"""Spectrum analyser: sources, stream, DSP, detectors, engine."""

import json
import time

import numpy as np
import pytest

from analyzer import detectors, dsp, engine, sources
from radiolink import pulse

FS, N = 2e6, 4096


# --- sources --------------------------------------------------------------------------------------


def test_synthetic_levels():
    sc = sources.Scenario(noise_dbfs=-200, tones=[sources.Tone(100 * FS / N, -10.0)],
                          signals=[sources.QpskSignal(250e3, -20.0)])
    x = sources.SyntheticSource(sc, FS, seed=1).read(1 << 18)
    p = dsp.welch(x.reshape(-1, N), dsp.window(N))
    assert dsp.to_db(p)[N // 2 + 100] == pytest.approx(-10.0, abs=0.05)
    noise_only = sources.SyntheticSource(sources.Scenario(noise_dbfs=-30.0), FS, seed=2).read(1 << 18)
    assert 10 * np.log10(np.mean(np.abs(noise_only) ** 2)) == pytest.approx(-30.0, abs=0.05)


def test_synthetic_qpsk_is_seamless_across_chunks():
    sc = sources.Scenario(noise_dbfs=-200, signals=[sources.QpskSignal(250e3, 0.0)])
    src = sources.SyntheticSource(sc, FS, seed=3)
    rng = np.random.default_rng(0)
    x = np.concatenate([src.read(int(n)) for n in rng.integers(1, 3000, 200)])
    sps, span = 8, 10
    y = pulse.matched_filter(x, sps, 0.35, span) / np.sqrt(sps)  # undo the power scaling
    symbols = y[span * sps + sps * np.arange(span, x.size // sps - 2 * span)]
    ideal = (np.sign(symbols.real) + 1j * np.sign(symbols.imag)) / np.sqrt(2)
    assert np.sqrt(np.mean(np.abs(symbols - ideal) ** 2)) < 0.03


def test_synthetic_tone_switches_on_at_time():
    sc = sources.Scenario(noise_dbfs=-200, tones=[sources.Tone(1000.0, 0.0, on_s=0.001)])
    x = sources.SyntheticSource(sc, FS).read(4000)
    assert np.all(np.abs(x[:2000]) < 1e-6) and np.allclose(np.abs(x[2000:]), 1.0, atol=1e-4)


def test_file_source_reads_sigmf_and_loops(tmp_path):
    data = (np.arange(100) + 1j).astype(np.complex64)
    data.tofile(tmp_path / "rec.sigmf-data")
    meta = {"global": {"core:datatype": "cf32_le", "core:sample_rate": 48000, "core:version": "1.0.0"},
            "captures": [{"core:sample_start": 0, "core:frequency": 433.9e6}], "annotations": []}
    (tmp_path / "rec.sigmf-meta").write_text(json.dumps(meta))
    src = sources.FileSource(tmp_path / "rec.sigmf-meta", loop=True)
    assert (src.sample_rate, src.center_freq) == (48000.0, 433.9e6)
    assert np.array_equal(src.read(150), np.concatenate([data, data[:50]]))
    once = sources.FileSource(tmp_path / "rec.sigmf-data")
    assert once.read(150).size == 100


def test_block_stream_drops_oldest_when_consumer_is_slow():
    src = sources.SyntheticSource(sources.Scenario(), FS)
    stream = sources.BlockStream(src, N, max_blocks=4).start()
    time.sleep(0.3)  # never consume for a while
    stream.stop()
    assert stream.dropped > 0
    assert len(stream.queue) == 4


def test_block_stream_ends_with_finite_source(tmp_path):
    np.zeros(3 * N + 10, dtype=np.complex64).tofile(tmp_path / "x.cfile")
    stream = sources.BlockStream(sources.FileSource(tmp_path / "x.cfile", sample_rate=FS), N).start()
    blocks = []
    while (b := stream.get(timeout=1.0)) is not None:
        blocks.append(b)
    assert len(blocks) == 3


# --- DSP ------------------------------------------------------------------------------------------


def test_full_scale_tone_reads_0_dbfs_in_the_right_bin():
    n = np.arange(N)
    k = 321
    p = dsp.power_spectrum(np.exp(2j * np.pi * k * n / N), dsp.window(N))
    assert np.argmax(p) == N // 2 + k
    assert dsp.to_db(p).max() == pytest.approx(0.0, abs=1e-9)
    assert dsp.bin_freqs(N, FS)[N // 2 + k] == pytest.approx(k * FS / N)


def test_hann_scalloping_and_flat_top():
    n = np.arange(N)
    half_bin = np.exp(2j * np.pi * 100.5 * n / N)
    assert dsp.to_db(dsp.power_spectrum(half_bin, dsp.window(N))).max() == pytest.approx(-1.42, abs=0.01)
    assert dsp.to_db(dsp.power_spectrum(half_bin, dsp.window(N, "flattop"))).max() == pytest.approx(0.0, abs=0.05)
    assert dsp.enbw_bins(dsp.window(N)) == pytest.approx(1.5)


def test_white_noise_floor_matches_enbw():
    rng = np.random.default_rng(80)
    x = (rng.standard_normal((200, N)) + 1j * rng.standard_normal((200, N))) * np.sqrt(0.5 * 1e-3)
    p = dsp.welch(x, dsp.window(N))
    assert dsp.to_db(np.array([np.mean(p)]))[0] == pytest.approx(-30.0 + 10 * np.log10(1.5 / N), abs=0.1)


def test_exp_averager():
    avg = dsp.ExpAverager(0.5)
    avg.update(np.array([4.0]))
    assert avg.update(np.array([0.0]))[0] == pytest.approx(2.0)


# --- detectors ------------------------------------------------------------------------------------


def test_peaks_found_with_sub_bin_frequency_accuracy():
    n = np.arange(N)
    f1, f2 = 123.3 * FS / N, -401.7 * FS / N
    rng = np.random.default_rng(81)
    x = 0.1 * np.exp(2j * np.pi * f1 * n / FS) + 0.01 * np.exp(2j * np.pi * f2 * n / FS)
    # Average 32 blocks, as the engine does: a single raw spectrum has noise bins 10 dB above the median.
    noisy = x + 1e-4 * (rng.standard_normal((32, N)) + 1j * rng.standard_normal((32, N)))
    p = dsp.welch(noisy, dsp.window(N))
    freqs = dsp.bin_freqs(N, FS)
    peaks = detectors.find_peaks(p, freqs, detectors.noise_floor(p))
    assert len(peaks) == 2
    assert peaks[0].freq_hz == pytest.approx(f1, abs=0.1 * FS / N)
    assert peaks[1].freq_hz == pytest.approx(f2, abs=0.1 * FS / N)


def test_ripple_on_a_wideband_signal_is_not_a_peak():
    sc = sources.Scenario(noise_dbfs=-60, signals=[sources.QpskSignal(250e3, -20.0)],
                          tones=[sources.Tone(-700e3, -48.0)])
    x = sources.SyntheticSource(sc, FS, seed=6).read(33 * N)
    p = dsp.welch(x.reshape(-1, N), dsp.window(N))
    peaks = detectors.find_peaks(p, dsp.bin_freqs(N, FS), detectors.noise_floor(p))
    assert len(peaks) == 1
    assert peaks[0].freq_hz == pytest.approx(-700e3, abs=FS / N)


def test_occupied_bandwidth_of_shaped_qpsk():
    sc = sources.Scenario(noise_dbfs=-80, signals=[sources.QpskSignal(250e3, -10.0)])
    x = sources.SyntheticSource(sc, FS, seed=4).read(1 << 19)
    p = dsp.welch(x.reshape(-1, N), dsp.window(N))
    freqs = dsp.bin_freqs(N, FS)
    width, lo, hi = detectors.occupied_bandwidth(p, freqs, detectors.noise_floor(p))
    # 99 percent of an RRC (beta 0.35) spectrum lies within about 1.16 x the symbol rate.
    assert width / 250e3 == pytest.approx(1.16, abs=0.03)
    assert lo == pytest.approx(-hi, abs=2 * FS / N)


def frames_with(event_frame: int | None, n_frames: int, rng, kind: str = "tone") -> list[np.ndarray]:
    """Synthetic averaged spectra: a flat floor with small fluctuations, plus an event."""
    out = []
    for i in range(n_frames):
        p = 1e-9 * (1 + 0.1 * rng.standard_normal(512)) ** 2
        if event_frame is not None and i >= event_frame:
            if kind == "tone":
                p[300:303] *= 1000  # +30 dB in 3 bins
            else:
                p *= 4  # +6 dB everywhere
        out.append(p)
    return out


def test_detector_flags_new_tone_quickly_and_keeps_it():
    rng = np.random.default_rng(82)
    det = detectors.InterferenceDetector(512, history=10, snapshot_every=15, persist=3)
    freqs = np.arange(512.0)
    first_alert = None
    for i, p in enumerate(frames_with(75, 1000, rng)):
        alerts = det.update(p, freqs)
        if i < 75:
            assert alerts == []
        elif first_alert is None and alerts:
            first_alert = i
            assert alerts[0].kind == "narrowband"
            assert (alerts[0].lo_hz, alerts[0].hi_hz) == (300.0, 302.0)
            assert alerts[0].excess_db == pytest.approx(30.0, abs=2.0)
    assert first_alert is not None and first_alert - 75 < 15  # within a second at 15 frames/s
    assert alerts and alerts[0].since_frame == first_alert  # still flagged long after the history window


def test_detector_quiet_on_steady_scene():
    rng = np.random.default_rng(83)
    det = detectors.InterferenceDetector(512, history=10, snapshot_every=15)
    assert all(det.update(p, np.arange(512.0)) == [] for p in frames_with(None, 600, rng))


def test_detector_flags_noise_floor_rise():
    rng = np.random.default_rng(84)
    det = detectors.InterferenceDetector(512, history=10, snapshot_every=15)
    kinds = set()
    for p in frames_with(100, 200, rng, kind="floor"):
        kinds |= {a.kind for a in det.update(p, np.arange(512.0))}
    assert "floor_rise" in kinds


# --- engine ---------------------------------------------------------------------------------------


def test_engine_flags_interferer_in_recording_style_stream():
    fs, n = 250e3, 1024
    sc = sources.Scenario(noise_dbfs=-40, signals=[sources.QpskSignal(31.25e3, -20.0)],
                          tones=[sources.Tone(40e3, -30.0, on_s=5.0)])
    src = sources.SyntheticSource(sc, fs, seed=5)
    eng = engine.Engine(fs, fft_size=n, frame_rate=10)
    flagged_at = None
    while src.n < 8 * fs:
        f = eng.process(src.read(n))
        if f is None:
            continue
        if f.t_s < 5.0:
            assert f.alerts == [], f"false alert at {f.t_s:.2f} s"
        elif flagged_at is None and any(a.lo_hz <= 40e3 <= a.hi_hz for a in f.alerts):
            flagged_at = f.t_s
    assert flagged_at is not None and flagged_at - 5.0 < 1.0
