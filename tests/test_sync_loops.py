"""Week 3: coarse frequency, Gardner timing, Costas carrier and the full receiver."""

import numpy as np
import pytest

from radiolink import channel, frame, mod, pulse, rx, sync, tx

SPS, BETA, SPAN = 8, 0.35, 10


def impaired_frame(rng, payload, ebn0_db, **impairments):
    y, start = channel.apply(tx.transmit(payload, seq=1), ebn0_db, 2, rng, sps=SPS, **impairments)
    return y, start


def test_sample_clock_offset_scales_frequency():
    f, ppm = 0.03, 500.0
    n = np.arange(6000)
    y = channel.sample_clock_offset(np.exp(2j * np.pi * f * n), ppm)
    m = np.arange(200, y.size - 200)
    assert np.max(np.abs(y[m] - np.exp(2j * np.pi * f * (1 + ppm * 1e-6) * m))) < 1e-4


@pytest.mark.parametrize("cfo", [0.0, 0.0123, -0.037, 0.08])
def test_coarse_cfo_estimate(cfo):
    rng = np.random.default_rng(50)
    y, _ = impaired_frame(rng, rng.bytes(128), 6.0, cfo_norm=cfo, phase_rad=1.3, max_pad=400)
    est = sync.coarse_cfo(pulse.matched_filter(y, SPS, BETA, SPAN), SPS)
    assert est == pytest.approx(cfo, abs=2e-4)


def test_cubic_interpolation_is_exact_for_cubics():
    n = np.arange(50, dtype=np.float64)
    x = 0.5 * n**3 - 2 * n**2 + n - 7
    t = np.array([3.25, 10.5, 20.9])
    assert np.allclose(sync.interp_cubic(x, t), 0.5 * t**3 - 2 * t**2 + t - 7)


def test_gardner_s_curve_has_positive_slope_and_zero_crossing():
    offsets, errors = sync.gardner_s_curve(BETA, SPS, SPAN)
    assert sync.gardner_gain(BETA, SPS, SPAN) > 0
    assert abs(errors[offsets.size // 2]) < 1e-3  # zero error at the right timing


def test_gardner_converges_from_wrong_start():
    rng = np.random.default_rng(51)
    s = tx.transmit(rng.bytes(64), seq=0)
    y, start = channel.apply(s, 30.0, 2, rng, sps=SPS, timing_offset=0.37, max_pad=200)
    ymf = pulse.matched_filter(y, SPS, BETA, SPAN)
    truth0 = start + 2 * pulse.filter_delay(SPS, SPAN) + 0.37 * SPS
    truth = truth0 + SPS * np.arange(330)
    # Start 2.5 samples late with a wide loop (bn = 0.02) so it settles within the frame.
    _, pos = sync.gardner(ymf, truth0 + 2.5, 330, SPS, BETA, SPAN, bn=0.02)
    error = pos - truth
    assert abs(error[0]) > 2.0
    # What remains is the Gardner detector's pattern-dependent jitter.
    assert np.sqrt(np.mean(error[60:] ** 2)) < 0.25
    # The default, narrower loop (bn = 0.01) started on time jitters about half as much.
    _, pos = sync.gardner(ymf, truth0, 330, SPS, BETA, SPAN)
    assert np.sqrt(np.mean((pos - truth)[60:] ** 2)) < 0.15


def test_preamble_phase_estimate():
    rng = np.random.default_rng(55)
    p = frame.preamble_symbols()
    noisy = p * np.exp(-1.1j) + 0.3 * (rng.standard_normal(p.size) + 1j * rng.standard_normal(p.size))
    assert sync.preamble_phase(noisy, p) == pytest.approx(-1.1, abs=0.1)


def test_costas_pulls_in_residual_frequency():
    rng = np.random.default_rng(52)
    symbols = mod.qpsk(rng.integers(0, 2, 1200, dtype=np.uint8))
    w = 2 * np.pi * 0.002  # 0.002 cycles per symbol
    received = symbols * np.exp(1j * (0.3 + w * np.arange(symbols.size)))
    z, _, freqs = sync.costas(received, "qpsk")
    assert freqs[-1] == pytest.approx(w, rel=0.02)
    _, rotation = sync.resolve_ambiguity(z, symbols[:63], "qpsk")
    assert np.allclose(z[400:] * np.exp(-1j * rotation), symbols[400:], atol=0.05)


def test_resolve_ambiguity_fixes_90_degree_rotation():
    p = frame.preamble_symbols()
    fixed, rotation = sync.resolve_ambiguity(p * 1j, p)
    assert rotation == pytest.approx(np.pi / 2)
    assert np.allclose(fixed, p)


@pytest.mark.parametrize("seed", range(5))
def test_receiver_decodes_with_all_impairments(seed):
    rng = np.random.default_rng(100 + seed)
    payload = rng.bytes(128)
    y, _ = impaired_frame(
        rng, payload, 12.0,
        cfo_norm=rng.uniform(-0.05, 0.05), phase_rad=rng.uniform(-np.pi, np.pi),
        timing_offset=rng.uniform(0, 1), clock_ppm=100.0, max_pad=400,
    )
    f = rx.receive(y)
    assert f is not None and f.crc_ok and f.payload == payload


def test_week2_receiver_fails_where_week3_succeeds():
    rng = np.random.default_rng(53)
    payload = rng.bytes(128)
    y, _ = impaired_frame(rng, payload, 15.0, cfo_norm=0.01, timing_offset=0.5, max_pad=400)
    baseline = rx.receive_aligned(y)
    assert baseline is None or not baseline.crc_ok
    assert rx.receive(y).payload == payload


def test_receiver_returns_none_on_noise():
    rng = np.random.default_rng(54)
    assert rx.receive(rng.standard_normal(6000) + 1j * rng.standard_normal(6000)) is None
