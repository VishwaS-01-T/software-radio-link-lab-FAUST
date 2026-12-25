import numpy as np
import pytest

from radiolink import channel, frame, pulse, rx, sync, tx

SPS, BETA, SPAN = 8, 0.35, 10


def test_threshold_and_pfa_are_inverses():
    t = sync.threshold_for_pfa(1e-6, 63)
    assert t == pytest.approx(0.447, abs=1e-3)
    assert sync.pfa_for_threshold(t, 63) == pytest.approx(1e-6)


def test_metric_finds_exact_start_without_noise():
    s = tx.transmit(b"payload", seq=1)
    y = np.concatenate([np.zeros(333), s, np.zeros(200)])
    metric, _ = sync.preamble_metric(pulse.matched_filter(y, SPS, BETA, SPAN), frame.preamble_symbols(), SPS)
    assert sync.detect(metric, 0.9) == 333 + 2 * pulse.filter_delay(SPS, SPAN)
    assert metric.max() == pytest.approx(1.0, abs=0.01)


def test_detection_ignores_carrier_phase():
    rng = np.random.default_rng(40)
    s = tx.transmit(b"payload", seq=1)
    y, start = channel.apply(s, 6.0, 2, rng, sps=SPS, phase_rad=2.2, max_pad=1500)
    metric, corr = sync.preamble_metric(pulse.matched_filter(y, SPS, BETA, SPAN), frame.preamble_symbols(), SPS)
    n0 = sync.detect(metric, sync.threshold_for_pfa(1e-6, 63))
    assert n0 == start + 2 * pulse.filter_delay(SPS, SPAN)
    assert np.angle(corr[n0]) == pytest.approx(2.2, abs=0.1)


def test_noise_alone_rarely_crosses_threshold():
    rng = np.random.default_rng(41)
    noise = rng.standard_normal(200_000) + 1j * rng.standard_normal(200_000)
    metric, _ = sync.preamble_metric(pulse.matched_filter(noise, SPS, BETA, SPAN), frame.preamble_symbols(), SPS)
    t = 0.30  # loose threshold, so false alarms are common enough to count
    measured = np.mean(metric > t)
    assert measured == pytest.approx(sync.pfa_for_threshold(t, 63), rel=0.25)


@pytest.mark.parametrize("phase", [0.0, 1.0, -2.5])
def test_receive_aligned_decodes_frame(phase):
    rng = np.random.default_rng(42)
    payload = bytes(range(32))
    y, _ = channel.apply(tx.transmit(payload, seq=9), 12.0, 2, rng, sps=SPS, phase_rad=phase, max_pad=800)
    f = rx.receive_aligned(y)
    assert f is not None and f.crc_ok
    assert (f.seq, f.payload) == (9, payload)


def test_receive_aligned_returns_none_on_noise():
    rng = np.random.default_rng(43)
    assert rx.receive_aligned(rng.standard_normal(5000) + 1j * rng.standard_normal(5000)) is None
