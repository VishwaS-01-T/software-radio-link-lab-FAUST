import numpy as np
import pytest

from radiolink import channel, pulse, tx


def test_frequency_offset_measured_from_phase_slope():
    sps, cfo = 8, 0.0123
    y = channel.frequency_offset(np.ones(4000, dtype=np.complex128), cfo, sps, phase_rad=0.4)
    slope = np.mean(np.angle(y[1:] * np.conj(y[:-1])))  # radians per sample
    assert slope * sps / (2 * np.pi) == pytest.approx(cfo, rel=1e-9)
    assert np.angle(y[0]) == pytest.approx(0.4)


@pytest.mark.parametrize("delay", [0.0, 0.37, 3.0, 5.62])
def test_fractional_delay_on_a_tone(delay):
    f = 0.03  # cycles per sample, well inside the band of an 8x-oversampled signal
    n = np.arange(2000)
    x = np.exp(2j * np.pi * f * n)
    y = channel.fractional_delay(x, delay)
    assert y.size == x.size + int(np.ceil(delay))
    m = np.arange(200, 1800)
    expected = np.exp(2j * np.pi * f * (m - delay))
    assert np.max(np.abs(y[m] - expected)) < 1e-3


def test_fractional_delay_moves_the_pulse_peak():
    # Delay a shaped single symbol by 2.5 samples; the matched-filter peak should move by 2.5.
    sps, span = 8, 10
    s = pulse.shape(np.array([1.0 + 0j]), sps, 0.35, span)
    y = pulse.matched_filter(channel.fractional_delay(s, 2.5), sps, 0.35, span)
    k = int(np.argmax(np.abs(y)))
    # Parabolic interpolation around the peak sample.
    a, b, c = np.abs(y[k - 1 : k + 2])
    peak = k + 0.5 * (a - c) / (a - 2 * b + c)
    assert peak == pytest.approx(2 * pulse.filter_delay(sps, span) + 2.5, abs=0.05)


def test_pad_random_reports_start():
    rng = np.random.default_rng(30)
    x = np.arange(1, 11, dtype=np.complex128)
    buf, start = channel.pad_random(x, rng, 50)
    assert buf.size == 60
    assert np.array_equal(buf[start : start + 10], x)
    assert np.count_nonzero(buf) == 10


def test_apply_without_impairments_is_plain_awgn():
    rng_a, rng_b = np.random.default_rng(31), np.random.default_rng(31)
    s = tx.transmit(b"abc", seq=1)
    y, start = channel.apply(s, 6.0, 2, rng_a, sps=8)
    assert start == 0
    assert np.allclose(y, channel.awgn(s.astype(np.complex128), 6.0, 2, rng_b))
