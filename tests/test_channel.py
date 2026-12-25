import numpy as np
import pytest

from radiolink import channel


def test_noise_variance_matches_n0():
    rng = np.random.default_rng(2)
    n = 400_000
    # Eb/N0 = 0 dB, 1 bit per symbol, Es = 1  ->  N0 = 1.
    noise = channel.awgn(np.zeros(n, dtype=np.complex128), 0.0, 1, rng)
    assert np.var(noise) == pytest.approx(1.0, rel=0.01)
    assert np.var(noise.real) == pytest.approx(0.5, rel=0.01)
    assert np.var(noise.imag) == pytest.approx(0.5, rel=0.01)


def test_code_rate_and_bits_per_symbol_scale_n0():
    base = channel.noise_n0(6.0, 1)
    assert channel.noise_n0(6.0, 2) == pytest.approx(base / 2)
    assert channel.noise_n0(6.0, 1, code_rate=0.5) == pytest.approx(base * 2)


def test_n0_drops_tenfold_per_10_db():
    assert channel.noise_n0(10.0, 1) == pytest.approx(channel.noise_n0(0.0, 1) / 10)
