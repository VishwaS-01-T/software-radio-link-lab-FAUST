import numpy as np
import pytest

from radiolink import channel, fhss, mod


def test_hop_sequence_is_shared_and_spread():
    a = fhss.hop_sequence(10_000, seed=7)
    assert np.array_equal(a, fhss.hop_sequence(10_000, seed=7))
    assert not np.array_equal(a, fhss.hop_sequence(10_000, seed=8))
    counts = np.bincount(a, minlength=fhss.N_CHANNELS)
    assert counts.min() > 0.8 * 10_000 / fhss.N_CHANNELS


def test_hop_slices_cover_every_symbol_once():
    slices = fhss.hop_slices(281, 16)
    assert len(slices) == 16
    assert np.array_equal(np.concatenate(slices), np.arange(281))


def test_interfered_hops_are_noisier_and_detected():
    rng = np.random.default_rng(70)
    symbols = mod.qpsk(rng.integers(0, 2, 2 * 576, dtype=np.uint8))
    channels = np.arange(16)  # hop h on channel h
    interfered = np.zeros(16, dtype=bool)
    interfered[[3, 9]] = True
    rx, hit = fhss.apply_hops(symbols, channels, interfered, 10.0, 2, rng, sir_db=-10.0)
    assert hit.tolist() == interfered.tolist()
    est = fhss.estimate_hop_noise(rx, 16)
    clean = est[~hit]
    assert np.all(est[hit] > 10 * clean.max())
    assert np.median(clean) == pytest.approx(channel.noise_n0(10.0, 2), rel=0.3)


def test_per_symbol_expansion():
    v = fhss.per_symbol(np.array([1.0, 2.0, 3.0]), 10)
    assert v.tolist() == [1, 1, 1, 1, 2, 2, 2, 3, 3, 3]
