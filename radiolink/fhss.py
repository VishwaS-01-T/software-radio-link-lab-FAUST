"""Frequency hopping, as a system-level model.

A frame is split into dwells ("hops"); each hop is sent on one of N channels chosen by a
pseudo-random sequence both ends share. An interferer occupies M of the channels. A hop that
lands on an interfered channel sees extra noise, modelled as Gaussian with power set by the
signal-to-interference ratio. Each hop is simulated at baseband with its own noise level,
not as a wideband waveform; that is enough to show why hopping needs coding to pay off.

Real systems derive the hop sequence from a shared secret key so an outsider cannot predict
it; here a seeded generator stands in for that.
"""

import numpy as np

from radiolink import channel, mod

N_CHANNELS = 16


def hop_sequence(n_hops: int, seed: int, n_channels: int = N_CHANNELS) -> np.ndarray:
    """Channel index for each hop. Same seed -> same sequence at both ends."""
    return np.random.default_rng(seed).integers(0, n_channels, n_hops)


def hop_slices(n_symbols: int, n_hops: int) -> list[np.ndarray]:
    """Split symbol indices into n_hops contiguous dwells of nearly equal length."""
    return np.array_split(np.arange(n_symbols), n_hops)


def apply_hops(
    symbols: np.ndarray,
    channels: np.ndarray,
    interfered: np.ndarray,
    ebn0_db: float,
    bits_per_symbol: int,
    rng: np.random.Generator,
    sir_db: float,
    code_rate: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Send each dwell on its channel. interfered[c] is True for channels the interferer occupies.

    Returns (received, hit) where hit[h] says whether hop h landed on an interfered channel.
    """
    n0 = channel.noise_n0(ebn0_db, bits_per_symbol, code_rate)
    hit = interfered[channels]
    var = np.empty(symbols.size)
    for h, idx in enumerate(hop_slices(symbols.size, channels.size)):
        var[idx] = n0 + (10 ** (-sir_db / 10) if hit[h] else 0.0)  # unit symbol energy
    noise = rng.standard_normal(symbols.size) + 1j * rng.standard_normal(symbols.size)
    return symbols + np.sqrt(var / 2) * noise, hit


def estimate_hop_noise(rx: np.ndarray, n_hops: int, scheme: str = "qpsk") -> np.ndarray:
    """Decision-directed noise variance per hop: mean squared distance to the nearest symbol.

    It underestimates very high noise (decisions snap to the wrong point), but interfered hops
    still stand out by an order of magnitude, which is all the decoder needs to down-weight them.
    """
    decide = mod.MODULATORS[scheme](mod.HARD_DEMAPPERS[scheme](rx))
    err = np.abs(rx - decide) ** 2
    return np.array([err[idx].mean() for idx in hop_slices(rx.size, n_hops)])


def per_symbol(values_per_hop: np.ndarray, n_symbols: int) -> np.ndarray:
    """Expand one value per hop to one value per symbol."""
    out = np.empty(n_symbols)
    for v, idx in zip(values_per_hop, hop_slices(n_symbols, values_per_hop.size)):
        out[idx] = v
    return out
