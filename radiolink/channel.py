"""Channel models. Week 1: additive white Gaussian noise at one sample per symbol."""

import numpy as np


def noise_n0(ebn0_db: float, bits_per_symbol: int, code_rate: float = 1.0, es: float = 1.0) -> float:
    """Noise spectral density N0 for a target Eb/N0.

    Eb = Es / (bits_per_symbol * code_rate), so N0 = Es / (k * R * Eb/N0).
    Leaving out the code rate here is the classic way to fake a coding gain.
    """
    ebn0 = 10.0 ** (ebn0_db / 10.0)
    return es / (bits_per_symbol * code_rate * ebn0)


def awgn(
    symbols: np.ndarray,
    ebn0_db: float,
    bits_per_symbol: int,
    rng: np.random.Generator,
    code_rate: float = 1.0,
    es: float = 1.0,
) -> np.ndarray:
    """Add complex white Gaussian noise with variance N0 (N0/2 per real dimension).

    Assumes one sample per symbol and symbols with average energy `es`.
    """
    n0 = noise_n0(ebn0_db, bits_per_symbol, code_rate, es)
    noise = rng.standard_normal(symbols.size) + 1j * rng.standard_normal(symbols.size)
    return symbols + np.sqrt(n0 / 2.0) * noise
