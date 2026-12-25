"""BPSK and Gray-mapped QPSK with unit average symbol energy.

Mapping conventions:
  BPSK: bit 0 -> +1, bit 1 -> -1
  QPSK: bit pair (b0, b1) -> ((1 - 2*b0) + 1j*(1 - 2*b1)) / sqrt(2)
        b0 rides on I and b1 on Q, so neighbouring symbols differ in one bit (Gray).
"""

import numpy as np

BITS_PER_SYMBOL = {"bpsk": 1, "qpsk": 2}


def bpsk(bits: np.ndarray) -> np.ndarray:
    return (1.0 - 2.0 * np.asarray(bits, dtype=np.float64)).astype(np.complex128)


def bpsk_demap_hard(symbols: np.ndarray) -> np.ndarray:
    return (np.real(symbols) < 0).astype(np.uint8)


def qpsk(bits: np.ndarray) -> np.ndarray:
    bits = np.asarray(bits, dtype=np.float64)
    if bits.size % 2:
        raise ValueError("QPSK needs an even number of bits")
    pairs = bits.reshape(-1, 2)
    return ((1.0 - 2.0 * pairs[:, 0]) + 1j * (1.0 - 2.0 * pairs[:, 1])) / np.sqrt(2.0)


def qpsk_demap_hard(symbols: np.ndarray) -> np.ndarray:
    out = np.empty((symbols.size, 2), dtype=np.uint8)
    out[:, 0] = np.real(symbols) < 0
    out[:, 1] = np.imag(symbols) < 0
    return out.reshape(-1)


MODULATORS = {"bpsk": bpsk, "qpsk": qpsk}
HARD_DEMAPPERS = {"bpsk": bpsk_demap_hard, "qpsk": qpsk_demap_hard}
