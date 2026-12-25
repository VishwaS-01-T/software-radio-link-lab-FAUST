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


def bpsk_demap_soft(symbols: np.ndarray, n0: float | None = None) -> np.ndarray:
    """Soft values, positive for bit 0. With n0 given they are LLRs: 4 * Re(r) / N0."""
    soft = np.real(symbols).astype(np.float64)
    return soft * 4.0 / n0 if n0 else soft


def qpsk_demap_soft(symbols: np.ndarray, n0: float | None = None) -> np.ndarray:
    """Soft values [I0, Q0, I1, Q1, ...], positive for bit 0. With n0 they are LLRs: 2*sqrt(2)*x / N0."""
    soft = np.empty(2 * symbols.size)
    soft[0::2] = np.real(symbols)
    soft[1::2] = np.imag(symbols)
    return soft * 2.0 * np.sqrt(2.0) / n0 if n0 else soft


MODULATORS = {"bpsk": bpsk, "qpsk": qpsk}
HARD_DEMAPPERS = {"bpsk": bpsk_demap_hard, "qpsk": qpsk_demap_hard}
SOFT_DEMAPPERS = {"bpsk": bpsk_demap_soft, "qpsk": qpsk_demap_soft}
