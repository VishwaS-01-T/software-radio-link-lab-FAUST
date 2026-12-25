"""Bit-level helpers: PRBS test patterns, CRC-16 and byte/bit conversion.

Bits are numpy uint8 arrays holding 0 or 1, most significant bit first.
"""

from functools import lru_cache

import numpy as np

PRBS15_PERIOD = 2**15 - 1


@lru_cache(maxsize=1)
def _prbs15_period(seed: int) -> np.ndarray:
    """One full period of PRBS-15 (polynomial x^15 + x^14 + 1) from a Fibonacci LFSR."""
    state = seed
    out = np.empty(PRBS15_PERIOD, dtype=np.uint8)
    for i in range(PRBS15_PERIOD):
        # Taps at stages 15 and 14 (bits 14 and 13 of the 15-bit register).
        bit = ((state >> 14) ^ (state >> 13)) & 1
        out[i] = bit
        state = ((state << 1) | bit) & 0x7FFF
    return out


def prbs15(n: int, seed: int = 0x7FFF) -> np.ndarray:
    """Return n bits of PRBS-15, repeating with period 32767.

    The seed is the initial 15-bit register state and must be non-zero.
    """
    if not 0 < seed <= 0x7FFF:
        raise ValueError("seed must be a non-zero 15-bit value")
    period = _prbs15_period(seed)
    reps = -(-n // PRBS15_PERIOD)  # ceiling division
    return np.tile(period, reps)[:n]


def crc16_ccitt_false(data: bytes) -> int:
    """CRC-16/CCITT-FALSE: polynomial 0x1021, init 0xFFFF, no reflection, no final XOR."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def bytes_to_bits(data: bytes | np.ndarray) -> np.ndarray:
    """Unpack bytes into bits, most significant bit first."""
    return np.unpackbits(np.frombuffer(bytes(data), dtype=np.uint8))


def bits_to_bytes(bits: np.ndarray) -> bytes:
    """Pack bits (MSB first) into bytes. The bit count must be a multiple of 8."""
    bits = np.asarray(bits, dtype=np.uint8)
    if bits.size % 8:
        raise ValueError("bit count must be a multiple of 8")
    return np.packbits(bits).tobytes()
