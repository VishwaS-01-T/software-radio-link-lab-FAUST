"""Error counting and signal-quality metrics."""

from dataclasses import dataclass
from typing import Callable

import numpy as np


def bit_errors(tx_bits: np.ndarray, rx_bits: np.ndarray) -> int:
    return int(np.count_nonzero(np.asarray(tx_bits) != np.asarray(rx_bits)))


@dataclass
class BerResult:
    errors: int
    bits: int

    @property
    def ber(self) -> float:
        return self.errors / self.bits if self.bits else float("nan")


def ber_monte_carlo(
    run_chunk: Callable[[int, np.random.Generator], tuple[int, int]],
    rng: np.random.Generator,
    target_errors: int = 100,
    max_bits: int = 10_000_000,
    chunk_bits: int = 1_000_000,
) -> BerResult:
    """Run chunks until `target_errors` errors are seen or `max_bits` is reached.

    Counting errors rather than bits keeps the relative error of every point similar:
    about 1/sqrt(target_errors), so 100 errors gives roughly 10 percent.
    run_chunk(n_bits, rng) must return (errors, bits_simulated).
    """
    errors = bits = 0
    while errors < target_errors and bits < max_bits:
        n = min(chunk_bits, max_bits - bits)
        e, b = run_chunk(n, rng)
        errors += e
        bits += b
    return BerResult(errors, bits)


def ebn0_at_ber(ebn0_db: np.ndarray, ber: np.ndarray, target: float) -> float:
    """Eb/N0 where a BER curve crosses `target`, interpolating log10(BER) linearly in dB."""
    ebn0_db, ber = np.asarray(ebn0_db, dtype=np.float64), np.asarray(ber, dtype=np.float64)
    logb = np.log10(np.maximum(ber, 1e-300))
    i = int(np.flatnonzero(logb < np.log10(target))[0])
    x0, x1, y0, y1 = ebn0_db[i - 1], ebn0_db[i], logb[i - 1], logb[i]
    return float(x0 + (np.log10(target) - y0) * (x1 - x0) / (y1 - y0))


def evm_rms(received: np.ndarray, reference: np.ndarray) -> float:
    """RMS error vector magnitude as a fraction of the reference RMS amplitude.

    In AWGN with no other impairment, EVM^2 = N0 / Es, so EVM is about 1/sqrt(Es/N0).
    """
    err = np.mean(np.abs(received - reference) ** 2)
    ref = np.mean(np.abs(reference) ** 2)
    return float(np.sqrt(err / ref))
