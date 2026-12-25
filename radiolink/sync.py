"""Synchronisation. Week 2: frame detection by normalised correlation with the preamble.

The metric at sample n correlates the preamble with matched-filter samples spaced one symbol
apart starting at n:

    m[n] = |sum_k conj(p_k) y[n + k*sps]| / ( ||p|| * sqrt(sum_k |y[n + k*sps]|^2) )

It lies in [0, 1], ignores the carrier phase (it uses a magnitude) and ignores the signal
level (it is normalised). On noise alone, the symbol-spaced samples after a root-raised-cosine
matched filter are independent complex Gaussians, so m^2 follows Beta(1, L - 1) and

    P(m > t) = (1 - t^2)^(L - 1)        for a preamble of L symbols.

That closed form sets the detection threshold for a chosen false-alarm rate. Coherent
correlation needs the carrier frequency offset to be small: an offset of f (as a fraction of
the symbol rate) rotates the phase by 360 * f * L degrees across the preamble.
"""

import numpy as np


def threshold_for_pfa(pfa: float, preamble_len: int) -> float:
    """Threshold t with P(m > t) = pfa per position on noise alone."""
    return float(np.sqrt(1.0 - pfa ** (1.0 / (preamble_len - 1))))


def pfa_for_threshold(t, preamble_len: int):
    """False-alarm probability per position for threshold t (inverse of threshold_for_pfa)."""
    return (1.0 - np.asarray(t, dtype=np.float64) ** 2) ** (preamble_len - 1)


def preamble_metric(y: np.ndarray, preamble: np.ndarray, sps: int) -> tuple[np.ndarray, np.ndarray]:
    """Normalised correlation metric and raw correlation for every start sample n.

    Returns (metric, corr), both of length len(y) - (L - 1) * sps. corr[n] carries the
    carrier phase at a correct detection: angle(corr[n]) is the phase offset of the frame.
    """
    L = preamble.size
    n_out = y.size - (L - 1) * sps
    if n_out <= 0:
        return np.zeros(0), np.zeros(0, dtype=np.complex128)
    corr = np.zeros(n_out, dtype=np.complex128)
    energy = np.zeros(n_out)
    ones = np.ones(L)
    for phase in range(sps):
        branch = y[phase::sps]  # samples phase, phase + sps, phase + 2*sps, ...
        if branch.size < L:
            continue
        c = np.correlate(branch, preamble, mode="valid")  # sum_k branch[j + k] * conj(p[k])
        e = np.convolve(np.abs(branch) ** 2, ones, mode="valid")
        idx = phase + sps * np.arange(c.size)
        keep = idx < n_out
        corr[idx[keep]] = c[keep]
        energy[idx[keep]] = e[keep]
    norm = np.linalg.norm(preamble) * np.sqrt(energy)
    metric = np.divide(np.abs(corr), norm, out=np.zeros(n_out), where=norm > 0)
    return metric, corr


def detect(metric: np.ndarray, threshold: float) -> int | None:
    """Index of the strongest correlation peak if it clears the threshold, else None."""
    if metric.size == 0:
        return None
    n = int(np.argmax(metric))
    return n if metric[n] > threshold else None
