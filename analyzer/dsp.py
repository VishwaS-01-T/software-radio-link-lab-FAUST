"""Spectrum estimation.

Power is normalised so that a complex tone of amplitude 1 sitting exactly on a bin reads 0 dBFS:
the window's coherent gain (its sum) is divided out. A Hann window has a coherent gain of 0.5
(-6 dB if not corrected) and an equivalent noise bandwidth of 1.5 bins, so white noise of total
power P reads P * 1.5 / N per bin. A tone between two bins reads up to 1.42 dB low (scalloping).
"""

import numpy as np

EPS = 1e-20


def window(n: int, kind: str = "hann") -> np.ndarray:
    if kind == "hann":
        return np.hanning(n + 1)[:-1]  # periodic Hann: exact for spectral analysis
    if kind == "rect":
        return np.ones(n)
    if kind == "flattop":
        k = np.arange(n) / n
        a = [0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368]
        return sum(c * np.cos(2 * np.pi * i * k) * (-1) ** i for i, c in enumerate(a))
    raise ValueError(f"unknown window {kind}")


def enbw_bins(w: np.ndarray) -> float:
    """Equivalent noise bandwidth in bins: N * sum(w^2) / sum(w)^2 (1.5 for Hann)."""
    return float(w.size * np.sum(w**2) / np.sum(w) ** 2)


def power_spectrum(block: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Linear power per bin, DC in the middle (fftshift), normalised to dBFS for tones."""
    x = np.fft.fftshift(np.fft.fft(block * w))
    return (np.abs(x) ** 2) / np.sum(w) ** 2


def to_db(p: np.ndarray) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(p, EPS))


def bin_freqs(n: int, sample_rate: float, center_freq: float = 0.0) -> np.ndarray:
    """Absolute frequency of each bin after fftshift."""
    return center_freq + np.fft.fftshift(np.fft.fftfreq(n, 1.0 / sample_rate))


def welch(blocks: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Average of linear power spectra over the rows of `blocks` (no overlap)."""
    return np.mean([power_spectrum(b, w) for b in blocks], axis=0)


class ExpAverager:
    """Exponential averaging of linear power: avg = (1 - alpha) * avg + alpha * new.

    alpha = 1 shows every frame raw; smaller alpha smooths noise at the cost of response time
    (about 1/alpha frames).
    """

    def __init__(self, alpha: float = 0.3):
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha, self.value = alpha, None

    def update(self, p: np.ndarray) -> np.ndarray:
        if self.value is None or self.value.shape != p.shape:
            self.value = p.copy()
        else:
            self.value = (1 - self.alpha) * self.value + self.alpha * p
        return self.value
