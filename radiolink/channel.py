"""Channel models: additive white Gaussian noise and the impairments a receiver must undo."""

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
    """Add complex white Gaussian noise with variance N0 (N0/2 per real dimension) per sample.

    Valid at one sample per symbol, and at any oversampling when the pulse has unit energy:
    the matched filter then sees signal energy Es and noise variance N0, so Eb/N0 is preserved
    even though the per-sample SNR is lower by a factor of sps.
    """
    n0 = noise_n0(ebn0_db, bits_per_symbol, code_rate, es)
    noise = rng.standard_normal(symbols.size) + 1j * rng.standard_normal(symbols.size)
    return symbols + np.sqrt(n0 / 2.0) * noise


def frequency_offset(x: np.ndarray, cfo_norm: float, sps: int, phase_rad: float = 0.0) -> np.ndarray:
    """Rotate by a carrier frequency offset of cfo_norm * symbol rate, starting at phase_rad."""
    n = np.arange(x.size)
    return x * np.exp(1j * (2 * np.pi * cfo_norm * n / sps + phase_rad))


def fractional_delay(x: np.ndarray, delay_samples: float, ntaps: int = 63) -> np.ndarray:
    """Delay by any non-negative number of samples: an integer shift plus a windowed-sinc FIR.

    Output length is len(x) + ceil(delay_samples), so the tail is not cut off.
    """
    if delay_samples < 0:
        raise ValueError("delay must be non-negative")
    d_int = int(np.floor(delay_samples))
    frac = delay_samples - d_int
    half = (ntaps - 1) // 2
    n = np.arange(ntaps) - half
    h = np.sinc(n - frac) * np.blackman(ntaps)
    h /= h.sum()  # unity gain at DC
    y = np.convolve(x, h)[half : half + x.size + (1 if frac else 0)]
    return np.concatenate([np.zeros(d_int, dtype=y.dtype), y])


def sample_clock_offset(x: np.ndarray, ppm: float, ntaps: int = 31) -> np.ndarray:
    """Resample as if the receiver's sample clock ran ppm parts per million slow.

    Output sample m is the input at time m * (1 + ppm * 1e-6), found by windowed-sinc
    interpolation, so the symbol timing drifts by ppm * 1e-6 samples per sample.
    """
    eps = ppm * 1e-6
    n_out = int((x.size - 1) / (1 + eps)) + 1
    tau = np.arange(n_out) * (1 + eps)
    base = np.floor(tau).astype(np.int64)
    frac = tau - base
    half = ntaps // 2
    offsets = np.arange(-half, half + 1)
    idx = base[:, None] + offsets[None, :]
    w = np.sinc(frac[:, None] - offsets[None, :]) * np.blackman(ntaps)[None, :]
    w /= w.sum(axis=1, keepdims=True)
    padded = np.concatenate([np.zeros(half, dtype=np.complex128), x, np.zeros(half + 1, dtype=np.complex128)])
    return np.sum(padded[idx + half] * w, axis=1)


def pad_random(x: np.ndarray, rng: np.random.Generator, max_pad: int) -> tuple[np.ndarray, int]:
    """Place x at a random offset in a buffer of len(x) + max_pad zeros. Returns (buffer, start)."""
    start = int(rng.integers(0, max_pad + 1))
    out = np.zeros(x.size + max_pad, dtype=np.complex128)
    out[start : start + x.size] = x
    return out, start


def apply(
    tx: np.ndarray,
    ebn0_db: float,
    bits_per_symbol: int,
    rng: np.random.Generator,
    *,
    sps: int,
    code_rate: float = 1.0,
    cfo_norm: float = 0.0,
    phase_rad: float = 0.0,
    timing_offset: float = 0.0,
    clock_ppm: float = 0.0,
    max_pad: int = 0,
) -> tuple[np.ndarray, int]:
    """Timing offset (in symbols), sample-clock offset, a random start, frequency and phase
    offset, then AWGN.

    Returns (received, start), where start is the sample index at which the undelayed
    transmit waveform would begin; the timing offset adds timing_offset * sps on top.
    """
    y = fractional_delay(tx, timing_offset * sps) if timing_offset else tx.astype(np.complex128)
    if clock_ppm:
        y = sample_clock_offset(y, clock_ppm)
    start = 0
    if max_pad:
        y, start = pad_random(y, rng, max_pad)
    if cfo_norm or phase_rad:
        y = frequency_offset(y, cfo_norm, sps, phase_rad)
    return awgn(y, ebn0_db, bits_per_symbol, rng, code_rate), start
