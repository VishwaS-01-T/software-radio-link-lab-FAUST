"""Synchronisation: frequency, frame, timing and carrier.

Coarse frequency (coarse_cfo)
    QPSK symbols raised to the 4th power all become -1, so the 4th power of the received signal
    carries a tone at 4x the carrier frequency offset. An FFT finds it.

Frame detection (preamble_metric, detect)
    Normalised correlation with the known preamble; see below.

Timing (gardner)
    Gardner timing error detector at 2 samples per symbol, a cubic interpolator to sample at
    fractional positions, and a proportional-plus-integral loop filter.

Carrier (preamble_phase, costas)
    The phase measured on the preamble starts a Costas loop that is data-aided over the
    preamble and decision-directed after it.

Frame detection metric. The metric at sample n correlates the preamble with matched-filter samples spaced one symbol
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

import cmath
from functools import lru_cache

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


def parabolic_peak(v: np.ndarray, n: int) -> float:
    """Fractional offset (in samples, within +-0.5) of a peak at index n, from a parabola through 3 points."""
    if n <= 0 or n >= v.size - 1:
        return 0.0
    a, b, c = v[n - 1], v[n], v[n + 1]
    denom = a - 2 * b + c
    return float(0.5 * (a - c) / denom) if denom else 0.0


# --- coarse frequency ---------------------------------------------------------------------------


def coarse_cfo(y: np.ndarray, sps: int, max_cfo_norm: float = 0.1, fft_oversample: int = 8) -> float:
    """Blind 4th-power estimate of the carrier frequency offset, as a fraction of the symbol rate.

    The tone sits at 4 * offset; pulse shaping also puts weaker lines at 4 * offset +- symbol
    rate. Searching only |offset| <= max_cfo_norm keeps those out of the window as long as
    max_cfo_norm < 1/8. The FFT is zero-padded and the peak refined with a parabola.
    """
    z = y**4
    nfft = 1 << int(np.ceil(np.log2(z.size * fft_oversample)))
    mag = np.abs(np.fft.fft(z, nfft))
    freqs = np.fft.fftfreq(nfft)  # cycles per sample
    window = np.flatnonzero(np.abs(freqs) <= 4 * max_cfo_norm / sps)
    k = int(window[np.argmax(mag[window])])
    a, b, c = mag[(k - 1) % nfft], mag[k], mag[(k + 1) % nfft]
    denom = a - 2 * b + c
    delta = 0.5 * (a - c) / denom if denom else 0.0
    f4 = freqs[k] + delta / nfft
    return float(f4 / 4 * sps)


# --- timing ---------------------------------------------------------------------------------------


def interp_cubic(x: np.ndarray, t) -> np.ndarray:
    """Cubic Lagrange interpolation of x at fractional sample positions t (needs 1 <= t < len(x) - 2)."""
    t = np.asarray(t, dtype=np.float64)
    b = np.floor(t).astype(np.int64)
    mu = t - b
    return (
        -mu * (mu - 1) * (mu - 2) / 6 * x[b - 1]
        + (mu + 1) * (mu - 1) * (mu - 2) / 2 * x[b]
        - (mu + 1) * mu * (mu - 2) / 2 * x[b + 1]
        + (mu + 1) * mu * (mu - 1) / 6 * x[b + 2]
    )


def gardner_error(y_prev: complex, y_mid: complex, y_now: complex) -> float:
    """Gardner timing error: positive when sampling late, independent of carrier phase."""
    return float(np.real(np.conj(y_mid) * (y_now - y_prev)))


def loop_gains(bn: float, zeta: float, detector_gain: float) -> tuple[float, float]:
    """Proportional and integral gains of a second-order loop updated once per symbol.

    bn is the noise bandwidth normalised to the symbol rate; zeta the damping factor.
    Standard design, as in Rice, Digital Communications: A Discrete-Time Approach, appendix C.
    """
    theta = bn / (zeta + 1.0 / (4.0 * zeta))
    d = 1.0 + 2.0 * zeta * theta + theta**2
    return 4.0 * zeta * theta / d / detector_gain, 4.0 * theta**2 / d / detector_gain


@lru_cache(maxsize=8)
def gardner_s_curve(beta: float, sps: int, span: int, n_symbols: int = 4000) -> tuple[np.ndarray, np.ndarray]:
    """Mean Gardner error against timing offset (in samples) for noiseless random QPSK."""
    from radiolink import mod, pulse  # local import avoids a cycle at module load

    rng = np.random.default_rng(0)
    symbols = mod.qpsk(rng.integers(0, 2, 2 * n_symbols, dtype=np.uint8))
    y = pulse.matched_filter(pulse.shape(symbols, sps, beta, span), sps, beta, span)
    centres = 2 * pulse.filter_delay(sps, span) + sps * np.arange(span, n_symbols - span)
    offsets = np.linspace(-sps / 2, sps / 2, 33)
    errors = []
    for tau in offsets:
        now = interp_cubic(y, centres + tau)
        prev = interp_cubic(y, centres + tau - sps)
        mid = interp_cubic(y, centres + tau - sps / 2)
        errors.append(np.mean(np.real(np.conj(mid) * (now - prev))))
    return offsets, np.array(errors)


def gardner_gain(beta: float, sps: int, span: int) -> float:
    """Slope of the Gardner S-curve at zero offset, in error units per sample of timing error."""
    offsets, errors = gardner_s_curve(beta, sps, span)
    near = np.abs(offsets) <= sps / 8
    return float(np.polyfit(offsets[near], errors[near], 1)[0])


def gardner(
    y: np.ndarray, t0: float, n_symbols: int, sps: int, beta: float, span: int, bn: float = 0.01, zeta: float = 0.707
) -> tuple[np.ndarray, np.ndarray]:
    """Recover n_symbols on-time samples from matched-filter output y, starting near position t0.

    Returns (symbols, positions): the interpolated samples and the fractional positions used.
    Pure Python inner loop over Python complex numbers: much faster than numpy scalar indexing.
    """
    k1, k2 = loop_gains(bn, zeta, gardner_gain(beta, sps, span))
    xs = y.tolist()
    half = sps / 2

    def at(t: float) -> complex:
        b = int(t)
        mu = t - b
        return (
            -mu * (mu - 1) * (mu - 2) / 6 * xs[b - 1]
            + (mu + 1) * (mu - 1) * (mu - 2) / 2 * xs[b]
            - (mu + 1) * mu * (mu - 2) / 2 * xs[b + 1]
            + (mu + 1) * mu * (mu - 1) / 6 * xs[b + 2]
        )

    out = np.empty(n_symbols, dtype=np.complex128)
    pos = np.empty(n_symbols)
    t, integ = float(t0), 0.0
    prev = at(t - sps)
    for k in range(n_symbols):
        now = at(t)
        if k:  # the sample before the preamble is noise, so skip the first error
            e = ((now - prev) * at(t - half).conjugate()).real
            integ += k2 * e
            t -= k1 * e + integ  # late -> positive error -> sample earlier
        out[k], pos[k] = now, t
        prev = now
        t += sps
    return out, pos


# --- carrier --------------------------------------------------------------------------------------


def preamble_phase(samples: np.ndarray, preamble: np.ndarray) -> float:
    """Data-aided carrier phase from the preamble: the angle of its correlation with the known symbols.

    Only the phase is taken from the preamble. A frequency estimate from 63 noisy symbols
    (lag-1 phase differences) has an error of about 0.08 rad/symbol at 4.5 dB Eb/N0; seeding
    the Costas loop with it made the loop slip on about 7 percent of frames. The 4th-power
    estimate over the whole burst is around 1000 times more accurate, so the loop starts at zero.
    """
    return float(np.angle(np.sum(samples * np.conj(preamble))))


def _decide(z: complex, scheme: str) -> complex:
    if scheme == "qpsk":
        return complex(1.0 if z.real >= 0 else -1.0, 1.0 if z.imag >= 0 else -1.0) / np.sqrt(2.0)
    return complex(1.0 if z.real >= 0 else -1.0, 0.0)


def costas(
    symbols: np.ndarray,
    scheme: str = "qpsk",
    phase0: float = 0.0,
    freq0: float = 0.0,
    known: np.ndarray | None = None,
    bn: float = 0.02,
    zeta: float = 0.707,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decision-directed carrier loop. Uses `known` symbols as decisions while they last.

    Error = Im(z * conj(decision)), which is sin(phase error) for unit-energy symbols, so the
    detector gain is 1. Returns (corrected symbols, phase estimate, frequency estimate in rad/symbol).
    """
    k1, k2 = loop_gains(bn, zeta, 1.0)
    n = symbols.size
    out = np.empty(n, dtype=np.complex128)
    phases = np.empty(n)
    freqs = np.empty(n)
    known_list = [] if known is None else known.tolist()
    phase, freq = float(phase0), float(freq0)
    for i, s in enumerate(symbols.tolist()):
        z = s * cmath.exp(-1j * phase)
        d = known_list[i] if i < len(known_list) else _decide(z, scheme)
        e = (z * d.conjugate()).imag
        out[i], phases[i], freqs[i] = z, phase, freq
        freq += k2 * e
        phase += freq + k1 * e
    return out, phases, freqs


def resolve_ambiguity(symbols: np.ndarray, preamble: np.ndarray, scheme: str = "qpsk") -> tuple[np.ndarray, float]:
    """Rotate by the multiple of 90 degrees (180 for BPSK) that best matches the preamble."""
    step = np.pi / 2 if scheme == "qpsk" else np.pi
    angle = np.angle(np.sum(symbols[: preamble.size] * np.conj(preamble)))
    rotation = step * np.round(angle / step)
    return symbols * np.exp(-1j * rotation), float(rotation)
