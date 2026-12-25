"""Root-raised-cosine pulse shaping and matched filtering.

The transmit and receive filters are the same unit-energy RRC. Their product is a raised
cosine, which has zero ISI at symbol instants, and the receive half is the matched filter.

Delay bookkeeping: each filter has (taps - 1) / 2 = span * sps / 2 samples of delay, so a
symbol sent at sample k * sps peaks at k * sps + span * sps after both filters.
"""

import numpy as np
from scipy.signal import oaconvolve, upfirdn


def rrc_taps(beta: float, sps: int, span: int) -> np.ndarray:
    """RRC impulse response covering `span` symbols at `sps` samples per symbol, unit energy."""
    if not 0.0 < beta <= 1.0:
        raise ValueError("beta must be in (0, 1]")
    if (span * sps) % 2:
        raise ValueError("span * sps must be even so the filter has a centre tap")

    t = (np.arange(span * sps + 1) - span * sps / 2) / sps  # time in symbol periods
    h = np.empty_like(t)
    at_zero = np.isclose(t, 0.0)
    at_pole = np.isclose(np.abs(t), 1.0 / (4.0 * beta))  # where the closed form divides by zero
    regular = ~(at_zero | at_pole)

    tr = t[regular]
    h[regular] = (np.sin(np.pi * tr * (1 - beta)) + 4 * beta * tr * np.cos(np.pi * tr * (1 + beta))) / (
        np.pi * tr * (1 - (4 * beta * tr) ** 2)
    )
    h[at_zero] = 1 - beta + 4 * beta / np.pi
    h[at_pole] = (beta / np.sqrt(2)) * (
        (1 + 2 / np.pi) * np.sin(np.pi / (4 * beta)) + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta))
    )
    return h / np.sqrt(np.sum(h**2))


def filter_delay(sps: int, span: int) -> int:
    """Delay of one RRC filter in samples."""
    return span * sps // 2


def shape(symbols: np.ndarray, sps: int, beta: float, span: int) -> np.ndarray:
    """Upsample by sps and apply the transmit RRC (polyphase, so only non-zero products are computed)."""
    return upfirdn(rrc_taps(beta, sps, span), symbols, up=sps)


def matched_filter(x: np.ndarray, sps: int, beta: float, span: int) -> np.ndarray:
    """Full-rate matched filter output (full convolution, delay = filter_delay)."""
    return oaconvolve(x, rrc_taps(beta, sps, span))


def matched_filter_decimate(x: np.ndarray, sps: int, beta: float, span: int) -> np.ndarray:
    """Matched filter followed by keeping every sps-th output sample.

    With perfect timing, symbol k of a signal produced by `shape` lands at index k + span.
    """
    return upfirdn(rrc_taps(beta, sps, span), x, up=1, down=sps)


def residual_isi_db(beta: float, sps: int, span: int) -> float:
    """Power of transmit-plus-receive RRC at non-zero symbol instants relative to the main tap."""
    h = rrc_taps(beta, sps, span)
    rc = np.convolve(h, h)
    centre = len(rc) // 2
    samples = rc[centre % sps :: sps]
    main = rc[centre]
    isi = np.sum(samples**2) - main**2
    return float(10 * np.log10(isi / main**2))
