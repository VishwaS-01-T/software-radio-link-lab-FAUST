"""Receiver.

Week 2 version: matched filter, preamble detection, phase from the preamble correlation, then
symbol-spaced sampling from the detected start. It assumes no frequency offset and timing
within half a sample of the detected peak; week 3 adds coarse frequency, timing and carrier
recovery in front of this.
"""

import numpy as np

from radiolink import frame, mod, pulse, sync

DEFAULT_PFA = 1e-6


def receive_aligned(
    y: np.ndarray,
    scheme: str = "qpsk",
    sps: int = 8,
    beta: float = 0.35,
    span: int = 10,
    threshold: float | None = None,
) -> frame.Frame | None:
    """Find one frame in y and decode it. Returns None if no preamble clears the threshold."""
    p = frame.preamble_symbols()
    if threshold is None:
        threshold = sync.threshold_for_pfa(DEFAULT_PFA, p.size)
    ymf = pulse.matched_filter(y, sps, beta, span)
    metric, corr = sync.preamble_metric(ymf, p, sps)
    n0 = sync.detect(metric, threshold)
    if n0 is None:
        return None

    derotate = np.exp(-1j * np.angle(corr[n0]))  # the preamble is real, so this is the carrier phase
    first_data = n0 + p.size * sps
    k = mod.BITS_PER_SYMBOL[scheme]
    demap = mod.HARD_DEMAPPERS[scheme]

    def data_bits(n_symbols: int) -> np.ndarray | None:
        idx = first_data + sps * np.arange(n_symbols)
        if idx[-1] >= ymf.size:
            return None
        return demap(ymf[idx] * derotate)

    header = data_bits(8 * frame.HEADER_BYTES // k)
    if header is None:
        return None
    n_bits = frame.frame_bits(frame.parse_header(header)[3])
    bits = data_bits(-(-n_bits // k))
    if bits is None:  # a corrupted length field pointed past the end of the buffer
        return frame.Frame(*frame.parse_header(header)[:3], b"", False)
    return frame.parse(bits[:n_bits])
