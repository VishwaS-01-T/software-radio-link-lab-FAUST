"""Receiver.

receive() is the synchronising receiver:

    coarse frequency (4th power)  ->  correct  ->  matched filter  ->  preamble detection
    ->  Gardner timing from the detected start  ->  carrier phase from the preamble
    ->  Costas tracking  ->  90-degree ambiguity check  ->  demap  ->  parse

Detection comes before the tracking loops, unlike a continuous-stream receiver. In a burst
the loops have nothing to lock to until the frame arrives, and starting them on the preamble
with known timing and phase avoids the loops wandering in noise first.

receive_aligned() is the week 2 receiver, kept as a baseline: no frequency correction and no
timing recovery.
"""

from dataclasses import dataclass

import numpy as np

from radiolink import channel, frame, mod, pulse, sync

DEFAULT_PFA = 1e-6


@dataclass
class SyncResult:
    symbols: np.ndarray  # corrected symbols starting at the first preamble symbol
    cfo_norm: float  # coarse frequency estimate, fraction of the symbol rate
    start: float  # fractional matched-filter sample index of the first preamble symbol
    positions: np.ndarray  # sample positions chosen by the timing loop
    phases: np.ndarray  # carrier loop phase estimate per symbol (radians)
    freqs: np.ndarray  # carrier loop frequency estimate per symbol (radians per symbol)
    rotation: float  # ambiguity correction applied after the carrier loop (radians)


def synchronise(
    y: np.ndarray,
    scheme: str = "qpsk",
    sps: int = 8,
    beta: float = 0.35,
    span: int = 10,
    threshold: float | None = None,
    max_cfo_norm: float = 0.1,
    timing_bn: float = 0.01,
    carrier_bn: float = 0.02,
) -> SyncResult | None:
    """Find a frame and return its synchronised symbols, or None if no preamble is detected."""
    p = frame.preamble_symbols(scheme)
    if threshold is None:
        threshold = sync.threshold_for_pfa(DEFAULT_PFA, p.size)

    cfo = sync.coarse_cfo(pulse.matched_filter(y, sps, beta, span), sps, max_cfo_norm)
    ymf = pulse.matched_filter(channel.frequency_offset(y, -cfo, sps), sps, beta, span)

    metric, _ = sync.preamble_metric(ymf, p, sps)
    n0 = sync.detect(metric, threshold)
    if n0 is None:
        return None
    t0 = n0 + sync.parabolic_peak(metric, n0)

    n_symbols = int((ymf.size - 4 - t0) // sps) - 1
    if n_symbols <= p.size:
        return None
    on_time, positions = sync.gardner(ymf, t0, n_symbols, sps, beta, span, bn=timing_bn)

    phase0 = sync.preamble_phase(on_time[: p.size], p)
    z, phases, freqs = sync.costas(on_time, scheme, phase0, 0.0, known=p, bn=carrier_bn)
    z, rotation = sync.resolve_ambiguity(z, p, scheme)
    return SyncResult(z, cfo, t0, positions, phases, freqs, rotation)


def parse_symbols(data_symbols: np.ndarray, scheme: str = "qpsk") -> frame.Frame | None:
    """Demap symbols that follow the preamble and parse the frame they carry."""
    k = mod.BITS_PER_SYMBOL[scheme]
    demap = mod.HARD_DEMAPPERS[scheme]
    n_header = 8 * frame.HEADER_BYTES // k
    if data_symbols.size < n_header:
        return None
    header = demap(data_symbols[:n_header])
    n_bits = frame.frame_bits(frame.parse_header(header)[3])
    n_sym = -(-n_bits // k)
    if n_sym > data_symbols.size:  # a corrupted length field pointed past the end of the buffer
        return frame.Frame(*frame.parse_header(header)[:3], b"", False)
    return frame.parse(demap(data_symbols[:n_sym])[:n_bits])


def receive(y: np.ndarray, scheme: str = "qpsk", **kwargs) -> frame.Frame | None:
    """Synchronise and decode one frame. Returns None if no preamble is detected."""
    result = synchronise(y, scheme, **kwargs)
    if result is None:
        return None
    return parse_symbols(result.symbols[frame.PREAMBLE_LEN :], scheme)


def receive_aligned(
    y: np.ndarray,
    scheme: str = "qpsk",
    sps: int = 8,
    beta: float = 0.35,
    span: int = 10,
    threshold: float | None = None,
) -> frame.Frame | None:
    """Week 2 baseline: detect, take the phase from the preamble, sample at the detected peak."""
    p = frame.preamble_symbols(scheme)
    if threshold is None:
        threshold = sync.threshold_for_pfa(DEFAULT_PFA, p.size)
    ymf = pulse.matched_filter(y, sps, beta, span)
    metric, corr = sync.preamble_metric(ymf, p, sps)
    n0 = sync.detect(metric, threshold)
    if n0 is None:
        return None
    derotate = np.exp(-1j * np.angle(corr[n0]))  # correlating with the known preamble leaves only the carrier phase
    idx = n0 + p.size * sps + sps * np.arange((ymf.size - n0) // sps - p.size)
    return parse_symbols(ymf[idx] * derotate, scheme)
