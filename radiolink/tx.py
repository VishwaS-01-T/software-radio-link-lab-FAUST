"""Transmitter: frame -> symbols -> shaped waveform."""

import numpy as np

from radiolink import frame, mod, pulse


def frame_symbols(payload: bytes, seq: int, scheme: str = "qpsk", msg_type: int = 0) -> np.ndarray:
    """Preamble symbols followed by the modulated frame bits (zero-padded to a whole symbol)."""
    k = mod.BITS_PER_SYMBOL[scheme]
    b = frame.build(payload, seq, msg_type)
    if b.size % k:
        b = np.concatenate([b, np.zeros(k - b.size % k, dtype=np.uint8)])
    return np.concatenate([frame.preamble_symbols(scheme), mod.MODULATORS[scheme](b)])


def transmit(
    payload: bytes, seq: int, scheme: str = "qpsk", sps: int = 8, beta: float = 0.35, span: int = 10, msg_type: int = 0
) -> np.ndarray:
    """Complete baseband waveform for one frame."""
    return pulse.shape(frame_symbols(payload, seq, scheme, msg_type), sps, beta, span)
