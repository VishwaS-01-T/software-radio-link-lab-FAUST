"""End-to-end simulation helpers that tie the blocks together."""

import numpy as np

from radiolink import channel, metrics, mod, pulse


def awgn_chunk(scheme: str, ebn0_db: float):
    """Return a run_chunk(n_bits, rng) function for an uncoded link over AWGN."""
    k = mod.BITS_PER_SYMBOL[scheme]
    modulate = mod.MODULATORS[scheme]
    demap = mod.HARD_DEMAPPERS[scheme]

    def run_chunk(n_bits: int, rng: np.random.Generator) -> tuple[int, int]:
        n_bits -= n_bits % k
        tx_bits = rng.integers(0, 2, n_bits, dtype=np.uint8)
        rx = channel.awgn(modulate(tx_bits), ebn0_db, k, rng)
        return metrics.bit_errors(tx_bits, demap(rx)), n_bits

    return run_chunk


def shaped_awgn_chunk(scheme: str, ebn0_db: float, sps: int = 8, beta: float = 0.35, span: int = 10):
    """Like awgn_chunk, but with RRC shaping, oversampled noise and a matched filter at the receiver."""
    k = mod.BITS_PER_SYMBOL[scheme]
    modulate = mod.MODULATORS[scheme]
    demap = mod.HARD_DEMAPPERS[scheme]

    def run_chunk(n_bits: int, rng: np.random.Generator) -> tuple[int, int]:
        n_bits -= n_bits % k
        tx_bits = rng.integers(0, 2, n_bits, dtype=np.uint8)
        symbols = modulate(tx_bits)
        rx = channel.awgn(pulse.shape(symbols, sps, beta, span), ebn0_db, k, rng)
        z = pulse.matched_filter_decimate(rx, sps, beta, span)
        return metrics.bit_errors(tx_bits, demap(z[span : span + symbols.size])), n_bits

    return run_chunk
