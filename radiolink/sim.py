"""End-to-end simulation helpers that tie the blocks together."""

import numpy as np

from radiolink import channel, metrics, mod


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
