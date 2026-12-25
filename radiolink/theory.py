"""Theoretical error-rate curves used to validate the simulator."""

import numpy as np
from scipy.special import erfc


def ber_bpsk(ebn0_db):
    """BER of coherent BPSK in AWGN: Q(sqrt(2 Eb/N0)) = 0.5 * erfc(sqrt(Eb/N0))."""
    ebn0 = 10.0 ** (np.asarray(ebn0_db, dtype=np.float64) / 10.0)
    return 0.5 * erfc(np.sqrt(ebn0))


def ber_qpsk(ebn0_db):
    """Gray-mapped QPSK is two independent BPSK streams on I and Q, so its BER per bit is the same."""
    return ber_bpsk(ebn0_db)


THEORY = {"bpsk": ber_bpsk, "qpsk": ber_qpsk}
