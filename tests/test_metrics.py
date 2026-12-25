import numpy as np
import pytest

from radiolink import channel, metrics, mod, sim, theory


def test_theory_known_values():
    assert theory.ber_bpsk(0.0) == pytest.approx(0.0786496, rel=1e-5)
    # BPSK reaches 1e-5 at about 9.6 dB.
    assert theory.ber_bpsk(9.6) == pytest.approx(1e-5, rel=0.1)


@pytest.mark.parametrize("scheme", ["bpsk", "qpsk"])
def test_simulated_ber_matches_theory(scheme):
    ebn0_db = 4.0
    rng = np.random.default_rng(3)
    res = metrics.ber_monte_carlo(
        sim.awgn_chunk(scheme, ebn0_db), rng, target_errors=10**9, max_bits=400_000, chunk_bits=100_000
    )
    expected = theory.THEORY[scheme](ebn0_db) * res.bits
    # Error count is close to Poisson: allow four standard deviations.
    assert abs(res.errors - expected) < 4 * np.sqrt(expected)


def test_monte_carlo_stops_at_target_errors():
    rng = np.random.default_rng(4)
    res = metrics.ber_monte_carlo(sim.awgn_chunk("bpsk", 0.0), rng, target_errors=100, chunk_bits=1000)
    assert 100 <= res.errors < 300
    assert res.bits < 10_000


def test_evm_tracks_snr():
    rng = np.random.default_rng(5)
    bits = rng.integers(0, 2, 200_000, dtype=np.uint8)
    tx = mod.qpsk(bits)
    # Es/N0 = 20 dB is Eb/N0 = 20 - 10*log10(2) dB for QPSK; EVM should be 1/sqrt(100) = 10 percent.
    rx = channel.awgn(tx, 20.0 - 10 * np.log10(2), 2, rng)
    assert metrics.evm_rms(rx, tx) == pytest.approx(0.10, rel=0.02)
