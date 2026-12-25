import numpy as np
import pytest

from radiolink import metrics, mod, pulse, sim, theory


@pytest.mark.parametrize("beta", [0.25, 0.35, 0.5, 1.0])
def test_rrc_is_finite_symmetric_unit_energy(beta):
    # beta = 0.25 with sps = 8 puts taps exactly on the closed form's poles (t = +-1 symbol).
    h = pulse.rrc_taps(beta, sps=8, span=10)
    assert np.all(np.isfinite(h))
    assert np.allclose(h, h[::-1])
    assert np.sum(h**2) == pytest.approx(1.0)
    assert np.argmax(h) == len(h) // 2


def test_rrc_pole_value_matches_neighbours():
    # The special-case value at t = 1/(4 beta) should sit smoothly between its neighbours.
    sps, beta = 8, 0.25
    h = pulse.rrc_taps(beta, sps, span=10)
    c = len(h) // 2
    i = c + 8  # t = +1 symbol = 1/(4 * 0.25)
    assert min(h[i - 1], h[i + 1]) - 1e-3 <= h[i] <= max(h[i - 1], h[i + 1]) + 1e-3


def test_raised_cosine_has_low_isi():
    assert pulse.residual_isi_db(beta=0.35, sps=8, span=10) < -30.0


@pytest.mark.parametrize("beta", [0.25, 0.35, 0.5])
def test_isi_improves_with_span_overall(beta):
    # Not monotonic: the truncation point lands at different phases of the tail (see E3),
    # but a long filter always beats a very short one.
    assert pulse.residual_isi_db(beta, 8, 16) < pulse.residual_isi_db(beta, 8, 4) - 10


def test_shape_and_matched_filter_recover_symbols_without_noise():
    rng = np.random.default_rng(10)
    symbols = mod.qpsk(rng.integers(0, 2, 2000, dtype=np.uint8))
    sps, span = 8, 10
    z = pulse.matched_filter_decimate(pulse.shape(symbols, sps, 0.35, span), sps, 0.35, span)
    recovered = z[span : span + symbols.size]
    assert metrics.evm_rms(recovered, symbols) < 0.03  # residual ISI only


def test_full_rate_and_decimated_matched_filter_agree():
    rng = np.random.default_rng(11)
    x = rng.standard_normal(500) + 1j * rng.standard_normal(500)
    full = pulse.matched_filter(x, 8, 0.35, 10)
    dec = pulse.matched_filter_decimate(x, 8, 0.35, 10)
    assert np.allclose(full[::8], dec)


def test_oversampled_ber_matches_theory():
    # If noise were scaled per symbol instead of per sample, this would be off by 10*log10(8) = 9 dB.
    ebn0_db = 4.0
    rng = np.random.default_rng(12)
    res = metrics.ber_monte_carlo(
        sim.shaped_awgn_chunk("qpsk", ebn0_db), rng, target_errors=10**9, max_bits=200_000, chunk_bits=100_000
    )
    expected = theory.ber_qpsk(ebn0_db) * res.bits
    assert abs(res.errors - expected) < 4 * np.sqrt(expected)
