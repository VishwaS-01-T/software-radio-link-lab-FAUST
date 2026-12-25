import numpy as np
import pytest

from radiolink import mod


@pytest.mark.parametrize("scheme", ["bpsk", "qpsk"])
def test_round_trip_without_noise(scheme):
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, 1000, dtype=np.uint8)
    symbols = mod.MODULATORS[scheme](bits)
    assert np.array_equal(mod.HARD_DEMAPPERS[scheme](symbols), bits)


@pytest.mark.parametrize("scheme", ["bpsk", "qpsk"])
def test_unit_average_energy(scheme):
    rng = np.random.default_rng(1)
    symbols = mod.MODULATORS[scheme](rng.integers(0, 2, 10_000, dtype=np.uint8))
    assert np.mean(np.abs(symbols) ** 2) == pytest.approx(1.0)


def test_qpsk_is_gray_mapped():
    # Every pair of neighbouring constellation points (90 degrees apart) differs in exactly one bit.
    pairs = {(0, 0), (0, 1), (1, 0), (1, 1)}
    points = {p: mod.qpsk(np.array(p))[0] for p in pairs}
    for a in pairs:
        for b in pairs:
            angle = np.angle(points[b] / points[a], deg=True)
            if np.isclose(abs(angle), 90.0):
                assert sum(x != y for x, y in zip(a, b)) == 1


def test_qpsk_rejects_odd_bit_count():
    with pytest.raises(ValueError):
        mod.qpsk(np.array([0, 1, 1]))
