import itertools

import numpy as np
import pytest

from radiolink import fec


def test_hamming_codewords_have_min_distance_3():
    words = [fec.hamming74_encode(np.array(d)) for d in itertools.product([0, 1], repeat=4)]
    dists = [np.count_nonzero(a != b) for a, b in itertools.combinations(words, 2)]
    assert min(dists) == 3


def test_hamming_corrects_every_single_error():
    rng = np.random.default_rng(60)
    data = rng.integers(0, 2, 4 * 50, dtype=np.uint8)
    code = fec.hamming74_encode(data)
    assert np.array_equal(fec.hamming74_decode(code), data)
    for block in range(5):
        for pos in range(7):
            corrupted = code.copy()
            corrupted[7 * block + pos] ^= 1
            assert np.array_equal(fec.hamming74_decode(corrupted), data)


def test_conv_impulse_response_is_the_generators():
    out = fec.conv_encode(np.array([1]))
    assert out.size == fec.conv_coded_length(1) == 14
    for j, g in enumerate(fec.GENERATORS):
        assert out[j::2].tolist() == [(g >> k) & 1 for k in range(fec.K)]


def test_conv_encoder_matches_commpy():
    commpy = pytest.importorskip("commpy.channelcoding")
    rng = np.random.default_rng(61)
    bits = rng.integers(0, 2, 500, dtype=np.uint8)
    trellis = commpy.Trellis(np.array([fec.MEMORY]), np.array([list(fec.GENERATORS)]))
    ref = commpy.conv_encode(bits, trellis, "cont")[: fec.conv_coded_length(bits.size) - 2 * fec.MEMORY]
    ours = fec.conv_encode(bits)[: ref.size]
    assert np.array_equal(ours, ref)


def test_viterbi_matches_commpy_on_noisy_hard_input():
    commpy = pytest.importorskip("commpy.channelcoding")
    rng = np.random.default_rng(62)
    bits = rng.integers(0, 2, 300, dtype=np.uint8)
    code = fec.conv_encode(bits)
    noisy = code ^ (rng.random(code.size) < 0.04).astype(np.uint8)
    trellis = commpy.Trellis(np.array([fec.MEMORY]), np.array([list(fec.GENERATORS)]))
    ref = commpy.viterbi_decode(noisy.astype(float), trellis, tb_depth=5 * fec.K, decoding_type="hard")[: bits.size]
    ours = fec.viterbi_decode(1.0 - 2.0 * noisy)
    # Both should recover the data at this error rate.
    assert np.array_equal(ours, bits)
    assert np.array_equal(ref, bits)


def test_viterbi_decodes_clean_and_corrects_scattered_errors():
    rng = np.random.default_rng(63)
    bits = rng.integers(0, 2, 400, dtype=np.uint8)
    code = fec.conv_encode(bits)
    assert np.array_equal(fec.viterbi_decode(1.0 - 2.0 * code), bits)
    # Four errors far apart (free distance 10 corrects up to 4 in a window).
    noisy = code.copy()
    noisy[[50, 250, 450, 650]] ^= 1
    assert np.array_equal(fec.viterbi_decode(1.0 - 2.0 * noisy), bits)


def test_viterbi_treats_zero_as_erasure():
    rng = np.random.default_rng(64)
    bits = rng.integers(0, 2, 200, dtype=np.uint8)
    soft = 1.0 - 2.0 * fec.conv_encode(bits)
    soft[::4] = 0.0  # erase a quarter of the coded bits
    assert np.array_equal(fec.viterbi_decode(soft), bits)


def test_viterbi_batch_equals_single():
    rng = np.random.default_rng(65)
    frames = rng.integers(0, 2, (6, 120), dtype=np.uint8)
    soft = np.stack([1.0 - 2.0 * fec.conv_encode(f) for f in frames]) + 0.8 * rng.standard_normal((6, 252))
    batch = fec.viterbi_decode(soft)
    for i in range(6):
        assert np.array_equal(batch[i], fec.viterbi_decode(soft[i]))


@pytest.mark.parametrize("n", [100, 128, 1001])
def test_interleaver_round_trip(n):
    x = np.arange(n)
    y = fec.block_interleave(x, rows=16)
    assert np.array_equal(fec.block_deinterleave(y, 16, n), x)


def test_interleaver_spreads_neighbours():
    x = np.arange(16 * 40)
    y = fec.block_interleave(x, rows=16)
    # Symbols adjacent on air (within a column) were 40 apart before interleaving.
    assert np.all(np.diff(y[:16]) == 40)
