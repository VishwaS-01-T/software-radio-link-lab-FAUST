import numpy as np
import pytest

from radiolink import frame, tx


def test_mseq63_is_maximal_length():
    s = frame.mseq63()
    assert s.size == 63
    assert s.sum() == 32  # one more 1 than 0
    # Periodic autocorrelation of the +-1 sequence: 63 at zero lag, -1 at every other lag.
    p = 1 - 2 * s.astype(int)
    for lag in range(1, 63):
        assert np.dot(p, np.roll(p, lag)) == -1


@pytest.mark.parametrize("length", [0, 1, 16, 255, 1000])
def test_build_parse_round_trip(length):
    rng = np.random.default_rng(length)
    payload = rng.integers(0, 256, length, dtype=np.uint8).tobytes()
    bits = frame.build(payload, seq=42, msg_type=3)
    assert bits.size == frame.frame_bits(length)
    f = frame.parse(bits)
    assert f.crc_ok
    assert (f.version, f.msg_type, f.seq, f.payload) == (frame.VERSION, 3, 42, payload)


def test_parse_ignores_trailing_bits():
    bits = frame.build(b"hello", seq=1)
    assert frame.parse(np.concatenate([bits, [1, 0, 1]])).payload == b"hello"


def test_any_single_bit_flip_fails_crc():
    bits = frame.build(b"radio link", seq=7)
    for i in range(bits.size):
        corrupted = bits.copy()
        corrupted[i] ^= 1
        assert not frame.parse(corrupted).crc_ok


def test_length_field_beyond_data_is_rejected_not_raised():
    bits = frame.build(b"abc", seq=1)
    bits[16] ^= 1  # set the top bit of the length field: now claims ~32 kB
    f = frame.parse(bits)
    assert not f.crc_ok


def test_frame_symbols_layout():
    syms = tx.frame_symbols(b"\x00" * 10, seq=0, scheme="qpsk")
    n_data = frame.frame_bits(10) // 2
    assert syms.size == frame.PREAMBLE_LEN + n_data
    assert np.allclose(syms[: frame.PREAMBLE_LEN], frame.preamble_symbols())
    assert np.mean(np.abs(syms) ** 2) == pytest.approx(1.0)
