import numpy as np
import pytest

from radiolink import bits


def test_crc16_check_value():
    # Standard check value for CRC-16/CCITT-FALSE.
    assert bits.crc16_ccitt_false(b"123456789") == 0x29B1


def test_crc16_detects_single_bit_flip():
    data = bytearray(b"radio link lab")
    good = bits.crc16_ccitt_false(bytes(data))
    data[3] ^= 0x10
    assert bits.crc16_ccitt_false(bytes(data)) != good


def test_prbs15_period_and_balance():
    seq = bits.prbs15(2 * bits.PRBS15_PERIOD)
    one_period = seq[: bits.PRBS15_PERIOD]
    # A maximal-length sequence repeats exactly after 2^15 - 1 bits...
    assert np.array_equal(one_period, seq[bits.PRBS15_PERIOD :])
    # ...and has one more 1 than 0 in each period.
    assert one_period.sum() == 2**14


def test_prbs15_rejects_zero_seed():
    with pytest.raises(ValueError):
        bits.prbs15(10, seed=0)


def test_bits_bytes_round_trip():
    data = bytes(range(256))
    b = bits.bytes_to_bits(data)
    assert b.size == 2048
    assert b[:8].tolist() == [0, 0, 0, 0, 0, 0, 0, 0]
    assert b[8:16].tolist() == [0, 0, 0, 0, 0, 0, 0, 1]  # MSB first
    assert bits.bits_to_bytes(b) == data
