"""Frame format.

On air:   [ preamble: 63 BPSK symbols ][ header | payload | CRC-16 : data symbols ]

Header (4 bytes): version (4 bits) | message type (4 bits) | sequence (8 bits) | payload length (16 bits)
CRC-16/CCITT-FALSE covers header and payload. The preamble is a maximal-length sequence: its
periodic autocorrelation is 63 at zero lag and -1 elsewhere, which makes it easy to find in noise.

For QPSK frames the BPSK preamble is rotated by 45 degrees onto the QPSK diagonal. Raised to
the 4th power, QPSK symbols all become -1 but unrotated BPSK symbols become +1; without the
rotation the preamble and the data would produce opposite-sign tones in the 4th-power
frequency estimator and partly cancel.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from radiolink import bits as bitlib

VERSION = 1
HEADER_BYTES = 4
CRC_BYTES = 2
PREAMBLE_LEN = 63


@lru_cache(maxsize=1)
def mseq63() -> np.ndarray:
    """63-bit maximal-length sequence from a 6-stage LFSR, polynomial x^6 + x^5 + 1."""
    state = 0b111111
    out = np.empty(PREAMBLE_LEN, dtype=np.uint8)
    for i in range(PREAMBLE_LEN):
        bit = ((state >> 5) ^ (state >> 4)) & 1
        out[i] = bit
        state = ((state << 1) | bit) & 0x3F
    return out


def preamble_symbols(scheme: str = "qpsk") -> np.ndarray:
    """The preamble as unit-energy BPSK symbols (bit 0 -> +1, bit 1 -> -1), rotated 45 degrees for QPSK."""
    rotation = np.exp(1j * np.pi / 4) if scheme == "qpsk" else 1.0
    return (1.0 - 2.0 * mseq63()) * rotation + 0j


@dataclass
class Frame:
    version: int
    msg_type: int
    seq: int
    payload: bytes
    crc_ok: bool


def frame_bits(payload_len: int) -> int:
    """Number of bits in header + payload + CRC."""
    return 8 * (HEADER_BYTES + payload_len + CRC_BYTES)


def build(payload: bytes, seq: int, msg_type: int = 0) -> np.ndarray:
    """Header + payload + CRC as bits (no preamble; that is added at symbol level)."""
    if len(payload) > 0xFFFF:
        raise ValueError("payload too long for a 16-bit length field")
    header = bytes([(VERSION << 4) | (msg_type & 0xF), seq & 0xFF]) + len(payload).to_bytes(2, "big")
    body = header + bytes(payload)
    return bitlib.bytes_to_bits(body + bitlib.crc16_ccitt_false(body).to_bytes(2, "big"))


def parse_header(header_bits: np.ndarray) -> tuple[int, int, int, int]:
    """Return (version, msg_type, seq, payload_length) from the first 32 bits."""
    h = bitlib.bits_to_bytes(np.asarray(header_bits[: 8 * HEADER_BYTES]))
    return h[0] >> 4, h[0] & 0xF, h[1], int.from_bytes(h[2:4], "big")


def parse(frame_bits_in: np.ndarray) -> Frame:
    """Parse header + payload + CRC bits. Extra trailing bits are ignored.

    If the (possibly corrupted) length field asks for more bits than are present, the frame
    is reported with crc_ok=False rather than raising.
    """
    b = np.asarray(frame_bits_in, dtype=np.uint8)
    if b.size < frame_bits(0):
        return Frame(0, 0, 0, b"", False)
    version, msg_type, seq, length = parse_header(b)
    need = frame_bits(length)
    if b.size < need:
        return Frame(version, msg_type, seq, b"", False)
    data = bitlib.bits_to_bytes(b[:need])
    body, crc = data[:-CRC_BYTES], int.from_bytes(data[-CRC_BYTES:], "big")
    return Frame(version, msg_type, seq, body[HEADER_BYTES:], bitlib.crc16_ccitt_false(body) == crc)
