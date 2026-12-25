"""Forward error correction and interleaving.

Hamming(7,4)
    Systematic: codeword = 4 data bits + 3 parity bits. Corrects any single bit error per block.

Convolutional code, rate 1/2, constraint length 7, generators 171 and 133 (octal)
    The industry-standard code (802.11, DVB, many military radios). Free distance 10.
    Bit convention matches scikit-commpy: bit k of a generator taps the input delayed by k,
    so the least significant bit is the current input. Six zero tail bits return the encoder
    to state 0, so the decoder knows the final state.

Viterbi decoder
    Works on "soft values" where positive means bit 0 and negative means bit 1. Pass +-1 for
    hard decisions, or real-valued samples (or LLRs) for soft decisions; the branch metric is
    the correlation, which is maximum likelihood in Gaussian noise. A soft value of 0 is an
    erasure: it carries no information either way. Decodes a whole batch of frames at once.

Block interleaver
    Writes row by row and reads column by column, so symbols adjacent on air were `cols`
    apart before interleaving, and a burst of up to `rows` symbols becomes scattered errors.
"""

from functools import lru_cache

import numpy as np

# --- Hamming(7,4) ---------------------------------------------------------------------------------

_P = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]], dtype=np.uint8)
_G = np.hstack([np.eye(4, dtype=np.uint8), _P])  # 4 x 7
_H = np.hstack([_P.T, np.eye(3, dtype=np.uint8)])  # 3 x 7
# Syndrome (as an integer) -> position of the single bit in error, -1 for no error.
_SYNDROME_TO_POS = np.full(8, -1)
for _pos in range(7):
    _s = _H[:, _pos]
    _SYNDROME_TO_POS[_s[0] * 4 + _s[1] * 2 + _s[2]] = _pos


def hamming74_encode(bits: np.ndarray) -> np.ndarray:
    bits = np.asarray(bits, dtype=np.uint8)
    if bits.size % 4:
        raise ValueError("Hamming(7,4) needs a multiple of 4 bits")
    return (bits.reshape(-1, 4) @ _G % 2).astype(np.uint8).ravel()


def hamming74_decode(bits: np.ndarray) -> np.ndarray:
    """Hard-decision syndrome decoding; returns the data bits."""
    r = np.asarray(bits, dtype=np.uint8).reshape(-1, 7).copy()
    s = r @ _H.T % 2
    pos = _SYNDROME_TO_POS[s[:, 0] * 4 + s[:, 1] * 2 + s[:, 2]]
    rows = np.flatnonzero(pos >= 0)
    r[rows, pos[rows]] ^= 1
    return r[:, :4].ravel()


# --- Convolutional code ---------------------------------------------------------------------------

K = 7
GENERATORS = (0o171, 0o133)
MEMORY = K - 1
N_STATES = 1 << MEMORY


def _taps(g: int) -> np.ndarray:
    return np.array([(g >> k) & 1 for k in range(K)], dtype=np.uint8)


def conv_encode(bits: np.ndarray) -> np.ndarray:
    """Rate-1/2 encoding with six tail bits; output is interleaved [a0, b0, a1, b1, ...]."""
    u = np.concatenate([np.asarray(bits, dtype=np.uint8), np.zeros(MEMORY, dtype=np.uint8)])
    out = np.empty(2 * u.size, dtype=np.uint8)
    for j, g in enumerate(GENERATORS):
        out[j::2] = np.convolve(u, _taps(g))[: u.size] % 2
    return out


def conv_coded_length(n_info: int) -> int:
    return 2 * (n_info + MEMORY)


@lru_cache(maxsize=1)
def _trellis() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each next state: its two predecessor states and the +-1 output signs of each branch.

    State = the last six inputs, newest in bit 0. Feeding input u into state s gives the 7-bit
    register (s << 1) | u and next state ((s << 1) | u) & 63, so next state ns came from
    s = (ns >> 1) | (i << 5) for i in {0, 1}, and the input was u = ns & 1.
    """
    ns = np.arange(N_STATES)
    u = ns & 1
    pred = np.stack([(ns >> 1), (ns >> 1) | (1 << 5)], axis=1)  # (64, 2)
    signs = np.empty((N_STATES, 2, 2))  # (next state, which predecessor, which output)
    for i in range(2):
        reg = (pred[:, i] << 1) | u  # bit k = input delayed by k
        for j, g in enumerate(GENERATORS):
            parity = np.array([bin(r & g).count("1") & 1 for r in reg])
            signs[:, i, j] = 1.0 - 2.0 * parity  # bit 0 -> +1
    return pred, signs, u


def viterbi_decode(soft: np.ndarray) -> np.ndarray:
    """Decode one frame (1-D input) or a batch (2-D input, one frame per row).

    soft has length conv_coded_length(n) per frame; returns the n information bits per frame.
    """
    soft = np.asarray(soft, dtype=np.float64)
    single = soft.ndim == 1
    r = soft[None, :] if single else soft
    batch, n_coded = r.shape
    steps = n_coded // 2
    pred, signs, u_of_state = _trellis()

    pm = np.full((batch, N_STATES), -np.inf)
    pm[:, 0] = 0.0
    survivors = np.empty((steps, batch, N_STATES), dtype=np.uint8)
    for t in range(steps):
        r0 = r[:, 2 * t, None]
        r1 = r[:, 2 * t + 1, None]
        cand0 = pm[:, pred[:, 0]] + r0 * signs[:, 0, 0] + r1 * signs[:, 0, 1]
        cand1 = pm[:, pred[:, 1]] + r0 * signs[:, 1, 0] + r1 * signs[:, 1, 1]
        choose = cand1 > cand0
        pm = np.where(choose, cand1, cand0)
        pm -= pm.max(axis=1, keepdims=True)  # keep metrics bounded
        survivors[t] = choose

    # Terminated trellis: trace back from state 0.
    decoded = np.empty((batch, steps), dtype=np.uint8)
    state = np.zeros(batch, dtype=np.int64)
    rows = np.arange(batch)
    for t in range(steps - 1, -1, -1):
        decoded[:, t] = u_of_state[state]
        state = pred[state, survivors[t, rows, state]]
    info = decoded[:, : steps - MEMORY]
    return info[0] if single else info


# --- Interleaving ---------------------------------------------------------------------------------


def block_interleave(x: np.ndarray, rows: int) -> np.ndarray:
    """Write row by row into a rows x cols matrix (zero-padded), read column by column."""
    x = np.asarray(x)
    cols = -(-x.size // rows)
    m = np.zeros(rows * cols, dtype=x.dtype)
    m[: x.size] = x
    return m.reshape(rows, cols).T.ravel()


def block_deinterleave(y: np.ndarray, rows: int, n: int) -> np.ndarray:
    """Inverse of block_interleave; n is the original length before padding."""
    y = np.asarray(y)
    cols = y.size // rows
    return y.reshape(cols, rows).T.ravel()[:n]
