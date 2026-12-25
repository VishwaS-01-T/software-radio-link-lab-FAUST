"""E6: what coding buys. BER against information-bit Eb/N0 for QPSK over AWGN:
uncoded, Hamming(7,4) hard decision, convolutional K=7 rate 1/2 with hard and soft Viterbi.

Eb/N0 counts every transmitted bit against the information bits, including the six tail bits,
so no coding gain is faked.
Pass criterion: soft decisions beat hard decisions by 1.5 to 2.5 dB at BER 1e-4 (the classic
figure is about 2 dB).
Writes results/e06_coding.csv and results/e06_coding.png.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from radiolink import channel, fec, metrics, mod, sim, theory

RESULTS = Path(__file__).resolve().parent.parent / "results"
EBN0_DB = np.arange(0.0, 10.01, 0.5)
INFO_BITS = 1000  # per convolutional frame
TARGET_BER = 1e-4
FLOOR = 2e-7  # stop a curve once it is this low


def hamming_chunk(ebn0_db):
    rate = 4 / 7

    def run(n_bits, rng):
        n_bits -= n_bits % 8  # whole Hamming blocks, and an even number of coded bits for QPSK
        info = rng.integers(0, 2, n_bits, dtype=np.uint8)
        rx = channel.awgn(mod.qpsk(fec.hamming74_encode(info)), ebn0_db, 2, rng, code_rate=rate)
        return metrics.bit_errors(info, fec.hamming74_decode(mod.qpsk_demap_hard(rx))), n_bits

    return run


def conv_chunk(ebn0_db, soft: bool):
    rate = INFO_BITS / fec.conv_coded_length(INFO_BITS)

    def run(n_bits, rng):
        frames = max(1, n_bits // INFO_BITS)
        info = rng.integers(0, 2, (frames, INFO_BITS), dtype=np.uint8)
        coded = np.stack([fec.conv_encode(f) for f in info])
        rx = channel.awgn(mod.qpsk(coded.ravel()), ebn0_db, 2, rng, code_rate=rate)
        demap = mod.qpsk_demap_soft(rx) if soft else 1.0 - 2.0 * mod.qpsk_demap_hard(rx)
        decoded = fec.viterbi_decode(demap.reshape(frames, -1))
        return metrics.bit_errors(info, decoded), info.size

    return run


SCHEMES = {
    "Uncoded QPSK": lambda e: sim.awgn_chunk("qpsk", e),
    "Hamming(7,4), hard": hamming_chunk,
    "Conv. K=7 r=1/2, hard Viterbi": lambda e: conv_chunk(e, soft=False),
    "Conv. K=7 r=1/2, soft Viterbi": lambda e: conv_chunk(e, soft=True),
}


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(606)
    curves, rows = {}, []
    for name, make in SCHEMES.items():
        xs, ys = [], []
        for ebn0 in EBN0_DB:
            res = metrics.ber_monte_carlo(make(ebn0), rng, target_errors=200, max_bits=6_000_000, chunk_bits=200_000)
            if res.errors == 0:
                break
            xs.append(ebn0)
            ys.append(res.ber)
            rows.append([name, f"{ebn0:.1f}", res.bits, res.errors, f"{res.ber:.4e}"])
            print(f"{name:32s} {ebn0:4.1f} dB  ber={res.ber:.3e}  ({res.errors} errors / {res.bits} bits)")
            if res.ber < FLOOR:
                break
        curves[name] = (np.array(xs), np.array(ys))

    with open(RESULTS / "e06_coding.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scheme", "ebn0_db", "bits", "errors", "ber"])
        w.writerows(rows)

    at = {name: metrics.ebn0_at_ber(*curves[name], TARGET_BER) for name in curves}
    soft_gain = at["Conv. K=7 r=1/2, hard Viterbi"] - at["Conv. K=7 r=1/2, soft Viterbi"]
    uncoded_x = brentq(lambda x: theory.ber_qpsk(x) - TARGET_BER, 0, 15)
    for name, x in at.items():
        print(f"{name:32s} reaches 1e-4 at {x:.2f} dB  (gain over uncoded theory {uncoded_x - x:+.2f} dB)")
    print(f"soft over hard Viterbi: {soft_gain:.2f} dB")

    fig, ax = plt.subplots(figsize=(7.5, 5), layout="constrained")
    fine = np.linspace(0, 10.5, 200)
    ax.semilogy(fine, theory.ber_qpsk(fine), color="0.6", lw=1, ls="--", label="Uncoded theory")
    markers = ["o", "s", "^", "D"]
    for (name, (x, y)), m in zip(curves.items(), markers):
        ax.semilogy(x, y, marker=m, ms=4, lw=1.3, label=f"{name}  ({at[name]:.1f} dB at 1e-4)")
    ax.axhline(TARGET_BER, color="0.75", ls=":", lw=1)
    ax.set_xlabel("Eb/N0 per information bit (dB)")
    ax.set_ylabel("Bit error rate")
    ax.set_ylim(1e-7, 0.5)
    ax.set_xlim(0, 10.5)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    ax.set_title(f"E6: soft-decision Viterbi gains {uncoded_x - at['Conv. K=7 r=1/2, soft Viterbi']:.1f} dB "
                 f"over uncoded, {soft_gain:.1f} dB over hard")
    fig.savefig(RESULTS / "e06_coding.png", dpi=150)

    passed = 1.5 <= soft_gain <= 2.5
    print("E6", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
