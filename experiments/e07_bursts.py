"""E7: why interleaving matters when errors arrive in bursts.

Gilbert-Elliott channel: 5 percent of symbols are in bad bursts with 20 dB more noise (close to
random), the rest at 7 dB Eb/N0. The mean burst length is swept. Convolutional K=7 rate 1/2
code with hard-decision Viterbi, with and without a 44 x 46 block interleaver over each frame.
Pass criterion: interleaving never raises the frame error rate, and lowers it for bursts of 4
or more symbols.
Writes results/e07_bursts.csv and results/e07_bursts.png.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from radiolink import channel, fec, mod

RESULTS = Path(__file__).resolve().parent.parent / "results"
INFO_BITS = 1000
CODED = fec.conv_coded_length(INFO_BITS)  # 2012
ROWS = 44  # 44 x 46 = 2024 >= 2012; bursts up to 22 symbols land 46 bits apart
EBN0_DB = 7.0
BAD_FRACTION = 0.05
MEAN_BURSTS = [1, 2, 4, 8, 16, 32, 64]
FRAMES = 600
BATCH = 200


def run(mean_burst: float, interleave: bool, coded: bool, rng) -> float:
    failures = 0
    for _ in range(FRAMES // BATCH):
        info = rng.integers(0, 2, (BATCH, INFO_BITS), dtype=np.uint8)
        if coded:
            rate = INFO_BITS / CODED
            tx_bits = np.stack([fec.conv_encode(f) for f in info])
            if interleave:
                tx_bits = np.stack([fec.block_interleave(b, ROWS) for b in tx_bits])
        else:
            rate, tx_bits = 1.0, info
        width = tx_bits.shape[1]
        rx, _ = channel.burst_awgn(mod.qpsk(tx_bits.ravel()), EBN0_DB, 2, rng,
                                   mean_burst=mean_burst, bad_fraction=BAD_FRACTION, code_rate=rate)
        hard = mod.qpsk_demap_hard(rx).reshape(BATCH, width)
        if coded:
            if interleave:
                hard = np.stack([fec.block_deinterleave(h, ROWS, CODED) for h in hard])
            decoded = fec.viterbi_decode(1.0 - 2.0 * hard)
        else:
            decoded = hard
        failures += int(np.count_nonzero(np.any(decoded != info, axis=1)))
    return failures / FRAMES


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(707)
    table = {"uncoded": [], "coded": [], "coded + interleaver": []}
    for b in MEAN_BURSTS:
        table["uncoded"].append(run(b, False, False, rng))
        table["coded"].append(run(b, False, True, rng))
        table["coded + interleaver"].append(run(b, True, True, rng))
        print(f"mean burst {b:3d} symbols: " + "  ".join(f"{k} FER {v[-1]:.3f}" for k, v in table.items()))

    with open(RESULTS / "e07_bursts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mean_burst_symbols"] + [f"fer_{k.replace(' ', '_').replace('+', 'and')}" for k in table])
        for i, b in enumerate(MEAN_BURSTS):
            w.writerow([b] + [f"{table[k][i]:.4f}" for k in table])

    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    styles = {"uncoded": ("o", "0.5"), "coded": ("s", "tab:red"), "coded + interleaver": ("^", "tab:green")}
    for k, (m, c) in styles.items():
        ax.semilogx(MEAN_BURSTS, np.maximum(table[k], 1 / FRAMES / 2), marker=m, color=c, lw=1.4, label=k)
    ax.set_yscale("log")
    ax.set_xticks(MEAN_BURSTS)
    ax.set_xticklabels([str(b) for b in MEAN_BURSTS])
    ax.set_xlabel("Mean burst length (symbols)")
    ax.set_ylabel("Frame error rate")
    ax.set_ylim(1 / FRAMES / 3, 1.5)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9)
    depth = ROWS // 2  # QPSK carries 2 coded bits per symbol
    ax.axvline(depth, color="tab:green", ls=":", lw=1)
    ax.text(depth * 1.05, 0.004, f"interleaver depth\n{depth} symbols", fontsize=8, color="tab:green")
    ax.set_title(f"E7: {100 * BAD_FRACTION:.0f}% of symbols in noise bursts, {EBN0_DB:.0f} dB Eb/N0 elsewhere, "
                 f"hard-decision Viterbi", fontsize=9)
    fig.savefig(RESULTS / "e07_bursts.png", dpi=150)

    c, ci = np.array(table["coded"]), np.array(table["coded + interleaver"])
    long_bursts = np.array(MEAN_BURSTS) >= 4
    passed = bool(np.all(ci <= c + 0.02) and np.all(ci[long_bursts] < c[long_bursts]))
    print("E7", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
