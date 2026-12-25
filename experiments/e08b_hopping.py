"""E8b: frequency hopping against an interferer that occupies M of 16 channels.

Each frame (560 information bits) is split into 16 hops. A hop that lands on an interfered
channel sees interference 10 dB stronger than the signal; everything else is at 9 dB Eb/N0.
Five systems are compared:
  fixed channel, uncoded         one channel for the whole frame
  fixed channel, coded           K=7 rate 1/2, soft Viterbi
  hopping, uncoded
  hopping, coded, hard           hard-decision Viterbi, interleaving across hops
  hopping, coded, weighted       soft Viterbi with each hop's LLRs scaled by its measured noise,
                                 so hit hops count for almost nothing (close to erasures)
Pass criterion: hopping with coding and per-hop weighting has the lowest frame error rate at
every M from 1 to 6.
Writes results/e08b_hopping.csv and results/e08b_hopping.png.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from radiolink import fec, fhss, mod

RESULTS = Path(__file__).resolve().parent.parent / "results"
INFO_BITS = 560
CODED = fec.conv_coded_length(INFO_BITS)  # 1132
ROWS = 72  # 72 x 16 = 1152 >= 1132: each hop carries one interleaver column, 36 QPSK symbols
N_HOPS = 16
EBN0_DB = 9.0
SIR_DB = -10.0
M_VALUES = list(range(0, 13))
FRAMES = 400
BATCH = 200

SYSTEMS = [
    "fixed channel, uncoded",
    "fixed channel, coded",
    "hopping, uncoded",
    "hopping, coded, hard decisions",
    "hopping, coded, per-hop weighting",
]


def run(system: str, m: int, rng, frame_counter: list) -> float:
    hopping = system.startswith("hopping")
    coded = "uncoded" not in system
    failures = 0
    for _ in range(FRAMES // BATCH):
        info = rng.integers(0, 2, (BATCH, INFO_BITS), dtype=np.uint8)
        soft_rows = []
        for f in range(BATCH):
            interfered = np.zeros(fhss.N_CHANNELS, dtype=bool)
            interfered[rng.choice(fhss.N_CHANNELS, m, replace=False)] = True
            seed = frame_counter[0]
            frame_counter[0] += 1
            if hopping:
                channels = fhss.hop_sequence(N_HOPS, seed)
            else:
                channels = np.full(N_HOPS, np.random.default_rng(seed).integers(fhss.N_CHANNELS))

            if coded:
                bits = np.zeros(ROWS * N_HOPS, dtype=np.uint8)
                bits[:CODED] = fec.conv_encode(info[f])
                tx = mod.qpsk(fec.block_interleave(bits, ROWS))
                rate = INFO_BITS / bits.size
            else:
                tx, rate = mod.qpsk(info[f]), 1.0
            rx, _ = fhss.apply_hops(tx, channels, interfered, EBN0_DB, 2, rng, SIR_DB, rate)

            if not coded:
                soft_rows.append(mod.qpsk_demap_hard(rx))
                continue
            if "hard" in system:
                soft = 1.0 - 2.0 * mod.qpsk_demap_hard(rx)
            else:
                noise = fhss.per_symbol(fhss.estimate_hop_noise(rx, N_HOPS), rx.size)
                soft = mod.qpsk_demap_soft(rx / noise)  # LLR up to a constant: x / sigma^2
            soft_rows.append(fec.block_deinterleave(soft, ROWS, ROWS * N_HOPS)[:CODED])

        if coded:
            decoded = fec.viterbi_decode(np.stack(soft_rows))
        else:
            decoded = np.stack(soft_rows)
        failures += int(np.count_nonzero(np.any(decoded != info, axis=1)))
    return failures / FRAMES


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(818)
    counter = [0]
    fer = {s: [] for s in SYSTEMS}
    for m in M_VALUES:
        for s in SYSTEMS:
            fer[s].append(run(s, m, rng, counter))
        print(f"M = {m:2d}: " + "  ".join(f"{v[-1]:.3f}" for v in fer.values()))

    with open(RESULTS / "e08b_hopping.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["interfered_channels"] + SYSTEMS)
        for i, m in enumerate(M_VALUES):
            w.writerow([m] + [f"{fer[s][i]:.4f}" for s in SYSTEMS])

    floor = 1 / FRAMES / 2
    fig, ax = plt.subplots(figsize=(7.5, 4.8), layout="constrained")
    styles = [("o", "0.55", "--"), ("s", "0.3", "--"), ("^", "tab:red", "-"), ("v", "tab:orange", "-"), ("D", "tab:green", "-")]
    for s, (mk, c, ls) in zip(SYSTEMS, styles):
        ax.semilogy(M_VALUES, np.maximum(fer[s], floor), marker=mk, color=c, ls=ls, ms=4, lw=1.4, label=s)
    ax.set_xlabel(f"Channels occupied by the interferer (out of {fhss.N_CHANNELS})")
    ax.set_ylabel("Frame error rate")
    ax.set_ylim(floor / 2, 1.5)
    ax.set_xticks(M_VALUES)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title(f"E8b: hopping alone makes it worse; hopping with weighted coding survives\n"
                 f"({EBN0_DB:.0f} dB Eb/N0; hit hops see interference {abs(SIR_DB):.0f} dB above the signal; "
                 f"floor = no errors in {FRAMES} frames)", fontsize=9)
    fig.savefig(RESULTS / "e08b_hopping.png", dpi=150)

    best = np.array(fer["hopping, coded, per-hop weighting"])
    others = np.array([fer[s] for s in SYSTEMS if s != "hopping, coded, per-hop weighting"])
    window = slice(1, 7)
    passed = bool(np.all(best[window] <= others[:, window].min(axis=0)))
    print("E8b", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
