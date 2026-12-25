"""E3: residual ISI of transmit plus receive RRC against filter span.

Pass criterion: below -30 dB at the span used everywhere else (10 symbols, beta = 0.35).
The curve is not monotonic: the truncation point lands at different phases of the RRC tail.
Writes results/e03_isi.csv and results/e03_isi.png.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from radiolink import pulse

RESULTS = Path(__file__).resolve().parent.parent / "results"
SPS = 8
SPANS = np.arange(2, 33)
BETAS = [0.25, 0.35, 0.5]
CHOSEN_BETA, CHOSEN_SPAN, LIMIT_DB = 0.35, 10, -30.0


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    table = {b: [pulse.residual_isi_db(b, SPS, int(s)) for s in SPANS] for b in BETAS}

    with open(RESULTS / "e03_isi.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["span_symbols"] + [f"isi_db_beta_{b}" for b in BETAS])
        for i, s in enumerate(SPANS):
            w.writerow([s] + [f"{table[b][i]:.2f}" for b in BETAS])

    fig, ax = plt.subplots(figsize=(7, 4.4), layout="constrained")
    for b in BETAS:
        ax.plot(SPANS, table[b], "o-", ms=3, lw=1.2, label=f"beta = {b}")
    ax.axhline(LIMIT_DB, color="0.5", ls=":", lw=1)
    chosen = pulse.residual_isi_db(CHOSEN_BETA, SPS, CHOSEN_SPAN)
    ax.plot([CHOSEN_SPAN], [chosen], "s", ms=9, mfc="none", color="black")
    ax.annotate(
        f"used: span {CHOSEN_SPAN}, beta {CHOSEN_BETA}\n{chosen:.1f} dB",
        (CHOSEN_SPAN, chosen), xytext=(14, -22), fontsize=9,
        arrowprops=dict(arrowstyle="-", color="0.4"),
    )
    ax.set_xlabel("RRC span (symbols)")
    ax.set_ylabel("Residual ISI (dB relative to main tap)")
    ax.set_title("E3: longer filters cut ISI overall, but not monotonically")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.savefig(RESULTS / "e03_isi.png", dpi=150)

    passed = chosen < LIMIT_DB
    print(f"span {CHOSEN_SPAN}, beta {CHOSEN_BETA}: {chosen:.1f} dB -> {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
