"""E1: BER against Eb/N0 for BPSK and QPSK over AWGN, with theory overlaid.

Pass criterion: each simulated curve reaches BER 1e-4 within 0.25 dB of theory.
  python experiments/e01_ber.py           one sample per symbol  -> results/e01_ber.{csv,png}
  python experiments/e01_ber.py --sps 8   RRC-shaped, 8 samples per symbol, matched filter
                                          -> results/e01_ber_sps8.{csv,png}
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from radiolink import metrics, sim, theory

RESULTS = Path(__file__).resolve().parent.parent / "results"
EBN0_DB = np.arange(0.0, 10.01, 0.5)
SCHEMES = ["bpsk", "qpsk"]
TARGET_BER = 1e-4
TOLERANCE_DB = 0.25


def ebn0_at_ber(ebn0_db: np.ndarray, ber: np.ndarray, target: float) -> float:
    """Interpolate log10(BER) linearly in dB to find where the curve crosses `target`."""
    logb = np.log10(ber)
    i = np.flatnonzero(logb < np.log10(target))[0]
    x0, x1, y0, y1 = ebn0_db[i - 1], ebn0_db[i], logb[i - 1], logb[i]
    return float(x0 + (np.log10(target) - y0) * (x1 - x0) / (y1 - y0))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sps", type=int, default=1, help="samples per symbol (1 = no pulse shaping)")
    sps = parser.parse_args().sps
    shaped = sps > 1
    suffix = f"_sps{sps}" if shaped else ""

    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(2026)
    rows, sim_ber = [], {}

    for scheme in SCHEMES:
        bers = []
        for ebn0 in EBN0_DB:
            if shaped:
                chunk = sim.shaped_awgn_chunk(scheme, ebn0, sps=sps)
                max_bits, chunk_bits = 20_000_000, 500_000  # oversampling costs memory and time
            else:
                chunk = sim.awgn_chunk(scheme, ebn0)
                max_bits, chunk_bits = 60_000_000, 2_000_000
            res = metrics.ber_monte_carlo(chunk, rng, target_errors=200, max_bits=max_bits, chunk_bits=chunk_bits)
            bers.append(res.ber)
            rows.append([scheme, f"{ebn0:.1f}", res.bits, res.errors, f"{res.ber:.4e}", f"{theory.THEORY[scheme](ebn0):.4e}"])
            print(f"{scheme} {ebn0:4.1f} dB  bits={res.bits:>10d}  errors={res.errors:>5d}  ber={res.ber:.3e}")
        sim_ber[scheme] = np.array(bers)

    with open(RESULTS / f"e01_ber{suffix}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scheme", "ebn0_db", "bits", "errors", "ber", "ber_theory"])
        w.writerows(rows)

    theory_x = brentq(lambda x: theory.ber_bpsk(x) - TARGET_BER, 0.0, 15.0)
    passed = True
    summary = []
    for scheme in SCHEMES:
        x = ebn0_at_ber(EBN0_DB, sim_ber[scheme], TARGET_BER)
        delta = x - theory_x
        ok = abs(delta) <= TOLERANCE_DB
        passed &= ok
        summary.append(f"{scheme.upper()}: {delta:+.2f} dB from theory at BER 1e-4")
        print(f"{scheme}: reaches 1e-4 at {x:.2f} dB, theory {theory_x:.2f} dB, delta {delta:+.3f} dB -> {'PASS' if ok else 'FAIL'}")

    fine = np.linspace(0, 10.5, 200)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.semilogy(fine, theory.ber_bpsk(fine), color="0.35", lw=1.5, label="Theory (BPSK = QPSK per bit)")
    ax.semilogy(EBN0_DB, sim_ber["bpsk"], "o", ms=6, mfc="none", color="tab:blue", label="Simulated BPSK")
    ax.semilogy(EBN0_DB, sim_ber["qpsk"], "x", ms=6, color="tab:orange", label="Simulated QPSK")
    ax.axhline(TARGET_BER, color="0.7", ls=":", lw=1)
    ax.set_xlabel("Eb/N0 (dB)")
    ax.set_ylabel("Bit error rate")
    ax.set_ylim(1e-6, 0.5)
    ax.set_xlim(0, 10.5)
    ax.grid(True, which="both", alpha=0.3)
    title = "E1: simulated BER sits on the theory curve"
    if shaped:
        title += f"\n({sps} samples/symbol, RRC beta = 0.35, matched filter)"
    ax.set_title(title)
    ax.text(0.3, 2e-6, "\n".join(summary), fontsize=9, color="0.25")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(RESULTS / f"e01_ber{suffix}.png", dpi=150)

    print("E1", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
