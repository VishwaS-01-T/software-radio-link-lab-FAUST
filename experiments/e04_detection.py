"""E4: frame detection probability against Eb/N0, and false alarms on noise alone.

Threshold: chosen from the closed form P(m > t) = (1 - t^2)^(L - 1) for a false-alarm rate of
1e-6 per sample position (L = 63 preamble symbols).
Pass criteria: detection at least 99 percent at 0 dB Eb/N0, and the measured false-alarm rate
within 50 percent of the closed form where it can be measured well.
Writes results/e04_detection.csv and results/e04_detection.png.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from radiolink import channel, frame, pulse, sync, tx

RESULTS = Path(__file__).resolve().parent.parent / "results"
SPS, BETA, SPAN = 8, 0.35, 10
L = frame.PREAMBLE_LEN
PFA_TARGET = 1e-6
EBN0_DB = np.arange(-14.0, 2.01, 1.0)
TRIALS = 400
NOISE_BUFFERS, NOISE_LEN = 500, 40_000
THRESHOLDS = np.round(np.arange(0.25, 0.551, 0.025), 3)


def detection_curve(rng: np.random.Generator, threshold: float) -> list[tuple[float, float, float]]:
    p = frame.preamble_symbols()
    truth_offset = 2 * pulse.filter_delay(SPS, SPAN)
    out = []
    for ebn0 in EBN0_DB:
        hits = wrong = 0
        for _ in range(TRIALS):
            s = tx.transmit(rng.bytes(16), seq=0)
            y, start = channel.apply(s, ebn0, 2, rng, sps=SPS, phase_rad=rng.uniform(-np.pi, np.pi), max_pad=2000)
            metric, _ = sync.preamble_metric(pulse.matched_filter(y, SPS, BETA, SPAN), p, SPS)
            n0 = sync.detect(metric, threshold)
            if n0 is None:
                continue
            # Within half a symbol counts as found: the raised-cosine main lobe is wide, so at low SNR
            # the peak can land a sample or two off, which timing recovery (week 3) corrects.
            if abs(n0 - (start + truth_offset)) <= SPS // 2:
                hits += 1
            else:
                wrong += 1
        out.append((ebn0, hits / TRIALS, wrong / TRIALS))
        print(f"{ebn0:6.1f} dB  detected {hits / TRIALS:6.1%}  wrong place {wrong / TRIALS:5.1%}")
    return out


def false_alarm_curve(rng: np.random.Generator) -> tuple[np.ndarray, int]:
    p = frame.preamble_symbols()
    exceed = np.zeros(THRESHOLDS.size, dtype=np.int64)
    positions = 0
    for _ in range(NOISE_BUFFERS):
        noise = rng.standard_normal(NOISE_LEN) + 1j * rng.standard_normal(NOISE_LEN)
        metric, _ = sync.preamble_metric(pulse.matched_filter(noise, SPS, BETA, SPAN), p, SPS)
        positions += metric.size
        exceed += (metric[:, None] > THRESHOLDS[None, :]).sum(axis=0)
    return exceed, positions


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(404)
    threshold = sync.threshold_for_pfa(PFA_TARGET, L)
    print(f"threshold for Pfa {PFA_TARGET:g} per position: {threshold:.4f}")

    curve = detection_curve(rng, threshold)
    exceed, positions = false_alarm_curve(rng)
    pfa_measured = exceed / positions
    pfa_theory = sync.pfa_for_threshold(THRESHOLDS, L)

    with open(RESULTS / "e04_detection.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ebn0_db", "p_detect", "p_wrong_place"])
        w.writerows([[f"{e:.1f}", f"{pd:.4f}", f"{pw:.4f}"] for e, pd, pw in curve])
        w.writerow([])
        w.writerow(["threshold", "pfa_measured", "pfa_theory", "exceedances", "positions"])
        for t, pm, pt, ex in zip(THRESHOLDS, pfa_measured, pfa_theory, exceed):
            w.writerow([t, f"{pm:.3e}", f"{pt:.3e}", ex, positions])

    pd_at_0 = dict((e, pd) for e, pd, _ in curve)[0.0]
    min_ok = next((e for e, pd, _ in curve if pd >= 0.99), None)
    i_check = int(np.argmin(np.abs(THRESHOLDS - 0.35)))
    pfa_ratio = pfa_measured[i_check] / pfa_theory[i_check]
    passed = pd_at_0 >= 0.99 and 0.5 <= pfa_ratio <= 1.5

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    ax1.plot([c[0] for c in curve], [c[1] for c in curve], "o-", ms=4, label="found within half a symbol")
    ax1.plot([c[0] for c in curve], [c[2] for c in curve], "x--", ms=4, color="tab:red", label="false detection elsewhere")
    ax1.axhline(0.99, color="0.6", ls=":", lw=1)
    ax1.set_xlabel("Eb/N0 of the data (dB)")
    ax1.set_ylabel("Probability")
    ax1.set_title(f"Detection with threshold {threshold:.3f} (Pfa {PFA_TARGET:g} per position)")
    if min_ok is not None:
        ax1.annotate(f"99% from {min_ok:.0f} dB", (min_ok, 0.99), xytext=(min_ok + 2, 0.8),
                     arrowprops=dict(arrowstyle="-", color="0.4"), fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="center right", fontsize=8)

    ok = exceed > 0
    ax2.semilogy(THRESHOLDS[ok], pfa_measured[ok], "o", ms=5, label=f"measured ({positions:.1e} positions)")
    fine = np.linspace(0.2, 0.6, 200)
    ax2.semilogy(fine, sync.pfa_for_threshold(fine, L), color="0.3", label="closed form (1 - t^2)^62")
    ax2.axvline(threshold, color="tab:green", ls="--", lw=1, label=f"chosen threshold {threshold:.3f}")
    ax2.set_xlabel("Threshold t")
    ax2.set_ylabel("False alarms per position")
    ax2.set_ylim(1e-9, 1)
    ax2.set_title("False alarms on noise alone")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(fontsize=8)
    fig.suptitle("E4: a 63-symbol preamble finds frames far below the Eb/N0 the payload needs")
    fig.savefig(RESULTS / "e04_detection.png", dpi=150)

    print(f"P(detect) at 0 dB: {pd_at_0:.1%}; 99% reached from {min_ok} dB")
    print(f"Pfa at t = {THRESHOLDS[i_check]}: measured {pfa_measured[i_check]:.3e}, closed form {pfa_theory[i_check]:.3e}")
    print("E4", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
