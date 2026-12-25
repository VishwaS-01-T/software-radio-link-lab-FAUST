"""E2: eye diagrams (I channel, after the matched filter) and constellations at three Eb/N0 values.

Pass criterion: the eye is clearly open at 10 dB (positive vertical opening at the sampling instant).
Writes results/e02_eye.png.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from radiolink import channel, mod, pulse

RESULTS = Path(__file__).resolve().parent.parent / "results"
SPS, BETA, SPAN = 8, 0.35, 10
EBN0_DB = [5.0, 10.0, 20.0]
N_SYMBOLS = 600


def vertical_opening(samples_i: np.ndarray) -> float:
    """Gap between the lowest positive and highest negative I sample, as a fraction of the ideal 2/sqrt(2)."""
    gap = samples_i[samples_i > 0].min() - samples_i[samples_i < 0].max()
    return float(gap / np.sqrt(2.0))


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(22)
    delay = 2 * pulse.filter_delay(SPS, SPAN)
    t = np.arange(-SPS, SPS + 1) / SPS
    fig, axes = plt.subplots(2, len(EBN0_DB), figsize=(10, 6.4), layout="constrained")
    opening_at_10 = None

    for col, ebn0 in enumerate(EBN0_DB):
        symbols = mod.qpsk(rng.integers(0, 2, 2 * N_SYMBOLS, dtype=np.uint8))
        rx = channel.awgn(pulse.shape(symbols, SPS, BETA, SPAN), ebn0, 2, rng)
        y = pulse.matched_filter(rx, SPS, BETA, SPAN)

        eye_ax, con_ax = axes[0, col], axes[1, col]
        ks = range(SPAN, N_SYMBOLS - SPAN)  # skip edge symbols whose neighbours are missing
        for k in ks:
            centre = delay + k * SPS
            eye_ax.plot(t, y[centre - SPS : centre + SPS + 1].real, color="tab:blue", alpha=0.08, lw=0.8)
        eye_ax.axvline(0, color="0.4", ls=":", lw=1)
        eye_ax.set_title(f"Eb/N0 = {ebn0:.0f} dB")
        eye_ax.set_xlabel("time (symbols)")
        eye_ax.set_ylim(-1.6, 1.6)

        sampled = y[delay + SPS * np.arange(len(symbols))]
        inner = sampled[SPAN : N_SYMBOLS - SPAN]
        opening = vertical_opening(inner.real)
        if ebn0 == 10.0:
            opening_at_10 = opening
        eye_ax.text(
            0.03, 0.03, f"vertical opening {100 * opening:.0f}%", transform=eye_ax.transAxes, fontsize=8,
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"),
        )
        con_ax.scatter(inner.real, inner.imag, s=3, alpha=0.5, color="tab:blue", linewidths=0)
        con_ax.axhline(0, color="0.6", lw=0.8)
        con_ax.axvline(0, color="0.6", lw=0.8)
        con_ax.set_aspect("equal")
        con_ax.set_xlim(-1.6, 1.6)
        con_ax.set_ylim(-1.6, 1.6)
        con_ax.set_xlabel("I")
        print(f"{ebn0:4.1f} dB  vertical eye opening {100 * opening:5.1f}%")

    axes[0, 0].set_ylabel("I after matched filter")
    axes[1, 0].set_ylabel("Q")
    fig.suptitle(f"E2: QPSK with RRC shaping (beta = {BETA}, {SPS} samples/symbol): the eye opens as noise falls")
    fig.savefig(RESULTS / "e02_eye.png", dpi=150)

    passed = opening_at_10 is not None and opening_at_10 > 0
    print("E2", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
