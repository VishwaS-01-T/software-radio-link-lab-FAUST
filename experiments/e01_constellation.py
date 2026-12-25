"""E1 companion: QPSK constellations at 0, 5 and 10 dB Eb/N0, with measured and expected EVM.

Expected EVM in pure AWGN is 1/sqrt(Es/N0), with Es/N0 = Eb/N0 * bits_per_symbol.
Writes results/e01_constellation.png.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from radiolink import channel, metrics, mod

RESULTS = Path(__file__).resolve().parent.parent / "results"
EBN0_DB = [0.0, 5.0, 10.0]
N_SYMBOLS = 3000


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(7)
    fig, axes = plt.subplots(1, len(EBN0_DB), figsize=(10, 3.9), sharex=True, sharey=True, layout="constrained")

    for ax, ebn0 in zip(axes, EBN0_DB):
        bits = rng.integers(0, 2, 2 * N_SYMBOLS, dtype=np.uint8)
        tx = mod.qpsk(bits)
        rx = channel.awgn(tx, ebn0, 2, rng)
        evm = metrics.evm_rms(rx, tx)
        esn0 = 10 ** (ebn0 / 10) * 2
        expected = 1 / np.sqrt(esn0)
        errors = metrics.bit_errors(bits, mod.qpsk_demap_hard(rx))

        ax.scatter(rx.real, rx.imag, s=2, alpha=0.35, color="tab:blue", linewidths=0)
        ideal = mod.qpsk(np.array([0, 0, 0, 1, 1, 0, 1, 1]))
        ax.scatter(ideal.real, ideal.imag, s=40, marker="+", color="black")
        ax.axhline(0, color="0.6", lw=0.8)
        ax.axvline(0, color="0.6", lw=0.8)
        ax.set_title(f"Eb/N0 = {ebn0:.0f} dB")
        ax.text(
            0.03, 0.03,
            f"EVM {100 * evm:.1f}% (expected {100 * expected:.1f}%)\nbit errors {errors}/{bits.size}",
            transform=ax.transAxes, fontsize=8, color="0.2",
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"),
        )
        ax.set_aspect("equal")
        ax.set_xlim(-2, 2)
        ax.set_ylim(-2, 2)
        ax.set_xlabel("I")
        print(f"{ebn0:4.1f} dB  EVM {100 * evm:5.2f}%  expected {100 * expected:5.2f}%  bit errors {errors}")

    axes[0].set_ylabel("Q")
    fig.suptitle("QPSK in AWGN: the cloud shrinks as Eb/N0 rises; the axes are the decision boundaries")
    fig.savefig(RESULTS / "e01_constellation.png", dpi=150)


if __name__ == "__main__":
    main()
