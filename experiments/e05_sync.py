"""E5: the synchronising receiver under frequency, phase, timing and clock offsets.

Panels: coarse frequency estimate accuracy, timing-loop convergence, carrier-loop convergence,
and BER of the full receiver against theory.
Impairments for the BER curve: carrier offset 1% of the symbol rate, random phase, 0.37-symbol
timing offset, 50 ppm sample-clock offset, random frame start.
Pass criterion: penalty below 1 dB at BER 1e-3.
Writes results/e05_sync.csv and results/e05_sync.png.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from radiolink import channel, frame, metrics, mod, pulse, rx, sync, theory, tx

RESULTS = Path(__file__).resolve().parent.parent / "results"
SPS, BETA, SPAN = 8, 0.35, 10
L = frame.PREAMBLE_LEN
PAYLOAD = 128
TARGET_BER = 1e-3
LIMIT_DB = 1.0


def detection_tolerance(loss_db: float = 1.0) -> float:
    """Residual offset (fraction of symbol rate) at which preamble correlation loses loss_db."""
    gain = lambda d: abs(np.sin(np.pi * L * d) / (L * np.sin(np.pi * d)))
    return brentq(lambda d: gain(d) - 10 ** (-loss_db / 20), 1e-6, 0.5 / L)


def cfo_accuracy(rng):
    points = np.arange(-2.0, 12.1, 1.0)
    rms = []
    for ebn0 in points:
        errs = []
        for _ in range(100):
            cfo = rng.uniform(-0.05, 0.05)
            y, _ = channel.apply(tx.transmit(rng.bytes(PAYLOAD), 0), ebn0, 2, rng, sps=SPS,
                                 cfo_norm=cfo, phase_rad=rng.uniform(-np.pi, np.pi), max_pad=400)
            errs.append(sync.coarse_cfo(pulse.matched_filter(y, SPS, BETA, SPAN), SPS) - cfo)
        rms.append(np.sqrt(np.mean(np.square(errs))))
    return points, np.array(rms)


EXTRA_RESIDUAL = 0.003  # cycles per symbol, about 300x what the coarse stage actually leaves


def convergence(rng, n_frames=4, ebn0=10.0, cfo=0.01, timing=0.37):
    """Per-symbol timing error, and carrier frequency error when the loop must pull in EXTRA_RESIDUAL.

    No clock offset here, so the true sample positions are known exactly.
    """
    timing_err, freq_err = [], []
    p = frame.preamble_symbols()
    n_sym = len(tx.frame_symbols(b"\0" * PAYLOAD, 0))
    for _ in range(n_frames):
        s = tx.transmit(rng.bytes(PAYLOAD), 0)
        y, start = channel.apply(s, ebn0, 2, rng, sps=SPS, cfo_norm=cfo, timing_offset=timing,
                                 phase_rad=rng.uniform(-np.pi, np.pi), max_pad=400)
        r = rx.synchronise(y)
        truth = start + 2 * pulse.filter_delay(SPS, SPAN) + timing * SPS + SPS * np.arange(n_sym)
        timing_err.append(r.positions[:n_sym] - truth)

        # Re-run the carrier loop on the same on-time samples with an extra residual offset added.
        ymf = pulse.matched_filter(channel.frequency_offset(y, -r.cfo_norm, SPS), SPS, BETA, SPAN)
        on_time, _ = sync.gardner(ymf, r.start, n_sym, SPS, BETA, SPAN)
        on_time = on_time * np.exp(2j * np.pi * EXTRA_RESIDUAL * np.arange(n_sym))
        _, _, freqs = sync.costas(on_time, "qpsk", sync.preamble_phase(on_time[:L], p), 0.0, known=p)
        freq_err.append(freqs / (2 * np.pi) - (cfo - r.cfo_norm + EXTRA_RESIDUAL))
    return np.array(timing_err), np.array(freq_err)


def lock_time(errors: np.ndarray, threshold: float) -> int:
    """First symbol after which every frame's error stays below threshold."""
    above = np.abs(errors) >= threshold
    last = [np.flatnonzero(row)[-1] + 1 if row.any() else 0 for row in above]
    return int(max(last))


def ber_curve(rng):
    points = np.arange(2.0, 9.01, 1.0)
    results = []
    for ebn0 in points:
        errors = bits = missed = frames = 0
        while errors < 200 and bits < 1_500_000:
            payload = rng.bytes(PAYLOAD)
            tx_bits = frame.build(payload, frames % 256)
            y, _ = channel.apply(tx.transmit(payload, frames % 256), ebn0, 2, rng, sps=SPS, cfo_norm=0.01,
                                 phase_rad=rng.uniform(-np.pi, np.pi), timing_offset=0.37, clock_ppm=50.0,
                                 max_pad=400)
            r = rx.synchronise(y)
            n_sym = tx_bits.size // 2
            if r is None or r.symbols.size < L + n_sym:
                missed += 1
                errors += tx_bits.size // 2  # a lost frame counts as random guessing
            else:
                errors += metrics.bit_errors(tx_bits, mod.qpsk_demap_hard(r.symbols[L : L + n_sym]))
            bits += tx_bits.size
            frames += 1
        results.append((ebn0, bits, errors, errors / bits, missed, frames))
        print(f"{ebn0:4.1f} dB  frames={frames:5d}  missed={missed}  ber={errors / bits:.3e}  theory={theory.ber_qpsk(ebn0):.3e}")
    return results


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(505)

    cfo_points, cfo_rms = cfo_accuracy(rng)
    tol = detection_tolerance()
    timing_err, freq_err = convergence(rng)
    ber = ber_curve(rng)

    ebn0 = np.array([b[0] for b in ber])
    sim_ber = np.array([b[3] for b in ber])
    x_sim = metrics.ebn0_at_ber(ebn0, sim_ber, TARGET_BER)
    x_theory = brentq(lambda x: theory.ber_qpsk(x) - TARGET_BER, 0.0, 15.0)
    penalty = x_sim - x_theory
    settled = slice(L, None)
    timing_rms = float(np.sqrt(np.mean(timing_err[:, settled] ** 2)))
    lock = lock_time(freq_err, 5e-4)  # steady-state loop jitter is about +-0.3 millicycles at 10 dB

    with open(RESULTS / "e05_sync.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ebn0_db", "bits", "errors", "ber", "ber_theory", "frames_missed", "frames"])
        for e, b, err, r, m, fr in ber:
            w.writerow([f"{e:.1f}", b, err, f"{r:.4e}", f"{theory.ber_qpsk(e):.4e}", m, fr])
        w.writerow([])
        w.writerow(["ebn0_db", "coarse_cfo_rms_error_fraction_of_symbol_rate"])
        w.writerows([[f"{e:.1f}", f"{v:.3e}"] for e, v in zip(cfo_points, cfo_rms)])

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    ax = axes[0, 0]
    ax.semilogy(cfo_points, cfo_rms, "o-", ms=4, label="4th-power estimate, RMS error")
    ax.axhline(tol, color="tab:red", ls="--", lw=1, label=f"preamble detection loses 1 dB ({tol:.1e})")
    ax.set_xlabel("Eb/N0 (dB)")
    ax.set_ylabel("Frequency error (fraction of symbol rate)")
    ax.set_title("Coarse frequency (offsets up to 5% of symbol rate)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    for e in timing_err:
        ax.plot(e, lw=0.9, alpha=0.8)
    ax.axvline(L, color="0.5", ls=":", lw=1)
    ax.text(L + 5, 0.9 * ax.get_ylim()[1], "end of preamble", fontsize=8, color="0.4")
    ax.set_xlabel("Symbol index")
    ax.set_ylabel("Timing error (samples, 8 per symbol)")
    ax.set_title(f"Gardner timing at 10 dB: {timing_rms:.2f} samples RMS")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    for e in freq_err:
        ax.plot(1e3 * e, lw=0.9, alpha=0.8)
    ax.axvline(L, color="0.5", ls=":", lw=1)
    ax.axvline(lock, color="tab:green", ls="--", lw=1)
    ax.text(lock + 8, -2.5, f"within 0.5 millicycles\nfrom symbol {lock}", fontsize=8, color="tab:green")
    ax.set_xlabel("Symbol index")
    ax.set_ylabel("Frequency error (millicycles per symbol)")
    ax.set_title(f"Costas loop at 10 dB pulling in a {1e3 * EXTRA_RESIDUAL:.0f} millicycle/symbol residual")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    fine = np.linspace(1.5, 9.5, 200)
    ax.semilogy(fine, theory.ber_qpsk(fine), color="0.35", lw=1.5, label="Theory, ideal synchronisation")
    ax.semilogy(ebn0, sim_ber, "o", ms=6, mfc="none", color="tab:blue", label="Full receiver, all offsets")
    ax.axhline(TARGET_BER, color="0.7", ls=":", lw=1)
    ax.set_xlabel("Eb/N0 (dB)")
    ax.set_ylabel("Bit error rate")
    ax.set_title(f"Penalty at BER 1e-3: {penalty:+.2f} dB (target < {LIMIT_DB:.0f} dB)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle("E5: the receiver finds frequency, timing and phase by itself, at almost no cost in Eb/N0")
    fig.savefig(RESULTS / "e05_sync.png", dpi=150)

    passed = abs(penalty) < LIMIT_DB
    print(f"timing RMS after preamble {timing_rms:.3f} samples; carrier pull-in of {EXTRA_RESIDUAL} cycles/symbol locked by symbol {lock}")
    print(f"BER 1e-3 at {x_sim:.2f} dB vs theory {x_theory:.2f} dB: penalty {penalty:+.2f} dB")
    print("E5", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
