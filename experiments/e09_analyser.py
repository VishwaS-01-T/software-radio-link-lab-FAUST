"""E9: how accurate and how fast the spectrum analyser is, and the interference flag on a recording.

Panels: tone frequency error; tone level against position within a bin (scalloping); SNR of a
QPSK signal measured against the truth; 99 percent occupied bandwidth against theory; throughput
against FFT size; and (second figure) the waterfall of data/tone_interference with the alert.
Pass criteria: frequency within one bin; level within 0.5 dB for bin-centred tones; SNR within
1 dB from 5 to 30 dB; the recorded interferer flagged within 1 s of switching on, with no false alarm.
Writes results/e09_analyser.csv, results/e09_analyser.png and results/e09_waterfall.png.
Run experiments/make_recording.py first (make data does it).
"""

import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyzer import detectors, dsp, engine, sources

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RECORDING = ROOT / "data" / "tone_interference.sigmf-meta"
FS, N = 2e6, 4096
RS = 250e3


def tone_block(freq_hz: float, rng, n: int = N, noise_dbfs: float = -80.0) -> np.ndarray:
    t = np.arange(n) / FS
    noise = np.sqrt(10 ** (noise_dbfs / 10) / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return np.exp(2j * np.pi * freq_hz * t) + noise


def frequency_errors(rng) -> np.ndarray:
    w, freqs = dsp.window(N), dsp.bin_freqs(N, FS)
    errs = []
    for _ in range(300):
        f = rng.uniform(-0.45, 0.45) * FS
        p = dsp.power_spectrum(tone_block(f, rng), w)
        peak = detectors.find_peaks(p, freqs, detectors.noise_floor(p))[0]
        errs.append((peak.freq_hz - f) / (FS / N))
    return np.array(errs)


def scalloping(rng):
    offsets = np.linspace(0, 1, 21)
    freqs = dsp.bin_freqs(N, FS)
    out = {"Hann, highest bin": [], "Hann, parabola-refined": [], "Flat-top, highest bin": []}
    for d in offsets:
        f = (300 + d) * FS / N
        for kind in ("hann", "flattop"):
            p = dsp.power_spectrum(tone_block(f, rng), dsp.window(N, kind))
            if kind == "hann":
                out["Hann, highest bin"].append(dsp.to_db(p).max())
                out["Hann, parabola-refined"].append(detectors.find_peaks(p, freqs, detectors.noise_floor(p))[0].power_db)
            else:
                out["Flat-top, highest bin"].append(dsp.to_db(p).max())
    return offsets, {k: np.array(v) for k, v in out.items()}


def snr_accuracy():
    band = (1 + 0.35) * RS
    true_snr = np.arange(0.0, 41.0, 2.5)
    measured = []
    w, freqs = dsp.window(N), dsp.bin_freqs(N, FS)
    for i, snr in enumerate(true_snr):
        noise_total = -20.0 - snr - 10 * np.log10(band / FS)
        sc = sources.Scenario(noise_dbfs=noise_total, signals=[sources.QpskSignal(RS, -20.0)])
        x = sources.SyntheticSource(sc, FS, seed=100 + i).read(64 * N)
        p = dsp.welch(x.reshape(-1, N), w)
        measured.append(detectors.band_snr_db(p, freqs, -band / 2, band / 2, detectors.noise_floor(p)))
    return true_snr, np.array(measured)


def rrc_obw_theory(beta: float, rs: float, fraction: float = 0.99) -> float:
    """99 percent bandwidth of an ideal raised-cosine power spectrum (the RRC pulse squared)."""
    f = np.linspace(0, (1 + beta) * rs / 2, 20001)
    edge = (1 - beta) * rs / 2
    s = np.where(f <= edge, 1.0, 0.5 * (1 + np.cos(np.pi / (beta * rs) * (f - edge))))
    c = np.cumsum(s) / np.sum(s)
    return float(2 * f[np.searchsorted(c, fraction)])


def obw_accuracy():
    rows = []
    w, freqs = dsp.window(N), dsp.bin_freqs(N, FS)
    for beta in (0.2, 0.35, 0.5):
        sc = sources.Scenario(noise_dbfs=-80, signals=[sources.QpskSignal(RS, -10.0, beta=beta)])
        x = sources.SyntheticSource(sc, FS, seed=7).read(64 * N)
        p = dsp.welch(x.reshape(-1, N), w)
        measured = detectors.occupied_bandwidth(p, freqs, detectors.noise_floor(p))[0]
        rows.append((beta, measured / RS, rrc_obw_theory(beta, RS) / RS))
    return rows


def throughput():
    sizes = [1024, 2048, 4096, 8192, 16384]
    rates = []
    rng = np.random.default_rng(9)
    for n in sizes:
        eng = engine.Engine(FS, fft_size=n)
        blocks = (rng.standard_normal((64, n)) + 1j * rng.standard_normal((64, n))).astype(np.complex64)
        total = 0
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 1.5:
            for b in blocks:
                eng.process(b)
            total += blocks.size
        rates.append(total / (time.perf_counter() - t0))
    return sizes, np.array(rates)


def recorded_alert():
    src = sources.FileSource(RECORDING)
    eng = engine.Engine(src.sample_rate, fft_size=1024, frame_rate=15)
    rows, times, first, false_alarm = [], [], None, False
    while True:
        b = src.read(1024)
        if b.size < 1024:
            break
        f = eng.process(b)
        if f is None:
            continue
        rows.append(dsp.to_db(f.power))
        times.append(f.t_s)
        if f.alerts:
            if f.t_s < 4.0:
                false_alarm = True
            elif first is None:
                first = (f.t_s, f.alerts[0])
    return np.array(rows), np.array(times), eng.freqs, first, false_alarm


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(909)
    ferr = frequency_errors(rng)
    offsets, scal = scalloping(rng)
    true_snr, meas_snr = snr_accuracy()
    obw = obw_accuracy()
    sizes, rates = throughput()
    wf, wf_t, wf_f, first, false_alarm = recorded_alert()

    snr_window = (true_snr >= 5) & (true_snr <= 30)
    snr_err = meas_snr - true_snr
    checks = {
        "frequency error within 1 bin": np.max(np.abs(ferr)) < 1.0,
        "bin-centred level within 0.5 dB": abs(scal["Hann, highest bin"][0]) < 0.5,
        "SNR within 1 dB from 5 to 30 dB": np.max(np.abs(snr_err[snr_window])) < 1.0,
        "recorded interferer flagged within 1 s": first is not None and first[0] - 4.0 < 1.0,
        "no false alarm before the interferer": not false_alarm,
    }

    with open(RESULTS / "e09_analyser.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["measure", "value"])
        w.writerow(["tone frequency error, RMS (bins)", f"{np.sqrt(np.mean(ferr ** 2)):.4f}"])
        w.writerow(["tone frequency error, max (bins)", f"{np.max(np.abs(ferr)):.4f}"])
        w.writerow(["Hann scalloping, worst (dB)", f"{scal['Hann, highest bin'].min():.3f}"])
        w.writerow(["Hann parabola-refined level, worst (dB)", f"{scal['Hann, parabola-refined'].min():.3f}"])
        w.writerow(["flat-top level, worst (dB)", f"{scal['Flat-top, highest bin'].min():.3f}"])
        w.writerow(["SNR error 5-30 dB, max (dB)", f"{np.max(np.abs(snr_err[snr_window])):.3f}"])
        for beta, m, t in obw:
            w.writerow([f"99% OBW beta {beta}, measured / theory (x symbol rate)", f"{m:.3f} / {t:.3f}"])
        for n, r in zip(sizes, rates):
            w.writerow([f"throughput FFT {n} (MS/s)", f"{r / 1e6:.1f}"])
        if first:
            w.writerow(["recorded interferer flagged at (s)", f"{first[0]:.2f}"])
        for k, v in checks.items():
            w.writerow([k, "PASS" if v else "FAIL"])

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    ax = axes[0, 0]
    ax.hist(ferr, bins=30, color="tab:blue")
    ax.set_xlabel("Frequency error (bins)")
    ax.set_ylabel("Tones")
    ax.set_title(f"Tone frequency: RMS error {np.sqrt(np.mean(ferr ** 2)):.3f} bins")

    ax = axes[0, 1]
    for name, v in scal.items():
        ax.plot(offsets, v, marker="o", ms=3, label=name)
    ax.set_xlabel("Tone position within a bin")
    ax.set_ylabel("Measured level of a 0 dBFS tone (dB)")
    ax.set_title("Scalloping: Hann loses up to 1.42 dB between bins")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[0, 2]
    ax.plot(true_snr, meas_snr, "o", ms=4, label="measured")
    ax.plot(true_snr, true_snr, color="0.5", lw=1, label="ideal")
    ax.set_xlabel("True in-band SNR (dB)")
    ax.set_ylabel("Measured SNR (dB)")
    ax.set_title(f"QPSK SNR: worst error {np.max(np.abs(snr_err[snr_window])):.2f} dB from 5 to 30 dB")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    betas = [r[0] for r in obw]
    x = np.arange(len(betas))
    ax.bar(x - 0.2, [r[1] for r in obw], 0.38, label="measured 99% OBW")
    ax.bar(x + 0.2, [r[2] for r in obw], 0.38, label="ideal raised cosine, 99%")
    ax.plot(x, [1 + b for b in betas], "k_", ms=30, label="(1 + beta) x symbol rate")
    ax.set_xticks(x, [f"beta {b}" for b in betas])
    ax.set_ylabel("Bandwidth (x symbol rate)")
    ax.set_ylim(0, 2.0)
    ax.set_title("Occupied bandwidth of RRC-shaped QPSK")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.plot(sizes, rates / 1e6, "o-")
    ax.axhline(2.0, color="tab:green", ls="--", lw=1, label="2 MS/s (demo rate)")
    ax.axhline(2.4, color="tab:orange", ls=":", lw=1, label="2.4 MS/s (RTL-SDR)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes, [str(s) for s in sizes])
    ax.set_xlabel("FFT size")
    ax.set_ylabel("Samples processed per second (millions)")
    ax.set_title("Throughput, one core, including detectors")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 2]
    ax.axis("off")
    lines = [("PASS  " if v else "FAIL  ") + k for k, v in checks.items()]
    ax.text(0.0, 0.95, "\n".join(lines), va="top", family="monospace", fontsize=10)
    fig.suptitle("E9: spectrum analyser accuracy and speed")
    fig.savefig(RESULTS / "e09_analyser.png", dpi=150)

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    extent = [wf_f[0] / 1e3, wf_f[-1] / 1e3, wf_t[-1], wf_t[0]]
    im = ax.imshow(wf, aspect="auto", extent=extent, cmap="viridis", vmin=np.median(wf) - 5, vmax=np.median(wf) + 50)
    ax.axhline(4.0, color="white", ls=":", lw=1)
    ax.text(wf_f[0] / 1e3 + 3, 3.9, "interferer switches on (4.0 s)", color="white", fontsize=9, va="bottom")
    if first:
        t_alert, alert = first
        ax.axhline(t_alert, color="tab:red", lw=1.2)
        ax.text(wf_f[-1] / 1e3 - 3, t_alert + 0.12, f"alert at {t_alert:.2f} s: +{alert.excess_db:.0f} dB at "
                f"{alert.lo_hz / 1e3:.2f}-{alert.hi_hz / 1e3:.2f} kHz", color="tab:red", fontsize=9, ha="right", va="top")
    ax.set_xlabel("Frequency (kHz)")
    ax.set_ylabel("Signal time (s)")
    fig.colorbar(im, ax=ax, label="dBFS per bin")
    delay = f"{first[0] - 4.0:.2f} s after it appears" if first else "not flagged"
    ax.set_title(f"E9: the analyser on data/tone_interference: the new interferer is flagged {delay}")
    fig.savefig(RESULTS / "e09_waterfall.png", dpi=150)

    for k, v in checks.items():
        print(("PASS  " if v else "FAIL  ") + k)
    print(f"frequency error RMS {np.sqrt(np.mean(ferr ** 2)):.4f} bins, max {np.max(np.abs(ferr)):.4f}")
    print(f"throughput MS/s: " + ", ".join(f"{n}: {r / 1e6:.1f}" for n, r in zip(sizes, rates)))
    print("OBW measured/theory: " + ", ".join(f"beta {b}: {m:.3f}/{t:.3f}" for b, m, t in obw))
    if first:
        print(f"recorded interferer flagged at {first[0]:.2f} s")
    passed = all(checks.values())
    print("E9", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
