"""E10: FAUST-generated DSP against SciPy.

Three Faust programs (faust/*.dsp) are compiled to C++ inside faust/harness.cpp, in float and in
double precision, and run on test signals: a 63-tap FIR, a 4th-order Butterworth low-pass, and a
two-channel digital downconverter. The same operations are done in SciPy in float64.
Measured: worst error-to-signal ratio over impulse, chirp and noise inputs; frequency responses;
throughput against SciPy.
Pass criteria: double builds agree to better than -200 dB, float builds to better than -100 dB
(float32 rounding), for all three programs.

Faust clamps ma.SR to 192 kHz, so this runs at 96 kHz with every frequency normalised to the
sample rate; the same coefficients apply unchanged at 2 MS/s.

Needs the Faust compiler and a C++ compiler. Point to an uninstalled Faust build with:
    FAUST=~/faust/build/bin/faust FAUST_LIB=~/faust/libraries FAUST_ARCH=~/faust/architecture
Without Faust it prints SKIP and exits 0, leaving earlier results in place.
Writes results/e10_faust.csv and results/e10_faust.png.
"""

import csv
import os
import shutil
import subprocess
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, chirp, firwin, lfilter, sosfilt

ROOT = Path(__file__).resolve().parent.parent
RESULTS, BUILD, DSP_DIR = ROOT / "results", ROOT / "build" / "faust", ROOT / "faust"
FS = 96_000
FIR = firwin(63, 0.1, fs=1.0)
LOWPASS = butter(4, 0.1 * FS, fs=FS, output="sos")
DDC_F0, DDC_LP = 0.125, butter(4, 0.05 * FS, fs=FS, output="sos")
PROGRAMS = ["fir", "lowpass", "ddc"]
PRECISIONS = ["float", "double"]
LIMITS_DB = {"float": -100.0, "double": -200.0}


def tools():
    faust = os.environ.get("FAUST") or shutil.which("faust")
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
    if not faust or not Path(faust).expanduser().exists() and not shutil.which(faust):
        return None
    faust = str(Path(faust).expanduser())
    lib = os.environ.get("FAUST_LIB") or None
    arch = os.environ.get("FAUST_ARCH") or None
    if arch is None:  # an installed Faust knows where its C++ headers live
        arch = subprocess.run([faust, "--includedir"], capture_output=True, text=True).stdout.strip() or None
    if not cxx or arch is None or not (Path(arch).expanduser() / "faust" / "dsp" / "dsp.h").exists():
        return None
    return faust, cxx, lib and str(Path(lib).expanduser()), str(Path(arch).expanduser())


def build(program: str, precision: str, faust: str, cxx: str, lib: str | None, arch: str) -> Path:
    cpp, exe = BUILD / f"{program}_{precision}.cpp", BUILD / f"{program}_{precision}"
    cmd = [faust, "-I", str(BUILD), "-a", str(DSP_DIR / "harness.cpp"), "-lang", "cpp"]
    if lib:
        cmd += ["-I", lib]
    if precision == "double":
        cmd.append("-double")
    subprocess.run(cmd + [str(DSP_DIR / f"{program}.dsp"), "-o", str(cpp)], check=True)
    flags = ["-DFAUSTFLOAT=double"] if precision == "double" else []
    subprocess.run([cxx, "-O2", "-std=c++17", "-I", arch, *flags, str(cpp), "-o", str(exe)], check=True)
    return exe


def run(exe: Path, x: np.ndarray, n_out: int) -> tuple[np.ndarray, float]:
    """x has shape (frames, inputs). Returns outputs (frames, n_out) and ns per frame inside compute()."""
    src, dst = BUILD / "in.f64", BUILD / "out.f64"
    np.ascontiguousarray(x, dtype=np.float64).tofile(src)
    ns = float(subprocess.run([str(exe), str(FS), str(src), str(dst)], check=True, capture_output=True, text=True).stdout)
    return np.fromfile(dst).reshape(-1, n_out), ns


def reference(program: str, x: np.ndarray) -> np.ndarray:
    if program == "fir":
        return lfilter(FIR, 1.0, x[:, 0])[:, None]
    if program == "lowpass":
        return sosfilt(LOWPASS, x[:, 0])[:, None]
    phase = ((np.arange(x.shape[0]) + 1) * DDC_F0) % 1.0  # Faust's accumulator starts at f0/SR
    c, s = np.cos(2 * np.pi * phase), np.sin(2 * np.pi * phase)
    i, q = x[:, 0], x[:, 1]
    return np.stack([sosfilt(DDC_LP, i * c + q * s), sosfilt(DDC_LP, q * c - i * s)], axis=1)


def test_signals(program: str, rng) -> dict[str, np.ndarray]:
    n = 1 << 16
    if program == "ddc":
        t = np.arange(n)
        tone = np.exp(2j * np.pi * (DDC_F0 + 0.02) * t)
        z = tone + 0.1 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        impulse = np.zeros(4096, complex)
        impulse[0] = 1 + 1j
        return {name: np.stack([v.real, v.imag], axis=1) for name, v in
                {"impulse": impulse, "tone and noise": z}.items()}
    impulse = np.zeros(4096)
    impulse[0] = 1.0
    sweep = chirp(np.arange(n) / FS, f0=0, f1=0.45 * FS, t1=n / FS, method="linear")
    return {"impulse": impulse[:, None], "chirp": sweep[:, None], "noise": rng.standard_normal(n)[:, None]}


def esr_db(y: np.ndarray, ref: np.ndarray) -> float:
    err = np.sum((y - ref) ** 2)
    return float(10 * np.log10(max(err, 1e-300) / np.sum(ref**2)))


def main() -> int:
    found = tools()
    if found is None:
        print("SKIP: Faust or its C++ headers not found (set FAUST, FAUST_LIB, FAUST_ARCH)")
        return 0
    faust, cxx, lib, arch = found
    BUILD.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    (BUILD / "fir_coeffs.lib").write_text("coeffs = (" + ", ".join(repr(float(c)) for c in FIR) + ");\n")
    exes = {(p, prec): build(p, prec, faust, cxx, lib, arch) for p in PROGRAMS for prec in PRECISIONS}

    rng = np.random.default_rng(1010)
    worst, rows, impulse_out = {}, [], {}
    for p in PROGRAMS:
        n_out = 2 if p == "ddc" else 1
        for name, x in test_signals(p, rng).items():
            ref = reference(p, x)
            for prec in PRECISIONS:
                y, _ = run(exes[p, prec], x, n_out)
                e = esr_db(y, ref)
                worst[p, prec] = max(worst.get((p, prec), -np.inf), e)
                rows.append([p, prec, name, f"{e:.1f}", f"{np.max(np.abs(y - ref)):.3e}"])
                print(f"{p:8s} {prec:6s} {name:15s} error-to-signal {e:7.1f} dB  max abs {np.max(np.abs(y - ref)):.2e}")
                if name == "impulse" and prec == "float" and p != "ddc":
                    impulse_out[p] = (y[:, 0], ref[:, 0])
                if name == "tone and noise" and prec == "float":
                    ddc_demo = (x, y)

    speed = {}
    long_noise = rng.standard_normal((1 << 21, 2))
    for p in PROGRAMS:
        n_in = 2 if p == "ddc" else 1
        x = long_noise[:, :n_in]
        for prec in PRECISIONS:
            _, ns = run(exes[p, prec], x, n_in)
            speed[p, prec] = 1e3 / ns  # million frames per second
        t0 = time.perf_counter()
        reference(p, x)
        speed[p, "scipy"] = x.shape[0] / (time.perf_counter() - t0) / 1e6

    checks = {f"{p} {prec} better than {LIMITS_DB[prec]:.0f} dB": worst[p, prec] < LIMITS_DB[prec]
              for p in PROGRAMS for prec in PRECISIONS}

    with open(RESULTS / "e10_faust.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["program", "precision", "signal", "error_to_signal_db", "max_abs_error"])
        w.writerows(rows)
        w.writerow([])
        w.writerow(["program", "faust_float_msps", "faust_double_msps", "scipy_msps"])
        for p in PROGRAMS:
            w.writerow([p, f"{speed[p, 'float']:.1f}", f"{speed[p, 'double']:.1f}", f"{speed[p, 'scipy']:.1f}"])

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    ax = axes[0, 0]
    x = np.arange(len(PROGRAMS))
    for k, prec in enumerate(PRECISIONS):
        vals = [worst[p, prec] for p in PROGRAMS]
        ax.bar(x + (k - 0.5) * 0.38, vals, 0.36, label=f"Faust {prec}")
        for xi, v in zip(x, vals):
            ax.text(xi + (k - 0.5) * 0.38, v + 6, f"{v:.0f} dB", ha="center", va="bottom", fontsize=8, color="white")
    for prec, lim in LIMITS_DB.items():
        ax.axhline(lim, color="0.5", ls=":", lw=1)
    ax.set_ylim(-380, 0)
    ax.set_xticks(x, ["63-tap FIR", "Butterworth low-pass", "Downconverter"])
    ax.set_ylabel("Worst error-to-signal ratio against SciPy (dB)")
    ax.set_title("Agreement with SciPy (float64 reference); dotted lines are the pass limits")
    ax.legend(fontsize=8, loc="lower center", ncol=2)

    ax = axes[0, 1]
    for p, label in (("fir", "FIR"), ("lowpass", "Butterworth")):
        y, ref = impulse_out[p]
        f = np.fft.rfftfreq(8192)
        ax.plot(f, 20 * np.log10(np.abs(np.fft.rfft(ref, 8192)) + 1e-12), lw=2.5, alpha=0.4, label=f"{label}, SciPy")
        ax.plot(f, 20 * np.log10(np.abs(np.fft.rfft(y, 8192)) + 1e-12), lw=1, ls="--", label=f"{label}, Faust float")
    ax.set_ylim(-140, 5)
    ax.set_xlabel("Frequency (fraction of sample rate)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_title("Frequency responses from the impulse: the curves coincide")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    for k, (key, label) in enumerate((("float", "Faust float"), ("double", "Faust double"), ("scipy", "SciPy"))):
        ax.bar(x + (k - 1) * 0.27, [speed[p, key] for p in PROGRAMS], 0.25, label=label)
    ax.set_xticks(x, ["63-tap FIR", "Butterworth low-pass", "Downconverter"])
    ax.set_ylabel("Million samples per second, one core")
    ax.set_title("Throughput")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    xin, yout = ddc_demo
    zin, zout = xin[:, 0] + 1j * xin[:, 1], yout[:, 0] + 1j * yout[:, 1]
    win = np.hanning(zin.size)
    f = np.fft.fftshift(np.fft.fftfreq(zin.size))
    for z, label in ((zin, "input: tone at 0.145 fs"), (zout, "Faust output: tone at 0.020 fs")):
        spec = np.fft.fftshift(np.abs(np.fft.fft(z * win)) ** 2)
        ax.plot(f, 10 * np.log10(spec / spec.max() + 1e-15), lw=0.8, label=label)
    ax.axvline(DDC_F0, color="0.5", ls=":", lw=1)
    ax.set_ylim(-120, 5)
    ax.set_xlabel("Frequency (fraction of sample rate)")
    ax.set_ylabel("Relative power (dB)")
    ax.set_title("Downconverter: the NCO at 0.125 fs shifts the band down")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.suptitle("E10: FAUST-generated C++ matches SciPy to rounding error")
    fig.savefig(RESULTS / "e10_faust.png", dpi=150)

    for k, v in checks.items():
        print(("PASS  " if v else "FAIL  ") + k)
    print("throughput (Msamples/s): " + "; ".join(
        f"{p}: Faust float {speed[p, 'float']:.0f}, double {speed[p, 'double']:.0f}, SciPy {speed[p, 'scipy']:.0f}" for p in PROGRAMS))
    passed = all(checks.values())
    print("E10", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
