"""E8a: a narrowband interferer. BER against signal-to-interference ratio at 8 dB Eb/N0.

A continuous tone at 0.1 x symbol rate from the carrier sits inside the signal band and passes
the matched filter; a tone at 0.8 x symbol rate sits outside the band ((1 + beta) / 2 = 0.675)
and the matched filter removes it. Ideal timing and phase, so only the interference is measured.

Also writes data/tone_interference.sigmf-data and .sigmf-meta: a QPSK stream in which an
interferer switches on halfway through, for the spectrum analyser.
Writes results/e08a_tone.csv and results/e08a_tone.png.
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from radiolink import channel, fec, metrics, mod, pulse, theory

ROOT = Path(__file__).resolve().parent.parent
RESULTS, DATA = ROOT / "results", ROOT / "data"
SPS, BETA, SPAN = 8, 0.35, 10
EBN0_DB = 8.0
SIR_DB = np.arange(-10.0, 20.1, 2.5)
INFO_BITS = 1000
MAX_BITS = 1_000_000


def ber_with_tone(sir_db: float, freq_norm: float, coded: bool, rng) -> tuple[int, int]:
    errors = bits = 0
    while bits < MAX_BITS and errors < 300:
        info = rng.integers(0, 2, (50, INFO_BITS), dtype=np.uint8)
        if coded:
            rate = INFO_BITS / fec.conv_coded_length(INFO_BITS)
            tx_bits = np.stack([fec.conv_encode(f) for f in info]).ravel()
        else:
            rate, tx_bits = 1.0, info.ravel()
        symbols = mod.qpsk(tx_bits)
        y = channel.tone_interference(pulse.shape(symbols, SPS, BETA, SPAN), sir_db, freq_norm, SPS, rng)
        y = channel.awgn(y, EBN0_DB, 2, rng, code_rate=rate)
        z = pulse.matched_filter_decimate(y, SPS, BETA, SPAN)[SPAN : SPAN + symbols.size]
        if coded:
            decoded = fec.viterbi_decode(mod.qpsk_demap_soft(z).reshape(info.shape[0], -1))
        else:
            decoded = mod.qpsk_demap_hard(z).reshape(info.shape)
        errors += metrics.bit_errors(info, decoded)
        bits += info.size
    return errors, bits


def write_sample_file(rng) -> None:
    """2 MS/s capture (250 kBd QPSK, 8 samples/symbol) with a tone switching on at the halfway point."""
    DATA.mkdir(exist_ok=True)
    fs, rs, n = 2_000_000, 250_000, 200_000
    symbols = mod.qpsk(rng.integers(0, 2, 2 * (n // SPS), dtype=np.uint8))
    x = pulse.shape(symbols, SPS, BETA, SPAN)[:n]
    tone_hz = 0.2 * rs
    with_tone = channel.tone_interference(x, 0.0, tone_hz / rs, SPS, rng)
    x = np.concatenate([x[: n // 2], with_tone[n // 2 :]])
    x = channel.awgn(x, 10.0, 2, rng).astype(np.complex64)
    x.tofile(DATA / "tone_interference.sigmf-data")
    meta = {
        "global": {
            "core:datatype": "cf32_le",
            "core:sample_rate": fs,
            "core:version": "1.0.0",
            "core:description": "Simulated 250 kBd QPSK (RRC 0.35) at 10 dB Eb/N0; a CW interferer at "
                                "+50 kHz, 0 dB SIR, switches on halfway through.",
            "core:recorder": "radiolink experiments/e08a_tone.py",
        },
        "captures": [{"core:sample_start": 0, "core:frequency": 0}],
        "annotations": [
            {"core:sample_start": n // 2, "core:sample_count": n - n // 2,
             "core:freq_lower_edge": tone_hz - 1000, "core:freq_upper_edge": tone_hz + 1000,
             "core:label": "CW interferer"}
        ],
    }
    (DATA / "tone_interference.sigmf-meta").write_text(json.dumps(meta, indent=2) + "\n")


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(808)
    cases = {
        "in band (0.1 Rs), uncoded": (0.1, False),
        "in band (0.1 Rs), soft Viterbi": (0.1, True),
        "out of band (0.8 Rs), uncoded": (0.8, False),
    }
    results = {}
    with open(RESULTS / "e08a_tone.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "sir_db", "bits", "errors", "ber"])
        for name, (fn, coded) in cases.items():
            bers = []
            for sir in SIR_DB:
                e, b = ber_with_tone(sir, fn, coded, rng)
                bers.append(e / b)
                w.writerow([name, f"{sir:.1f}", b, e, f"{e / b:.4e}"])
                print(f"{name:32s} SIR {sir:5.1f} dB  ber={e / b:.3e}")
            results[name] = np.array(bers)

    floor = 0.5 / MAX_BITS
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    for (name, bers), m in zip(results.items(), ["o", "D", "s"]):
        ax.semilogy(SIR_DB, np.maximum(bers, floor), marker=m, ms=4, lw=1.3, label=name)
    ax.axhline(theory.ber_qpsk(EBN0_DB), color="0.5", ls="--", lw=1, label="uncoded, no interferer (theory)")
    ax.set_xlabel("Signal-to-interference ratio (dB)")
    ax.set_ylabel("Bit error rate")
    ax.set_ylim(floor / 2, 0.6)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(f"E8a: a tone inside the band hurts; the matched filter removes one outside it\n"
                 f"({EBN0_DB:.0f} dB Eb/N0; points on the floor had no errors in {MAX_BITS:.0e} bits)", fontsize=9)
    fig.savefig(RESULTS / "e08a_tone.png", dpi=150)

    write_sample_file(rng)
    inband, outband = results["in band (0.1 Rs), uncoded"], results["out of band (0.8 Rs), uncoded"]
    passed = bool(inband[0] > 10 * outband[0])  # at -10 dB SIR the in-band tone is far worse
    print("E8a", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
