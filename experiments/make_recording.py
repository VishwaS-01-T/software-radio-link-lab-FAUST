"""Write data/tone_interference.sigmf-{meta,data}: a simulated capture for the spectrum analyser.

6 s at 250 kS/s, 16-bit integer I/Q (6 MB): 31.25 kBd QPSK (RRC 0.35) at -20 dBFS over noise at
-50 dBFS, and a CW interferer at +6.25 kHz, -24 dBFS, that switches on at 4.0 s. The first 4 s
give the analyser time to learn a baseline, so the interferer should be flagged as new.
"""

import json
from pathlib import Path

import numpy as np

from analyzer import sources

DATA = Path(__file__).resolve().parent.parent / "data"
FS, DURATION_S, TONE_ON_S, TONE_HZ = 250_000, 6.0, 4.0, 6_250.0

SCENE = sources.Scenario(
    noise_dbfs=-50.0,
    signals=[sources.QpskSignal(31_250, -20.0)],
    tones=[sources.Tone(TONE_HZ, -24.0, on_s=TONE_ON_S)],
)


def main() -> None:
    DATA.mkdir(exist_ok=True)
    x = sources.SyntheticSource(SCENE, FS, seed=2026).read(int(FS * DURATION_S))
    iq = np.empty(2 * x.size, dtype="<i2")
    iq[0::2] = np.clip(np.round(x.real * 32767), -32768, 32767)
    iq[1::2] = np.clip(np.round(x.imag * 32767), -32768, 32767)
    iq.tofile(DATA / "tone_interference.sigmf-data")
    meta = {
        "global": {
            "core:datatype": "ci16_le",
            "core:sample_rate": FS,
            "core:version": "1.0.0",
            "core:description": "Simulated 31.25 kBd QPSK (RRC 0.35) at -20 dBFS, noise at -50 dBFS; "
                                "a CW interferer at +6.25 kHz, -24 dBFS, switches on at 4.0 s.",
            "core:recorder": "radiolink experiments/make_recording.py",
        },
        "captures": [{"core:sample_start": 0, "core:frequency": 0}],
        "annotations": [
            {"core:sample_start": int(TONE_ON_S * FS), "core:sample_count": int((DURATION_S - TONE_ON_S) * FS),
             "core:freq_lower_edge": TONE_HZ - 100, "core:freq_upper_edge": TONE_HZ + 100,
             "core:label": "CW interferer"}
        ],
    }
    (DATA / "tone_interference.sigmf-meta").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {x.size} samples ({iq.nbytes / 1e6:.1f} MB) to {DATA / 'tone_interference.sigmf-data'}")


if __name__ == "__main__":
    main()
