"""E11: the link study. How real MAVLink 2 frames fare on this radio link, turned into netem
settings for Project 1's reliability lab.

Three messages packed by pymavlink (HEARTBEAT 21 bytes, GLOBAL_POSITION_INT 40, SYS_STATUS 43)
are carried as the payload of this project's frames (4-byte header + CRC-16), QPSK over AWGN,
uncoded and with the K=7 rate-1/2 code and soft Viterbi. Ideal synchronisation is assumed; E5
measured its cost at 0.15 dB.
Then GLOBAL_POSITION_INT frames are sent back to back through a fading (Gilbert-Elliott) channel,
and a two-state loss model is fitted to the resulting frame-loss sequence.
Pass criterion: uncoded frame error rate matches 1 - (1 - BER)^n within statistical error.
Writes results/e11_link.csv, results/e11_link.png and results/e11_netem_profiles.md.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pymavlink.dialects.v20 import common as mavlink

from radiolink import channel, fec, frame, metrics, mod, theory

RESULTS = Path(__file__).resolve().parent.parent / "results"
EBN0_DB = np.arange(0.0, 12.01, 0.5)
BATCH, MAX_FRAMES, TARGET_ERRORS = 500, 20_000, 100
TARGETS = {"good": 0.001, "marginal": 0.02}  # coded GLOBAL_POSITION_INT frame error rates
# Fades last 2000 symbols on average: 8 ms at 250 kBd, about 5 frames, long enough for losses to cluster.
FADING = {"ebn0_db": 8.0, "bad_fraction": 0.02, "mean_burst": 2000, "penalty_db": 20.0}
ROWS = 22  # per-frame interleaver for the fading run


def mavlink_frames() -> dict[str, bytes]:
    mav = mavlink.MAVLink(None, srcSystem=1, srcComponent=1)
    return {
        "HEARTBEAT": mav.heartbeat_encode(mavlink.MAV_TYPE_QUADROTOR, mavlink.MAV_AUTOPILOT_PX4, 0x81, 0x40000,
                                          mavlink.MAV_STATE_ACTIVE).pack(mav),
        "GLOBAL_POSITION_INT": mav.global_position_int_encode(123456, 284561234, 770612345, 215000, 15000,
                                                              120, -35, 8, 18000).pack(mav),
        "SYS_STATUS": mav.sys_status_encode(0x3FFFFF, 0x3FFFFF, 0x3FFFFF, 420, 15600, 1250, 87,
                                            0, 0, 0, 0, 0, 0).pack(mav),
    }


def fer_point(tx_bits: np.ndarray, coded: bool, ebn0_db: float, rng) -> tuple[float, int]:
    on_air = fec.conv_encode(tx_bits) if coded else tx_bits
    rate = tx_bits.size / on_air.size
    errors = frames = 0
    while errors < TARGET_ERRORS and frames < MAX_FRAMES:
        rx = channel.awgn(mod.qpsk(np.tile(on_air, BATCH)), ebn0_db, 2, rng, code_rate=rate)
        if coded:
            decoded = fec.viterbi_decode(mod.qpsk_demap_soft(rx).reshape(BATCH, -1))
        else:
            decoded = mod.qpsk_demap_hard(rx).reshape(BATCH, -1)
        errors += int(np.count_nonzero(np.any(decoded != tx_bits, axis=1)))
        frames += BATCH
    return errors / frames, frames


def fading_losses(tx_bits: np.ndarray, rng, n_frames: int = 30_000, chunk: int = 2000) -> np.ndarray:
    """Frames sent back to back through one continuous Gilbert-Elliott channel; True = frame lost.

    The fade states are drawn once for the whole stream so fades run across frame boundaries;
    noise and decoding are done in chunks to keep memory small.
    """
    code = fec.conv_encode(tx_bits)
    symbols = mod.qpsk(fec.block_interleave(code, ROWS))
    states = channel.gilbert_elliott_states(n_frames * symbols.size, FADING["mean_burst"], FADING["bad_fraction"], rng)
    n0 = channel.noise_n0(FADING["ebn0_db"], 2, tx_bits.size / code.size)
    lost = np.empty(n_frames, dtype=bool)
    for start in range(0, n_frames, chunk):
        frames = min(chunk, n_frames - start)
        bad = states[start * symbols.size : (start + frames) * symbols.size]
        sigma = np.sqrt(n0 / 2) * np.where(bad, 10 ** (FADING["penalty_db"] / 20), 1.0)
        noise = rng.standard_normal(bad.size) + 1j * rng.standard_normal(bad.size)
        rx = np.tile(symbols, frames) + sigma * noise
        hard = mod.qpsk_demap_hard(rx).reshape(frames, -1)
        soft = np.stack([1.0 - 2.0 * fec.block_deinterleave(h, ROWS, code.size) for h in hard])
        lost[start : start + frames] = np.any(fec.viterbi_decode(soft) != tx_bits, axis=1)
    return lost


def fit_gilbert(lost: np.ndarray) -> tuple[float, float]:
    """Two-state Gilbert model: p = P(loss after a success), r = P(success after a loss)."""
    prev, cur = lost[:-1], lost[1:]
    p = np.count_nonzero(~prev & cur) / max(np.count_nonzero(~prev), 1)
    r = np.count_nonzero(prev & ~cur) / max(np.count_nonzero(prev), 1)
    return float(p), float(r)


def run_lengths(lost: np.ndarray) -> np.ndarray:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], lost.astype(int), [0]])))
    return edges[1::2] - edges[::2]


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(1111)
    msgs = mavlink_frames()
    parsed = mavlink.MAVLink(None).parse_buffer(b"".join(msgs.values()))
    assert [m.get_type() for m in parsed] == list(msgs), "pymavlink round trip failed"

    curves, rows, checks_ok = {}, [], True
    for name, payload in msgs.items():
        tx_bits = frame.build(payload, seq=0)
        n = tx_bits.size
        for coded in (False, True):
            xs, ys = [], []
            for ebn0 in EBN0_DB:
                fer, frames = fer_point(tx_bits, coded, ebn0, rng)
                predicted = 1 - (1 - theory.ber_qpsk(ebn0)) ** n
                if not coded and 0.01 < predicted < 0.9:
                    sigma = np.sqrt(predicted * (1 - predicted) / frames)
                    checks_ok &= abs(fer - predicted) < 4 * sigma + 0.005
                rows.append([name, len(payload), n, "coded" if coded else "uncoded", f"{ebn0:.1f}", frames,
                             f"{fer:.5f}", f"{predicted:.5f}" if not coded else ""])
                if fer == 0:
                    break
                xs.append(ebn0)
                ys.append(fer)
            curves[name, coded] = (np.array(xs), np.array(ys))
            print(f"{name:20s} {'coded  ' if coded else 'uncoded'} {n:4d} bits  "
                  f"FER 1% at {metrics.ebn0_at_ber(*curves[name, coded], 0.01):.2f} dB")

    with open(RESULTS / "e11_link.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["message", "mavlink_bytes", "frame_bits", "coding", "ebn0_db", "frames", "fer", "fer_predicted_uncoded"])
        w.writerows(rows)

    gpi_x, gpi_y = curves["GLOBAL_POSITION_INT", True]
    points = {k: metrics.ebn0_at_ber(gpi_x, gpi_y, v) for k, v in TARGETS.items()}
    lost = fading_losses(frame.build(msgs["GLOBAL_POSITION_INT"], seq=0), rng)
    p, r = fit_gilbert(lost)
    runs = run_lengths(lost)

    profiles = [
        ("good", f"AWGN at {points['good']:.1f} dB Eb/N0, coded", f"{100 * TARGETS['good']:.1f}%",
         f"tc qdisc add dev veth-v1 root netem loss {100 * TARGETS['good']:.1f}%"),
        ("marginal", f"AWGN at {points['marginal']:.1f} dB Eb/N0, coded", f"{100 * TARGETS['marginal']:.1f}%",
         f"tc qdisc add dev veth-v1 root netem loss {100 * TARGETS['marginal']:.1f}%"),
        ("fading", f"{100 * FADING['bad_fraction']:.0f}% of time in fades averaging {FADING['mean_burst']} symbols "
                   f"(8 ms at 250 kBd), {FADING['ebn0_db']:.0f} dB Eb/N0 otherwise, coded and interleaved",
         f"{100 * lost.mean():.1f}%, mean loss burst {runs.mean():.1f} frames",
         f"tc qdisc add dev veth-v1 root netem loss gemodel {100 * p:.2f}% {100 * r:.2f}% 100% 0%"),
    ]
    lines = [
        "# netem profiles for Project 1",
        "",
        "Derived by experiments/e11_link_study.py from GLOBAL_POSITION_INT frames (40-byte MAVLink 2",
        "message in a 4-byte-header, CRC-16 radio frame), QPSK, K=7 rate-1/2 code with soft Viterbi.",
        "The gemodel arguments are p, r, 1-h, 1-k: the chance of entering the loss state, of leaving it,",
        "and of losing a packet inside and outside it. Replace veth-v1 with the vehicle's interface.",
        "",
        "| Profile | Radio condition | Frame loss | netem |",
        "| --- | --- | --- | --- |",
    ] + [f"| {a} | {b} | {c} | `{d}` |" for a, b, c, d in profiles]
    (RESULTS / "e11_netem_profiles.md").write_text("\n".join(lines) + "\n")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), layout="constrained")
    ax = axes[0, 0]
    colors = {"HEARTBEAT": "tab:blue", "GLOBAL_POSITION_INT": "tab:orange", "SYS_STATUS": "tab:green"}
    fine = np.linspace(0, 12, 200)
    for name, payload in msgs.items():
        n = frame.build(payload, 0).size
        c = colors[name]
        ax.semilogy(fine, 1 - (1 - theory.ber_qpsk(fine)) ** n, color=c, lw=0.8, ls=":")
        ax.semilogy(*curves[name, False], "o", color=c, ms=3.5, mfc="none")
        ax.semilogy(*curves[name, True], "-s", color=c, ms=3, lw=1.3, label=f"{name} ({len(payload)} B), coded")
    ax.plot([], [], "o", color="0.4", mfc="none", label="uncoded, simulated")
    ax.plot([], [], ":", color="0.4", label="uncoded, 1 - (1 - BER)^n")
    for k, x in points.items():
        ax.plot([x], [TARGETS[k]], "k*", ms=10)
        ax.annotate(f"{k}: {x:.1f} dB", (x, TARGETS[k]), xytext=(6, 4), textcoords="offset points", fontsize=8)
    ax.set_ylim(1e-4, 1.2)
    ax.set_xlabel("Eb/N0 per frame bit (dB)")
    ax.set_ylabel("Frame error rate")
    ax.set_title("MAVLink frames over the radio link")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7, loc="lower left")

    ax = axes[0, 1]
    show = lost[:3000].reshape(60, 50)
    ax.imshow(show, cmap="Reds", aspect="auto", interpolation="nearest")
    ax.set_xlabel("Frame (within a row of 50)")
    ax.set_ylabel("Row")
    ax.set_title(f"Fading channel, first 3000 frames: losses (red) cluster ({100 * lost.mean():.1f}% lost overall)")

    ax = axes[1, 0]
    max_len = int(runs.max()) if runs.size else 1
    k = np.arange(1, max_len + 1)
    observed = np.bincount(runs, minlength=max_len + 1)[1:] / max(runs.size, 1)
    ax.bar(k, observed, color="tab:red", alpha=0.6, label="observed loss bursts")
    ax.plot(k, r * (1 - r) ** (k - 1), "ko-", ms=3, label=f"Gilbert model, r = {r:.3f}")
    ax.set_xlabel("Consecutive frames lost")
    ax.set_ylabel("Fraction of loss bursts")
    ax.set_title(f"Fitted model: p = {p:.4f}, r = {r:.3f}")
    ax.set_xlim(0.5, min(max_len, 15) + 0.5)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.axis("off")
    short = {"good": f"AWGN, {points['good']:.1f} dB, coded", "marginal": f"AWGN, {points['marginal']:.1f} dB, coded",
             "fading": f"8 ms fades 2% of the time, {FADING['ebn0_db']:.0f} dB otherwise"}
    text = ["netem profiles for Project 1 (GLOBAL_POSITION_INT):", ""]
    for a, _, c, d in profiles:
        text += [f"{a}: {c}", f"  {short[a]}", f"  {d.replace('tc qdisc add dev veth-v1 root ', '')}", ""]
    text += ["Same 2% loss, different structure: test both.", "Full commands: results/e11_netem_profiles.md"]
    ax.text(0.0, 1.0, "\n".join(text), va="top", family="monospace", fontsize=8.5, wrap=True)
    fig.suptitle("E11: link study, from bit errors to netem settings for the fleet telemetry lab")
    fig.savefig(RESULTS / "e11_link.png", dpi=150)

    print(f"operating points: good {points['good']:.2f} dB, marginal {points['marginal']:.2f} dB")
    print(f"fading run: {100 * lost.mean():.2f}% lost, mean burst {runs.mean():.2f} frames, p={p:.4f} r={r:.4f}")
    print((RESULTS / "e11_netem_profiles.md").read_text())
    print("E11", "PASS" if checks_ok else "FAIL")
    return 0 if checks_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
