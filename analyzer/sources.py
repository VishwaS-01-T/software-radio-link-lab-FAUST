"""Sample sources and a bounded producer queue.

Every source has `sample_rate`, `center_freq` and `read(n)`, which returns up to n complex64
samples (fewer only when a non-looping file ends). With `realtime=True` a source paces itself to
its sample rate, like hardware would.

BlockStream runs a source on a producer thread and hands fixed-size blocks to the consumer
through a bounded queue. When the consumer falls behind, the oldest block is dropped and
counted: a spectrum analyser should show what is happening now, not a growing backlog.
"""

import json
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from radiolink import mod, pulse


class _Pacer:
    """Sleeps so that samples are delivered no faster than the sample rate."""

    def __init__(self, sample_rate: float, enabled: bool):
        self.rate, self.enabled = sample_rate, enabled
        self.start, self.delivered = time.monotonic(), 0

    def wait(self, n: int) -> None:
        self.delivered += n
        if self.enabled:
            ahead = self.delivered / self.rate - (time.monotonic() - self.start)
            if ahead > 0:
                time.sleep(ahead)


@dataclass
class Tone:
    freq_hz: float
    power_dbfs: float
    on_s: float = 0.0
    off_s: float = float("inf")


@dataclass
class QpskSignal:
    symbol_rate: float
    power_dbfs: float
    freq_hz: float = 0.0
    beta: float = 0.35
    span: int = 10


@dataclass
class Scenario:
    noise_dbfs: float = -60.0  # total noise power across the band
    tones: list[Tone] = field(default_factory=list)
    signals: list[QpskSignal] = field(default_factory=list)


class SyntheticSource:
    """Noise, switchable tones and RRC-shaped QPSK, generated continuously in chunks.

    QPSK is shaped with a symbol history carried between chunks, so the waveform is seamless.
    """

    def __init__(self, scenario: Scenario, sample_rate: float = 2e6, center_freq: float = 0.0,
                 seed: int = 0, realtime: bool = False):
        self.scenario, self.sample_rate, self.center_freq = scenario, sample_rate, center_freq
        self.rng = np.random.default_rng(seed)
        self.n = 0  # samples produced so far
        self.pacer = _Pacer(sample_rate, realtime)
        self._qpsk_state = []
        for s in scenario.signals:
            sps = sample_rate / s.symbol_rate
            if abs(sps - round(sps)) > 1e-9:
                raise ValueError("sample_rate must be an integer multiple of the symbol rate")
            self._qpsk_state.append({"sps": int(round(sps)), "history": np.zeros(s.span, complex), "pending": np.zeros(0, complex)})

    def _qpsk(self, s: QpskSignal, state: dict, n: int) -> np.ndarray:
        sps, span = state["sps"], s.span
        while state["pending"].size < n:
            k = max(1, (n - state["pending"].size) // sps + 1)
            syms = mod.qpsk(self.rng.integers(0, 2, 2 * k, dtype=np.uint8))
            full = np.concatenate([state["history"], syms])
            y = pulse.shape(full, sps, s.beta, span)[span * sps : (span + k) * sps]
            state["history"] = full[-span:]
            state["pending"] = np.concatenate([state["pending"], y])
        out, state["pending"] = state["pending"][:n], state["pending"][n:]
        # The RRC has unit energy per symbol, so power per sample is 1/sps; scale to the target.
        gain = np.sqrt(10 ** (s.power_dbfs / 10) * sps)
        if s.freq_hz:
            t = (self.n + np.arange(n)) / self.sample_rate
            out = out * np.exp(2j * np.pi * s.freq_hz * t)
        return gain * out

    def read(self, n: int) -> np.ndarray:
        sc = self.scenario
        t = (self.n + np.arange(n)) / self.sample_rate
        sigma = np.sqrt(10 ** (sc.noise_dbfs / 10) / 2)
        x = sigma * (self.rng.standard_normal(n) + 1j * self.rng.standard_normal(n))
        for tone in sc.tones:
            on = (t >= tone.on_s) & (t < tone.off_s)
            if on.any():
                x += on * np.sqrt(10 ** (tone.power_dbfs / 10)) * np.exp(2j * np.pi * tone.freq_hz * t)
        for s, state in zip(sc.signals, self._qpsk_state):
            x += self._qpsk(s, state, n)
        self.n += n
        self.pacer.wait(n)
        return x.astype(np.complex64)


class FileSource:
    """A recording: a SigMF pair (.sigmf-meta + .sigmf-data, cf32_le or ci16_le) or a raw
    complex64 .cfile (pass sample_rate). With loop=True the recording repeats forever.
    """

    def __init__(self, path: str | Path, sample_rate: float | None = None, center_freq: float = 0.0,
                 loop: bool = False, realtime: bool = False):
        path = Path(path)
        datatype = "cf32_le"
        if path.suffix in (".sigmf-meta", ".sigmf-data"):
            meta = json.loads(path.with_suffix(".sigmf-meta").read_text())
            g = meta["global"]
            datatype = g["core:datatype"]
            if datatype not in ("cf32_le", "ci16_le"):
                raise ValueError(f"unsupported SigMF datatype {datatype}")
            sample_rate = float(g["core:sample_rate"])
            captures = meta.get("captures") or [{}]
            center_freq = float(captures[0].get("core:frequency", 0.0))
            path = path.with_suffix(".sigmf-data")
        if sample_rate is None:
            raise ValueError("raw files need a sample_rate")
        self.sample_rate, self.center_freq, self.loop = sample_rate, center_freq, loop
        if datatype == "ci16_le":
            self.data = np.memmap(path, dtype="<i2", mode="r").reshape(-1, 2)  # rows of (I, Q)
        else:
            self.data = np.memmap(path, dtype=np.complex64, mode="r")
        self.ci16 = datatype == "ci16_le"
        self.pos = 0
        self.pacer = _Pacer(sample_rate, realtime)

    @property
    def n_samples(self) -> int:
        return self.data.shape[0]

    def _slice(self, a: int, b: int) -> np.ndarray:
        if self.ci16:
            iq = np.asarray(self.data[a:b], dtype=np.float32) / 32768.0
            return (iq[:, 0] + 1j * iq[:, 1]).astype(np.complex64)
        return np.asarray(self.data[a:b])

    def read(self, n: int) -> np.ndarray:
        out = []
        need = n
        while need:
            chunk = self._slice(self.pos, min(self.pos + need, self.n_samples))
            out.append(chunk)
            self.pos += chunk.size
            need -= chunk.size
            if self.pos >= self.n_samples:
                if not self.loop:
                    break
                self.pos = 0
        x = np.concatenate(out) if out else np.zeros(0, np.complex64)
        self.pacer.wait(x.size)
        return x


class RtlSdrSource:
    """Live samples from an RTL-SDR dongle (receive only). Needs the optional pyrtlsdr package."""

    def __init__(self, center_freq: float, sample_rate: float = 2.4e6, gain: float | str = "auto"):
        from rtlsdr import RtlSdr  # optional dependency

        self.sdr = RtlSdr()
        self.sdr.sample_rate, self.sdr.center_freq, self.sdr.gain = sample_rate, center_freq, gain
        self.sample_rate, self.center_freq = float(self.sdr.sample_rate), float(self.sdr.center_freq)

    def read(self, n: int) -> np.ndarray:
        return np.asarray(self.sdr.read_samples(n), dtype=np.complex64)

    def close(self) -> None:
        self.sdr.close()


class BlockStream:
    """Producer thread filling a bounded queue of blocks; the oldest block is dropped when full."""

    def __init__(self, source, block_size: int, max_blocks: int = 64):
        self.source, self.block_size = source, block_size
        self.queue: deque[np.ndarray] = deque()
        self.max_blocks = max_blocks
        self.produced = self.dropped = 0
        self.finished = False
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "BlockStream":
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            block = self.source.read(self.block_size)
            if block.size < self.block_size:
                break
            with self._cond:
                if len(self.queue) >= self.max_blocks:
                    self.queue.popleft()
                    self.dropped += 1
                self.queue.append(block)
                self.produced += 1
                self._cond.notify()
        with self._cond:
            self.finished = True
            self._cond.notify_all()

    def get(self, timeout: float = 1.0) -> np.ndarray | None:
        """Next block, or None if the source has ended (or nothing arrived within timeout)."""
        with self._cond:
            if not self.queue and not self.finished:
                self._cond.wait(timeout)
            return self.queue.popleft() if self.queue else None

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
