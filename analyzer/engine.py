"""The processing loop: blocks in, spectrum frames plus measurements out.

Blocks arrive far faster than anyone can look at them (about 490 per second at 2 MS/s with a
4096-point FFT), so they are averaged (Welch, no overlap) into frames at `frame_rate` per second.
Measurements and the interference detector run once per frame.
"""

import time
from dataclasses import dataclass

import numpy as np

from analyzer import detectors, dsp


@dataclass
class Frame:
    index: int
    t_s: float  # signal time at the end of the frame
    power: np.ndarray  # averaged linear power per bin
    floor: float
    peaks: list[detectors.Peak]
    alerts: list[detectors.Alert]
    process_s: float  # processing time spent on this frame's blocks
    duration_s: float  # signal time the frame covers

    @property
    def realtime_factor(self) -> float:
        """Processing time over signal time; above 1 means the analyser is falling behind."""
        return self.process_s / self.duration_s


class Engine:
    def __init__(self, sample_rate: float, center_freq: float = 0.0, fft_size: int = 4096,
                 frame_rate: float = 15.0, alpha: float = 1.0, window_kind: str = "hann",
                 history_s: float = 30.0, **detector_args):
        self.sample_rate, self.center_freq, self.fft_size = sample_rate, center_freq, fft_size
        self.w = dsp.window(fft_size, window_kind)
        self.freqs = dsp.bin_freqs(fft_size, sample_rate, center_freq)
        self.blocks_per_frame = max(1, round(sample_rate / fft_size / frame_rate))
        self.averager = dsp.ExpAverager(alpha)
        frames_per_s = sample_rate / fft_size / self.blocks_per_frame
        detector_args.setdefault("snapshot_every", max(1, round(frames_per_s)))  # one snapshot a second
        detector_args.setdefault("history", max(3, round(history_s)))
        self.detector = detectors.InterferenceDetector(fft_size, **detector_args)
        self.frame_index = self.blocks_seen = 0
        self._acc = np.zeros(fft_size)
        self._acc_n = 0
        self._acc_time = 0.0

    @property
    def frame_duration(self) -> float:
        return self.blocks_per_frame * self.fft_size / self.sample_rate

    def process(self, block: np.ndarray) -> Frame | None:
        """Add one block of fft_size samples; returns a Frame when one is complete."""
        t0 = time.perf_counter()
        self._acc += dsp.power_spectrum(block, self.w)
        self._acc_n += 1
        self.blocks_seen += 1
        if self._acc_n < self.blocks_per_frame:
            self._acc_time += time.perf_counter() - t0
            return None
        p = self.averager.update(self._acc / self._acc_n)
        floor = detectors.noise_floor(p)
        peaks = detectors.find_peaks(p, self.freqs, floor)
        alerts = self.detector.update(p, self.freqs)
        process_s = self._acc_time + time.perf_counter() - t0
        frame = Frame(self.frame_index, self.blocks_seen * self.fft_size / self.sample_rate, p, floor,
                      peaks, alerts, process_s, self.frame_duration)
        self.frame_index += 1
        self._acc[:] = 0.0
        self._acc_n, self._acc_time = 0, 0.0
        return frame
