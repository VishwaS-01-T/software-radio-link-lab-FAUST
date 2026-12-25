"""Measurements on a spectrum, and the interference detector.

All functions take linear power per bin (from dsp.power_spectrum) unless they say dB.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter

from analyzer.dsp import to_db


def noise_floor(p: np.ndarray) -> float:
    """Median bin power: robust to a few strong signals occupying part of the band."""
    return float(np.median(p))


@dataclass
class Peak:
    bin: int
    freq_hz: float
    power_db: float


def find_peaks(p: np.ndarray, freqs: np.ndarray, floor: float, threshold_db: float = 10.0,
               min_spacing_bins: int = 4, prominence_db: float = 6.0, window_bins: int = 32) -> list[Peak]:
    """Narrowband peaks, strongest first, at least min_spacing_bins apart.

    A peak must be a local maximum, more than threshold_db above the noise floor, and more than
    prominence_db above the median of the bins around it (window_bins each side). The prominence
    test keeps the ripple on top of a wideband signal from being reported as a peak.
    The frequency is refined with a parabola through the peak and its neighbours (in dB).
    """
    db = to_db(p)
    limit = to_db(np.array([floor]))[0] + threshold_db
    local = median_filter(db, size=2 * window_bins + 1, mode="nearest")
    interior = np.arange(1, p.size - 1)
    is_max = (
        (db[interior] >= db[interior - 1]) & (db[interior] > db[interior + 1])
        & (db[interior] > limit) & (db[interior] - local[interior] > prominence_db)
    )
    candidates = interior[is_max]
    candidates = candidates[np.argsort(db[candidates])[::-1]]
    chosen: list[int] = []
    for c in candidates:
        if all(abs(c - k) >= min_spacing_bins for k in chosen):
            chosen.append(int(c))
    df = freqs[1] - freqs[0]
    peaks = []
    for k in chosen:
        a, b, c = db[k - 1], db[k], db[k + 1]
        denom = a - 2 * b + c
        delta = 0.5 * (a - c) / denom if denom else 0.0
        peaks.append(Peak(k, float(freqs[k] + delta * df), float(b - 0.25 * (a - c) * delta)))
    return peaks


def occupied_bandwidth(p: np.ndarray, freqs: np.ndarray, floor: float | None = None,
                       fraction: float = 0.99) -> tuple[float, float, float]:
    """Bandwidth containing `fraction` of the power: (width, low edge, high edge) in Hz.

    With a floor given, it is subtracted first, so noise across the whole span does not widen the result.
    """
    q = p - floor if floor is not None else p.copy()
    q = np.maximum(q, 0.0)
    c = np.cumsum(q) / np.sum(q)
    tail = (1 - fraction) / 2
    lo = freqs[np.searchsorted(c, tail)]
    hi = freqs[min(np.searchsorted(c, 1 - tail), freqs.size - 1)]
    return float(hi - lo), float(lo), float(hi)


def band_snr_db(p: np.ndarray, freqs: np.ndarray, lo_hz: float, hi_hz: float, floor: float) -> float:
    """SNR of a signal occupying [lo_hz, hi_hz]: (power above the floor) / (floor power in that band)."""
    band = (freqs >= lo_hz) & (freqs <= hi_hz)
    signal = np.sum(np.maximum(p[band] - floor, 0.0))
    return float(10 * np.log10(max(signal, 1e-30) / (floor * np.count_nonzero(band))))


@dataclass
class Alert:
    kind: str  # "narrowband" or "floor_rise"
    lo_hz: float
    hi_hz: float
    excess_db: float
    since_frame: int


class InterferenceDetector:
    """Flags bins that rise above their own history, and a rise of the overall noise floor.

    The baseline for each bin is its median over the last `history` snapshots, one snapshot taken
    every `snapshot_every` frames (once a second in the engine). Keeping snapshots rather than
    every frame makes the median about 15 times cheaper: over 30 x 4096 bins it takes a few
    milliseconds instead of stalling the pipeline long enough to drop blocks. A bin alarms when it
    stays more than `excess_db` above baseline for `persist` consecutive frames; adjacent alarming
    bins are grouped into one alert. Bins in alarm are not learned into the baseline, so a
    persistent interferer stays flagged instead of quietly becoming "normal".
    """

    def __init__(self, n_bins: int, history: int = 30, snapshot_every: int = 15, min_history: int = 3,
                 excess_db: float = 10.0, persist: int = 3, floor_rise_db: float = 3.0):
        self.history: deque[np.ndarray] = deque(maxlen=history)
        self.floors: deque[float] = deque(maxlen=history)
        self.min_history, self.excess_db, self.persist, self.floor_rise_db = min_history, excess_db, persist, floor_rise_db
        self.snapshot_every = snapshot_every
        self.baseline: np.ndarray | None = None
        self.floor_base = 0.0
        self.count = np.zeros(n_bins, dtype=np.int64)
        self.floor_count = 0
        self.frame = 0
        self.since = np.full(n_bins, -1, dtype=np.int64)
        self.floor_since = -1

    def update(self, p: np.ndarray, freqs: np.ndarray) -> list[Alert]:
        db = to_db(p)
        floor_db = float(to_db(np.array([noise_floor(p)]))[0])
        alerts: list[Alert] = []
        alarm = np.zeros(db.size, dtype=bool)
        floor_alarm = False
        if self.baseline is not None:
            excess = db - self.baseline
            hot = excess > self.excess_db
            self.count = np.where(hot, self.count + 1, 0)
            alarm = self.count >= self.persist
            self.since = np.where(alarm & (self.since < 0), self.frame, np.where(alarm, self.since, -1))
            alerts += self._group(alarm, excess, freqs)

            self.floor_count = self.floor_count + 1 if floor_db - self.floor_base > self.floor_rise_db else 0
            floor_alarm = self.floor_count >= self.persist
            if floor_alarm:
                if self.floor_since < 0:
                    self.floor_since = self.frame
                alerts.append(Alert("floor_rise", float(freqs[0]), float(freqs[-1]), floor_db - self.floor_base, self.floor_since))
            else:
                self.floor_since = -1

        if self.frame % self.snapshot_every == 0:
            self.history.append(np.where(alarm, self.baseline, db) if self.baseline is not None else db)
            self.floors.append(self.floor_base if floor_alarm else floor_db)
            if len(self.history) >= self.min_history:
                self.baseline = np.median(np.stack(self.history), axis=0)
                self.floor_base = float(np.median(self.floors))
        self.frame += 1
        return alerts

    def _group(self, alarm: np.ndarray, excess: np.ndarray, freqs: np.ndarray) -> list[Alert]:
        out = []
        idx = np.flatnonzero(alarm)
        if idx.size == 0:
            return out
        splits = np.flatnonzero(np.diff(idx) > 1) + 1
        for run in np.split(idx, splits):
            out.append(Alert("narrowband", float(freqs[run[0]]), float(freqs[run[-1]]),
                             float(excess[run].max()), int(self.since[run].min())))
        return out
