"""WebSocket server: streams spectrum frames to the browser.

    uvicorn analyzer.server:app --port 8000

The client opens /ws and sends a JSON config; it may send a new config at any time, which
restarts the pipeline. For each frame the server sends one binary message and one JSON message.

Binary message, little-endian: a 48-byte header, then one uint8 per bin (dB mapped linearly from
db_min..db_max onto 0..255, so 80 dB of range resolves to about 0.3 dB):

    magic "SPEC" | version u8 | pad u8 | pad u16 | seq u32 | t_s f64 | center_hz f64
    | sample_rate f64 | n_bins u32 | db_min f32 | db_max f32

JSON message: floor, peaks, alerts and health (real-time factor, dropped blocks).
"""

import asyncio
import struct
import threading
from pathlib import Path

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from analyzer import dsp, engine, sources

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
WEB_DIST = ROOT / "web" / "dist"
HEADER = struct.Struct("<4sBBHIdddIff")  # 48 bytes
DEMO_RATE = 2e6

DEMO_SCENARIO = sources.Scenario(
    noise_dbfs=-60.0,
    signals=[sources.QpskSignal(250e3, -20.0), sources.QpskSignal(125e3, -32.0, freq_hz=600e3)],
    tones=[
        sources.Tone(-700e3, -48.0),  # a weak steady carrier: part of the scene, never flagged
        sources.Tone(50e3, -30.0, on_s=10.0, off_s=40.0),  # an interferer that appears at 10 s
    ],
)

DEFAULTS = {"source": "synthetic", "fft_size": 4096, "frame_rate": 15.0, "alpha": 1.0,
            "db_min": None, "db_max": None, "realtime": True}


def list_sources() -> list[dict]:
    out = [{"id": "synthetic", "label": "Synthetic scene (interferer at +50 kHz from 10 s)"}]
    for meta in sorted(DATA_DIR.glob("*.sigmf-meta")):
        out.append({"id": f"file:{meta.name}", "label": f"Recording: {meta.stem}"})
    try:
        import rtlsdr  # noqa: F401

        out.append({"id": "rtlsdr:100e6", "label": "RTL-SDR at 100 MHz (receive only)"})
    except ImportError:
        pass
    return out


def make_source(source_id: str, realtime: bool):
    if source_id == "synthetic":
        return sources.SyntheticSource(DEMO_SCENARIO, DEMO_RATE, realtime=realtime)
    if source_id.startswith("file:"):
        path = (DATA_DIR / source_id[5:]).resolve()
        if path.parent != DATA_DIR.resolve() or path.suffix != ".sigmf-meta" or not path.exists():
            raise ValueError("unknown recording")
        return sources.FileSource(path, loop=True, realtime=realtime)
    if source_id.startswith("rtlsdr:"):
        return sources.RtlSdrSource(float(source_id.split(":", 1)[1]))
    raise ValueError(f"unknown source {source_id}")


def encode(frame: engine.Frame, eng: engine.Engine, db_min: float, db_max: float, dropped: int) -> tuple[bytes, dict]:
    db = dsp.to_db(frame.power)
    q = np.clip((db - db_min) / (db_max - db_min) * 255.0, 0, 255).astype(np.uint8)
    header = HEADER.pack(b"SPEC", 1, 0, 0, frame.index, frame.t_s, eng.center_freq, eng.sample_rate,
                         q.size, db_min, db_max)
    meta = {
        "type": "frame",
        "seq": frame.index,
        "t_s": frame.t_s,
        "floor_db": float(dsp.to_db(np.array([frame.floor]))[0]),
        "peaks": [{"freq_hz": p.freq_hz, "power_db": p.power_db} for p in frame.peaks[:8]],
        "alerts": [{"kind": a.kind, "lo_hz": a.lo_hz, "hi_hz": a.hi_hz, "excess_db": a.excess_db,
                    "since_s": a.since_frame * eng.frame_duration} for a in frame.alerts],
        "realtime_factor": frame.realtime_factor,
        "dropped_blocks": dropped,
        "sample_rate": eng.sample_rate,
        "center_freq": eng.center_freq,
        "fft_size": eng.fft_size,
        "rbw_hz": dsp.enbw_bins(eng.w) * eng.sample_rate / eng.fft_size,
        "frame_rate": 1.0 / eng.frame_duration,
        "db_min": db_min,
        "db_max": db_max,
    }
    return header + q.tobytes(), meta


class Session:
    """One running pipeline: source -> BlockStream -> Engine on a worker thread, frames to an asyncio queue."""

    def __init__(self, config: dict, loop: asyncio.AbstractEventLoop):
        self.config = config
        self.loop = loop
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=30)
        self._stop = threading.Event()
        source = make_source(config["source"], bool(config["realtime"]))
        self.stream = sources.BlockStream(source, int(config["fft_size"]))
        self.engine = engine.Engine(source.sample_rate, source.center_freq, int(config["fft_size"]),
                                    frame_rate=float(config["frame_rate"]), alpha=float(config["alpha"]))
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "Session":
        self.stream.start()
        self.thread.start()
        return self

    def _offer(self, item) -> None:  # runs on the event loop
        if self.queue.full():
            self.queue.get_nowait()  # keep the newest frames
        self.queue.put_nowait(item)

    def _run(self) -> None:
        db_min, db_max = self.config["db_min"], self.config["db_max"]
        while not self._stop.is_set():
            block = self.stream.get(timeout=0.5)
            if block is None:
                if self.stream.finished:
                    break
                continue
            frame = self.engine.process(block)
            if frame is None:
                continue
            if db_min is None or db_max is None:  # fix the colour scale from the first frame
                floor_db = float(dsp.to_db(np.array([frame.floor]))[0])
                db_min, db_max = floor_db - 10.0, floor_db + 70.0
            self.loop.call_soon_threadsafe(self._offer, encode(frame, self.engine, db_min, db_max, self.stream.dropped))

    def stop(self) -> None:
        self._stop.set()
        self.stream.stop()
        self.thread.join(timeout=2.0)


app = FastAPI(title="Radio link lab spectrum analyser")


@app.get("/api/sources")
def api_sources() -> JSONResponse:
    return JSONResponse(list_sources())


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    loop = asyncio.get_running_loop()
    session = None
    try:
        config = {**DEFAULTS, **(await websocket.receive_json())}
        receive = asyncio.create_task(websocket.receive_json())
        while True:
            try:
                session = Session(config, loop).start()
            except ValueError as err:
                await websocket.send_json({"type": "error", "message": str(err)})
                config = {**config, **(await receive)}
                receive = asyncio.create_task(websocket.receive_json())
                continue
            while True:
                get = asyncio.create_task(session.queue.get())
                done, _ = await asyncio.wait({receive, get}, return_when=asyncio.FIRST_COMPLETED)
                if get in done:
                    binary, meta = get.result()
                    await websocket.send_bytes(binary)
                    await websocket.send_json(meta)
                else:
                    get.cancel()
                if receive in done:
                    config = {**config, **receive.result()}
                    receive = asyncio.create_task(websocket.receive_json())
                    session.stop()
                    break
    except WebSocketDisconnect:
        pass
    finally:
        if session is not None:
            session.stop()


if WEB_DIST.exists():
    app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
