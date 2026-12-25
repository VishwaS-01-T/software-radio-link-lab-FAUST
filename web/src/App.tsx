import { useEffect, useRef, useState } from "react";
import SpectrumView, { type SpectrumViewHandle } from "./SpectrumView";
import { formatHz, parseRow, type FrameMeta, type SourceInfo } from "./protocol";

interface Config {
  source: string;
  fft_size: number;
  alpha: number;
}

const FFT_SIZES = [1024, 2048, 4096, 8192];
const AVERAGING = [
  { alpha: 1.0, label: "None" },
  { alpha: 0.5, label: "Light" },
  { alpha: 0.2, label: "Medium" },
  { alpha: 0.05, label: "Heavy" },
];

export default function App() {
  const [sources, setSources] = useState<SourceInfo[]>([{ id: "synthetic", label: "Synthetic scene" }]);
  const [config, setConfig] = useState<Config>({ source: "synthetic", fft_size: 4096, alpha: 1.0 });
  const [meta, setMeta] = useState<FrameMeta | null>(null);
  const [status, setStatus] = useState("connecting");
  const [error, setError] = useState<string | null>(null);
  const view = useRef<SpectrumViewHandle>(null);
  const ws = useRef<WebSocket | null>(null);
  const configRef = useRef(config);
  configRef.current = config;

  useEffect(() => {
    fetch("/api/sources")
      .then((r) => r.json())
      .then(setSources)
      .catch(() => setError("could not list sources"));
  }, []);

  useEffect(() => {
    const socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
    socket.binaryType = "arraybuffer";
    socket.onopen = () => {
      setStatus("live");
      socket.send(JSON.stringify(configRef.current));
    };
    socket.onmessage = (ev) => {
      if (typeof ev.data === "string") {
        const msg = JSON.parse(ev.data);
        if (msg.type === "frame") setMeta(msg);
        else if (msg.type === "error") setError(msg.message);
      } else {
        view.current?.push(parseRow(ev.data));
      }
    };
    socket.onclose = () => setStatus("disconnected");
    socket.onerror = () => setStatus("error");
    ws.current = socket;
    return () => socket.close();
  }, []);

  const update = (patch: Partial<Config>) => {
    setConfig((c) => ({ ...c, ...patch }));
    setError(null);
    setMeta(null);
    view.current?.reset();
    ws.current?.send(JSON.stringify(patch));
  };

  const behind = meta !== null && meta.realtime_factor > 1;
  return (
    <div className="app">
      <header>
        <h1>Spectrum analyser</h1>
        <span className={`status ${status}`}>{status}</span>
        <div className="controls">
          <label>
            Source
            <select value={config.source} onChange={(e) => update({ source: e.target.value })}>
              {sources.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.label}
                </option>
              ))}
            </select>
          </label>
          <label>
            FFT size
            <select value={config.fft_size} onChange={(e) => update({ fft_size: Number(e.target.value) })}>
              {FFT_SIZES.map((n) => (
                <option key={n} value={n}>
                  {n}
                </option>
              ))}
            </select>
          </label>
          <label>
            Averaging
            <select value={config.alpha} onChange={(e) => update({ alpha: Number(e.target.value) })}>
              {AVERAGING.map((a) => (
                <option key={a.alpha} value={a.alpha}>
                  {a.label}
                </option>
              ))}
            </select>
          </label>
        </div>
      </header>
      {error && <div className="error">{error}</div>}
      <main>
        <SpectrumView ref={view} meta={meta} />
        <aside>
          <section>
            <h2>Alerts</h2>
            {meta && meta.alerts.length === 0 && <p className="quiet">No interference detected</p>}
            <ul className="alerts">
              {meta?.alerts.map((a, i) => (
                <li key={i}>
                  <strong>{a.kind === "narrowband" ? "New signal" : "Noise floor rise"}</strong>
                  <span>
                    {a.kind === "narrowband" ? `${formatHz(a.lo_hz)} to ${formatHz(a.hi_hz)}` : "whole band"}
                  </span>
                  <span>
                    +{a.excess_db.toFixed(1)} dB, since {a.since_s.toFixed(1)} s
                  </span>
                </li>
              ))}
            </ul>
          </section>
          <section>
            <h2>Measurements</h2>
            {meta ? (
              <dl>
                <dt>Signal time</dt>
                <dd>{meta.t_s.toFixed(1)} s</dd>
                <dt>Sample rate</dt>
                <dd>{formatHz(meta.sample_rate).replace("Hz", "S/s")}</dd>
                <dt>Resolution bandwidth</dt>
                <dd>{formatHz(meta.rbw_hz)}</dd>
                <dt>Frames</dt>
                <dd>{meta.frame_rate.toFixed(1)} per second</dd>
                <dt>Noise floor</dt>
                <dd>{meta.floor_db.toFixed(1)} dBFS per bin</dd>
                <dt>Real-time factor</dt>
                <dd className={behind ? "bad" : ""}>{meta.realtime_factor.toFixed(3)}</dd>
                <dt>Dropped blocks</dt>
                <dd className={meta.dropped_blocks ? "bad" : ""}>{meta.dropped_blocks}</dd>
              </dl>
            ) : (
              <p className="quiet">Waiting for the first frame</p>
            )}
          </section>
          <section>
            <h2>Strongest peaks</h2>
            <ol className="peaks">
              {meta?.peaks.slice(0, 5).map((p, i) => (
                <li key={i}>
                  {formatHz(p.freq_hz)} at {p.power_db.toFixed(1)} dBFS
                </li>
              ))}
            </ol>
          </section>
        </aside>
      </main>
    </div>
  );
}
