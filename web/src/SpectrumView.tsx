import { forwardRef, useEffect, useImperativeHandle, useRef } from "react";
import { LUT } from "./colormap";
import { formatHz, type FrameMeta, type Row } from "./protocol";

export interface SpectrumViewHandle {
  push(row: Row): void;
  reset(): void;
}

const WATERFALL_ROWS = 300;

// Max-pool bins into `cols` display columns so narrow peaks never disappear when zoomed out.
function pool(bins: Uint8Array, cols: number): Uint8Array {
  const out = new Uint8Array(cols);
  const n = bins.length;
  for (let c = 0; c < cols; c++) {
    const a = Math.floor((c * n) / cols);
    const b = Math.max(a + 1, Math.floor(((c + 1) * n) / cols));
    let m = 0;
    for (let i = a; i < b; i++) if (bins[i] > m) m = bins[i];
    out[c] = m;
  }
  return out;
}

function niceStep(span: number, target: number): number {
  const raw = span / target;
  const p = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 2.5, 5, 10].map((m) => m * p).find((s) => s >= raw) ?? 10 * p;
}

function fitCanvas(canvas: HTMLCanvasElement): CanvasRenderingContext2D {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.round(canvas.clientWidth * dpr);
  const h = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

const SpectrumView = forwardRef<SpectrumViewHandle, { meta: FrameMeta | null }>(({ meta }, ref) => {
  const specRef = useRef<HTMLCanvasElement>(null);
  const fallRef = useRef<HTMLCanvasElement>(null);
  const offscreen = useRef<HTMLCanvasElement>(document.createElement("canvas"));
  const latest = useRef<Row | null>(null);
  const metaRef = useRef<FrameMeta | null>(null);
  const dirty = useRef(false);
  metaRef.current = meta;

  useImperativeHandle(ref, () => ({
    push(row: Row) {
      latest.current = row;
      const off = offscreen.current;
      const cols = Math.max(64, Math.min(row.bins.length, Math.round((fallRef.current?.clientWidth ?? 1024) * (window.devicePixelRatio || 1))));
      if (off.width !== cols || off.height !== WATERFALL_ROWS) {
        off.width = cols;
        off.height = WATERFALL_ROWS;
      }
      const ctx = off.getContext("2d")!;
      ctx.drawImage(off, 0, 1); // scroll down one row
      const pooled = pool(row.bins, cols);
      const img = ctx.createImageData(cols, 1);
      for (let c = 0; c < cols; c++) img.data.set(LUT.subarray(pooled[c] * 4, pooled[c] * 4 + 4), c * 4);
      ctx.putImageData(img, 0, 0);
      dirty.current = true;
    },
    reset() {
      const off = offscreen.current;
      off.getContext("2d")!.clearRect(0, 0, off.width, off.height);
      latest.current = null;
      dirty.current = true;
    },
  }));

  useEffect(() => {
    let raf = 0;
    const draw = () => {
      raf = requestAnimationFrame(draw);
      if (!dirty.current || !specRef.current || !fallRef.current) return;
      dirty.current = false;
      drawSpectrum(specRef.current, latest.current, metaRef.current);
      const fctx = fitCanvas(fallRef.current);
      fctx.imageSmoothingEnabled = false;
      fctx.fillStyle = "#0b0f17";
      fctx.fillRect(0, 0, fallRef.current.clientWidth, fallRef.current.clientHeight);
      if (offscreen.current.width) fctx.drawImage(offscreen.current, 0, 0, fallRef.current.clientWidth, fallRef.current.clientHeight);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, []);

  return (
    <div className="views">
      <canvas ref={specRef} className="spectrum" aria-label="Spectrum: power against frequency" />
      <canvas ref={fallRef} className="waterfall" aria-label="Waterfall: newest row at the top" />
    </div>
  );
});

function drawSpectrum(canvas: HTMLCanvasElement, row: Row | null, meta: FrameMeta | null) {
  const ctx = fitCanvas(canvas);
  const W = canvas.clientWidth;
  const H = canvas.clientHeight;
  const pad = { l: 48, r: 8, t: 8, b: 22 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;
  ctx.fillStyle = "#0b0f17";
  ctx.fillRect(0, 0, W, H);
  if (!row) return;

  const { dbMin, dbMax, sampleRate, centerHz } = row;
  const y = (db: number) => pad.t + ph * (1 - (db - dbMin) / (dbMax - dbMin));
  const fLo = centerHz - sampleRate / 2;
  const x = (hz: number) => pad.l + ((hz - fLo) / sampleRate) * pw;

  // Grid and axis labels.
  ctx.font = "11px system-ui, sans-serif";
  ctx.strokeStyle = "#1e2636";
  ctx.fillStyle = "#8a94a8";
  ctx.lineWidth = 1;
  for (let db = Math.ceil(dbMin / 10) * 10; db <= dbMax; db += 10) {
    ctx.beginPath();
    ctx.moveTo(pad.l, y(db));
    ctx.lineTo(W - pad.r, y(db));
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.fillText(`${db}`, pad.l - 6, y(db) + 4);
  }
  ctx.textAlign = "left";
  ctx.fillText("dBFS", 4, H - 6);
  const step = niceStep(sampleRate, 8);
  for (let f = Math.ceil(fLo / step) * step; f <= fLo + sampleRate; f += step) {
    ctx.beginPath();
    ctx.moveTo(x(f), pad.t);
    ctx.lineTo(x(f), pad.t + ph);
    ctx.stroke();
    // Ticks at the very edges keep their grid line but lose the label, which would collide.
    if (x(f) < pad.l + 30 || x(f) > W - pad.r - 30) continue;
    ctx.textAlign = "center";
    ctx.fillText(formatHz(f), x(f), H - 6);
  }

  // Alerts behind the trace.
  for (const a of meta?.alerts ?? []) {
    if (a.kind !== "narrowband") continue;
    const x0 = x(a.lo_hz) - 3;
    const x1 = x(a.hi_hz) + 3;
    ctx.fillStyle = "rgba(255, 82, 82, 0.25)";
    ctx.fillRect(x0, pad.t, x1 - x0, ph);
    ctx.fillStyle = "#ff8a8a";
    ctx.textAlign = "left";
    ctx.fillText(`+${a.excess_db.toFixed(0)} dB`, x1 + 3, pad.t + 12);
  }

  // Trace, max-pooled to the plot width.
  const cols = Math.max(1, Math.round(pw));
  const pooled = pool(row.bins, cols);
  ctx.strokeStyle = "#7fd4ff";
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  for (let c = 0; c < cols; c++) {
    const db = dbMin + (pooled[c] / 255) * (dbMax - dbMin);
    const px = pad.l + (c / cols) * pw;
    if (c === 0) ctx.moveTo(px, y(db));
    else ctx.lineTo(px, y(db));
  }
  ctx.stroke();

  if (meta) {
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "#e0b050";
    ctx.beginPath();
    ctx.moveTo(pad.l, y(meta.floor_db));
    ctx.lineTo(W - pad.r, y(meta.floor_db));
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#e0b050";
    ctx.textAlign = "left";
    ctx.fillText(`floor ${meta.floor_db.toFixed(1)} dBFS/bin`, pad.l + 4, y(meta.floor_db) - 4);

    ctx.fillStyle = "#ffffff";
    ctx.textAlign = "center";
    for (const p of meta.peaks.slice(0, 5)) {
      ctx.beginPath();
      ctx.arc(x(p.freq_hz), y(p.power_db), 3, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
}

export default SpectrumView;
