// Mirrors analyzer/server.py: a 48-byte little-endian header, then one uint8 per bin.

export interface Row {
  seq: number;
  tS: number;
  centerHz: number;
  sampleRate: number;
  dbMin: number;
  dbMax: number;
  bins: Uint8Array;
}

export interface Alert {
  kind: "narrowband" | "floor_rise";
  lo_hz: number;
  hi_hz: number;
  excess_db: number;
  since_s: number;
}

export interface FrameMeta {
  type: "frame";
  seq: number;
  t_s: number;
  floor_db: number;
  peaks: { freq_hz: number; power_db: number }[];
  alerts: Alert[];
  realtime_factor: number;
  dropped_blocks: number;
  sample_rate: number;
  center_freq: number;
  fft_size: number;
  rbw_hz: number;
  frame_rate: number;
  db_min: number;
  db_max: number;
}

export interface SourceInfo {
  id: string;
  label: string;
}

const HEADER_BYTES = 48;

export function parseRow(buf: ArrayBuffer): Row {
  const v = new DataView(buf);
  const magic = String.fromCharCode(v.getUint8(0), v.getUint8(1), v.getUint8(2), v.getUint8(3));
  if (magic !== "SPEC" || v.getUint8(4) !== 1) throw new Error("unexpected frame format");
  const nBins = v.getUint32(36, true);
  return {
    seq: v.getUint32(8, true),
    tS: v.getFloat64(12, true),
    centerHz: v.getFloat64(20, true),
    sampleRate: v.getFloat64(28, true),
    dbMin: v.getFloat32(40, true),
    dbMax: v.getFloat32(44, true),
    bins: new Uint8Array(buf, HEADER_BYTES, nBins),
  };
}

export function formatHz(hz: number): string {
  const a = Math.abs(hz);
  if (a >= 1e6) return `${(hz / 1e6).toFixed(3)} MHz`;
  if (a >= 1e3) return `${(hz / 1e3).toFixed(1)} kHz`;
  return `${hz.toFixed(0)} Hz`;
}
