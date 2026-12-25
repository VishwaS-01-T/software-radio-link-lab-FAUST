// 256-entry lookup table approximating viridis: perceptually even and readable in greyscale.
const ANCHORS: [number, number, number][] = [
  [68, 1, 84],
  [59, 82, 139],
  [33, 145, 140],
  [94, 201, 98],
  [253, 231, 37],
];

export const LUT: Uint8ClampedArray = (() => {
  const lut = new Uint8ClampedArray(256 * 4);
  for (let i = 0; i < 256; i++) {
    const x = (i / 255) * (ANCHORS.length - 1);
    const k = Math.min(Math.floor(x), ANCHORS.length - 2);
    const t = x - k;
    for (let c = 0; c < 3; c++) lut[i * 4 + c] = ANCHORS[k][c] * (1 - t) + ANCHORS[k + 1][c] * t;
    lut[i * 4 + 3] = 255;
  }
  return lut;
})();
