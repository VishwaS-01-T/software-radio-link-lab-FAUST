// 4th-order Butterworth low-pass at 0.1 x the sample rate.
//
// Frequencies are written as fractions of ma.SR. Faust is an audio language and clamps ma.SR to
// 192 kHz (platform.lib), so at radio sample rates an absolute cutoff in Hz would silently be
// designed for the wrong rate. Normalised, the same filter works at 96 kHz or at 2 MS/s.
import("stdfaust.lib");

process = fi.lowpass(4, 0.1 * ma.SR);
