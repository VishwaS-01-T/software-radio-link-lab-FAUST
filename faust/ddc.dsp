// Digital downconverter on two channels, I and Q.
//
// An NCO at f0 = 0.125 x the sample rate shifts the band down: (I + jQ) * exp(-j 2 pi phase),
// then each output is low-pass filtered at 0.05 x the sample rate. Faust runs at a single rate,
// so decimation (keeping every Mth sample) is left to the host.
// Frequencies are normalised to ma.SR because Faust clamps ma.SR to 192 kHz (see lowpass.dsp).
import("stdfaust.lib");

f0 = 0.125 * ma.SR;
fc = 0.05 * ma.SR;

// Phase accumulator in cycles: phase[n] = frac(phase[n-1] + f0 / SR), so phase[0] = f0 / SR.
phase = (+(f0 / ma.SR) : ma.frac) ~ _;
c = cos(2 * ma.PI * phase);
s = sin(2 * ma.PI * phase);

mix(i, q) = i * c + q * s, q * c - i * s;

process = mix : fi.lowpass(4, fc), fi.lowpass(4, fc);
