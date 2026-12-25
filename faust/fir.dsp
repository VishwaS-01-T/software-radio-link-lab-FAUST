// 63-tap low-pass FIR. The coefficients come from SciPy's firwin, written by
// experiments/e10_faust.py into build/faust/fir_coeffs.lib as `coeffs = (b0, b1, ...);`,
// so both implementations use exactly the same taps.
import("stdfaust.lib");
import("fir_coeffs.lib");

process = fi.fir(coeffs);
