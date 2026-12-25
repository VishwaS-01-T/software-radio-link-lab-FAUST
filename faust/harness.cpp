// Faust architecture file for the cross-check. The Faust compiler pastes the generated `mydsp`
// class in at <<includeclass>>. The resulting program filters a file of samples:
//
//     ./program <sample_rate> <in.f64> <out.f64>
//
// The input holds getNumInputs() interleaved channels of float64; the output holds
// getNumOutputs() channels. Samples are processed in blocks of 512, as an audio host would, and
// the time spent inside compute() is printed in nanoseconds per frame.
//
// Build with -DFAUSTFLOAT=double together with `faust -double` to keep the whole path in double.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "faust/dsp/dsp.h"
#include "faust/gui/UI.h"
#include "faust/gui/meta.h"

<<includeIntrinsic>>

<<includeclass>>

int main(int argc, char* argv[]) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s <sample_rate> <in.f64> <out.f64>\n", argv[0]);
        return 2;
    }
    const int sample_rate = std::atoi(argv[1]);

    std::FILE* fin = std::fopen(argv[2], "rb");
    if (!fin) {
        std::perror(argv[2]);
        return 1;
    }
    std::vector<double> raw;
    double v;
    while (std::fread(&v, sizeof v, 1, fin) == 1) raw.push_back(v);
    std::fclose(fin);

    mydsp dsp;
    dsp.init(sample_rate);
    const int nin = dsp.getNumInputs();
    const int nout = dsp.getNumOutputs();
    const size_t frames = raw.size() / std::max(nin, 1);

    const int block = 512;
    std::vector<std::vector<FAUSTFLOAT>> in(nin, std::vector<FAUSTFLOAT>(block));
    std::vector<std::vector<FAUSTFLOAT>> out(nout, std::vector<FAUSTFLOAT>(block));
    std::vector<FAUSTFLOAT*> in_ptr(nin), out_ptr(nout);
    for (int c = 0; c < nin; c++) in_ptr[c] = in[c].data();
    for (int c = 0; c < nout; c++) out_ptr[c] = out[c].data();

    std::vector<double> result(frames * nout);
    double busy_ns = 0.0;
    for (size_t pos = 0; pos < frames; pos += block) {
        const int n = static_cast<int>(std::min<size_t>(block, frames - pos));
        for (int c = 0; c < nin; c++)
            for (int i = 0; i < n; i++) in[c][i] = static_cast<FAUSTFLOAT>(raw[(pos + i) * nin + c]);
        const auto t0 = std::chrono::steady_clock::now();
        dsp.compute(n, in_ptr.data(), out_ptr.data());
        busy_ns += std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
        for (int c = 0; c < nout; c++)
            for (int i = 0; i < n; i++) result[(pos + i) * nout + c] = out[c][i];
    }

    std::FILE* fout = std::fopen(argv[3], "wb");
    if (!fout) {
        std::perror(argv[3]);
        return 1;
    }
    std::fwrite(result.data(), sizeof(double), result.size(), fout);
    std::fclose(fout);
    std::printf("%.4f\n", busy_ns / static_cast<double>(frames));
    return 0;
}
