# Radio link lab

A software model of a digital radio link: modem, channel, synchronising receiver, error correction,
frequency hopping and a real-time spectrum analyser. Every block is checked against theory or a
reference implementation before the next block is built on it.

![Signal chain and synchronising receiver](results/e05_sync.png)

## Results at a glance

| Experiment | What it shows | Headline result |
| --- | --- | --- |
| E1 | Simulator validity | BER within 0.03 dB of theory, with and without pulse shaping |
| E2, E3 | Pulse shaping | Eye 34% open at 10 dB; residual ISI −41 dB at a 10-symbol RRC span |
| E4 | Frame detection | 99% of frames found from −6 dB; false alarms match the closed form (1 − t²)^62 |
| E5 | Synchronisation | Frequency, phase, timing and clock offsets recovered with a 0.15 dB penalty |
| E6 | Error correction | Soft Viterbi gains 4.9 dB over uncoded at BER 1e-4, 2.3 dB over hard decisions |
| E7 | Interleaving | Frame errors stay near 5–8% for bursts up to 16 symbols, against 80–95% without |
| E8a | Narrowband interference | An in-band tone hurts; the matched filter removes an out-of-band one |
| E8b | Frequency hopping | With 4 of 16 channels interfered: 1.5% frame loss against 27% on a fixed channel |
| E9 | Spectrum analyser | Interferer flagged 0.19 s after it appears; 30–45 MS/s on one core |
| E10 | FAUST cross-check | FAUST-generated C++ matches SciPy to −297 dB in double, −135 dB in float |
| E11 | Link study for Project 1 | MAVLink frames: 2% loss at 3.1 dB, 0.1% at 4.1 dB; netem profiles derived |

## Run it

```bash
make venv      # create .venv and install the package with test and analyser dependencies
make test      # fast tests, as CI runs them
make data      # generate the I/Q recording in data/ (6 MB, not committed)
make results   # regenerate every plot and CSV in results/ (about 10 minutes)
make analyser  # build the web UI and serve the live analyser at http://localhost:8000
```

`make analyser` needs Node.js. E10 needs the Faust compiler and a C++ compiler; without them it
prints SKIP. For an uninstalled Faust build, pass its paths:

```bash
make results FAUST=~/faust/build/bin/faust FAUST_LIB=~/faust/libraries FAUST_ARCH=~/faust/architecture
```

## Results

### E1: simulated BER matches theory

![E1 BER curves](results/e01_ber.png)

BPSK and Gray-mapped QPSK over additive white Gaussian noise, Eb/N0 from 0 to 10 dB, each point run
until at least 200 bit errors. Both curves reach a BER of 1e-4 within 0.03 dB of the theoretical
0.5·erfc(√(Eb/N0)), against a pass criterion of 0.25 dB. QPSK matches BPSK per bit because Gray
mapping makes it two independent BPSK streams on I and Q.

![E1 with pulse shaping](results/e01_ber_sps8.png)

The same check with root-raised-cosine shaping at 8 samples per symbol and a matched filter: still
within 0.03 dB. This is the test that catches the classic oversampling mistake. With a unit-energy
pulse, noise variance per sample must stay N0. Scaling it per symbol instead shifts the curve by
10·log10(8) ≈ 9 dB.

![QPSK constellations](results/e01_constellation.png)

Measured EVM tracks the expected 1/√(Es/N0) at each Eb/N0, which confirms the noise scaling
independently of the error counts.

### E2: eye diagrams

![Eye diagrams](results/e02_eye.png)

I channel after the matched filter, two symbol periods per trace. The vertical eye opening at the
sampling instant is 1 percent at 5 dB, 34 percent at 10 dB and 80 percent at 20 dB.

### E3: residual ISI against filter span

![Residual ISI](results/e03_isi.png)

Transmit plus receive RRC is a raised cosine only if the filters are infinitely long. Truncating
them leaves residual ISI. At the span used everywhere (10 symbols, roll-off 0.35) it is −41 dB,
well under the −30 dB target. ISI falls with span overall but not monotonically: it swings by up
to about 15 dB depending on where the truncation lands in the RRC's oscillating tail. Picking a
span from this curve beats assuming "longer is always better".

### E4: frame detection

![Frame detection](results/e04_detection.png)

Frames start with a 63-symbol maximal-length preamble, found by normalised correlation after the
matched filter. On noise alone the metric squared follows Beta(1, 62), so the false-alarm rate per
position is (1 − t²)^62. The measurements over 2×10^7 positions sit on that curve (3.02e-4 measured
against 3.03e-4 predicted at t = 0.35). The threshold t = 0.447 gives 1e-6 false alarms per
position. With it, frames are found 99 percent of the time from −6 dB Eb/N0, about 14 dB below
where the payload becomes reliable, so the preamble is not the bottleneck.

Frame detection is tested without frequency offset. At an offset of 1 percent of the symbol rate,
the phase turns about 227° across the preamble and coherent correlation collapses. The
synchronising receiver (E5) removes the offset first.

### E5: the synchronising receiver

![Synchronisation](results/e05_sync.png)

The receiver handles a carrier frequency offset, an unknown phase, a fractional timing offset, a
sample-clock offset and an unknown frame start, all at once:

```text
coarse frequency (4th power) -> correct -> matched filter -> preamble detection
-> Gardner timing from the detected start -> carrier phase from the preamble
-> Costas loop -> 90-degree ambiguity check -> demap -> parse
```

With an offset of 1 percent of the symbol rate, random phase, a 0.37-symbol timing offset and a
50 ppm clock offset, it reaches BER 1e-3 only 0.15 dB later than ideal synchronisation (target:
under 1 dB). No frame was lost at any Eb/N0 from 2 to 9 dB.

- **Coarse frequency.** The 4th power of QPSK carries a tone at 4× the offset. Over a 600-symbol
  burst the estimate is within about 1e-5 of the symbol rate from 1 dB upwards. Below that it falls
  off a cliff, as threshold estimators do, so at very low Eb/N0 the frequency estimate fails before
  frame detection does (which works down to −6 dB).
- **Timing.** The Gardner loop starts from the detected peak, refined with a parabola, and holds
  0.15 samples RMS (2 percent of a symbol) at 10 dB. That residual is the detector's
  pattern-dependent jitter, not noise.
- **Carrier.** The Costas loop is data-aided over the preamble and decision-directed after it. Given
  a deliberate residual of 3 millicycles per symbol, about 300× what the coarse stage leaves, it
  locks within about 90 symbols.

Two design decisions:

- **Detection before the loops.** A continuous-stream receiver runs its loops all the time and finds
  the frame last. In a burst there is nothing to lock to before the frame arrives, so this receiver
  detects first and starts the loops on the preamble with known timing and phase.
- **The preamble sits on the QPSK diagonal.** Raised to the 4th power, QPSK symbols become −1 but
  plain BPSK symbols become +1. An unrotated BPSK preamble would produce a tone of opposite sign
  to the data and partly cancel it in the frequency estimator.

**A bug worth remembering.** The first version seeded the Costas loop with a frequency estimate
from the 63 preamble symbols (lag-1 phase differences). At 4.5 dB that estimate is off by about
0.08 rad/symbol. The loop could not remove it before the data started, and 7 percent of frames
slipped by 90° or 180° (BER 0.5 or 0.9 for the whole frame). The 4th-power estimate over the
whole burst is around 1000× more accurate, so the loop now starts at zero residual frequency and
takes only the phase from the preamble. Catastrophic frames at 4.5 dB went from 21 in 300 to 0.

### E6: what coding buys

![Coding gain](results/e06_coding.png)

QPSK over AWGN with Eb/N0 counted per information bit, including the six tail bits, so no gain is
faked. The convolutional code (constraint length 7, rate 1/2, generators 171 and 133 octal) with
soft-decision Viterbi reaches BER 1e-4 at 3.5 dB, 4.9 dB better than uncoded. Hard decisions give
up 2.3 dB of that, close to the classic 2 dB. Hamming(7,4) gains only 0.3 dB: it corrects one
error per 7 bits, and its rate of 4/7 costs almost as much as it recovers. The encoder and the
Viterbi decoder are checked against scikit-commpy in the tests.

### E7: interleaving against bursts

![Burst errors](results/e07_bursts.png)

A Gilbert–Elliott channel puts 5 percent of symbols into bursts with 20 dB more noise. Without an
interleaver the code falls apart as soon as bursts are 2 symbols long. A 44 × 46 block interleaver
keeps the frame error rate around 5 to 8 percent for bursts up to 16 symbols. Beyond the
interleaver's depth (22 symbols) it degrades, as it must. Even 1-symbol bursts benefit, because one
QPSK symbol carries two coded bits from the same trellis step and the interleaver separates them.

### E8a: a narrowband interferer

![Tone interference](results/e08a_tone.png)

A continuous tone at 0.1 × symbol rate sits inside the signal band and raises the uncoded BER from
2e-4 to 0.4 as it grows to 10 dB above the signal. The same tone at 0.8 × symbol rate is outside the
band, and the matched filter removes it completely. Coding shows a cliff: soft Viterbi is worse than
uncoded when the interferer is as strong as the signal, then error-free (in 1e6 bits) from about
7.5 dB SIR.

### E8b: frequency hopping

![Frequency hopping](results/e08b_hopping.png)

Sixteen hops per frame across 16 channels, with an interferer 10 dB above the signal on M of them.

- **A fixed channel** fails whenever it is one of the M, about M/16 of the time, coded or not.
  Coding cannot fix a channel that is drowned for the whole frame.
- **Hopping without coding is worse than not hopping**: one hit hop out of 16 ruins the frame, so
  one interfered channel already gives a 65 percent frame error rate.
- **Hopping with coding and hard decisions** helps a little, but the hit hops still feed confident
  wrong bits into the decoder.
- **Hopping with coding and per-hop weighting wins.** The receiver measures each hop's noise and
  scales its soft values by it, so a hit hop counts for almost nothing, close to an erasure. With 4
  of 16 channels interfered it fails 1.5 percent of the time against 27 percent for a fixed channel.
  It loses only once half the channels are interfered, where too few clean hops are left.

This is a system-level model: each hop is simulated at baseband with its own noise level, not as a
wideband waveform. Real systems derive the hop sequence from a shared key; a seeded generator stands
in for that here.

### E9: the spectrum analyser

A live analyser in the browser: spectrum, scrolling waterfall, peaks, measurements and an alert
panel that flags new signals and noise-floor rises. It runs on a synthetic scene (two QPSK signals,
a steady carrier, and an interferer that appears at 10 s), on SigMF recordings, or on an RTL-SDR
(receive only, with the optional `pyrtlsdr`).

```text
source thread -> bounded queue (drops oldest) -> engine: Hann window, FFT, Welch average per frame
-> noise floor, peaks, interference detector -> WebSocket: 48-byte header + 1 byte per bin
-> React: canvas spectrum and waterfall, alerts, measurements
```

![Recorded interferer flagged](results/e09_waterfall.png)

On `data/tone_interference` the interferer switches on at 4.0 s and is flagged at 4.19 s, +14 dB at
6.10 to 6.35 kHz, with no false alarm before it. Each bin's baseline is its median over 30
one-second snapshots. A bin alarms when it stays 10 dB above baseline for 3 frames, and bins in
alarm are not learned, so a persistent interferer stays flagged rather than becoming "normal".

![Analyser accuracy](results/e09_analyser.png)

- **Frequency:** tones are located to 0.012 bins RMS. The error is the known bias of parabolic
  interpolation on a Hann window (at most 0.016 bins), not noise.
- **Level:** a Hann window reads a tone up to 1.42 dB low between bins (scalloping). A flat-top
  window is within 0.01 dB. Refining the level with the same parabola overshoots by up to 0.3 dB.
- **SNR** of a QPSK signal is measured within 0.16 dB of the truth from 5 to 30 dB.
- **Occupied bandwidth:** 99 percent of RRC-shaped QPSK (roll-off 0.35) lies within 1.164 × the
  symbol rate, against 1.167 for an ideal raised cosine. That is less than the full (1 + β) = 1.35
  width, because the roll-off region carries little power.
- **Speed:** 30 to 45 MS/s on one core with all detectors, depending on machine load: 15 to 20
  times the 2 MS/s demo rate. Live,
  including the server and the synthetic source, the real-time factor is about 0.1 with no
  dropped blocks.

Three problems found while building it:

- **A median that stalled the pipeline.** The first detector kept 30 s of frames (450 × 4096 bins)
  and recomputed their median once a second. That took longer than the 32 ms of samples the queue
  could hold, so blocks were dropped. Keeping one snapshot per second makes the median 2.3 ms.
- **Ripple reported as peaks.** The peak finder listed bumps on top of the QPSK plateau. A peak now
  has to stand 6 dB above the median of the bins around it, not just above the noise floor.
- **A recording too short to test with.** The first recording lasted 0.1 s, so when looped the
  interferer was present from the start and never counted as new. The new 6 s recording gives the
  analyser 4 s to learn a baseline first.

### E10: FAUST-generated DSP against SciPy

![FAUST cross-check](results/e10_faust.png)

Three Faust programs ([faust/](faust/)) are compiled to C++ in float and in double precision:

- a 63-tap FIR, using SciPy's `firwin` taps;
- a 4th-order Butterworth low-pass (`fi.lowpass`);
- a two-channel downconverter: a phase-accumulator NCO, a complex mixer and low-pass filters.

Each runs on impulse, chirp and noise inputs and is compared with the same operation in SciPy.
The double builds agree to between −297 and −331 dB, which is double-precision rounding. The float
builds agree to between −135 and −155 dB, which is float32 rounding. So Faust's Butterworth design
is numerically the same filter as SciPy's. The fused Faust downconverter runs about three times faster
than the equivalent SciPy chain.

**A trap for radio work.** Faust is an audio language: `platform.lib` clamps `ma.SR` to 192 kHz.
At 2 MS/s, a cutoff written in Hz would silently be designed for 192 kHz. The programs therefore
write every frequency as a fraction of `ma.SR`, and the comparison runs at 96 kHz. The same
coefficients apply unchanged at any sample rate.

### E11: link study for the fleet telemetry project

![Link study](results/e11_link.png)

Real MAVLink 2 messages packed by pymavlink (HEARTBEAT 21 bytes, GLOBAL_POSITION_INT 40,
SYS_STATUS 43) are carried in this project's frames over QPSK, assuming ideal synchronisation (E5
measured its cost at 0.15 dB). Uncoded frame error rates match 1 − (1 − BER)^n. With the K=7
code and soft Viterbi, a GLOBAL_POSITION_INT frame is lost 2% of the time at 3.1 dB and 0.1% at
4.1 dB. One decibel separates a marginal link from a good one.

Frames sent back to back through a fading channel (8 ms fades, 2% of the time) are also lost about
2% of the time, but in bursts averaging 5.8 frames. A two-state Gilbert model fitted to the loss
sequence matches the loss rate and mean burst length. It predicts more single-frame bursts than
occur, because one fade usually spans several frames; netem's four-state loss model would fit the
shape better. The resulting profiles for the Project 1 reliability lab are in
[results/e11_netem_profiles.md](results/e11_netem_profiles.md):

| Profile | Frame loss | netem |
| --- | --- | --- |
| good | 0.1%, independent | `netem loss 0.1%` |
| marginal | 2%, independent | `netem loss 2.0%` |
| fading | 2%, in bursts of about 6 frames | `netem loss gemodel 0.36% 17.35% 100% 0%` |

## Limitations

- Everything is simulated. Nothing is transmitted, and the RTL-SDR path is receive-only.
- The frequency-hopping model simulates each hop at baseband with its own noise level, not as a
  wideband waveform. The hop sequence comes from a seeded generator, not a keyed one.
- The burst-noise experiments use hard decisions. Soft decoding there would need per-symbol noise
  estimates (CSI) to keep noisy burst symbols from dominating.
- The link study assumes ideal synchronisation. The full receiver costs 0.15 dB more (E5).

## What next

- Port the receiver core (Gardner, Costas, Viterbi) to C++, or generate it with Faust where it fits.
- OFDM and a multipath fading channel.
- A GNU Radio out-of-tree block wrapping the receiver.
- Soft decoding with per-symbol noise estimates in the burst and hopping experiments.
- netem's four-state loss model for the fading profile.

## Layout

```text
radiolink/
  bits.py      PRBS-15, CRC-16/CCITT-FALSE, byte and bit conversion
  mod.py       BPSK and Gray-mapped QPSK, hard and soft demapping
  pulse.py     RRC design, shaping, matched filter, residual ISI
  channel.py   AWGN, offsets, fractional delay, clock offset, random start, burst noise, tone interferer
  fec.py       Hamming(7,4), convolutional code, batch Viterbi decoder, block interleaver
  fhss.py      hop sequence, per-hop channel, per-hop noise estimate
  frame.py     preamble, header, payload and CRC: build and parse
  tx.py        frame to shaped waveform
  sync.py      coarse frequency, preamble detection, Gardner timing, Costas carrier loop
  rx.py        synchronising receiver, plus a baseline without frequency or timing recovery
  metrics.py   BER Monte Carlo, EVM
  theory.py    theoretical BER
  sim.py       end-to-end BER helpers
analyzer/
  sources.py   synthetic, SigMF file and RTL-SDR sources; producer thread with a bounded queue
  dsp.py       windows, normalised power spectrum, Welch and exponential averaging
  detectors.py noise floor, peaks, occupied bandwidth, band SNR, interference detector
  engine.py    blocks to frames, with measurements and real-time factor
  server.py    FastAPI WebSocket server and static UI
web/           React and TypeScript front end (Vite)
faust/         Faust programs (FIR, low-pass, downconverter) and the C++ harness for E10
experiments/   one script per experiment, each writing results/eNN_*.csv and .png
results/       generated output, never edited by hand
data/          generated I/Q recordings in SigMF format (make data)
tests/         pytest suite
```
