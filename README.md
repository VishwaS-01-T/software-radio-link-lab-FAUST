# Radio link lab

A software model of a digital radio link: modem, channel, synchronising receiver, error correction,
frequency hopping and a real-time spectrum analyser. Every block is checked against theory or a
reference implementation before the next block is built on it.

Status: week 4 of 6 (error correction, interleaving, interference and frequency hopping).

## Run it

```bash
make venv      # create .venv and install the package with test dependencies
make test      # fast tests, as CI runs them
make results   # regenerate every plot and CSV in results/ (about 6 minutes)
```

## Results so far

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
the phase turns about 227° across the preamble and coherent correlation collapses. Week 3 removes
the offset first.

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
7.5 dB SIR. The script also writes `data/tone_interference.sigmf-data`, a 2 MS/s recording in
which the tone switches on halfway through, for the week 5 spectrum analyser.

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
  rx.py        synchronising receiver, plus the week 2 baseline
  metrics.py   BER Monte Carlo, EVM
  theory.py    theoretical BER
  sim.py       end-to-end BER helpers
experiments/   one script per experiment, each writing results/eNN_*.csv and .png
results/       generated output, never edited by hand
data/          generated I/Q recordings in SigMF format
tests/         pytest suite
```
