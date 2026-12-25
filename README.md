# Radio link lab

A software model of a digital radio link: modem, channel, synchronising receiver, error correction,
frequency hopping and a real-time spectrum analyser. Every block is checked against theory or a
reference implementation before the next block is built on it.

Status: week 3 of 6 (synchronisation: frequency, timing and carrier recovery).

## Run it

```bash
make venv      # create .venv and install the package with test dependencies
make test      # fast tests, as CI runs them
make results   # regenerate every plot and CSV in results/ (about 3 minutes)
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

## Layout

```text
radiolink/
  bits.py      PRBS-15, CRC-16/CCITT-FALSE, byte and bit conversion
  mod.py       BPSK and Gray-mapped QPSK, hard demapping
  pulse.py     RRC design, shaping, matched filter, residual ISI
  channel.py   AWGN, frequency and phase offset, fractional delay, sample-clock offset, random start
  frame.py     preamble, header, payload and CRC: build and parse
  tx.py        frame to shaped waveform
  sync.py      coarse frequency, preamble detection, Gardner timing, Costas carrier loop
  rx.py        synchronising receiver, plus the week 2 baseline
  metrics.py   BER Monte Carlo, EVM
  theory.py    theoretical BER
  sim.py       end-to-end BER helpers
experiments/   one script per experiment, each writing results/eNN_*.csv and .png
results/       generated output, never edited by hand
tests/         pytest suite
```
