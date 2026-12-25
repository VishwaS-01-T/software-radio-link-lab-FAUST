# Radio link lab

A software model of a digital radio link: modem, channel, synchronising receiver, error correction,
frequency hopping and a real-time spectrum analyser. Every block is checked against theory or a
reference implementation before the next block is built on it.

Status: week 2 of 6 (pulse shaping, framing, channel impairments, frame detection).

## Run it

```bash
make venv      # create .venv and install the package with test dependencies
make test      # fast tests, as CI runs them
make results   # regenerate every plot and CSV in results/ (about 2 minutes)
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

## Layout

```text
radiolink/
  bits.py      PRBS-15, CRC-16/CCITT-FALSE, byte and bit conversion
  mod.py       BPSK and Gray-mapped QPSK, hard demapping
  pulse.py     RRC design, shaping, matched filter, residual ISI
  channel.py   AWGN, frequency and phase offset, fractional delay, random start
  frame.py     preamble, header, payload and CRC: build and parse
  tx.py        frame to shaped waveform
  sync.py      preamble correlation metric, detection threshold
  rx.py        week 2 receiver: detect, derotate, sample, parse
  metrics.py   BER Monte Carlo, EVM
  theory.py    theoretical BER
  sim.py       end-to-end BER helpers
experiments/   one script per experiment, each writing results/eNN_*.csv and .png
results/       generated output, never edited by hand
tests/         pytest suite
```
