# Radio link lab

A software model of a digital radio link: modem, channel, synchronising receiver, error correction,
frequency hopping and a real-time spectrum analyser. Every block is checked against theory or a
reference implementation before the next block is built on it.

Status: week 1 of 6 (BPSK and QPSK over AWGN).

## Run it

```bash
make venv      # create .venv and install the package with test dependencies
make test      # fast tests, as CI runs them
make results   # regenerate every plot and CSV in results/
```

## Results so far

### E1: simulated BER matches theory

![E1 BER curves](results/e01_ber.png)

BPSK and Gray-mapped QPSK over additive white Gaussian noise, Eb/N0 from 0 to 10 dB, each point run
until at least 200 bit errors. Both curves reach a BER of 1e-4 within 0.03 dB of the theoretical
0.5·erfc(√(Eb/N0)), against a pass criterion of 0.25 dB. QPSK matches BPSK per bit because Gray
mapping makes it two independent BPSK streams on I and Q.

![QPSK constellations](results/e01_constellation.png)

Measured EVM tracks the expected 1/√(Es/N0) at each Eb/N0, which confirms the noise scaling
independently of the error counts.

## Layout

```text
radiolink/     simulation package (bits, mod, channel, metrics, theory, sim)
experiments/   one script per experiment, each writing results/eNN_*.csv and .png
results/       generated output, never edited by hand
tests/         pytest suite; long Monte Carlo runs are marked slow
```
