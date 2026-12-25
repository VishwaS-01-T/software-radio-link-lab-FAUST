# netem profiles for Project 1

Derived by experiments/e11_link_study.py from GLOBAL_POSITION_INT frames (40-byte MAVLink 2
message in a 4-byte-header, CRC-16 radio frame), QPSK, K=7 rate-1/2 code with soft Viterbi.
The gemodel arguments are p, r, 1-h, 1-k: the chance of entering the loss state, of leaving it,
and of losing a packet inside and outside it. Replace veth-v1 with the vehicle's interface.

| Profile | Radio condition | Frame loss | netem |
| --- | --- | --- | --- |
| good | AWGN at 4.1 dB Eb/N0, coded | 0.1% | `tc qdisc add dev veth-v1 root netem loss 0.1%` |
| marginal | AWGN at 3.1 dB Eb/N0, coded | 2.0% | `tc qdisc add dev veth-v1 root netem loss 2.0%` |
| fading | 2% of time in fades averaging 2000 symbols (8 ms at 250 kBd), 8 dB Eb/N0 otherwise, coded and interleaved | 2.0%, mean loss burst 5.8 frames | `tc qdisc add dev veth-v1 root netem loss gemodel 0.36% 17.35% 100% 0%` |
