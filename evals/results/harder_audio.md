# Beat grid on harder audio (our A1-A7 rebuilt with REALISM=1)

Same clips as Part 1 with hit-time jitter (per clip, up to 16 ms at REALISM=1, half of that at REALISM=light), velocity variation, room reverb and a noise floor. References are the exact grid. Shipped calibration, leave-one-clip-out, nothing tuned on these clips. F at ±70/±20/±10 ms (mir_eval, trimmed); downbeat F at ±70 ms. 'clean' = the same clip without the realism layer (Part 1).

| clip | ref→est BPM | grid | meter | beats ref/est | F70 (clean) | F20 | F10 | downbeat F (clean) | median / p95 / max err ms (clean median) |
|---|---|---|---|---|---|---|---|---|---|
| A1 | 124.0→124.6 | variable | 4/4 | 744/747 | 0.835 (1.000) | 0.755 | 0.518 | 0.570 (1.000) | 9.3 / 214.0 / 270.7 (1.6) |
| A2 | 90.0→90.0 | constant | 4/4 | 192/197 | 0.987 (1.000) | 0.987 | 0.981 | 0.980 (1.000) | 4.0 / 9.5 / 10.1 (0.5) |
| A3 | 96.3→96.3 | variable | 4/4 | 336/337 | 0.998 (1.000) | 0.953 | 0.682 | n/a (n/a) | 6.4 / 19.8 / 26.6 (6.4) |
| A4 | 100.0→100.0 | constant | 4/4 | 112/192 | 0.757 (1.000) | 0.757 | 0.757 | 0.737 (1.000) | 2.3 / 2.4 / 2.4 (0.0) |
| A5 | 120.0→128.0 | piecewise | 4/4 | 256/264 | 0.984 (1.000) | 0.984 | 0.984 | 0.985 (1.000) | 1.6 / 5.3 / 5.9 (0.7) |
| A6 | 70.0→69.9 | variable | 6/8 | 140/139 | 0.262 (1.000) | 0.232 | 0.142 | 0.257 (1.000) | 282.1 / 299.2 / 561.9 (0.7) |
| A7 | 128.0→128.0 | constant | 4/4 | 384/390 | 0.992 (1.000) | 0.992 | 0.992 | 0.000 (1.000) | 0.7 / 1.9 / 2.1 (1.2) |

Mean F70 0.831 (clean 1.000); 4/7 clips at F70 ≥ 0.90.
