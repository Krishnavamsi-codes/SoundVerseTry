# Beat grid on harder audio (our A1-A7 rebuilt with REALISM=light)

Same clips as Part 1 with hit-time jitter (per clip, up to 16 ms at REALISM=1, half of that at REALISM=light), velocity variation, room reverb and a noise floor. References are the exact grid. Shipped calibration, leave-one-clip-out, nothing tuned on these clips. F at ±70/±20/±10 ms (mir_eval, trimmed); downbeat F at ±70 ms. 'clean' = the same clip without the realism layer (Part 1).

| clip | ref→est BPM | grid | meter | beats ref/est | F70 (clean) | F20 | F10 | downbeat F (clean) | median / p95 / max err ms (clean median) |
|---|---|---|---|---|---|---|---|---|---|
| A1 | 124.0→124.7 | variable | 4/4 | 744/744 | 0.860 (1.000) | 0.802 | 0.662 | 0.559 (1.000) | 7.2 / 192.6 / 255.8 (1.6) |
| A2 | 90.0→90.0 | constant | 4/4 | 192/192 | 1.000 (1.000) | 1.000 | 1.000 | 1.000 (1.000) | 1.8 / 4.3 / 4.6 (0.5) |
| A3 | 96.3→96.5 | variable | 4/4 | 336/336 | 1.000 (1.000) | 0.973 | 0.732 | n/a (n/a) | 6.2 / 18.5 / 30.1 (6.4) |
| A4 | 100.0→100.0 | constant | 4/4 | 112/114 | 0.991 (1.000) | 0.991 | 0.991 | 1.000 (1.000) | 0.0 / 0.0 / 0.0 (0.0) |
| A5 | 120.0→122.2 | piecewise | 4/4 | 256/256 | 1.000 (1.000) | 1.000 | 1.000 | 1.000 (1.000) | 0.9 / 2.3 / 2.5 (0.7) |
| A6 | 70.0→104.9 | variable | 3/4 | 140/208 | 0.384 (1.000) | 0.348 | 0.234 | 0.345 (1.000) | 156.0 / 288.7 / 294.4 (0.7) |
| A7 | 128.0→128.0 | constant | 4/4 | 384/384 | 1.000 (1.000) | 1.000 | 1.000 | 0.000 (1.000) | 1.1 / 2.4 / 2.7 (1.2) |

Mean F70 0.891 (clean 1.000); 5/7 clips at F70 ≥ 0.90.
