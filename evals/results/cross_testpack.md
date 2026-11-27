# Beat grid on a different synthetic test pack (foreign generator and references)

Source dir: `D:/InternshipTrials/Soundverse Try/testpack` (not committed). Calibration/tuning never saw these clips. F at ±70/±20/±10 ms (mir_eval, trimmed); downbeat F at ±70 ms; errors are per-beat grid - reference.

| clip | set | ref→est BPM | grid | meter | beats ref/est | F70 | F20 | F10 | downbeat F | median / p95 / max err (ms) | librosa F70 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | dev | 124.0→124.0 | constant | 4/4 | 744/744 | 1.000 | 1.000 | 1.000 | 1.000 | 0.7 / 1.5 / 1.7 | 0.942 |
| A2 | dev | 88.0→88.1 | variable | 2/4 | 96/96 | 0.809 | 0.798 | 0.775 | 0.556 | 1.8 / 339.7 / 356.7 | 0.290 |
| A3 | dev | 100.9→100.7 | variable | 4/4 | 144/144 | 1.000 | 0.985 | 0.816 | n/a | 5.4 / 16.5 / 21.6 | 1.000 |
| A4 | dev | 120.0→120.0 | constant | 4/4 | 120/120 | 1.000 | 1.000 | 1.000 | 1.000 | 2.7 / 5.2 / 5.7 | 0.996 |
| A5 | dev | 120.0→126.7 | piecewise | 4/4 | 256/257 | 0.998 | 0.998 | 0.998 | 0.496 | 1.0 / 6.7 / 7.9 | 1.000 |
| A6 | dev | 64.0→96.0 | constant | 3/4 | 80/120 | 0.396 | 0.396 | 0.396 | 1.000 | 156.3 / 312.4 / 312.5 | 0.396 |
| A7 | dev | 128.0→128.0 | constant | 4/4 | 384/384 | 1.000 | 1.000 | 1.000 | 1.000 | 0.6 / 1.4 / 1.5 | 1.000 |
| H1 | heldout | 118.0→118.0 | constant | 4/4 | 588/588 | 1.000 | 1.000 | 1.000 | 1.000 | 0.6 / 0.8 / 0.8 | 0.991 |
| H2 | heldout | 80.0→80.0 | constant | 4/4 | 80/81 | 0.993 | 0.993 | 0.993 | 0.000 | 0.5 / 1.1 / 1.1 | 0.664 |
| H3 | heldout | 88.8→89.0 | variable | 4/4 | 120/120 | 0.991 | 0.947 | 0.664 | n/a | 6.4 / 19.6 / 122.2 | 1.000 |
| H4 | heldout | 126.0→126.0 | constant | 4/4 | 104/99 | 0.975 | 0.975 | 0.975 | 0.960 | 1.4 / 3.0 / 2383.1 | 0.985 |
| H5 | heldout | 126.0→122.7 | piecewise | 4/4 | 192/192 | 1.000 | 1.000 | 0.962 | 1.000 | 2.0 / 9.6 / 11.2 | 1.000 |
| H6 | heldout | 56.0→84.0 | constant | 3/4 | 64/96 | 0.392 | 0.392 | 0.392 | 1.000 | 178.6 / 357.0 / 357.1 | 0.392 |
| H7 | heldout | 132.0→132.0 | constant | 6/8 | 96/96 | 1.000 | 1.000 | 1.000 | 0.667 | 0.7 / 1.6 / 1.8 | 0.994 |
