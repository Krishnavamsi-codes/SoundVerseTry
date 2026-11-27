# LISTENING NOTES

Written on 2026-11-28 after the author listened on headphones. Each item has three parts, kept apart so they are not confused:

- **Heard**: what the author reported hearing, in their words and paraphrased as little as possible.
- **Measured**: the matching numbers from `evals/RESULTS.md` or the eval outputs, for comparison.
- **Reading**: how the two fit together. This is interpretation, not listening evidence.

Anything marked "not listened to" was not listened to. For those only the numbers exist, and no listening is claimed.

## What was listened to

### 1. A1 click audition (start, middle, end)
Files: `outputs/part1_click/A1_click_start.ogg`, `A1_click_middle.ogg`, `A1_click_end.ogg`; plot `evals/results/part1/A1/A1_drift.png`.

- **Heard:** the clicks were mostly on the beat, but small delays between the click and the beat came and went at times. The author said this matched what the drift plot shows.
- **Measured:** estimated beat vs exact reference on A1: median 1.6 ms, 95th percentile 3.5 ms, max 3.8 ms; constant 4/4 at 124.00 BPM; beat F 1.000. The drift target is 10 ms.
- **Reading:** the worst measured error (3.8 ms) is smaller than most listeners notice as a delay, so part of what was heard may come from the click sound's attack or from playback timing rather than from the grid. This could not be separated by listening alone. What can be said is that the delays were small and varied rather than growing steadily, which agrees with a plot that wanders within a few milliseconds and shows no slope.

### 2. Sync A7 into A1 (`sync_split` and `sync_mix`)
Files: `outputs/sync_A7_to_A1/sync_split.ogg` (A left, B right) and `sync_mix.ogg`.

- **Heard:** both the split and the mix sounded good and satisfactory, with the two tracks locked.
- **Measured:** B's bar 1 placed on A's bar 33 (62.144 s); offset between the two tracks' kicks median 1.30 ms, 95th percentile 6.5 ms, max 8.75 ms over the 62 beats that have a kick. Targets: median 5 ms or less, max 15 ms or less.
- **Reading:** the listening and the numbers agree. An 8.75 ms worst case is close to the edge of audible flamming, and none was reported.

### 3. Fade edit in the chat
Where: app, Chat tab, command "fade out the last 8 beats" (the history entry; no excerpt file was exported for this listen).

- **Heard:** the fade worked and sounded right, fading out properly.
- **Measured:** the default fade curve is now logarithmic (steady fall in dB: about -12 dB at 25 % of the fade, -25 dB at 50 %, -38 dB at 75 %, -48 dB at the end, then silence). The previous equal-power default was only -3 dB at the halfway point, and the author had reported that fade as barely audible.
- **Reading:** the change from equal-power to logarithmic is the likely reason the fade now sounds like a fade. The fade was not compared against the old curve again in the same sitting, so this is the explanation, not a measured A/B result.

### 4. P2 recreation next to the original
Files: `demo/audio/P2_original.wav` and `demo/pages/P2.html`.

- **Heard:** the recreation was close to the original.
- **Measured:** note F (onset, 50 ms) drums 0.855, bass 1.000. Drums miss ghost notes.
- **Reading:** "close" fits a clean bass line and a drum track that gets the main hits but not the quiet ones. Which specific hits were missing was not noted while listening.

### 5. P4 recreation next to the original
Files: `demo/audio/P4_original.wav` and `demo/pages/P4.html`.

- **Heard:** the recreation was not nice. The author recalled it having three tracks (not checked against the score file).
- **Measured:** no reference exists for P4, so there is no note F. Three melodic parts are merged into one keys track in the score.
- **Reading:** the weak result is the expected one for a dense mix with no reference, and it matches what the README says about this clip. It is a known limit, not a surprise.

## Not listened to
A2, A3, A4, A5, A6 and A7 click auditions (A7 only as part of the sync); P1 and P3 recreations; the splice quality of cut, repeat, move, copy and gain edits (only the fade was heard). The click detector's numbers in `evals/RESULTS.md` are the only evidence for those splices. Individual page controls (BPM, loop point) were not checked one by one.

## Overall
The listening agreed with the numbers wherever both exist: small A1 timing wander, a locked sync, a close P2 and a weak P4. What listening cannot add here is any claim about real recordings, because all clips are synthetic.
