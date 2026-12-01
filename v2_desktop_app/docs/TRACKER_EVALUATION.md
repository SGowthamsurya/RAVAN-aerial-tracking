# Tracker evaluation (and why OC-SORT is the default)

Reproduce: `python scripts/eval_trackers.py` (table) and `python scripts/eval_trackers.py --paired 120` (statistics).
Raw data: `docs/data/tracker_eval.json`, `docs/data/tracker_paired.json`.

## What was evaluated, and what was not

The question is not "which tracker wins MOT17" but: *for ONE Foe that must keep the servos steady, which backend, driven through
our target-selection state machine, loses the target least and swaps it least?*

Candidates (all from Ultralytics 8.4.171, used standalone on our own detections): ByteTrack, BoT-SORT (ReID off, camera-motion
compensation off), OC-SORT, FastTracker, TrackTrack, Deep OC-SORT (ReID off), plus `none` (no tracker, spatial continuity only).
No ReID anywhere: this is a single-target problem and there is no appearance model for a toy rocket.

**Synthetic data, seeded, 30 FPS, 20 s, 1280x720.** A manoeuvring Foe (sudden accelerations), detector jitter, 10% missed
detections, random false-positive Foe boxes, a Friendly passing through. Three scenarios:

* `base` - plus two occlusions (15 and 24 frames) and a 12-frame motion-blur episode (40% detection rate, low confidence);
* `cross_visible` - a second, *more confident* Foe crosses the target's path twice while the target stays visible;
* `cross_occluded` - the same crossings, but the target is hidden exactly while the other Foe passes: **ambiguous by construction**.

**Not evaluated:** real video (none exists in the project), camera motion (so BoT-SORT's global-motion compensation cannot show a
benefit; its cost was not measured because it needs frames), and appearance. Treat the ranking as evidence about behaviour on these
failure modes, not as a prediction of field performance.

## Results (25 seeds, mean)

`retention` = share of frames with the target visible in which the system is locked on it (coasting counts).
`wrong%` = locked on a non-target while the target is visible. `jumps` = followed box jumped > 120 px between frames (a servo jerk).
`idchg` = tracker id changes of the locked target per 20 s run. `upd us` = CPU time of the backend's `update()` per frame.

| scenario | tracker | retention | wrong% | jumps | idchg | rmse px | upd us |
|---|---|---:|---:|---:|---:|---:|---:|
| base | none | 98.1% | 0.07% | 0.40 | 0 | 4.28 | 1 |
| base | bytetrack | 96.9% | 0.40% | 0.24 | 3.68 | 4.09 | 146 |
| base | **ocsort** | 97.5% | 0.20% | **0.00** | **1.92** | 4.25 | 188 |
| base | fasttrack | 97.5% | 0.36% | 0.28 | 3.60 | 4.09 | 148 |
| base | tracktrack | 95.0% | 0.97% | 0.40 | 6.48 | 3.80 | 178 |
| cross_visible | none | 85.7% | 8.43% | 0.96 | 0 | 5.64 | 1 |
| cross_visible | bytetrack | 98.2% | 0.57% | 0.16 | 1.96 | 4.15 | 163 |
| cross_visible | **ocsort** | **98.7%** | **0.48%** | **0.08** | **0.40** | 4.31 | 212 |
| cross_visible | fasttrack | 95.4% | 1.98% | 0.20 | 2.64 | 4.42 | 168 |
| cross_visible | tracktrack | 91.0% | 3.57% | 0.44 | 4.84 | 4.04 | 221 |
| cross_occluded | all of them | 68-71% | 16.5-17.3% | 1.2-2.1 | - | 4.4-4.7 | - |

BoT-SORT and ByteTrack are identical (without ReID and camera-motion compensation BoT-SORT reduces to ByteTrack); Deep OC-SORT is
identical to OC-SORT for the same reason. `cross_occluded` is the same for every method, including `none`: when the target is hidden
while another Foe passes the same spot, nothing without an appearance cue can tell them apart. The system follows the intruder in
~17% of locked frames there. **That is a known, unresolved limitation.**

## Is OC-SORT really better than ByteTrack? (paired, 120 seeds)

Same scenario for both trackers on every seed; difference of means with standard error:

| scenario | metric | OC-SORT - ByteTrack | z |
|---|---|---:|---:|
| base | retention | +0.75 pp (+-0.19) | +4.0 |
| base | wrong-target | -0.20 pp (+-0.03) | -6.4 |
| base | jerk events | -0.12 (+-0.03) | -3.6 |
| base | id changes | -1.42 (+-0.12) | -12.0 |
| cross_visible | retention | +1.33 pp (+-0.34) | +3.9 |
| cross_visible | wrong-target | -0.68 pp (+-0.19) | -3.5 |
| cross_visible | jerk events | -0.11 (+-0.03) | -3.3 |
| cross_visible | id changes | -1.53 (+-0.13) | -11.8 |

Reliable, small in absolute size: roughly 1 pp retention and 3-4x fewer id changes, for ~40 us more CPU per frame (0.1% of a
33 ms frame). FastTracker is slightly better than ByteTrack in `base` but clearly worse in `cross_visible`. TrackTrack is worst here.

## What the numbers say, honestly

1. **A tracker is worth having only when something else Foe-like can be in view.** With several Foe-like objects (`cross_visible`)
   ByteTrack vs no tracker is +14.4 pp retention and -8.5 pp wrong-target (z ~ 13). With a single object (`base`) the plain
   continuity logic is *marginally better* (98.5% vs 96.6% over 120 seeds), because accepting a new tracker id costs a few
   frames. This is the price of the id-confirmation rule.
2. **Most of the robustness comes from the state machine, not the backend** (confirmation, coasting, tight motion gate, id-takeover
   confirmation). Two real bugs of the first version were found by this evaluation and fixed:
   * the continuity gate was 2.5 box diagonals, so ONE missed detection let another Foe 300 px away take over the lock
     (jerk events in `cross_visible` fell from 3.7 to 0.8 per run, then wrong-target frames from 12% to 0.5% after the next fix);
   * a track with a *different id* at the predicted position is now accepted only after `RELABEL_CONFIRM_FRAMES` (3) frames while the
     controller coasts; the original id returning cancels the takeover; a box overlapping the last box with IoU >= 0.7 is the same object.
3. **Decision: `TRACKER_TYPE = "ocsort"` (default), `bytetrack` as the mature fallback.** OC-SORT's observation-centric re-update targets
   exactly this application (manoeuvring objects, short dropouts). Caveats: it is new in Ultralytics (>= 8.4.63), so it has less
   field mileage than ByteTrack; the evidence is synthetic. Switching is one line in `config/ravan.toml`; `none` is also supported.

Other settings applied by `tracker.py`: confidence tiers aligned with ours (`track_high_thresh = CONFIDENCE_THRESHOLD`,
`track_low_thresh` just under `NMS_CONFIDENCE_FLOOR`), `with_reid=False`, `use_byte=True` for OC-SORT (a measured +0.08 pp, harmless),
`TRACKER_GMC_METHOD="none"` for BoT-SORT/TrackTrack (camera-motion compensation costs CPU and needs the frame; enable it explicitly if you
choose those trackers on the moving gimbal).
