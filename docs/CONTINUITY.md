# Continuous motion

[locomotion](../examples/continuity/locomotion.json) · [wave](../examples/continuity/wave.json) · [loop](../examples/continuity/loop.json) · [JSON Schema](../examples/continuity/schema.json)

```powershell
python motion.py --sequence examples/continuity/locomotion.json --out local/take01/after.json
python motion.py --check local/take01/after.json
python motion.py --sequence examples/continuity/locomotion.json --out local/take01/after.bvh
python tests/continuity.py
python tests/benchmark_sequence.py local/take01
python tests/preview_sequence.py local/take01
Start-Process local/take01/preview.html
```

Use a new folder for every run. Open index.html, choose Skeleton only, then Open motion and select after.json. The last three commands build and open a synchronized comparison. Omit --sequence for legacy commands. Python callers can use `track, metrics = movement.sequence.generate(spec, base)` with pathlib paths. No new runtime packages.

- Windows start at zero or the preceding end. Fixed end times and ramp lengths are seconds. Times round to the nearest 30 or 60 fps sample, including one final sample. Speed is m/s, heading is absolute degrees from +Z toward +X. Brake to zero before a turn. Use loop for one constant-speed walk or run. Accumulate the ending displacement and skip the duplicate endpoint each cycle.
- Set seed, initial support and contacts (side, start, end) to constrain plants. A wave layer masks one arm. A pin layer targets the wrist at xyz metres in world space or relative to a named prop. Wave uses the existing 1.2–18 s scene limits.
- clip, jump and land require a dense 51-joint JSON clip relative to the recipe. Use in for the source start and flex up to 0.25 s for trim search. Optional source contacts are left/right pairs per frame, with −1 airborne, 0 heel, 1 ball and 2 toe. Otherwise the solver uses height and speed hysteresis. Group windows in seconds default to legs 0.14, pelvis 0.20, spine 0.27, arms 0.34 and head 0.21. Incompatible joins require a step or landing. Read failures and checker in the .metrics.json sidecar.
- JSON uses metres, +Y up, floor Y=0, +X actor right, +Z forward, local XYZW and absolute pelvis travel. BVH uses centimetres, ZXY degrees and no props. In Cascadeur or Unity/ALS map the rest pose and scale, check axes, then choose one owner of displacement. Extract a separate ground root for rigs that expect it. Avoid applying pelvis travel again in the controller. Check feet after retargeting.
