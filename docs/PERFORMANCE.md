# Actor performance

[JSON](../examples/performance/survivor.json) · [Presets](../examples/performance/presets.json)

```powershell
python motion.py --sequence examples/performance/survivor.json --out local/survivor02/take.json
python motion.py --check local/survivor02/take.json
python motion.py --sequence examples/performance/survivor.json --out local/survivor02/take.bvh
python tests/performance.py
python tests/performance_demo.py local/performance02
Start-Process local/performance02/preview.html
```

Use a fresh folder. Remove performance to return to the unchanged sequence controller. This extension takes non-looping procedural actions on the same clock.

- Set performance.preset to relaxed, alert, exhausted, injured-left or loaded. Override with actor. Confidence reduces preparation dip, urgency raises cadence and braking lean, alertness leads gaze, aggression pitches forward, experience reduces swing and corrections, fatigue shortens strides and increases respiration. Each ranges from 0 to 1, default 0. loadKg is 0–30, occupied is a list of left/right hands. injury has side and severity 0–1. Set injury to null to clear. A gaze string names a target.
- events use at in seconds or "touchdown" with actor fields. Set resume to the previous metrics memory.resume object for persistent state. Resume overrides preset and actor. Remove events or resume to disable those overrides. Set secondary to false to disable extra lag, breath-driven wrist and finger changes. Contacts override style. Avoid overlapping hand assignments.
- Remove tasks and objects to disable geometry. World coordinates use metres, +Z travel and +Y up. The fixtures use one forward crossing in an idle interval. Boxes use bottom centre xyz and size [width,height,depth]. For mantle set platform true. A step uses z and rise, a slope uses grade. Wall xyz is the palm anchor on a constant-Z plane. Door handles use xyz, a vertical hinge point and degrees. Pickup uses xyz and optional velocity in m/s. Tasks use absolute start/end seconds, target name and anatomical side. Crossing distance is in metres. The local comparison overlays the demo geometry. The stock viewer loads skeleton and portable props.
- Read checker and failures in the sidecar. Infeasible geometry can stop generation. A performance-diagnostic take needs review. Collision tests sample bones and soles, without skin or finger volumes. Equipment and eye channels are absent. Use the head for gaze.
