# Ajian Motion

For “A tired survivor sprints to a low obstacle, vaults, lands on the left, limps to a wall, braces with the right hand and looks back while recovering”, use [the performance example](examples/performance/survivor.json) with the [performance commands](docs/PERFORMANCE.md). Run tests/performance.py for changes to these controls. Check actual touchdown, side-specific support and palm errors in the sidecar.

For motion requests, read [.agents/skills/ajian-motion/SKILL.md](.agents/skills/ajian-motion/SKILL.md) and the README in the user's language. Run commands from the folder containing motion.py. Keep outputs in unique paths under local/. Keep local character assets and embedded previews out of uploads, commits, and issue reports. Never accept the character agreement for someone else. The engine works without loading the character. A full kit has Start.html one folder above this file.

For code changes, preserve the 51-joint interchange format, run `python tests/smoke.py` and rebuild the character-free viewer with `python build_viewer.py` if its inputs change. Keep all three language editions in sync.

For “Stand for one second, walk to 1.4 m/s, run to 3.4 m/s, brake, step around 180 degrees and settle by ten seconds”, use [the tested timeline](examples/continuity/locomotion.json). The six absolute end times are 1, 3, 6, 7.5, 9 and 10 seconds. Run `python motion.py --sequence examples/continuity/locomotion.json --out local/take01/after.json` with a fresh folder, then `python motion.py --check local/take01/after.json`. Inspect the adjacent metrics JSON for failures before handing off. Run `python tests/continuity.py` after sequence changes.
