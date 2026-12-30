"""Generate matched review takes, resource timings and round-trip checks."""

import numpy as np
from benchmark_sequence import Path, bvh, dump, g, measure, read, roundtrip, sys
from performance_preview import preview

from movement.performance import generate


def run(folder):
    folder.mkdir(exist_ok=True, parents=True)
    summary = {}
    for name in [
        "before",
        "survivor",
        "plain",
        "survivor30",
        "plain30",
        "relaxed",
        "exhausted",
        "controlled",
        "emergency",
        "short",
        "long",
    ]:
        if name in ("short", "long"):
            end = 3 if name == "short" else 21
            spec = dict(
                actions=[
                    dict(kind="run", end=end, ramp=1),
                    dict(kind="brake", end=end + 1),
                    dict(kind="settle", end=end + 9),
                ],
                performance={"preset": "relaxed"},
            )
        else:
            source = (
                name
                if name in ("relaxed", "exhausted", "controlled", "emergency")
                else "relaxed"
                if name == "before"
                else "survivor"
            )
            spec = read("examples/performance/" + source + ".json")
        if name == "before":
            spec.pop("performance")
        if name.startswith("plain"):
            spec["performance"]["secondary"] = False
        if name.endswith("30"):
            spec["fps"] = 30
        path = folder / (name + ".json")
        if name == "before" and path.exists():
            track = read(path)
            assert generate(spec)[0]["poses"] == track["poses"]
            continue
        if path.exists():
            raise FileExistsError(path)
        track, m = generate(spec)
        dump(path, track)
        dump(folder / (name + ".metrics.json"), m)
        if name == "before":
            continue
        a = np.array(track["poses"])
        p, D = g.unpack(a[:, :3], a[:, 3:])
        fps = spec.get("fps", 60)
        review = m["performance"]
        hist = m["memory"]["history"]
        checks = measure(track)
        item = dict(
            seconds=m["generationSeconds"],
            failures=m["failures"],
            slide=checks["slide"],
            warnings=checks["found"],
            stance=review["stance_s"],
            drift=max(e["drift"] for e in review["plants"]),
            penetration=review["penetration"]["m"],
            palms=review["palms"],
            breathEnd=hist["bpm"][-1],
            breathPeak=max(hist["bpm"]),
            lead=m["gazeLead_s"],
            pitchPeak=float(g.pitch(D[3]).max()),
            touch=m["touchdown"],
        )
        if name in ("controlled", "emergency", "short", "long"):
            stop = spec["actions"][1]["end"]
            pitch = g.pitch(D[3])
            item["brakePitch"] = float(pitch[3 * fps : round(stop * fps)].min())
            item["postureRecovery"] = (
                float(np.flatnonzero(abs(pitch[round(stop * fps) :] - pitch[-1]) > 1)[-1] / fps)
                if max(abs(pitch[round(stop * fps) :] - pitch[-1])) > 1
                else 0
            )
            item["effortStop"] = hist["effort"][round(stop * fps)]
        if name == "survivor":
            bvh(folder / "survivor.bvh", track)
            item["roundtrip"] = roundtrip(folder / "survivor.bvh", track)
        summary[name] = item
        print(name, item["failures"], flush=True)
    dump(folder / "summary.json", summary)
    preview(folder)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(f"Usage: python {sys.argv[0]} OUTPUT_FOLDER")
    run(Path(sys.argv[1]))
