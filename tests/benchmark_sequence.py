"""Measure native sequence exports against the crossfade baseline."""

import json
import sys
from pathlib import Path

import numpy as np
from comparison import baseline

from movement import rig as g
from movement.check import measure
from movement.evaluate import comparison, evaluate
from movement.export import bvh
from movement.format import dump, read
from movement.sequence import generate


def roundtrip(path, track):
    hierarchy, motion = path.read_text().split("MOTION\n")
    names = [
        line.split()[1]
        for line in hierarchy.splitlines()
        if line.strip().startswith(("ROOT ", "JOINT "))
    ]
    frames, interval, data = motion.split("\n", 2)
    a = np.loadtxt(data.splitlines())
    assert len(a) == int(frames.split()[1]) == len(track["poses"])
    order = [names.index(g.labels[j]) for j in g.ids]
    q = (
        g.R.from_euler("ZXY", a[:, 3:].reshape(-1, 3), degrees=True)
        .as_quat()
        .reshape(len(a), 51, 4)[:, order]
    )
    x = np.array(track["poses"])
    p, _ = g.unpack(x[:, :3], x[:, 3:])
    r, _ = g.unpack(a[:, :3] / 100, q)
    result = dict(
        time_s=abs(float(interval.split()[-1]) * (len(a) - 1) - track["duration"]),
        root_m=float(g.mag(x[:, :3] - a[:, :3] / 100).max()),
        pose_m=float(max(g.mag(p[j] - r[j]).max() for j in g.ids)),
        rotation_rad=float(
            (g.R.from_quat(q.reshape(-1, 4)) * g.R.from_quat(x[:, 3:].reshape(-1, 4)).inv())
            .magnitude()
            .max()
        ),
    )
    assert max(result.values()) < 1e-6
    return result


def run(folder):
    spec = read("examples/continuity/locomotion.json")
    if not (folder / "before.json").exists():
        baseline(folder)
    result = {}
    for fps in (60, 30):
        out = folder if fps == 60 else folder / "30fps"
        if fps == 30:
            baseline(out, fps)
        if not (out / "after.json").exists():
            track, m = generate(dict(spec, fps=fps))
            dump(out / "after.json", track)
            dump(out / "after.json.metrics.json", m)
        after = read(out / "after.json")
        m = read(out / "after.json.metrics.json")
        before = evaluate(read(out / "before.json"), m["contacts"], m["cuts"], 180, True)
        dump(out / "before.json.metrics.json", before)
        check = evaluate(after, m["contacts"], m["cuts"], 180, True)
        assert not check["failures"]
        if not (out / "after.bvh").exists():
            bvh(out / "after.bvh", after)
        result[str(fps)] = dict(
            comparison=comparison(before, check),
            bvh=roundtrip(out / "after.bvh", after),
            checker=measure(after)["found"],
        )
    dump(folder / "comparison.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(f"Usage: python {sys.argv[0]} OUTPUT_FOLDER")
    run(Path(sys.argv[1]))
