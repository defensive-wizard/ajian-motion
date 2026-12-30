"""Matched comparison for examples/continuity/locomotion.json only."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.integrate import cumulative_trapezoid

from movement import rig as g
from movement.actor import universal
from movement.format import dump, gait, read, resample, rows
from movement.motor import step


def baseline(folder, fps=60):
    spec = read("examples/continuity/locomotion.json")
    folder.mkdir(parents=True, exist_ok=True)
    actor = universal(1.5, spec["seed"], 60)
    actor.spine(0, 0.89, 0, (2, 0, 0), (2, 0, 0), (2, 0, 0), (1, 0, 0))
    actor.planted()
    for side in [-1, 1]:
        actor.free(side)
    root, q = actor.finish()
    sources = {
        "idle": dict(duration=1.5, poses=rows(np.c_[root, q.reshape(len(q), -1)])),
        "walk": gait("walk", 1.4, 2.5),
        "run": gait("run", 3.4, 3.5),
    }
    for key, src in sources.items():
        dump(folder / (key + ".json"), src)
    start = 0
    out = None
    for a in spec["actions"]:
        kind = a["kind"]
        n = round((a["end"] - start) * fps)
        pad = round(0.2 * fps)
        t = np.arange(n + pad + 1) / fps
        src = sources.get(kind, sources["run" if kind == "brake" else "idle"])
        if kind in ("walk", "run", "brake"):
            v0, v1 = {"walk": (0, 1.4), "run": (1.4, 3.4), "brake": (3.4, 0)}[kind]
            seconds = cumulative_trapezoid(
                v0 + (v1 - v0) * step(t, 0, a.get("ramp", 1.5)), t, initial=0
            ) / max(v0, v1)
        else:
            seconds = t
        x = resample(src["poses"], seconds / src["duration"])
        q = x[:, 3:].reshape(-1, 51, 4)
        if kind in ("turn", "settle"):
            q[:, 0] = (
                g.R.from_matrix(g.turn(y=180 * step(t, 0, 1.5) if kind == "turn" else t * 0 + 180))
                * g.R.from_quat(q[:, 0])
            ).as_quat()
        i = round(start * fps)
        if i:
            x[:, [0, 2]] += out[i, [0, 2]] - x[0, [0, 2]]
            u = np.linspace(0, 1, pad + 1)[:, None]
            prev = out[i:]
            x[: pad + 1, :3] = prev[:, :3] * (1 - u) + x[: pad + 1, :3] * u
            qa = g.R.from_quat(prev[:, 3:].reshape(-1, 4))
            qb = g.R.from_quat(q[: pad + 1].reshape(-1, 4))
            q[: pad + 1] = (
                (qa * g.R.from_rotvec((qa.inv() * qb).as_rotvec() * u.repeat(51, axis=0)))
                .as_quat()
                .reshape(-1, 51, 4)
            )
            out = np.vstack((out[:i], x))
        else:
            out = x
        start = a["end"]
    out = out[:-pad]
    dump(
        folder / "before.json",
        dict(
            duration=start,
            poses=rows(resample(out, np.linspace(0, 1, len(out)))),
            controller="comparison-200ms",
        ),
    )


if __name__ == "__main__":
    baseline(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 60)
