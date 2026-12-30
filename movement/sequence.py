"""Opt-in continuous timeline. All editing state stays outside the portable clip."""

import time
from pathlib import Path

import numpy as np

from . import rig as g
from .evaluate import evaluate
from .format import resample, rows
from .motor import step
from .stride import plan, schedule


def layers(x, spec, props):
    from .compose import author

    hands = []
    for layer in spec.get("layers", []):
        s = {"left": -1, "right": 1}[layer["side"]]
        j = 7 if s < 0 else 33
        a, b = layer["start"], layer["end"]
        if not 0 <= a < b <= x.t[-1] or (b - a) * x.hz < 1:
            raise ValueError("Layer outside timeline")
        if layer["kind"] == "wave":
            event = dict(
                kind="wave",
                side=layer["side"],
                at=a,
                duration=b - a,
                cycles=layer.get("cycles", 1),
                size=layer.get("size", 0.96),
            )
            wave = author(dict(label="sequence", seconds=float(x.t[-1]), events=[event]))
            z = resample(wave["poses"], x.t / x.t[-1])
            _, D = g.unpack(z[:, :3], z[:, 3:])
            weight = step(x.t, a, a + 0.21) - step(x.t, b - 0.21, b)
            for k in range(j - 1, j + 18):
                x.D[k] = g.blend(x.D[k], x.D[3] @ g.tr(D[3]) @ D[k], weight)
        elif layer["kind"] == "pin":
            goal = np.broadcast_to(layer["xyz"], (x.n, 3))
            if "prop" in layer:
                obj = np.array(props[layer["prop"]]["xyz_xyzw"])
                goal = obj[:, :3] + g.R.from_quat(obj[:, 3:]).apply(goal)
            weight = step(x.t, a - 0.14, a) - step(x.t, b, b + 0.14)
            x.p = g.chain(x.root, x.D)
            x.solveArm(s, goal, x.V(s * 0.4, -1, -0.4), x.D[j], x.D[j + 1], x.D[j + 2], weight, soft=0)
            i, k = np.searchsorted(x.t, [a, b])
            hands.append((j + 2, int(i), int(k), goal[i:k]))
        else:
            raise ValueError("Use wave or pin")
    return hands


def candidate(spec, base, variant):
    fps, spans = schedule(spec)
    x, legs, yaw, beat, v = plan(spec, spans, fps, variant)
    props = {}
    joins = []
    cuts = [round(a * fps) for a, *_ in spans[1:]]
    from scipy.ndimage import gaussian_filter1d

    # Anticipate the reach ceiling so it doesn't introduce an abrupt pelvis
    # correction on the first constrained frame.
    ceiling = x.root[:, 1].copy()
    for leg, j in zip(legs, (69, 83)):
        delta = g.mv(x.D[1], g.vec(j))
        offset = (x.root + delta - leg["ankle"])[:, [0, 2]]
        reach = g.mag(g.vec(j + 1)) + g.mag(g.vec(j + 2)) - 0.006
        ceiling = np.minimum(
            ceiling,
            leg["ankle"][:, 1] - delta[:, 1] + np.sqrt(np.maximum(0, reach**2 - g.mag(offset) ** 2)),
        )
    correction = x.root[:, 1] - ceiling

    def blur(values):
        if spec.get("loop"):
            y = gaussian_filter1d(values[:-1], 0.046 * fps, mode="wrap")
            return np.r_[y, y[0]]
        return gaussian_filter1d(values, 0.046 * fps)

    x.root[:, 1] -= blur(correction**4) ** 0.25
    x.feet(
        *(leg["ankle"] for leg in legs),
        angs=[(leg["pitch"], leg["yaw"], 0) for leg in legs],
        poles=[0.5 * (leg["yaw"] + yaw) - 0.31 * x.hip[1] for leg in legs],
    )
    if any("clip" in span[-1] for span in spans):
        from .transition import insert

        joins, props = insert(x, legs, spans, base, variant, spec)
    hands = layers(x, spec, props)
    root, q = x.finish()
    track = dict(
        duration=float(x.t[-1]), poses=rows(np.c_[root, q.reshape(x.n, -1)]), controller="sequence"
    )
    if props:
        track["props"] = props
    contacts = np.stack([np.where(l["down"], l["point"], -1) for l in legs], 1)
    for constraint in spec.get("contacts", []):
        c = contacts[:, {"left": 0, "right": 1}[constraint["side"]]]
        if not 0 <= constraint["start"] < constraint["end"] <= track["duration"]:
            raise ValueError("Contact outside timeline")
        mask = (x.t >= constraint["start"]) & (x.t <= constraint["end"])
        if not mask.any() or (c[mask] < 0).any():
            raise ValueError(f"Unsupported plant over {constraint}, change timing or initial support")
    end = spans[-1][-1]["kind"]
    metrics = evaluate(
        track,
        contacts,
        cuts,
        None if "clip" in spans[-1][-1] else yaw[-1],
        end in ("idle", "settle", "brake"),
        hands,
        spec.get("loop", False),
    )
    metrics.update(joins=joins, actions=spec["actions"], phase_steps=rows(beat), speedTarget=rows(v))
    return track, metrics


def generate(spec, base=Path(".")):
    start = time.perf_counter()
    if not isinstance(spec, dict):
        raise ValueError("Expected a sequence object")
    schedule(spec)
    trials = []
    best = None
    for variant in range(4):
        try:
            track, m = candidate(spec, base, variant)
        except ValueError as error:
            if not str(error).startswith(("No compatible support", "Unsupported plant")):
                raise
            trials.append(dict(variant=variant, rejected=str(error)))
            continue
        score = sum(
            e["root_m_s"] + e["major_m_s"] + 0.05 * e["angular_rad_s"]
            for e in m["events"]
            if e["frame"] in m["cuts"]
        )
        score += 0.001 * m["rootJerk_m_s3"]["value"] + m["balance_m"]["value"]
        from .check import measure

        warnings = measure(track)["found"] if len(track["poses"]) >= 9 else []
        m["checker"] = warnings
        trials.append(dict(variant=variant, score=score, failures=m["failures"], warnings=len(warnings)))
        key = (len(m["failures"]), len(warnings), score)
        if best is None or key < best[0]:
            best = key, track, m, variant
    if best is None:
        raise ValueError(trials[0]["rejected"])
    _, track, m, variant = best
    m.update(
        selected=variant,
        trials=trials,
        generationSeconds=time.perf_counter() - start,
    )
    if m["failures"]:
        track["controller"] = "sequence-diagnostic"
    return track, m
