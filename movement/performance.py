"""Optional actor and environment pass on the sequence planner's own samples."""

import time
from pathlib import Path

import numpy as np

from . import rig as g
from .check import runs
from .condition import SIDES, cadence_scale, initial, remember
from .evaluate import evaluate
from .format import rows
from .interactions import cross, gate, inspect, interact, terrain
from .motor import step
from .sequence import layers
from .stride import plan, schedule


def damp(signal, dt, tau):
    out = signal.copy()
    alpha = -np.expm1(-dt / tau)
    for i in range(1, len(signal)):
        out[i] = out[i - 1] + alpha * (signal[i] - out[i - 1])
    return out


def pose(x, legs, v, yaw, beat, state, opts, tasks, touch, crouch):
    t = x.t
    dt = 1 / x.hz
    a = np.gradient(v, dt)
    fatigue = state["fatigue"]
    effort = state["effort"]
    breath = np.sin(state["phase"]) * (0.004 + 0.009 * fatigue + 0.009 * effort)
    load = state["kg"] / 30
    readiness = state["alertness"]
    urgency = state["urgency"]
    skill = state["experience"]
    confidence = state["confidence"]
    aggression = state["aggression"]
    secondary = opts.get("secondary", True)
    moving = step(v, 0, 1)
    # Move the toe-off and heel strike inside the affected stance, keeping anchors fixed.
    for k, l in enumerate(legs):
        injury = state[SIDES[k]]
        warp = t.copy()
        for i, j in runs(l["down"]):
            if j - i < 4 or i == 0 or j == len(t):
                continue
            trim = (j - i) * dt * 0.17 * injury[(i + j) // 2]
            if trim:
                lo = max(0, i - round(0.15 * x.hz))
                hi = min(len(t) - 1, j + round(0.15 * x.hz))
                warp[lo : hi + 1] = np.interp(
                    t[lo : hi + 1],
                    [t[lo], t[i] + (0 if t[i] == touch else trim), t[j - 1] - trim, t[hi]],
                    [t[lo], t[i], t[j - 1], t[hi]],
                )
        for key in ("pitch", "yaw"):
            l[key] = np.interp(warp, t, l[key])
        l["ankle"] = np.stack([np.interp(warp, t, c) for c in l["ankle"].T], 1)
        l["down"] = np.interp(warp, t, l["down"].astype(float)) > 0.999
        l["point"] = np.where(l["pitch"] > 1e-5, 2, 0)
    limp = damp(state["left"] - state["right"], dt, 0.09)
    x.root += g.mv(g.turn(y=yaw), g.X) * (0.032 * limp)[:, None]
    braking = np.clip(-np.interp(t + 0.11, t, a) / 5, 0, 1)
    drive = np.clip(a / 5, -1, 1)
    x.root[:, 1] += (
        breath
        - 0.032 * fatigue
        - 0.018 * load
        - 0.045 * braking * (0.5 + urgency)
        - 0.025 * abs(limp) * moving
    )
    lean = (
        8 * fatigue
        + 6 * effort
        + 8 * load
        + 6 * aggression
        - 3 * confidence
        + drive * 5
        - braking * (4 + 7 * urgency)
    )
    airborne = t * 0
    if touch is not None:
        airborne = gate(t, touch - 0.48, touch - 0.29, 0.30)
    lean += 46 * crouch + 14 * airborne
    for i in np.flatnonzero((v[1:] < 1e-6) & (v[:-1] >= 1e-6)) + 1:
        if crouch[i] > 0.01:
            continue
        tail = np.maximum(0, t - t[i])
        settle = step(t, t[i] - 0.18, t[i] + 0.1) * np.exp(
            -tail / (0.22 + 0.45 * urgency[i] + 0.6 * fatigue[i])
        )
        lean += (2 + urgency[i] * 7 + fatigue[i] * 4) * settle
        x.root[:, 1] -= 0.017 * settle
    for i in np.flatnonzero((v[1:] > 0) & (v[:-1] == 0)):
        prep = gate(t, t[i] - 0.09, t[i], 0.18)
        x.root[:, 1] -= 0.018 * prep * (1 - confidence)
        lean += prep * (2 + urgency * 4)
    if touch is not None:
        impact = step(t, touch, touch + 0.14) * np.exp(
            -np.maximum(0, t - touch - 0.14) / (0.25 + 0.38 * fatigue)
        )
        x.root[:, 1] -= 0.058 * impact
        lean += 16 * impact
    lead = 0.09 + 0.16 * float(np.mean(readiness))
    gaze = np.interp(t + lead, t, yaw) - yaw + readiness * 5 * np.sin(3 * t)
    turn = t * 0
    gazeTasks = list(tasks)
    current = initial(opts).get("gaze")
    start = 0
    for event in sorted(
        [e for e in opts.get("events", []) if "gaze" in e],
        key=lambda e: touch if e["at"] == "touchdown" else e["at"],
    ):
        end = touch if event["at"] == "touchdown" else event["at"]
        if current:
            gazeTasks.append(dict(kind="look", target=current, start=start, end=end))
        current, start = event["gaze"], end
    if current:
        gazeTasks.append(dict(kind="look", target=current, start=start, end=t[-1]))
    for task in gazeTasks:
        if task["kind"] == "look":
            target = opts["objects"][task["target"]]
            offset = (
                np.asarray(target["xyz"])
                + t[:, None] * np.asarray(target.get("velocity", [0, 0, 0]))
                - x.root
            )
            direction = g.wrap(np.degrees(np.arctan2(offset[:, 0], offset[:, 2])) - yaw)
            start, end = task["start"], task["end"]
            gaze = gaze * (1 - gate(t, start - lead, end, 0.35)) + np.clip(direction, -122, 122) * gate(
                t, start - lead, end, 0.35
            )
            turn += np.clip(direction, -56, 56) * gate(t, start, end, 0.35)
        elif task["kind"] == "cover":
            x.root[:, 1] -= 0.14 * gate(t, task["start"], task["end"])
    x.D[1] = x.D[1] @ g.turn(lean * 0.23, turn * 0.26)
    for j, f in [(2, 0.55), (3, 1)]:
        x.D[j] = x.D[j] @ g.turn((lean + breath * 160) * f, turn * f, limp * 5 * f)
    x.D[4] = g.turn(0.45 * lean, yaw + turn * 0.55 + gaze * 0.45)
    x.D[5] = g.turn(0.2 * lean + fatigue * 4, yaw + gaze)
    lag = damp(drive, dt, 0.115) - drive
    for side, j in [(-1, 7), (1, 33)]:
        busy = state["busyLeft" if side < 0 else "busyRight"]
        correction = (1 - skill) * np.sin(beat * np.pi) * braking * 7
        swing = 1 - 0.3 * fatigue - 0.28 * load + 0.09 * aggression - 0.1 * skill
        x.D[j - 1] = x.D[3] @ g.turn(0, 0, side * lag * 4 if secondary else 0)
        for k in range(j, j + 3):
            relax = g.turn(6 if k == j else -10, yaw - side * 14, -side * 12)
            mat = g.blend(relax, x.D[k], swing)
            extra = (lag * (k - j + 1) * 4 + breath * 100) if secondary else 0
            mat = mat @ g.turn(fatigue * 9 + correction + extra)
            if touch is not None:
                # Reach forward with the free arm, trail the pushing arm, then
                # open both elbows clear of the knees during impact absorption.
                reach = (-40 if k == j else -75) if side < 0 else (32 if k == j else 12)
                fan = gate(t, touch - 0.25, touch + 0.1, 0.32)
                mat = mat @ g.turn(reach * airborne, 0, side * (25 * fan + 12 * airborne))

            old = x.D[k]
            x.D[k] = g.blend(mat, g.turn(-21 if k == j else -76, yaw, -side * 10), busy)
            if k == j + 2:
                g.carry_digits(x.D, k, old)
        if secondary:
            x.fingers(side, 0.18 + 0.27 * moving + 0.09 * damp(abs(drive), dt, 0.18) + 0.28 * busy)
    return lead


def take(spec, opts, variant, repair):
    fps, spans = schedule(spec)
    if spec.get("loop") or any("clip" in s[-1] for s in spans):
        raise ValueError("Performance currently requires non-looping procedural actions")
    x, legs, yaw, beat, v = plan(spec, spans, fps, variant, cadence_scale(initial(opts)))
    objects = opts.get("objects", {})
    tasks = list(opts.get("tasks", []))
    touch = None
    crouch = x.t * 0
    height = terrain(objects, x, legs)
    for task in list(tasks):
        if not 0 <= task["start"] < task["end"] <= x.t[-1]:
            raise ValueError("Invalid task window")
        if task["kind"] in ("vault", "mantle"):
            touch, crouch, support = cross(x, legs, opts, task, repair)
            tasks.append(support)
        if task["kind"] in ("brace", "door", "pickup", "cover"):
            a, b = task["start"], task["end"]
            target = objects[task["target"]]["xyz"]
            approach = gate(x.t, a, b, 0.45)
            offset = np.clip(target[2] - x.root[:, 2] - 0.34, 0, 0.055 + 0.035 * repair)
            x.root[:, 2] += approach * offset
    state, memory = remember(opts, x, v, touch)
    lead = pose(x, legs, v, yaw, beat, state, opts, tasks, touch, crouch)
    x.feet(
        *(l["ankle"] for l in legs),
        angs=[(l["pitch"], l["yaw"], 0) for l in legs],
        poles=[0.5 * (l["yaw"] + yaw) - 0.31 * x.hip[1] for l in legs],
    )
    memory["targets"] = [task for task in tasks if task["kind"] == "look"]
    hands = layers(x, spec, {})
    pins, props, grips = interact(x, opts, tasks, state, repair)
    root, q = x.finish()
    track = dict(
        duration=float(x.t[-1]), poses=rows(np.c_[root, q.reshape(x.n, -1)]), controller="performance"
    )
    if props:
        track["props"] = props
    contacts = np.stack([np.where(l["down"], l["point"], -1) for l in legs], 1)
    for c in spec.get("contacts", []):
        mask = (x.t >= c["start"]) & (x.t <= c["end"])
        if not mask.any() or (contacts[mask, SIDES.index(c["side"])] < 0).any():
            raise ValueError("Required plant conflicts with task")
    m = evaluate(track, contacts, [round(s[0] * fps) for s in spans[1:]], hands=hands)
    review = inspect(track, legs, pins, height, objects)
    m["failures"] = [e for e in m["failures"] if e[0] != "penetration_m"] + review["failures"]
    m.update(
        performance=review,
        actions=spec["actions"],
        phase_steps=rows(beat),
        speedTarget=rows(v),
        memory=memory,
        grips=grips,
        touchdown=touch,
        gazeLead_s=lead,
        objects=objects,
    )
    return track, m


def generate(spec, base=Path(".")):
    start = time.perf_counter()
    spec = spec.copy()
    opts = spec.pop("performance", None)
    if not opts:
        from .sequence import generate as neutral

        return neutral(spec, base)
    if set(opts) - set("preset actor resume events tasks secondary objects".split()):
        raise ValueError("Unknown performance control")
    from .check import measure

    best = None
    log = []
    for repair in range(4):
        for variant in range(4):
            track, m = take(spec, opts, variant, repair)
            errors = m["failures"]
            warnings = measure(track)["found"] if len(track["poses"]) >= 9 else []
            m["checker"] = warnings
            score = (
                len(errors),
                len(warnings),
                sum(p["m"] for p in m["performance"]["palms"]),
                m["rootJerk_m_s3"]["value"],
            )
            accepted = best is None or score < best[0]
            log.append(
                dict(round=repair, variant=variant, score=score, accepted=accepted, errors=errors)
            )
            if accepted:
                best = score, track, m
            if not errors and not warnings:
                break
        if not best[0][0] or (repair and not any(e["accepted"] for e in log if e["round"] == repair)):
            break
    _, track, m = best
    for grip in m["grips"]:
        if grip["end"] >= track["duration"]:
            occupied = m["memory"]["resume"].setdefault("occupied", [])
            if grip["hand"] not in occupied:
                occupied.append(grip["hand"])
    m.update(trials=log, generationSeconds=time.perf_counter() - start)
    if m["failures"]:
        track["controller"] = "performance-diagnostic"
    return track, m
