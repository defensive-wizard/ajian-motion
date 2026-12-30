"""Plan a shared step clock, stationary world anchors and rolling contact points."""

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.ndimage import gaussian_filter1d

from . import rig as g
from .actor import universal
from .locomotion import cadence
from .motor import step


def schedule(spec):
    unknown = set(spec) - set(
        "fps seed actions loop support windows layers contacts".split()
    )
    if unknown:
        raise ValueError(f"Unknown sequence fields {unknown}")
    fps = spec.get("fps", 60)
    if fps not in (30, 60) or spec.get("support", "left") not in ("left", "right"):
        raise ValueError("Use 30 or 60 fps and left or right support")
    actions = spec["actions"]
    if not actions or not 0.1 <= actions[-1]["end"] <= 30:
        raise ValueError("Supply 0.1 to 30 seconds of actions")
    start = speed = yaw = 0
    spans = []
    for a in actions:
        unknown = set(a) - set("kind end speed heading ramp clip in flex".split())
        if unknown:
            raise ValueError(f"Unknown action fields {unknown}")
        kind = a["kind"]
        if "clip" in a and kind not in ("clip", "jump", "land"):
            raise ValueError("Use kind clip for imported actions")
        if ("flex" in a or "in" in a) and "clip" not in a:
            raise ValueError("Source trims require clip")
        if kind not in ("idle", "walk", "run", "brake", "turn", "settle", "clip", "jump", "land"):
            raise ValueError(f"Unsupported action {kind}")
        end = round(a["end"] * fps) / fps
        dt = end - start
        target = a.get("speed", {"walk": 1.4, "run": 3.4}.get(kind, 0))
        heading = a.get("heading", yaw)
        if not np.isfinite([target, heading]).all() or not 0 <= target <= 4.05:
            raise ValueError("Speed must be 0–4.05 m/s and heading finite")
        if (kind in ("walk", "run")) != (target > 0):
            raise ValueError("Use positive speeds only for walk/run")
        if kind in ("jump", "land", "clip") and "clip" not in a:
            raise ValueError(f"{kind} requires an annotated or inferable clip")
        if heading != yaw and kind != "turn":
            raise ValueError("Use a turn for heading changes")
        if kind == "brake" and not speed:
            raise ValueError("Brake requires incoming motion")
        if kind == "turn" and (heading == yaw or speed):
            raise ValueError("Brake first and specify a new heading")
        if speed and kind in ("idle", "settle"):
            raise ValueError("Insert a brake before resting")
        minimum = max(
            3 / fps,
            abs(heading - yaw) / 180,
            abs(target - speed) / 4 if kind not in ("clip", "jump", "land") else 0,
        )
        ramp = a.get("ramp", dt if kind == "brake" else min(dt, max(minimum, 0.85)))
        if dt + 1e-8 < minimum or not minimum - 1e-8 <= ramp <= dt + 1e-8:
            raise ValueError(
                f"{kind} at {start:g}s needs at least {np.ceil(minimum * fps) / fps:.3f}s, end >= {start + np.ceil(minimum * fps) / fps:.3f}s and ramp within window"
            )
        spans.append((start, end, speed, target, yaw, heading, ramp, a))
        start, speed, yaw = end, target, heading
    if spec.get("loop") and (
        len(actions) != 1 or actions[0]["kind"] not in ("walk", "run") or "clip" in actions[0]
    ):
        raise ValueError("Loop requires a single procedural walk or run")
    if spec.get("loop") and spec.get("layers"):
        raise ValueError("Cyclic layers require a matched wrap")
    return fps, spans


def plan(spec, spans, fps, variant, cadence_scale=1.0):
    loop = spec.get("loop", False)
    duration = spans[-1][1]
    x = universal(duration, spec.get("seed", 342), fps)
    t = x.t
    v = t * 0
    yaw = t * 0
    turn = t * 0
    brake = t * 0
    for a, b, v0, v1, h0, h1, ramp, event in spans:
        if loop:
            v[:] = v1
        else:
            v += (v1 - v0) * step(t, a, a + ramp)
        if h1 != h0:
            yaw += (h1 - h0) * step(t, a, b)
            turn += step(t, a, a + 0.15) - step(t, b - 0.24, b - 0.04)
        if event["kind"] == "brake":
            brake += np.sin(np.pi * np.clip((t - a) / (b - a), 0, 1)) ** 2
    run = step(v, 1.45, 2.75)
    rate = np.array([cadence(s, False) for s in v]) * (1 - run) + cadence(v, True) * run
    rate *= cadence_scale
    rate = rate * (1 - turn) + 3.45 * turn
    path = cumulative_trapezoid(g.mv(g.turn(y=yaw), g.Z) * v[:, None], t, axis=0, initial=0)
    side = -1 if spec.get("support", "left") == "left" else 1
    # Adjacent moving windows share a clock, including through changes of gait.
    blocks = []
    for a, b, _, _, _, _, _, event in spans:
        if event["kind"] in ("walk", "run", "brake", "turn"):
            if blocks and blocks[-1][1] == a:
                blocks[-1][1] = b
            else:
                blocks.append([a, b])
    beat = t * 0
    activity = t * 0
    anchors = [[], []]
    for a, b in blocks:
        idx = (t >= a) & (t <= b)
        clock = cumulative_trapezoid(rate[idx], t[idx], initial=0)
        count = max(2, round(clock[-1]))
        if loop:
            count = max(2, 2 * round(clock[-1] / 2))
            if abs(count - clock[-1]) > 0.28 * clock[-1]:
                raise ValueError(f"Loop needs about {count / rate[0]:.3f}s for {count} steps")
        if count / (b - a) > 4.6:
            raise ValueError(f"Step block at {a:g}s needs at least {count / 4.6:.3f}s")
        offset = [0, 0.045, -0.045, 0.02][variant]
        clock = clock * count / clock[-1]
        if not loop:
            clock += offset * np.sin(np.pi * clock / count)
        phase = np.interp(t, t[idx], clock)
        if not loop:
            # Bring the oscillator to rest while the closing foot catches up.
            ease = min(0.32, (b - a) / 3)
            phase *= step(t, a - 0.04, a + ease)
            phase += (count - phase) * step(t, b - ease, b - 0.06)
        beat += phase
        activity += 1 if loop else step(t, a - 0.25, a + 0.18) - step(t, b - 0.34, b - 0.035)
        for i in range(-3 if loop else 0, count + (4 if loop else 1)):
            s = side * (-1) ** i
            mid = i * (b - a) / count if loop else np.interp(i, clock, t[idx])
            r = np.interp(mid, t, run)
            half = 0.54 - 0.22 * r

            def at(k):
                return k * (b - a) / count if loop else np.interp(k, clock, t[idx])

            enter, leave = at(i - half), at(i + half)
            angle = np.interp(mid, t, yaw)
            center = np.array([np.interp(mid, t, c) for c in path.T]) if not loop else g.Z * mid * v[0]
            movement = step(np.interp(mid, t, v), 0, 1.4)
            width = (0.085 - 0.03 * movement) * (1 + movement * [0, 0.04, -0.04, 0.02][variant])
            pos = center + g.turn(y=angle) @ np.array([s * width, 0, -0.055 * r])
            anchors[int(s > 0)].append((enter, leave, pos, angle + s * 4, r))
        if not loop:
            for s, items in zip((-1, 1), anchors):
                # The non-support foot starts at rest, then closes on the final step.
                for time, leading in [(a, True), (b, False)]:
                    angle = np.interp(time, t, yaw)
                    pos = (
                        np.array([np.interp(time, t, c) for c in path.T])
                        + g.turn(y=angle) @ g.X * s * 0.085
                    )
                    if leading and s != side:
                        items.insert(len(items) - ((count + 1) // 2), (a, a, pos, angle + s * 4, 0))
                    if not leading and s != side * (-1) ** count:
                        items.append((b - 0.025, b, pos, angle + s * 4, 0))
        side *= (-1) ** count
    legs = []
    for s, items in zip((-1, 1), anchors):
        if not items:
            items = [(0, duration, g.X * s * 0.085, s * 4, 0)]
        legs.append(foot(t, s, items))
    sign = -1 if spec.get("support", "left") == "left" else 1
    phi = np.pi * beat + (np.pi if sign < 0 else 0)
    sway = (0.047 - 0.012 * turn - 0.027 * step(v, 0, 1.45) - 0.009 * run) * np.cos(phi) * activity
    root = path + g.mv(g.turn(y=yaw), g.X) * sway[:, None]
    height = 0.889 - 0.031 * step(v, 0, 1.45) - 0.040 * run - 0.025 * brake - 0.017 * turn
    height += (0.014 - 0.038 * run) * np.cos(2 * phi) * activity
    root[:, 1] = height
    lead = np.interp(t + 0.115, t, yaw) - yaw
    pitch = 2 + 6 * run - 5 * brake
    twist = np.sin(phi) * activity
    x.spine(
        *root.T,
        (pitch, yaw + 7 * twist, 2 * twist),
        (pitch, yaw + lead * 0.22, 0),
        (pitch, yaw + lead * 0.55 - 6 * twist, -2 * twist),
        (1, yaw + lead, 0),
        neck=(2, yaw + 0.8 * lead, 0),
    )
    # World arm swing opposes the advancing leg. Filter angular drive, not positions.
    for s, j in [(-1, 7), (1, 33)]:
        drive = -s * (15 + 17 * run) * activity * np.sin(phi - 0.18)
        if not loop:
            for a, b in blocks:
                tail = np.maximum(0, t - b + 0.275)
                drive += s * 7 * np.exp(-4 * tail) * np.sin(10 * tail) * step(t, b - 0.275, b - 0.12)
        lag = gaussian_filter1d(np.interp(t - 0.065, t, drive), 0.032 * fps)
        if loop:
            lag = -s * (15 + 17 * run) * np.sin(phi - 0.18 - 0.065 * np.pi * count / duration)
        bend = 19 + 61 * run
        x.D[j - 1] = x.D[3]
        x.D[j] = g.turn(5 + drive + 9 * run, yaw - s * 11, -s * 10)
        x.D[j + 1] = g.turn(4 + lag - bend + 9 * run, yaw - s * 22, -s * 20)
        x.D[j + 2] = g.turn(6 + lag * 0.93 - bend + 9 * run, yaw - s * 18, -s * 18)
        x.fingers(s, 0.23 + 0.26 * run)
        if loop:
            for k in range(j + 3, j + 18):
                x.D[k] = x.D[j + 2] @ (x.D[j + 2][0].T @ x.D[k][0])
    return x, legs, yaw, beat, v


def foot(t, s, items):
    pos = np.tile(items[0][2], (len(t), 1))
    angle = t * 0 + items[0][3]
    lift = t * 0
    pitch = t * 0
    contact = np.ones(len(t), bool)
    for (_, off, p, h, r), (on, _, q, k, u) in zip(items, items[1:]):
        if on <= off or np.linalg.norm(q - p) < 1e-6 and h == k:
            continue
        f = np.clip((t - off) / (on - off), 0, 1)
        w = f * f * (3 - 2 * f)
        w += (step(f, 0, 1) - w) * (0.8 - 0.68 * max(r, u))
        pos += w[:, None] * (q - p)
        angle += w * (k - h)
        contact &= ~((t > off) & (t < on))
        stride = min(1, np.linalg.norm(q - p) / 0.85)
        clearance = min(1, (on - off) / 0.3) * (
            0.35 + 0.65 * min(1, np.linalg.norm(q - p) / 0.14 + abs(k - h) / 45)
        )
        power = 1.65 if stride > 0.5 else 3
        lift += (
            clearance
            * (0.063 + 0.107 * max(r, u))
            * np.sin(np.pi * f) ** power
            * (1 + 0.18 * np.cos(np.pi * f))
        )
        pitch += stride * (
            34 * step(t, off - 0.115, off + 0.06)
            - 48 * step(f, 0.2, 0.86)
            + 14 * step(t, on, on + 0.085)
        )
    # Rotate about heel at strike and toe at release, with a flat sole in between.
    heel = np.array([0, -0.073, -0.028])
    toe = g.vec(72 if s < 0 else 86) + [0, -0.023, 0.06]
    # During swing, shift the pivot continuously across the sole. A hard
    # switch at zero pitch would kink the airborne ankle trajectory.
    rigid = (pitch >= 0).astype(float)
    lever = rigid + step(lift, 0.007, 0.035) * (step(pitch, -13, 18) - rigid)
    point = heel + (toe - heel) * lever[:, None]
    ankle = pos + g.mv(g.turn(y=angle), point) - g.mv(g.turn(pitch, angle), point)
    ankle[:, 1] += 0.073 + lift
    return dict(ankle=ankle, pitch=pitch, yaw=angle, down=contact, point=np.where(pitch > 1e-5, 2, 0))
