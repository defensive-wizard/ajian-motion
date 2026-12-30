"""World-space contacts for forward (+Z) fixtures. Distances are metres."""

import numpy as np

from . import rig as g
from .check import runs, soles
from .condition import SIDES
from .format import rows
from .motor import handBasis, pose2wrist, step


def gate(t, a, b, r=0.24):
    return step(t, a - r, a) - step(t, b, b + r)


def terrain(objects, x, legs):
    t = x.t

    def height(z):
        y = z * 0.0
        for obj in objects.values():
            if obj.get("platform"):
                y += obj["size"][1] * (abs(z - obj["xyz"][2]) <= obj["size"][2] / 2)
            if obj["type"] == "step":
                y += obj["rise"] * (z >= obj["z"])
            if obj["type"] == "slope":
                y += obj["grade"] * z
        return y

    for obj in objects.values():
        if obj["type"] == "slope":
            if abs(obj["grade"]) > 0.25:
                raise ValueError("Slope exceeds 25 percent grade")
            angle = -np.degrees(np.arctan(obj["grade"]))
            R = g.turn(angle)
            x.root[:] = x.root @ R.T
            for l in legs:
                l["ankle"][:] = l["ankle"] @ R.T
                l["pitch"] += angle
        if obj["type"] == "step":
            h, z = obj["rise"], obj["z"]
            if not 0 < h <= 0.18:
                raise ValueError("Step rise must be within 0–0.18 m")
            x.root[:, 1] += h * step(x.root[:, 2], z - 0.36, z + 0.36)
            for l in legs:
                ankle = l["ankle"]
                for a, b in runs(~l["down"]):
                    if ankle[max(0, a - 1), 2] < z <= ankle[min(len(t) - 1, b), 2]:
                        if ankle[a, 2] + 0.17 >= z or ankle[b - 1, 2] - 0.05 < z:
                            raise ValueError(f"Step edge under planted foot at {t[a]:.3f}s")
                        clear = np.searchsorted(ankle[a:b, 2], z - 0.17) + a
                        ankle[:, 1] += h * step(t, t[a - 1], t[clear])
                        break
                else:
                    raise ValueError("Step outside path")
    return height


def cross(x, legs, opts, task, repair):
    obj = opts["objects"][task["target"]]
    a, b = task["start"], task["end"]
    t = x.t
    i = round(a * x.hz)
    z0 = x.root[i, 2]
    w, h, d = obj["size"]
    center = obj["xyz"][2]
    distance = task["distance"]
    mantle = task["kind"] == "mantle"
    if not 0.25 <= h <= 0.68 or w < 0.46 or b - a < 0.55:
        raise ValueError("Obstacle dimensions or crossing time infeasible")
    if not 0.33 <= center - d / 2 - z0 <= 0.65:
        raise ValueError("Insufficient takeoff room or obstacle out of reach")
    landing = z0 + distance
    if mantle:
        if not center - d / 2 + 0.2 < landing < center + d / 2 - 0.2:
            raise ValueError("Mantle landing requires platform depth")
    elif landing < center + d / 2 + 0.25:
        raise ValueError("Insufficient landing clearance")
    for key, o in opts["objects"].items():
        if (
            key != task["target"]
            and o["type"] == "box"
            and abs(o["xyz"][2] - landing) < o["size"][2] / 2 + 0.24
            and abs(o["xyz"][0]) < o["size"][0] / 2 + 0.16
        ):
            raise ValueError(f"Blocked landing by {key}")
    u = step(t, a, b)
    x.root[:, 2] += distance * u
    from scipy.interpolate import CubicHermiteSpline

    # Match velocity through lift-off and touchdown, then absorb at the hip.
    land = h if mantle else 0
    peak = land + 0.055 if mantle else 0.32
    mid = a + 0.55 * (b - a)
    times = [a - 0.72, a - 0.016, a + 0.18, mid, b, b + 0.12, b + 0.6]
    y = [0, -0.268, 0.08 if mantle else -0.025, peak, land, land - 0.065, land]
    x.root[:, 1] += CubicHermiteSpline(
        times, y, [0, 0, 2.75 if mantle else 2.05, 0, -0.45 if mantle else -1.2, 0, 0]
    )(np.clip(t, times[0], times[-1]))
    crouch = gate(t, a - 0.08, a + 0.11, 0.36)
    for side, l in enumerate(legs):
        end = round((b + 0.105 * side) * x.hz) / x.hz
        start = a + 0.04 * side
        advance = step(t, start, end)
        l["ankle"][:, 2] += distance * advance
        l["ankle"][:, 1] += (h + 0.075 + 0.04 * repair) * step(
            t, start, start + 0.44 * (end - start)
        ) - (0.075 + 0.04 * repair + (0 if mantle else h)) * step(t, start + 0.69 * (end - start), end)
        l["down"][(t > start) & (t < end)] = False
    touch = t[np.flatnonzero((t > (a + b) / 2) & legs[0]["down"])[0]]
    return (
        float(touch),
        crouch,
        dict(
            kind="support",
            side="right",
            start=a - 0.06,
            end=a + 0.049,
            target=task["target"],
            xyz=[0.17, h + 0.012, center - d / 2 + 0.025],
        ),
    )


def interact(x, opts, tasks, state, repair):
    t = x.t
    pins = []
    props = {}
    log = []
    for task in tasks:
        kind = task["kind"]
        if kind in ("vault", "mantle", "look"):
            continue
        if kind not in ("brace", "cover", "door", "pickup", "support"):
            raise ValueError(f"Unsupported task {kind}")
        obj = opts["objects"][task["target"]]
        a, b = task["start"], task["end"]
        active = (t >= a) & (t <= b)
        s = SIDES.index(task["side"]) * 2 - 1
        j = 7 if s < 0 else 33
        busy = state["busyLeft" if s < 0 else "busyRight"]
        if busy[active].any():
            raise ValueError(f"{task['side']} hand occupied")
        goal = np.tile(np.array(task.get("xyz", obj["xyz"]), float), (x.n, 1))
        if "velocity" in obj:
            goal += (t - a)[:, None] * np.array(obj["velocity"])
        if kind == "door":
            pivot = np.asarray(obj["hinge"])
            goal = pivot + g.mv(g.turn(y=obj["degrees"] * step(t, a, b)), goal - pivot)
        if kind == "pickup":
            carry = x.root + g.mv(x.D[1], [s * 0.25, 0.19, 0.31])
            goal += step(t, a, a + 0.5)[:, None] * (carry - goal)
            goal[t > b] = goal[np.flatnonzero(active)[-1]]
        if kind in ("pickup", "door"):
            props[task["target"]] = dict(
                shape="sphere",
                parameter=0.045,
                xyz_xyzw=rows(np.c_[goal, np.tile([0, 0, 0, 1], (x.n, 1))]),
            )
        palm = handBasis(j + 2, [0, 0, 1] if kind == "support" else [0, 1, 0], [s, 0, 0])
        palm = np.broadcast_to(palm, (x.n, 3, 3))
        wrist = pose2wrist(j + 2, goal, palm)
        weight = gate(t, a, b, 0.28 if kind != "support" else 0.32)
        x.p = g.chain(x.root, x.D)
        if kind in ("brace", "cover"):
            wrist[:, 2] -= 0.12 * (1 - weight)
        old = x.D[j + 2].copy()
        x.solveArm(
            s,
            wrist,
            x.V(s * 0.62, -1, -0.28),
            x.D[j],
            x.D[j + 1],
            palm,
            weight,
            soft=0.012 if kind == "support" else 0,
        )
        # Unwrap the palm approach across the pi branch before easing grip.
        relative = g.R.from_matrix(g.tr(old) @ palm).as_quat()
        relative[1:] *= np.where(g.dot(relative[:-1], relative[1:]) < 0, -1, 1).cumprod()[:, None]
        if relative[np.flatnonzero(active)[0], 3] < 0:
            relative *= -1
        angle = 2 * np.arctan2(g.mag(relative[:, :3]), relative[:, 3])
        x.D[j + 2] = (
            old @ g.R.from_rotvec(g.unit(relative[:, :3]) * (angle * weight)[:, None]).as_matrix()
        )
        g.carry_digits(x.D, j + 2, old)
        if kind in ("pickup", "door"):
            x.fingers(s, 0.22 + 0.58 * weight)
        pins.append((j + 2, goal, active, task["target"]))
        log.append(dict(hand=task["side"], target=task["target"], start=a, end=b))
    return pins, props, log


def inspect(track, legs, pins, height, objects):
    z = np.array(track["poses"])
    t = np.linspace(0, track["duration"], len(z))
    p, D = g.unpack(z[:, :3], z[:, 3:])
    points = soles(p, D)
    gap = points[:, :, 1] - height(points[:, :, 2])
    failures = []

    def peak(a):
        i = int(np.argmax(a))
        return dict(m=float(a[i]), at=float(t[i]))

    dip = peak(np.maximum(0, -gap.min(1)))
    if dip["m"] > 0.01:
        failures.append(["surface penetration", dip])
    errors = []
    stance = {}
    for s, l in enumerate(legs):
        stance[SIDES[s]] = float(np.sum(l["down"][:-1]) * (t[1] - t[0]))
        for k in (0, 1, 2):
            for a, b in runs(l["down"] & (l["point"] == k)):
                q = points[a:b, 3 * s + k]
                drift = g.mag(q - q[0])
                errors.append(
                    dict(
                        side=SIDES[s],
                        point=k,
                        drift=float(max(drift)),
                        gap=float(max(abs(gap[a:b, 3 * s + k]))),
                        at=float(t[a + drift.argmax()]),
                    )
                )
    for e in errors:
        if max(e["drift"], e["gap"]) > 0.02:
            failures.append(["missed foot contact", e])
    palms = []
    for j, goal, mask, name in pins:
        e = peak(g.mag(g.palm(p, j) - goal) * mask)
        palms.append(dict(target=name, **e))
        if e["m"] > 0.02:
            failures.append([f"{name} beyond palm reach", e])
    collisions = []
    # Sample along each major bone as well as the sole points.
    body = np.concatenate(
        [points]
        + [
            p[g.par[j]][:, None] + np.linspace(0.1, 1, 10)[None, :, None] * (p[j] - p[g.par[j]])[:, None]
            for j in (2, 3, 4, 5, 7, 8, 9, 33, 34, 35, 70, 71, 84, 85)
        ],
        axis=1,
    )
    for name, o in objects.items():
        if o["type"] == "box":
            size = np.array(o["size"])
            center = np.array(o["xyz"]) + [0, size[1] / 2, 0]
            inside = (abs(body - center) < size / 2 - 0.001).all(2).any(1)
        elif o["type"] == "wall":
            inside = (body[:, :, 2] > o["xyz"][2] + 0.003).any(1)
        else:
            continue
        if inside.any():
            collisions.append([name, float(t[inside.argmax()])])
    failures.extend(["intersection", c] for c in collisions)
    return dict(
        stance_s=stance,
        plants=errors,
        palms=palms,
        penetration=dip,
        intersections=collisions,
        failures=failures,
    )
