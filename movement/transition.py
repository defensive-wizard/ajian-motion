"""Clip search, interrupted inertial offsets and world-space contact projection."""

import numpy as np

from . import rig as g
from .check import runs, soles
from .format import read, resample, rows
from .motor import ik, step

WINDOWS = dict(legs=0.14, pelvis=0.20, spine=0.27, arms=0.34, head=0.21)


def infer(z, fps):
    p, D = g.unpack(z[:, :3], z[:, 3:])
    points = soles(p, D).reshape(len(z), 2, 3, 3)
    speed = g.mag(np.gradient(points, axis=0)) * fps
    c = np.full((len(z), 2), -1)
    for foot in range(2):
        active = -1
        for i, (height, rate) in enumerate(zip(points[:, foot, :, 1], speed[:, foot])):
            if active >= 0 and (height[active] > 0.025 or rate[active] > 0.55):
                active = -1
            if active < 0:
                k = np.argmin(height + 0.025 * rate)
                if height[k] < 0.012 and rate[k] < 0.28:
                    active = int(k)
            c[i, foot] = active
    return c


def decay(t, duration):
    u = np.clip(t / duration, 0, 1)
    return 1 - 10 * u**3 + 15 * u**4 - 6 * u**5, duration * (u - 6 * u**3 + 8 * u**4 - 3 * u**5)


def rot(q):
    return g.R.from_quat(q.reshape(-1, 4))


def inertialize(z, i, fps, windows, scale):
    # Use the displayed state, including any earlier residual still in flight.
    if i < 2 or i + 1 >= len(z):
        return
    dt = 1 / fps
    old, prev, new, nxt = z[i - 1], z[i - 2], z[i].copy(), z[i + 1].copy()
    end = min(len(z), i + 1 + int(np.ceil(max(windows.values()) * scale * fps)))
    t = np.arange(end - i) * dt
    a, b = decay(t, min(windows["pelvis"] * scale, (end - i - 1) * dt))
    vel = (old[:3] - prev[:3]) / dt
    z[i:end, :3] += a[:, None] * (old[:3] + vel * dt - new[:3]) + b[:, None] * (
        vel - (nxt[:3] - new[:3]) / dt
    )
    last = rot(old[3:])
    omega = last * rot(prev[3:]).inv()
    incoming = rot(new[3:])
    error = (omega * last * incoming.inv()).as_rotvec()
    # Differentiate the relative rotation in the parent frame.
    relative = (omega * omega * last * rot(nxt[3:]).inv()).as_rotvec()
    # Keep the logarithm on the same branch when an offset crosses pi.
    cross = g.mag(relative - error) > np.pi
    relative[cross] -= 2 * np.pi * g.unit(relative[cross])
    derivative = (relative - error) / dt
    groups = [
        "pelvis"
        if j == 1
        else "legs"
        if j >= 69
        else "spine"
        if j <= 3
        else "head"
        if j <= 5
        else "arms"
        for j in g.ids
    ]
    length = np.minimum([windows[k] * scale for k in groups], (end - i - 1) * dt)
    a, b = decay(t[:, None], length)
    offset = a[..., None] * error + b[..., None] * derivative
    z[i:end, 3:] = (
        (g.R.from_rotvec(offset.reshape(-1, 3)) * rot(z[i:end, 3:])).as_quat().reshape(-1, 204)
    )


def options(event, base, n, fps):
    clip = read(base / event["clip"])
    if clip.get("names", [g.labels[j] for j in g.ids]) != [g.labels[j] for j in g.ids]:
        raise ValueError("Incompatible skeleton")
    frames = round(clip["duration"] * fps)
    if frames < n or len(clip["poses"]) < 2:
        raise ValueError(f"Clip too short, need {n / fps:g}s and two or more poses")
    z = resample(clip["poses"], np.linspace(0, 1, frames + 1))
    if "contacts" in clip:
        raw = np.asarray(clip["contacts"])
        if raw.shape != (len(clip["poses"]), 2) or not np.isin(raw, [-1, 0, 1, 2]).all():
            raise ValueError("Supply one left/right contact pair per source frame")
        c = raw[np.rint(np.linspace(0, len(raw) - 1, len(z))).astype(int)].astype(int)
    else:
        c = infer(z, fps)
    # The action window stays fixed. Flexible source trims consume spare handles.
    center = round(event.get("in", 0) * fps)
    width = round(event.get("flex", 0) * fps)
    if not 0 <= center <= frames - n or width < 0 or width > fps * 0.25:
        raise ValueError("Invalid source trim or flex (0–0.25 s)")
    return [(z, c, k, clip) for k in range(max(0, center - width), min(frames - n, center + width) + 1)]


def cost(left, right, fps):
    z, c, i, _ = left
    u, d, j, _ = right
    a, b = c[i] >= 0, d[j] >= 0
    if (a.any() and b.any() and not (a & b).any()) or a.any() != b.any():
        return None
    p = max(0, i - 1)
    q = min(len(u) - 1, j + 1)
    va = (z[i, :3] - z[p, :3]) * fps
    vb = (u[q, :3] - u[j, :3]) * fps
    ra, rb = rot(z[i, 3:]), rot(u[j, 3:])
    wa = (ra * rot(z[p, 3:]).inv()).as_rotvec() * fps
    wb = (rot(u[q, 3:]) * rb.inv()).as_rotvec() * fps
    h = g.yaw(np.stack([ra[0].as_matrix(), rb[0].as_matrix()]))
    ahead = min(len(u) - j - 1, round(0.25 * fps))
    future = u[j + ahead, :3] - u[j, :3]
    hold = np.count_nonzero((d[j : j + ahead + 1] >= 0) == a) / (2 * (ahead + 1))
    return dict(
        pose=float((ra * rb.inv()).magnitude()[1:].mean() / 0.5),
        angular=float(g.mag(wa - wb).mean() / 5),
        speed=float(abs(g.mag(va) - g.mag(vb)) / 2),
        heading=float(abs(g.wrap(h[1] - h[0])) / 180),
        phase=float(np.mean(a != b)),
        future=float(g.mag(g.turn(y=h[0] - h[1]) @ future - va * ahead / fps) / 0.5),
        contact=1 - hold,
    )


def select(groups, lengths, fps):
    # Dynamic programming over source handles, retaining the best predecessor
    # for every exit. Incompatible changes cannot be bought with a low pose cost.
    paths = [(0, [], [])]
    for i, group in enumerate(groups):
        next_paths = []
        for entry in group:
            choices = []
            for score, path, log in paths:
                if not path:
                    choices.append((0, [entry], []))
                    continue
                z, c, k, src = path[-1]
                exit_frame = k + lengths[i - 1]
                parts = cost((z, c, exit_frame, src), entry, fps)
                if parts is not None:
                    choices.append(
                        (
                            score + sum(parts.values()),
                            path + [entry],
                            log + [dict(exit=exit_frame, entry=entry[2], cost=parts)],
                        )
                    )
            if choices:
                next_paths.append(min(choices, key=lambda e: e[0]))
        if not next_paths:
            raise ValueError(
                f"No compatible support at join {i}, allow source flex or add a landing or step"
            )
        paths = next_paths
    return min(paths, key=lambda e: e[0])[1:]


def insert(x, legs, spans, base, variant, spec):
    fps = x.hz
    root, q = x.finish()
    source = np.c_[root, q.reshape(x.n, -1)]
    contacts = np.stack([np.where(l["down"], l["point"], -1) for l in legs], 1)
    groups = []
    lengths = []
    for a, b, *_, event in spans:
        n = round((b - a) * fps)
        lengths.append(n)
        groups.append(
            options(event, base, n, fps)
            if "clip" in event
            else [(source, contacts, round(a * fps), None)]
        )
    path, log = select(groups, lengths, fps)
    z = source.copy()
    c = contacts.copy()
    props = {}
    cuts = []
    windows = {**WINDOWS, **spec.get("windows", {})}
    if set(windows) != set(WINDOWS) or not all(0.05 <= v <= 0.6 for v in windows.values()):
        raise ValueError("Use group windows in 0.05–0.6 seconds")
    i = 0
    for index, ((u, d, k, clip), n) in enumerate(zip(path, lengths)):
        data = u[k : k + n + 1].copy()
        if i and (clip or path[index - 1][3]):
            cuts.append(i)
        delta = 0
        if clip:
            delta = g.yaw(x.D[1][i : i + 1])[0] - g.yaw(rot(data[:1, 3:7]).as_matrix())[0]
        align = g.turn(y=delta)
        offset = z[i, :3] - align @ data[0, :3]
        offset[1] = 0
        data[:, :3] = data[:, :3] @ align.T + offset
        data[:, 3:7] = (g.R.from_matrix(align) * rot(data[:, 3:7])).as_quat()
        z[i : i + n + 1] = data
        c[i : i + n + 1] = d[k : k + n + 1]
        for name, obj in (clip or {}).get("props", {}).items():
            raw = np.asarray(obj["xyz_xyzw"])
            grid = np.clip((np.arange(x.n) - i + k) / (len(u) - 1), 0, 1)
            xyz = np.stack(
                [np.interp(grid, np.linspace(0, 1, len(raw)), col) for col in raw[:, :3].T], 1
            )
            r = g.Slerp(np.linspace(0, 1, len(raw)), rot(raw[:, 3:]))(grid)
            samples = np.c_[xyz @ align.T + offset, (g.R.from_matrix(align) * r).as_quat()]
            if name in props:
                samples[:i] = props[name]["xyz_xyzw"][:i]
            props[name] = dict(obj, xyz_xyzw=rows(samples))
        i += n
    for i in cuts:
        speed = g.mag(z[i, :3] - z[i - 1, :3]) * fps
        change = np.flatnonzero((c[i:] != c[i]).any(1))
        scale = np.clip(1.1 - 0.07 * speed, 0.76, 1.1) * [1, 0.85, 1.12, 0.95][variant]
        local = dict(windows)
        if len(change):
            local["legs"] = min(local["legs"], max(0.08, change[0] / fps))
        inertialize(z, i, fps, local, scale)
    x.root = z[:, :3]
    p, x.D = g.unpack(x.root, z[:, 3:])
    points = soles(p, x.D)
    goals = []
    for side, j in enumerate((71, 85)):
        goal = p[j].copy()
        for k in range(3):
            for a, b in runs(c[:, side] == k):
                point = points[:, side * 3 + k]
                anchor = point[a].copy()
                anchor[1] = 0
                w = step(x.t, (a - 3) / fps, a / fps) - step(x.t, (b - 1) / fps, (b + 2) / fps)
                correction = anchor - point
                correction[:a] = correction[a]
                correction[b:] = correction[b - 1]
                goal += w[:, None] * correction
        goals.append(goal)
        legs[side].update(down=c[:, side] >= 0, point=c[:, side])
    # Keep the authored airborne path. Reproject only constrained limbs.
    for side, j in enumerate((69, 83)):
        delta = p[j] - x.root
        h = p[j] - goals[side]
        reach = g.mag(g.vec(j + 1)) + g.mag(g.vec(j + 2)) - 0.0005
        ceiling = (
            goals[side][:, 1] - delta[:, 1] + np.sqrt(np.maximum(0, reach**2 - g.mag(h[:, [0, 2]]) ** 2))
        )
        planted = c[:, side] >= 0
        # Permit a small lateral pelvis correction before lowering it.
        length = g.mag(h[:, [0, 2]])
        radius = np.sqrt(np.maximum(0, reach**2 - h[:, 1] ** 2))
        shift = np.where(planted, np.clip(length - radius, 0, 0.025), 0)
        x.root[:, [0, 2]] -= g.unit(h[:, [0, 2]]) * shift[:, None]
        x.root[:, 1] = np.where(planted, np.minimum(x.root[:, 1], ceiling), x.root[:, 1])
    current = g.chain(x.root, x.D)
    for side, j in enumerate((69, 83)):
        pole = p[j + 1] - p[j]
        A, B, _, _ = ik(j, current[j], goals[side], pole, x.D[j], x.D[j + 1], soft=0)
        x.D[j], x.D[j + 1] = A, B
    return log, props
