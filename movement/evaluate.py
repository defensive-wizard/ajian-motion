"""Measure final dense samples independently of the controller and its IK."""

import numpy as np

from . import rig as g
from .check import outside, runs, soles
from .support import mass_estimate

MAJOR = [1, 2, 3, 5, 7, 8, 9, 33, 34, 35, 69, 70, 71, 83, 84, 85]
TARGETS = dict(
    drift_m=0.02,
    penetration_m=0.01,
    heading_deg=5,
    stop_m_s=0.05,
    reduction=0.30,
    linear_noise=0.01,
    angular_noise=0.05,
)


def evaluate(track, contacts, cuts, heading=None, stop=False, hands=(), loop=False):
    x = np.asarray(track["poses"])
    n = len(x)
    dt = track["duration"] / (n - 1)
    q = x[:, 3:].reshape(n, 51, 4)
    if not np.isfinite(x).all() or np.max(abs(g.mag(q) - 1)) > 1e-5:
        raise ValueError("Invalid transform")
    p, d = g.unpack(x[:, :3], q)
    sole = soles(p, d)
    com = mass_estimate(p, d)
    points = np.stack([p[j] for j in MAJOR], 1)
    v = np.diff(points, axis=0) / dt
    m = (
        g.R.from_quat(q[:, [g.ids.index(j) for j in MAJOR]].reshape(-1, 4))
        .as_matrix()
        .reshape(n, -1, 3, 3)
    )
    w = g.R.from_matrix((m[1:] @ g.tr(m[:-1])).reshape(-1, 3, 3)).as_rotvec().reshape(v.shape) / dt
    dv, dw = [np.pad(g.mag(np.diff(z, axis=0)), ((1, 1), (0, 0))) for z in (v, w)]
    if loop:
        dv[0] = dv[-1] = g.mag(v[0] - v[-1])
        dw[0] = dw[-1] = g.mag(w[0] - w[-1])

    def peak(z, offset=0):
        i = int(np.argmax(z))
        return dict(value=float(z[i]), s=round((i + offset) * dt, 6))

    drift = []
    events = set(cuts)
    if loop:
        events.update((0, n - 1))
    contacts = np.asarray(contacts)
    for side, c in enumerate(contacts.T):
        for i in np.flatnonzero(np.diff(c) != 0) + 1:
            events.add(int(i))
        for point in range(3):
            for a, b in runs(c == point):
                z = sole[a:b, 3 * side + point][:, [0, 2]]
                drift.append(
                    dict(
                        side=side,
                        point=point,
                        start=a * dt,
                        end=(b - 1) * dt,
                        **peak(g.mag(z - z[0]), a),
                    )
                )

    def window(i):
        radius = int(np.ceil(0.25 / dt))
        a, b = max(0, i - radius), min(n, i + radius + 1)
        return dict(
            frame=i,
            s=i * dt,
            root_m_s=float(dv[i, 0]),
            major_m_s=float(np.max(dv[i, 1:])),
            angular_rad_s=float(np.max(dw[i])),
            window={
                g.labels[j]: dict(linear=peak(dv[a:b, k], a), angular=peak(dw[a:b, k], a))
                for k, j in enumerate(MAJOR)
            },
        )

    checks = [window(i) for i in sorted(events)]
    changes = []
    for side, c in enumerate(contacts.T):
        for i in np.flatnonzero(np.diff(c >= 0)) + 1:
            changes.append(dict(s=float(i * dt), side=side, event="strike" if c[i] >= 0 else "toe-off"))
    flights = [[float(a * dt), float((b - 1) * dt)] for a, b in runs((contacts < 0).all(1))]
    balance = np.zeros(n)
    for a, b in runs((contacts >= 0).all(1)):
        if (b - a) * dt >= 0.3:
            for i in range(a, b):
                balance[i] = outside(com[i, [0, 2]], sole[i][:, [0, 2]])
    hand = []
    for j, a, b, goal in hands:
        hand.append(peak(g.mag(p[j][a:b] - goal), a))
    speed = g.mag(v[:, 0][:, [0, 2]])
    result = dict(
        thresholds=TARGETS,
        frames=n,
        dt=dt,
        duration=track["duration"],
        contacts=contacts.tolist(),
        changes=changes,
        flights=flights,
        plants=drift,
        drift_m=max(drift, key=lambda z: z["value"], default=dict(value=0, s=0)),
        penetration_m=peak(np.maximum(0, -sole[:, :, 1].min(1))),
        heading_deg=float(g.yaw(d[1])[-1]),
        stop_m_s=float(speed[-round(0.3 / dt) :].mean()),
        speed_m_s=peak(speed),
        speedChange_m_s=peak(abs(np.diff(speed)), 1),
        rootJerk_m_s3=peak(g.mag(np.diff(v[:, 0], n=2, axis=0)) / dt**2, 1),
        balance_m=peak(balance),
        handError_m=hand,
        flex_deg={g.labels[j]: peak(g.flex(p, j)) for j in (8, 34, 70, 84)},
        cuts=[z["frame"] for z in checks if z["frame"] in cuts],
        events=checks,
    )
    failures = []
    for name in ("drift_m", "penetration_m"):
        if result[name]["value"] > TARGETS[name]:
            failures.append([name, result[name]["s"]])
    if heading is not None and abs(g.wrap(result["heading_deg"] - heading)) > 5:
        failures.append(["heading", track["duration"]])
    if stop and result["stop_m_s"] >= 0.05:
        failures.append(["stop", track["duration"] - 0.3])
    for h in hand:
        if h["value"] > 0.01:
            failures.append(["unreachable wrist", h["s"]])
    for joint, item in result["flex_deg"].items():
        if item["value"] > 160:
            failures.append([joint, item["s"]])
    if loop:
        result["loop"] = dict(
            travel_m=(x[-1, :3] - x[0, :3]).tolist(),
            pose_rad=float((g.R.from_quat(q[-1]) * g.R.from_quat(q[0]).inv()).magnitude().max()),
            velocity_m_s=float(dv[0].max()),
            angular_rad_s=float(dw[0].max()),
        )
        if result["loop"]["pose_rad"] > 1e-4 or not np.array_equal(contacts[0], contacts[-1]):
            failures.append(["loop seam", track["duration"]])
    result["failures"] = failures
    return result


def comparison(before, after):
    report = {}
    for key in ("root_m_s", "major_m_s", "angular_rad_s"):

        def values(m):
            return np.array([e[key] for e in m["events"] if e["frame"] in m["cuts"]])

        a, b = values(before), values(after)
        use = a > TARGETS["angular_noise" if key.startswith("angular") else "linear_noise"]
        gain = float(1 - np.median(b[use]) / np.median(a[use])) if use.any() else None
        tolerance = TARGETS["angular_noise" if key.startswith("angular") else "linear_noise"]
        report[key] = dict(
            nearZeroExcess=np.maximum(0, b[~use] - a[~use] - tolerance).tolist(),
            before=a.tolist(),
            after=b.tolist(),
            included=use.tolist(),
            reduction=gain,
            worstBefore=float(a.max(initial=0)),
            worstAfter=float(b.max(initial=0)),
        )
    return report
