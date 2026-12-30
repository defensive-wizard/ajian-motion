"""Actor memory sampled at the planner's frame times."""

from pathlib import Path

import numpy as np

from .format import read, rows

PRESETS = Path(__file__).resolve().parents[1] / "examples/performance/presets.json"
TRAITS = "confidence urgency alertness aggression experience fatigue".split()
SIDES = ("left", "right")


def initial(options):
    actor = {
        **read(PRESETS).get(options.get("preset"), {}),
        **options.get("actor", {}),
        **options.get("resume", {}),
    }
    if options.get("preset") and options["preset"] not in read(PRESETS):
        raise ValueError("Unknown performance preset")
    return actor


def validate(actor):
    extra = set(actor) - set(TRAITS) - set("injury loadKg occupied gaze exertion breathPhase".split())
    if extra:
        raise ValueError(f"Unsupported actor channels {extra}")
    for key in TRAITS + ["exertion"]:
        if not 0 <= actor.get(key, 0) <= 1:
            raise ValueError(f"{key} must be 0 to 1")
    if not 0 <= actor.get("loadKg", 0) <= 30:
        raise ValueError("loadKg must be 0 to 30")
    if not set(actor.get("occupied", [])) <= set(SIDES):
        raise ValueError("Unknown hand")
    injury = actor.get("injury")
    if injury and (injury["side"] not in SIDES or not 0 <= injury["severity"] <= 1):
        raise ValueError("Specify injury side and severity 0 to 1")


def cadence_scale(actor):
    validate(actor)
    return 1 + 0.09 * actor.get("urgency", 0) + 0.08 * actor.get("fatigue", 0)


def remember(opts, x, v, touch):
    actor = initial(opts)
    validate(actor)
    effort = actor.get("exertion", 0.0)
    phase = actor.get("breathPhase", 0.0)
    pending = {}
    for e in opts.get("events", []):
        at = touch if e["at"] == "touchdown" else e["at"]
        if at is None or not 0 <= at <= x.t[-1]:
            raise ValueError("Event requires an actual touchdown or valid time")
        pending.setdefault(round(at * x.hz), []).append(e)
    data = []
    changes = []
    acceleration = np.gradient(v, x.t)
    climb = np.maximum(0, np.gradient(x.root[:, 1], x.t))
    for i, t in enumerate(x.t):
        for e in pending.get(i, []):
            actor.update({k: value for k, value in e.items() if k != "at"})
            validate(actor)
            changes.append(dict(actor, at=float(t)))
        fatigue = actor.get("fatigue", 0)
        load = actor.get("loadKg", 0)
        dt = t - x.t[i - 1] if i else 0
        work = (v[i] ** 2 * 0.005 + abs(acceleration[i]) * 0.009 + climb[i] * 0.025) * (1 + load / 20)
        effort = 1 - (1 - effort) * np.exp(-work * dt)
        effort *= np.exp(-dt / (6 + 9 * fatigue) * max(0, 1 - v[i]))
        bpm = 13 + 12 * fatigue + 21 * effort
        phase = (phase + dt * bpm * np.pi / 30) % (2 * np.pi)
        injury = actor.get("injury") or {}
        data.append(
            [actor.get(k, 0) for k in TRAITS]
            + [load, effort, bpm, phase]
            + [injury.get("severity", 0) if injury.get("side") == s else 0 for s in SIDES]
            + [int(s in actor.get("occupied", [])) for s in SIDES]
        )
    names = TRAITS + ["kg", "effort", "bpm", "phase", "left", "right", "busyLeft", "busyRight"]
    state = dict(zip(names, np.array(data).T))
    return state, dict(
        history={k: rows(a) for k, a in state.items()},
        events=changes,
        resume=dict(actor, exertion=float(effort), breathPhase=float(phase)),
    )
