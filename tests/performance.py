"""Run from the repository root. All fixtures use the portable skeleton."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from movement.format import read
from movement.performance import generate, take
from movement.sequence import generate as original


def scene(name):
    return read("examples/performance/" + name + ".json")


def sample(s):
    s = s.copy()
    return take(s, s.pop("performance"), 0, 0)


class Performance(unittest.TestCase):
    def test_neutral(self):
        s = scene("relaxed")
        s.pop("performance")
        self.assertEqual(original(s)[0], generate(dict(s, performance={}))[0])

    def test_survivor(self):
        for fps in (30, 60):
            for flag in [True, False]:
                s = scene("survivor")
                s["fps"] = fps
                s["performance"]["secondary"] = flag
                z, m = sample(s)
                self.assertFalse(m["failures"])
                self.assertEqual(m["memory"]["events"][0]["at"], m["touchdown"])
                self.assertEqual(m["contacts"][round(m["touchdown"] * fps) - 1], [-1, -1])
                self.assertGreaterEqual(m["contacts"][round(m["touchdown"] * fps)][0], 0)
                self.assertLess(max(k["m"] for k in m["performance"]["palms"]), 0.02)
                stance = m["performance"]["stance_s"]
                self.assertLess(stance["left"], stance["right"])
                if flag:
                    self.assertEqual(z, sample(s)[0])

    def test_environment(self):
        for name in (
            "vault",
            "mantle",
            "cover",
            "door",
            "pickup",
            "slope",
            "stairs",
            "controlled",
            "emergency",
            "relaxed",
            "exhausted",
        ):
            z, m = sample(scene(name))
            self.assertFalse(m["failures"], (name, m["failures"]))
            if name == "pickup":
                xyz = z["props"]["fixture"]["xyz_xyzw"]
                self.assertEqual(xyz[-1], xyz[180])
        with self.assertRaisesRegex(ValueError, "Blocked landing"):
            sample(scene("blocked"))
        z, m = generate(scene("unreachable"))
        self.assertIn("beyond palm reach", str(m["failures"]))
        self.assertIn("diagnostic", z["controller"])

    def test_memory(self):
        exertion = []
        for run in [2, 20]:
            s = dict(
                actions=[
                    dict(kind="run", end=run + 1, ramp=1),
                    dict(kind="brake", end=run + 2),
                    dict(kind="settle", end=run + 8),
                ],
                performance=dict(preset="relaxed"),
            )
            z, m = sample(s)
            exertion.append(m["memory"]["resume"]["exertion"])
        self.assertGreater(exertion[1], exertion[0])
        s = read("examples/continuity/locomotion.json")
        s["performance"] = dict(events=[dict(at=6, injury=dict(side="left", severity=0.7))])
        _, m = sample(s)
        self.assertEqual(m["memory"]["history"]["left"][-1], 0.7)
        self.assertEqual(m["memory"]["history"]["right"][-1], 0)
        _, next_m = sample(
            dict(actions=[dict(kind="idle", end=1)], performance=dict(resume=m["memory"]["resume"]))
        )
        self.assertEqual(next_m["memory"]["history"]["left"][0], 0.7)
        self.assertAlmostEqual(
            next_m["memory"]["history"]["phase"][0], m["memory"]["history"]["phase"][-1]
        )

    def test_controls(self):
        for key in "confidence urgency alertness aggression experience fatigue injury loadKg".split():
            poses = []
            for value in (0, 0.5, 1):
                actor = {key: value}
                if key == "injury":
                    actor[key] = dict(side="left", severity=value)
                if key == "loadKg":
                    actor[key] = value * 15
                z, m = sample(
                    dict(
                        fps=30,
                        actions=[dict(kind="walk", end=2), dict(kind="brake", end=3)],
                        performance=dict(actor=actor),
                    )
                )
                self.assertFalse(m["failures"])
                poses.append(np.array(z["poses"]))
            for a, b in zip(poses, poses[1:]):
                self.assertGreater(np.max(abs(a - b)), 0.001, key)

    def test_unsupported_fields(self):
        for key in ("reference", "cache"):
            with self.assertRaisesRegex(ValueError, "Unknown sequence fields"):
                generate({**scene("relaxed"), key: "unused"})
        with self.assertRaisesRegex(ValueError, "Unsupported actor"):
            sample(dict(actions=[dict(kind="idle", end=2)], performance={"actor": {"eyeRoll": 0.3}}))


if __name__ == "__main__":
    unittest.main()
