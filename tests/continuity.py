"""CPU regression tests for the opt-in sequence controller."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from movement import rig as g
from movement.evaluate import comparison, evaluate
from movement.format import dump, read
from movement.sequence import candidate, generate
from movement.transition import decay, inertialize, infer

DEMO = read(ROOT / "examples/continuity/locomotion.json")


def sample(spec, base=ROOT):
    return candidate(spec, base, 0)


class Continuity(unittest.TestCase):
    def test_demo(self):
        for fps in (30, 60):
            spec = dict(DEMO, fps=fps)
            z, m = generate(spec)
            self.assertEqual(z, generate(spec)[0])
            self.assertFalse(m["failures"])
            self.assertEqual(m["frames"], 10 * fps + 1)
            self.assertEqual(m["cuts"], [fps, 3 * fps, 6 * fps, round(7.5 * fps), 9 * fps])
            self.assertTrue(m["flights"])
            self.assertAlmostEqual(m["heading_deg"], 180, places=3)
            self.assertAlmostEqual(m["speed_m_s"]["value"], 3.4, places=2)
            q = np.asarray(z["poses"])[:, 3:].reshape(-1, 51, 4)
            self.assertTrue((g.dot(q[1:], q[:-1]) >= 0).all())
            from comparison import baseline

            with tempfile.TemporaryDirectory(dir=ROOT / "local") as tmp:
                folder = Path(tmp)
                baseline(folder, fps)
                old = evaluate(read(folder / "before.json"), m["contacts"], m["cuts"])
                report = comparison(old, m)
                for key in ("root_m_s", "major_m_s"):
                    self.assertGreaterEqual(report[key]["reduction"], 0.30)
                    self.assertFalse(any(report[key]["nearZeroExcess"]))
                self.assertFalse(m["checker"])

    def test_support_turn_and_constraints(self):
        for side in ("left", "right"):
            foot = int(side == "right")
            spec = dict(
                support=side,
                actions=[dict(kind="turn", end=1, heading=-180), dict(kind="settle", end=2)],
                contacts=[dict(side=side, start=0, end=0.08)],
            )
            z, m = sample(spec)
            self.assertFalse(m["failures"])
            self.assertGreaterEqual(m["contacts"][4][foot], 0)
            self.assertEqual(m["contacts"][4][1 - foot], -1)
            self.assertAlmostEqual(m["heading_deg"], -180, places=3)

    def test_layers(self):
        z, m = sample(
            dict(
                actions=[dict(kind="walk", end=3)],
                layers=[dict(kind="wave", side="right", start=0.4, end=2.6, cycles=2)],
            )
        )
        a = np.asarray(z["poses"])
        p, _ = g.unpack(a[:, :3], a[:, 3:])
        self.assertGreater((p[35][:, 1] - p[33][:, 1]).max(), 0)
        self.assertGreater(p[38][:, 1].max(), 1.35)
        _, m = sample(
            dict(
                actions=[dict(kind="idle", end=2)],
                layers=[dict(kind="pin", side="right", start=0.5, end=1.5, xyz=[0.32, 1.2, 0.3])],
            )
        )
        self.assertLess(m["handError_m"][0]["value"], 1e-5)

    def test_loops(self):
        for kind in ("walk", "run"):
            for fps in (30, 60):
                z, m = sample(dict(loop=True, fps=fps, actions=[dict(kind=kind, end=2)]))
                self.assertFalse(m["failures"])
                x = np.array(z["poses"])
                travel = x[-1, :3] - x[0, :3]
                repeat = np.vstack([x[:-1]] * 3 + [x[-1:]])
                for i in range(3):
                    repeat[i * (len(x) - 1) :, :3] += travel if i else 0
                self.assertTrue(np.allclose(repeat[-1, :3] - repeat[0, :3], 3 * travel))
                self.assertLess(m["loop"]["pose_rad"], 1e-5)
                self.assertLess(m["loop"]["velocity_m_s"], 1.8)
                self.assertLess(m["loop"]["angular_rad_s"], 8)

    def test_clips(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "local") as tmp:
            folder = Path(tmp)
            z, _ = sample(dict(actions=[dict(kind="idle", end=1)]))
            x = np.tile(z["poses"][0], (61, 1))
            x[1::2, 3:] *= -1
            self.assertTrue((infer(x, 60) >= 0).all())
            z.update(poses=x.tolist())
            dump(folder / "zero.json", z)
            seq = dict(
                actions=[dict(kind="clip", clip="zero.json", end=t, flex=0.05) for t in (0.2, 0.3, 0.8)]
            )
            track, m = sample(seq, folder)
            self.assertEqual(len(m["joins"]), 2)
            self.assertFalse(m["failures"])
            self.assertLess(np.ptp(np.array(track["poses"]), axis=0).max(), 1e-4)
            x[:, 1] += 0.25 * np.maximum(0, 1 - ((np.arange(61) - 30) / 15) ** 2)
            contacts = np.where(x[:, 1, None] > 0.90, [-1, -1], [0, 0])
            z.update(poses=x.tolist(), contacts=contacts.tolist())
            dump(folder / "jump.json", z)
            spec = dict(
                actions=[
                    dict(kind="jump", clip="jump.json", end=0.5),
                    dict(kind="land", clip="jump.json", end=1, **{"in": 0.5}),
                ]
            )
            track, m = sample(spec, folder)
            self.assertEqual(m["contacts"][30], [-1, -1])
            self.assertGreaterEqual(m["contacts"][56][0], 0)
            self.assertGreater(track["poses"][30][1] - track["poses"][0][1], 0.24)
            dump(folder / "zero.json", dict(z, names=["wrong"]))
            with self.assertRaisesRegex(ValueError, "skeleton"):
                sample(seq, folder)
            dump(folder / "zero.json", dict(z, poses=x[:1].tolist()))
            with self.assertRaisesRegex(ValueError, "too short"):
                sample(seq, folder)

    def test_interrupt(self):
        self.assertTrue(np.allclose(decay(np.array([0, 0.2]), 0.2), [[1, 0], [0, 0]]))
        from movement.transition import WINDOWS

        x = np.tile(np.r_[0.0, 0.89, 0.0, np.tile([0, 0, 0, 1], 51)], (50, 1))
        x[8:, 0] = 0.15
        x[8:, 3:7] = g.R.from_rotvec([0, 0.25, 0]).as_quat()
        inertialize(x, 8, 60, WINDOWS, 1)
        self.assertAlmostEqual(x[8, 0], 0)
        self.assertAlmostEqual(x[8, 4], 0)
        expected = 2 * x[11, 0] - x[10, 0]
        x[12:, 0] = -0.2
        inertialize(x, 12, 60, WINDOWS, 1)
        self.assertAlmostEqual(x[12, 0], expected)
        self.assertAlmostEqual(x[-1, 0], -0.2)

    def test_guards(self):
        for action in [
            dict(kind="turn", end=0.2, heading=180),
            dict(kind="unknown", end=1),
            dict(kind="jump", end=1),
            dict(kind="run", end=0.1),
        ]:
            with self.assertRaises(ValueError):
                sample(dict(actions=[action]))
        with self.assertRaisesRegex(ValueError, "Unknown sequence fields"):
            generate(dict(DEMO, reference={"index": "missing.db"}))


if __name__ == "__main__":
    (ROOT / "local").mkdir(exist_ok=True)
    unittest.main()
