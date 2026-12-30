"""Generate a standalone comparison from saved neutral JSON, without character data."""

import base64
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from movement import rig as g
from movement.check import soles
from movement.format import read


def encode(path):
    x = np.asarray(read(path)["poses"])
    p, D = g.unpack(x[:, :3], x[:, 3:])
    feet = soles(p, D)
    points = [p[j] for j in (1, 2, 3, 4, 5, 7, 8, 9, 33, 34, 35, 69, 70, 71, 83, 84, 85)]
    points += [feet[:, j] for j in (0, 2, 3, 5)]
    points += [p[5] + g.mv(D[5], [0, 0.07, 0.098])]
    return base64.b64encode(np.rint(np.stack(points, 1) * 1000).astype("<i2")).decode()


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    template = Path(__file__).with_name("comparison.html").read_text("utf8")
    for key in ("before", "after"):
        template = template.replace("@" + key + "@", encode(folder / (key + ".json")))
    (folder / "preview.html").write_text(template, "utf8")
