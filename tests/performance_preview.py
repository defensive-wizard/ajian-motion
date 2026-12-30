"""Write a local multi-take viewer with a shared camera and obstacle overlays."""

import json

from preview_sequence import Path, encode, read, sys


def preview(folder):
    names = [
        "survivor",
        "before",
        "relaxed",
        "exhausted",
        "controlled",
        "emergency",
        "plain",
        "survivor30",
        "plain30",
    ]
    data = {k: [read(folder / (k + ".json"))["duration"], encode(folder / (k + ".json"))] for k in names}
    template = Path(__file__).with_name("performance.html").read_text("utf8")
    (folder / "preview.html").write_text(template.replace("@data@", json.dumps(data)), "utf8")


if __name__ == "__main__":
    preview(Path(sys.argv[1]))
