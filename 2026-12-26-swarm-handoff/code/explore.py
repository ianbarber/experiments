"""Build a self-contained viewer of decisions and development search costs."""

import json
import sys
from pathlib import Path

from summarize import read, summary


def write(directory, destination):
    design = json.loads((directory / "design.json").read_text())
    blob = json.dumps(
        dict(
            report=summary(directory),
            schedule=design["schedule"],
            trials=read(directory / "trials.csv"),
        ),
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    destination.write_text(
        Path(__file__).with_name("viewer.html.in").read_text().replace("DATA_SLOT", blob)
    )


if __name__ == "__main__":
    write(Path(sys.argv[1]), Path(sys.argv[2]))
