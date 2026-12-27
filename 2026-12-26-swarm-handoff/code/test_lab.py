import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bench as b
import lab
from summarize import DEFAULT, forecast_baseline


class TestHarness(unittest.TestCase):
    def test_forecast_baseline(self):
        trial = dict(
            DEFAULT,
            arm="P",
            suite="docs",
            valid="1",
            in_budget="1",
            queued_s=10,
            elapsed_s=14,
            mean_ms=100,
            forecast_ms=125,
        )
        previous = dict(trial, queued_s=1, elapsed_s=2, mean_ms=50, forecast_ms="")
        # No history for the first forecast, even if an exact match is in flight.
        earlier = [
            dict(previous, suite="burst"),
            dict(previous, arm="J"),
            dict(previous, valid="0"),
            dict(previous, in_budget="0"),
            dict(previous, elapsed_s=10),
            dict(previous, elapsed_s=11),
        ]
        self.assertIsNone(forecast_baseline(earlier + [trial]))
        # A tie on differing fields goes to the latest completed neighbour.
        earlier.extend(
            [
                dict(previous, slots=3, elapsed_s=3, mean_ms=75),
                dict(previous, priority="drain", elapsed_s=4),
                dict(previous, slots=3, priority="short", elapsed_s=5, mean_ms=90),
            ]
        )
        self.assertEqual(
            forecast_baseline(earlier + [trial]),
            {
                "n": 1,
                "forecast_median_ape": 25,
                "closest_median_ape": 50,
            },
        )

    def test_choose(self):
        pending = {
            i: dict(at=m, kind=k) for i, (m, k) in enumerate([(0, "D"), (80, "G"), (120, "S")])
        }
        guard = b.config(b.GUARD)
        self.assertIsNone(b.choose(pending, [], 30, guard))
        self.assertEqual(b.choose(pending, [], 100, guard), 1)
        self.assertEqual(b.choose(pending, [], 200, guard), 2)
        self.assertEqual(b.choose(pending, [], 200, b.DEFAULT), 0)
        self.assertIsNone(b.choose({0: pending[0]}, ["S"], 3000, guard))
        self.assertEqual(b.choose({0: pending[0]}, [], 3000, guard), 0)

    def test_invalid(self):
        for c in (
            2,
            {"slots": 0},
            {"slots": True},
            {"continuous": 2},
            {"priority": "unknown"},
            {"engine": "hip"},
        ):
            with self.assertRaises(ValueError):
                b.config(c)

    def test_snap(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            w = root / "w"
            w.mkdir()
            (w / "notes.md").write_text("ok")
            (w / "outside.md").symlink_to(root / "secret")
            (w / "large.md").write_bytes(b"0" * 262145)
            (w / "b").symlink_to(root)
            info = lab.snapshot(w, root / "out")
            self.assertEqual(info["bytes"], 2)
            self.assertEqual(list((root / "out").iterdir()), [root / "out/notes.md"])

    def test_roles(self):
        with tempfile.TemporaryDirectory() as t:
            r = Path(t)
            for d in ("team", "files", "table"):
                (r / d).mkdir()

            def blank(path):
                path.mkdir()

            with (
                patch("lab.init_home", side_effect=blank),
                patch(
                    "bench.evaluate",
                    return_value={
                        "valid": True,
                        "wall_ms": 100,
                        "samples": [{"text": "private", "n": 1}],
                    },
                ),
            ):
                lab.material(r / "team", "team", "P", True)
                (r / "team/work/share/notes.md").write_text("only for full reader")
                with lab.Queue(r / "team", r / "team", 30, "team", "P", True) as q:

                    def job(w, s):
                        return dict(op="run", config={}, suite=s, worker=w, forecast=134)

                    with self.assertRaises(ValueError):
                        q.handle_query(job("D", "dev"))
                    with self.assertRaises(ValueError):
                        q.handle_query(job("D", "docs") | {"forecast": None})
                    with self.assertRaises(ValueError):
                        q.handle_query(dict(op="decide", policies={"city": {}, "batch": {}}))
                    for w, s in lab.OPENING.items():
                        q.handle_query(job(w, s))
                    q.handle_query(job("D", "dev"))
                    q.handle_query(dict(op="submit", trial=4))
                    q.handle_query(dict(op="freeze"))
                    with self.assertRaises(ValueError):
                        q.handle_query(job("S", "burst"))
                    q.handle_query(dict(op="decide", policies={"city": {}, "batch": {}}))
                (r / "team/work/share/notes.md").write_text("intervening change")
                for role in ("table", "files"):
                    d = r / role
                    lab.material(d, role, "P", True)
                    with lab.Queue(d, d, 30, role, "P", True) as q:
                        with self.assertRaises(ValueError):
                            q.handle_query(job("D", "dev"))
                    self.assertNotIn("forecast", (d / "work/history.json").read_text())
                    self.assertNotIn("private", (d / "work/history.json").read_text())
                self.assertEqual(
                    (r / "table/history.json").read_bytes(), (r / "files/history.json").read_bytes()
                )
                self.assertEqual(
                    (r / "files/work/share/notes.md").read_text(), "only for full reader"
                )
                self.assertFalse(list((r / "table/work/share").iterdir()))

    def test_quota(self):
        with tempfile.TemporaryDirectory() as t:
            r = Path(t)
            (r / "stderr.log").write_text("HTTP 429 quota exceeded")
            self.assertTrue(lab.quota(r))
            (r / "stderr.log").write_text("429 trials")
            self.assertFalse(lab.quota(r))
