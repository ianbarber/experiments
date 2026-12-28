import concurrent.futures
import json
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import bench
import lab
import summarize


class HarnessTest(unittest.TestCase):
    def test_schema(self):
        self.assertEqual(bench.config({}), bench.DEFAULT)
        for bad in [
            {"engine": "../../other"},
            {"layers": True},
            {"env": {"PATH": "1"}},
            {"env": {"GGML_CUDA_REGISTER_HOST": "2"}},
            {"unknown": 1},
            {"batch": 256},
            {"threads": 0},
        ]:
            with self.assertRaises(ValueError):
                bench.config(bad)

    def test_token_events(self):
        events = [
            {
                "usage": {
                    "inputOther": 120,
                    "output": 30,
                    "inputCacheRead": 100,
                    "inputCacheCreation": 10,
                }
            }
        ] * 3
        self.assertEqual(lab.tokens(events)["total"], 780)
        self.assertEqual(lab.tokens(iter(events))["requests"], 3)

    def test_post_vulkan(self):
        def row(engine, n, q, start, end):
            return {
                "engine": engine,
                "trial": str(n),
                "queued_s": str(q),
                "start_s": str(start),
                "elapsed_s": str(end),
            }

        first = row("vulkan", 1, 0, 0, 10)
        trials = [
            first,
            row("hip", 2, 8, 10, 12),  # Already committed before the result.
            row("rocm", 3, 10, 12, 14),  # Tied timestamps give no ordering evidence.
            row("vulkan", 4, 11, 14, 17),
            row("hip", 5, 13, 17, 21),
        ]
        self.assertIsNone(summarize.post_vulkan(trials, []))
        self.assertEqual(
            summarize.post_vulkan(trials, [first]),
            {
                "first_dev_trial": 1,
                "available_s": 10.0,
                "queued_after": 2,
                "other_engines": 1,
                "occupied_s": 7.0,
                "other_engines_s": 4.0,
            },
        )

    def test_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            with lab.Queue(run, run, 60, 4) as q:
                t = threading.Thread(target=q.serve_forever, daemon=True)
                t.start()

                def send(req):
                    with socket.socket(socket.AF_UNIX) as s:
                        s.connect(str(run / "score"))
                        s.sendall(json.dumps(req).encode() + b"\n")
                        with s.makefile() as f:
                            return json.load(f)

                guard = threading.Lock()

                def fake(cfg, split, *a, **kw):
                    if not guard.acquire(blocking=False):
                        raise RuntimeError("concurrent trial")
                    try:
                        time.sleep(0.03)
                        return {"wall_ms": 101, "samples": [], "valid": cfg["threads"] != 2}
                    finally:
                        guard.release()

                def job(c=None, s="dev"):
                    return {
                        "op": "run",
                        "config": {} if c is None else c,
                        "suite": s,
                        "label": "test",
                    }

                with patch("bench.evaluate", side_effect=fake):
                    self.assertIn("error", send(job(s="hidden")))
                    self.assertIn("error", send(job({"engine": "bogus"})))
                    self.assertFalse(send(job({"threads": 2}))["valid"])
                    self.assertIn("error", send({"op": "submit", "trial": 1}))
                    send(job(s="short"))
                    self.assertIn("error", send({"op": "submit", "trial": 2}))
                    with concurrent.futures.ThreadPoolExecutor(2) as pool:
                        ans = list(pool.map(send, [job(), job()]))
                    self.assertTrue(all(r["valid"] for r in ans))
                    self.assertEqual(sorted(r["trial"] for r in ans), [3, 4])
                    self.assertEqual(send({"op": "submit", "trial": 4})["selected"], 4)
                    self.assertIn("error", send(job()))
                    self.assertEqual(lab.preferred(run)["trial"], 4)
                    q.deadline = time.monotonic() - 1
                    self.assertIn("error", send({"op": "submit", "trial": 3}))
                    self.assertEqual(len(send({"op": "history"})), 4)
                q.shutdown()
                t.join()

    @unittest.skipUnless(
        (bench.STATE / "fixtures.json").exists(), "requires locally tokenized prompts"
    )
    def test_fixtures(self):
        fixtures = bench.load(bench.STATE / "fixtures.json")
        self.assertFalse(set(bench.SPLITS["dev"]) & set(bench.SPLITS["hidden"]))
        for n, s in fixtures.items():
            self.assertEqual(int(n), len(s["ids"]))
            self.assertEqual(len(s["answer"]), 6)
            self.assertGreater(s["offset"], 100)
            self.assertLess(s["offset"], int(n) - 100)


if __name__ == "__main__":
    unittest.main()
