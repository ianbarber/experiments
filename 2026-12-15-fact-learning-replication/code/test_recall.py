"""Run with python -m unittest."""

import unittest

import torch

from catalog import N_TRAIN, PREFIXES, VALUES, Catalog
from model import Decoder
from train import evaluate, sample_items


class RecallTests(unittest.TestCase):
    def setUp(self):
        self.c = Catalog(128, 16, 77)
        self.ids = torch.arange(144)
        self.g = torch.Generator().manual_seed(1)

    def test_split_and_population(self):
        self.assertEqual(self.c.names.unique(dim=0).size(0), len(self.ids))
        self.assertTrue(all(len(set(v)) == len(v) == 64 for v in VALUES.values()))
        self.assertEqual(len(PREFIXES) - N_TRAIN, 5)
        for pool in self.c.patterns:
            self.assertEqual(len(pool.unique(dim=0)), len(PREFIXES))
        self.assertTrue(
            torch.equal(
                self.c.split.sort(2).values, torch.arange(len(PREFIXES)).expand_as(self.c.split)
            )
        )

    def test_fact_positions_and_scoring(self):
        # An oracle knows the table in sentence order and no punctuation.
        c = self.c
        docs, order = c.render(self.ids, self.g, held_out=True)
        answers = c.values.gather(1, order)
        self.assertTrue(torch.equal(answers, docs[:, 9::10]))
        self.assertTrue(torch.equal(order.sort(1).values, c.fields.expand_as(order)))

        def oracle(inputs, positions):
            self.assertTrue(torch.equal(positions, torch.arange(8, 60, 10)))
            return 30.0 * torch.nn.functional.one_hot(answers, len(c.words))

        stats, examples = evaluate(oracle, c, (docs, self.ids), c.size, 16)
        self.assertEqual(stats["known_acc"], 1.0)
        self.assertEqual(stats["novel_acc"], 1.0)
        self.assertLess(stats["known_loss"], 1e-5)
        self.assertEqual(examples["known"]["answer"], c.words[answers[0, 0]])
        self.assertEqual(len(examples["known"]["prompt"].split()), 8)

    def test_causal_and_selected_logits(self):
        model = Decoder(len(self.c.words), 60, 64, 2).eval()
        docs, _ = self.c.render(self.ids[:2], self.g)
        x = docs[:, :-1]
        y = model(x)
        pos = torch.arange(8, 60, 10)
        torch.testing.assert_close(model(x, pos), y[:, pos])
        torch.testing.assert_close(model(x[:, :9]), y[:, :9])

    def test_paired_sampling(self):
        g2 = torch.Generator().manual_seed(1)
        a = sample_items(128, 16, 256, self.g, "cpu")
        b = sample_items(128, 128, 256, g2, "cpu")
        self.assertTrue((a < 16).all() and (b >= 16).any())
        self.c.render(a, self.g)
        self.c.render(b, g2)
        for g in (self.g, g2):
            ids = sample_items(128, 128, 256, g, "cpu")
            docs, _ = self.c.render(ids, g)
            if g is self.g:
                expected = docs
            else:
                self.assertTrue(torch.equal(expected, docs))

    def test_actual_wording_holdout(self):
        # Even when the same item/field occurs in a different sentence position,
        # the exact prompt used in a test document must never appear in training.
        c = self.c
        seen = self.ids[: c.size]
        test, _ = c.render(seen, self.g, held_out=True)
        held_out = set(map(tuple, test[:, 1:].reshape(-1, c.length).tolist()))
        train, _ = c.render(seen.repeat(64), self.g)
        training = set(map(tuple, train[:, 1:].reshape(-1, c.length).tolist()))
        self.assertFalse(held_out & training)

    def test_sustained_threshold(self):
        from report import sustained

        steps = [0, 512, 576, 640, 704, 768]
        self.assertEqual(sustained(steps, [False, True, False, True, True, True]), 640)
        self.assertIsNone(sustained(steps, [False, True, False, False, True, True]))

    def test_pairing_for_intervals(self):
        from report import estimate

        # Large seed variability, identical within-seed effect.
        pairs = [(x, x + 2) for x in (3, 1, 41, 29, 10)]
        stats = estimate("example", "steps", pairs)
        self.assertEqual(stats["difference"], 2)
        self.assertEqual((stats["low95"], stats["high95"]), (2, 2))
        self.assertIsNone(estimate("example", "steps", pairs[:1])["low95"])

    def test_isolated_prompts_weighted_by_counts(self):
        import numpy as np

        from report import summarize

        key = ("uniform", 11)
        run = np.array(
            [(0, 6.0, 0.0, 0.0), (64, 4.0, 0.1, 1.0)],
            dtype=[("step", int), ("known_loss", float), ("known_acc", float), ("seconds", float)],
        )
        groups = {"subset": (1, 1), "rest": (1, 7), "novel": (0, 2)}
        summary = summarize({key: run}, {key: groups}, 4.16)
        self.assertEqual(summary[key]["isolated_acc"], 2 / 8)
        self.assertIsNone(summary[key]["recall_10pct"])
