"""Fast CPU tests, no downloads. Includes deliberately broken conditions."""

import unittest

import numpy as np
import torch

from analyze import estimate, verdict
from evaluate import donor_average, gate_check, screen
from model import Decoder
from patch import forward, read, select


class Intervention(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = Decoder(90, 12, width=32, layers=4, heads=4, kv_heads=2).eval()
        self.source = torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 3, 4, 5, 6]])
        self.target = torch.tensor([[1, 2, 11, 12, 13, 6], [7, 8, 11, 12, 13, 6]])
        self.clean = forward(self.model, self.source)
        self.base = forward(self.model, self.target)

    def test_native_and_sham(self):
        native = self.model(self.target)[:, -1]
        torch.testing.assert_close(self.base.logits, native, atol=1e-5, rtol=0)
        sham = forward(self.model, self.target, self.base)
        torch.testing.assert_close(sham.logits, self.base.logits, atol=0, rtol=0)
        for row in self.base.probabilities:
            self.assertEqual(row.triu(1).count_nonzero().item(), 0)
            torch.testing.assert_close(row.sum(-1), torch.ones_like(row[..., 0]))

    def test_final_row_uses_recipient_values(self):
        # Identity values expose every substituted probability.
        values = torch.eye(6).expand(2, 4, 6, 6)
        _, result = read(self.base.probabilities[0].clone(), values, self.clean, {0}, "last", 0)
        torch.testing.assert_close(result[:, :, :-1], self.base.probabilities[0][:, :, :-1])
        torch.testing.assert_close(result[:, :, -1], self.clean.probabilities[0][:, :, -1])
        _, zero = read(
            self.base.probabilities[0].clone(), torch.zeros_like(values), self.clean, {0}, "last", 0
        )
        self.assertEqual(zero.count_nonzero().item(), 0)

    def test_layer_selection_and_order(self):
        swap = select(self.clean, [1, 0])
        edited = forward(self.model, self.target, swap, layers=[2])
        for depth in (0, 1):
            torch.testing.assert_close(edited.outputs[depth], self.base.outputs[depth])
        torch.testing.assert_close(
            edited.probabilities[2][:, :, -1], self.clean.probabilities[2].flip(0)[:, :, -1]
        )
        for depth in range(4):
            torch.testing.assert_close(
                edited.outputs[depth][:, :, :-1], self.base.outputs[depth][:, :, :-1]
            )
        self.assertFalse(torch.equal(edited.logits, self.base.logits))
        full = forward(self.model, self.target, swap, site="all")
        for depth in range(4):
            torch.testing.assert_close(full.probabilities[depth], swap.probabilities[depth])

    def test_entire_output_has_a_different_meaning(self):
        plumbing = forward(self.model, self.target, self.clean, site="output")
        torch.testing.assert_close(plumbing.logits, self.clean.logits, atol=1e-6, rtol=0)
        weights = forward(self.model, self.target, self.clean)
        self.assertFalse(torch.allclose(weights.logits, self.clean.logits))

    def test_gate_catches_flipped_top(self):
        tiny = torch.tensor([[0.000001, 0.0]])
        with self.assertRaises(ValueError):
            gate_check(tiny, tiny.flip(1), torch.tensor([0, 1]))


class Analysis(unittest.TestCase):
    def test_average_donors_before_places(self):
        values = np.repeat(np.array([[1.0], [0.0], [0.0], [0.0]]), 3, axis=1)
        n, y = donor_average(values, np.array([0, 1, 1, 1]), 3)
        np.testing.assert_array_equal(n, [1, 3, 0])
        self.assertAlmostEqual(y[:2, 0].mean(), 0.5)
        self.assertTrue(np.isnan(y[2]).all())

    def test_program_stop(self):
        ones = np.ones(128)
        wins = ones[:, None]
        screen(ones, ones, wins, 1 - wins)
        for counts, success, weak in [
            (0 * ones, ones, 1 - wins),
            (ones, 0 * ones, 1 - wins),
            (ones, ones, wins),
        ]:
            with self.assertRaises(RuntimeError):
                screen(counts, success, wins, weak)

    def test_decision(self):
        for delta, label in [(0.25, "supports"), (0.0, "rejects"), (0.05, "unresolved")]:
            rows = [
                dict(
                    cohort="all",
                    metric="state",
                    condition="same",
                    minus=b,
                    **estimate([delta - 0.01, delta, delta, delta, delta + 0.01]),
                )
                for b in ("other", "rewrite")
            ]
            self.assertEqual(verdict(rows), label)


if __name__ == "__main__":
    unittest.main()
