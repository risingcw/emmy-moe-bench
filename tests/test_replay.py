import hashlib
import json
import random
import unittest
from importlib.util import find_spec
from pathlib import Path

from emmy_moe import replay
from emmy_moe.codegen import split_kernels

HERE = Path(__file__).resolve().parents[1]


class ReplayTests(unittest.TestCase):
    def test_tie_break(self):
        self.assertEqual(
            replay.fit({3: [[3, 1], [2, 1]]}, 5), {"layers": {"3": [1, 2, 3, 0, 4]}}
        )

    def test_protect_hit_during_eviction(self):
        out = replay.run_layer([[0, 1], [0, 2], [2, 0]], [0, 1, 2, 3], 2)
        self.assertEqual((out["copies"], out["slot_hits"]), (3, 3))

    def test_direct_read_when_slots_full(self):
        out = replay.run_layer([[3, 1], [3, 1]], list(range(4)), 1)
        self.assertEqual((out["copies"], out["slot_hits"], out["direct"]), (1, 1, 2))

    def test_all_resident(self):
        out = replay.run_layer([[3, 1], [0, 2]], list(range(4)), 4)
        self.assertEqual((out["copies"], out["resident"]), (0, 4))

    def test_invalid_orders(self):
        for ids in ([1, 1, 0], [2, 1], [3, 2, 1], [False, 1, 2], [0.0, 1, 2], None):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                replay.validate_order({"layers": {"0": ids}}, [0], 3)
        with self.assertRaises(ValueError):
            replay.validate_order({"layers": {"1": [0, 1]}}, [0], 2)

    def test_invalid_budget_and_picks(self):
        for rows, budget in [
            ([[0, 1]], 0),
            ([[0, 1]], 4),
            ([[1, 1]], 2),
            ([[1, 2], [1]], 2),
        ]:
            with self.assertRaises(ValueError):
                replay.run_layer(rows, [0, 1, 2], budget)

    def test_missing_layer(self):
        with self.assertRaises(ValueError):
            replay.evaluate({0: [[1, 2]]}, {1: [[2, 1]]}, 3, [2])

    def test_reproduce_all_evidence_counts(self):
        saved = json.loads((HERE / "evidence/replay.json").read_text())
        self.assertEqual(replay.demo()["rows"], saved["rows"])

    def test_ptx_manifest(self):
        root = HERE / "evidence/ptx"
        data = json.loads((root / "manifest.json").read_text())
        self.assertEqual(set(data["targets"]), {"sm_89", "sm_120"})
        for target, kernels in data["targets"].items():
            self.assertTrue(kernels)
            for item in kernels:
                body = (root / target / item["file"]).read_bytes()
                self.assertEqual(hashlib.sha256(body).hexdigest(), item["sha256"])
                self.assertIn(b".target " + target.encode(), body)
                self.assertGreater(item["cubin_bytes"], 0)

    def test_invalid_listing(self):
        for body in (
            "",
            "=== 1: k ===\n.target sm_90\n.entry k(",
            "=== 0: k ===\n.target sm_89",
        ):
            with self.assertRaises(ValueError):
                list(split_kernels(body, "sm_89"))

    @unittest.skipUnless(
        find_spec("emmy") and find_spec("torch"), "requires emmy-ml and torch"
    )
    def test_upstream_randomized(self):
        rng = random.Random(24)
        for n, k in [(5, 2), (16, 4), (128, 8)]:
            for budget in [1, k, k + 1, n - 1]:
                with self.subTest(n=n, k=k, budget=budget):
                    replay.run_layer(
                        [rng.sample(range(n), k) for _ in range(24)],
                        rng.sample(range(n), n),
                        budget,
                        verify=True,
                    )


if __name__ == "__main__":
    unittest.main()
