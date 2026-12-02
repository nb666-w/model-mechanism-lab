import unittest

from token_scoring.audit import compare, toy_encode


class TokenScoringTest(unittest.TestCase):
    def evaluate(self, logits=(0, 7, 4, 2, 8), encode=toy_encode):
        return compare(encode, "shade:", ("amber", "violet"), logits)

    def test_new_boundary_flips_label_with_same_logits(self):
        result = self.evaluate()
        self.assertEqual((result.standalone_ids, result.continuation_ids), ((1, 2), (3, 4)))
        self.assertEqual((result.standalone_margin, result.continuation_margin), (3, -6))
        self.assertTrue(result.changed)

    def test_different_ids_can_preserve_ordering(self):
        self.assertFalse(self.evaluate((0, 6, 1, 3, 1)).changed)

    def test_tie_counts_as_a_distinct_decision(self):
        self.assertTrue(self.evaluate((0, 6, 6, 3, 1)).changed)
        self.assertFalse(self.evaluate((0, 1, 1, 3, 3)).changed)

    def test_retokenized_prefix_and_multiple_token_suffix_are_rejected(self):
        for ids, reason in [([5], "retokenizes"), ([0, 3, 2], "multi-token"),
                            ([0, 4], "same token"), ([0, -1], "outside")]:
            with self.subTest(ids=ids):
                def modified(text):
                    return ids if text == "shade: amber" else toy_encode(text)
                with self.assertRaisesRegex(ValueError, reason):
                    self.evaluate(encode=modified)

    def test_unusable_logits_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            self.evaluate((0, 6, 1, float("nan"), 0))
        with self.assertRaisesRegex(ValueError, "outside"):
            self.evaluate((0, 6, 1))


if __name__ == "__main__":
    unittest.main()
