import math
import unittest

from diffusion.response_eval import binary_metrics, demo, evaluate, predict


class ResponseEvalTests(unittest.TestCase):
    def test_ties_and_single_class(self):
        self.assertAlmostEqual(binary_metrics([0.5, 0.5, 0.9, 0.1], [0, 1, 1, 0])['auc'], 0.875)
        one = binary_metrics([0.5, 0.5], [1, 1])
        self.assertIsNone(one['auc'])
        self.assertEqual(one['brier'], 0.25)
        self.assertAlmostEqual(one['log_loss'], math.log(2))

    def test_frozen_standardization_and_reversed_control(self):
        rows = [dict(margin=0.5, attention=0.25, reverse_attention=1)]
        fit = dict(columns=[1], mean=[math.log(0.25)], scale=[2.0], coefficient=[2.0], intercept=0.0)
        self.assertEqual(predict(rows, fit), [0.5])
        self.assertAlmostEqual(predict(rows, fit, reverse=True)[0], 0.8)

    def test_endpoints_and_invalid_rows(self):
        self.assertTrue(math.isfinite(binary_metrics([0.0, 1.0], [1, 0])['log_loss']))
        for probs, labels in (([], []), ([1.1], [0]), ([0.3], [2]), ([float('nan')], [0])):
            with self.assertRaises(ValueError):
                binary_metrics(probs, labels)
        rows, fits = demo()
        rows[0]['margin'] = 0
        self.assertTrue(math.isfinite(predict(rows, fits['margin_only'])[0]))
        rows[0]['margin'] = -1
        with self.assertRaises(ValueError):
            evaluate(rows, fits)

    def test_paired_demo_comparison(self):
        rows, fits = demo()
        results = evaluate(rows, fits)
        self.assertEqual((results['directions'], results['flips']), (6, 3))
        self.assertEqual(results['scores']['margin_plus_attention']['auc'], 1)
        self.assertLess(results['scores']['reversed_attention_control']['auc'], 1)


if __name__ == '__main__':
    unittest.main()
