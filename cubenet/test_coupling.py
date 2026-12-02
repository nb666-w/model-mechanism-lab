import unittest

import torch
from torch import nn

from .coupling import CubeCoupling, TOKENS, round_trip_example, slice_permutation


class CouplingTests(unittest.TestCase):
    def test_slice_rotation_is_bijective_and_has_order_four(self):
        ids = torch.arange(TOKENS)
        for axis in range(3):
            for plane in range(4):
                permutation = slice_permutation(axis, plane)
                self.assertTrue(torch.equal(permutation.sort().values, ids))
                self.assertEqual((permutation != ids).sum().item(), 16)
                self.assertTrue(torch.equal(permutation[permutation[permutation[permutation]]], ids))

    def test_nonzero_update_leaves_conditioners_unchanged(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(11)
            for parity in (0, 1):
                layer = CubeCoupling(channels=3, parity=parity).double()
                x = torch.randn(2, TOKENS, 3, dtype=torch.float64, requires_grad=True)
                with torch.no_grad():
                    nn.init.normal_(layer.network[-1].weight, std=0.1)
                y = layer(x)
                routed = x[:, layer.permutation]
                self.assertFalse(torch.allclose(y[:, layer.updated], routed[:, layer.updated]))
                self.assertTrue(torch.equal(y[:, layer.source1], routed[:, layer.source1]))
                self.assertTrue(torch.equal(y[:, layer.source2], routed[:, layer.source2]))
                torch.testing.assert_close(layer.inverse(y), x, atol=1e-12, rtol=0)
                y.square().mean().backward()
                self.assertGreater(layer.network[-1].weight.grad.abs().sum().item(), 0)

    def test_stacked_float32_round_trip(self):
        self.assertLess(round_trip_example(), 2e-6)

    def test_even_weight_mask_is_invalid(self):
        with self.assertRaises(ValueError):
            CubeCoupling(masks=(1, 3))


if __name__ == "__main__":
    unittest.main()
