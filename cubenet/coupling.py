"""CubeNet additive coupling and a synthetic numerical audit (CPU)."""

from itertools import product

import torch
from torch import nn


SIDE = 4
TOKENS = SIDE ** 3


def slice_permutation(axis: int, plane: int) -> torch.Tensor:
    """Gather indices for a quarter turn of one plane in a 4 x 4 x 4 grid."""
    if axis not in (0, 1, 2) or plane not in range(SIDE):
        raise ValueError("axis must be 0..2 and plane must be 0..3")
    u, v = [coordinate for coordinate in range(3) if coordinate != axis]
    gather = torch.empty(TOKENS, dtype=torch.long)
    for source, coords in enumerate(product(range(SIDE), repeat=3)):
        target = list(coords)
        if coords[axis] == plane:
            target[u], target[v] = coords[v], SIDE - 1 - coords[u]
        destination = (target[0] * SIDE + target[1]) * SIDE + target[2]
        gather[destination] = source
    return gather


class CubeCoupling(nn.Module):
    """Permute the tokens, then add a learned function of the unchanged subset."""

    def __init__(self, channels=16, axis=0, plane=0, masks=(1, 7), parity=0):
        super().__init__()
        if parity not in (0, 1) or channels < 1:
            raise ValueError("parity must be 0 or 1 and channels must be positive")
        if len(masks) != 2 or any(m not in range(1, TOKENS) or m.bit_count() % 2 != 1 for m in masks):
            raise ValueError("provide two 6-bit XOR masks with odd bit counts")
        self.channels = channels
        permutation = slice_permutation(axis, plane)
        self.register_buffer("permutation", permutation)
        self.register_buffer("undo", permutation.argsort())
        updated = torch.tensor([i for i in range(TOKENS) if i.bit_count() % 2 != parity])
        self.register_buffer("updated", updated)
        self.register_buffer("source1", updated ^ masks[0])
        self.register_buffer("source2", updated ^ masks[1])
        self.position = nn.Embedding(TOKENS, 8)
        self.network = nn.Sequential(nn.Linear(2 * channels + 8, 128), nn.GELU(), nn.Linear(128, channels))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def _delta(self, tokens):
        if tokens.ndim != 3 or tokens.shape[1:] != (TOKENS, self.channels):
            raise ValueError(f"expected (batch, {TOKENS}, {self.channels})")
        position = self.position(self.updated).expand(tokens.size(0), -1, -1)
        inputs = torch.cat((tokens[:, self.source1], tokens[:, self.source2], position), dim=-1)
        return self.network(inputs)

    def forward(self, x):
        ordered = x.index_select(1, self.permutation)
        output = ordered.clone()
        output[:, self.updated] = ordered[:, self.updated] + self._delta(ordered)
        return output

    def inverse(self, y):
        ordered = y.clone()
        ordered[:, self.updated] = y[:, self.updated] - self._delta(y)
        return ordered.index_select(1, self.undo)


def round_trip_example():
    """Audit four successive nonzero updates using seeded random CPU tensors."""
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(7)
        layers = [CubeCoupling(channels=8, axis=i % 3, plane=i, parity=i % 2) for i in range(4)]
        for layer in layers:
            # A zero-initialised last layer would only test the permutations.
            nn.init.normal_(layer.network[-1].weight, std=0.08)
        inputs = torch.randn(3, TOKENS, 8)
        transformed = inputs
        for layer in layers:
            transformed = layer(transformed)
        reconstructed = transformed
        for layer in reversed(layers):
            reconstructed = layer.inverse(reconstructed)
        error = (reconstructed - inputs).abs().max().item()
        torch.testing.assert_close(reconstructed, inputs, atol=2e-6, rtol=0)
        return error


if __name__ == "__main__":
    print(f"Four-block round trip, max absolute error: {round_trip_example():.3g}")
