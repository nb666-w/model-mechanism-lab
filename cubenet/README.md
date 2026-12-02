# CubeNet reversible coupling

A self-contained excerpt of an independent CubeNet architecture experiment. The module preserves the original additive update, token-position embedding, two XOR context routes and quarter-turn slice permutation. The audit runs on random CPU tensors and does not require checkpoints, external data or network access.

## Run

From the repository root in an environment with Python 3.10+ and PyTorch 2.x:

~~~sh
python -m cubenet.coupling
python -m unittest cubenet.test_coupling -v
~~~

## What the experiment checks

A block first rotates one plane of a 4 x 4 x 4 index grid. It partitions the resulting 64 token indices by bit-count parity. Each updated token reads two unchanged tokens: XOR with a mask of odd bit count always flips parity. The conditioner reads those tokens and a position embedding. Forward adds the predicted offset; inverse recomputes the same offset from the unchanged tokens, subtracts it, and undoes the rotation.

The demo exercises four layers with alternating updated subsets. It gives the final conditioner weights nonzero values so the round trip tests both the permutation and learned update. It prints the maximum absolute reconstruction error for an FP32 synthetic batch. Tests cover each axis and plane, both parity choices, reversibility with a nonzero conditioner, and a gradient check that the conditioner receives a training signal.

This release isolates the reversible representation block. Numerical round-trip accuracy does not establish classification accuracy, group equivariance, or geometric locality of the XOR routes. The original project also explored normalization and classification heads, which are outside this example.
