"""Audit two candidate labels against one fixed next-token logit vector."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Comparison:
    standalone_ids: tuple
    continuation_ids: tuple
    standalone_margin: float
    continuation_margin: float

    @property
    def changed(self):
        def sign(value):
            return (value > 0) - (value < 0)
        return sign(self.standalone_margin) != sign(self.continuation_margin)


def compare(encode, prompt, labels, logits, separator=" "):
    """Compare isolated labels with true suffix IDs. A positive margin favors label 0.

    encode(text) must return token IDs with special tokens disabled. logits is
    one vocabulary vector at the final prompt position. Treat the separator
    as part of the intended continuation. Only one-token options are eligible.
    """
    if len(labels) != 2 or any(not label for label in labels):
        raise ValueError("expected exactly two nonempty candidate labels")
    prefix = list(encode(prompt))
    if not prefix:
        raise ValueError("the encoded prompt must contain a conditioning token")
    bare, contextual = [], []
    for label in labels:
        full = list(encode(prompt + separator + label))
        if full[:len(prefix)] != prefix:
            raise ValueError("candidate retokenizes the prompt boundary; single-step scoring is undefined")
        standalone = list(encode(label))
        suffix = full[len(prefix):]
        if len(standalone) != 1 or len(suffix) != 1:
            raise ValueError("multi-token or empty label encoding; use sequence scoring")
        bare.append(standalone[0])
        contextual.append(suffix[0])

    def margin(ids):
        if ids[0] == ids[1]:
            raise ValueError("both labels map to the same token ID")
        if any(i < 0 or i >= len(logits) for i in ids):
            raise ValueError("candidate ID is outside the logit vector")
        left, right = (float(logits[i]) for i in ids)
        if not (isfinite(left) and isfinite(right)):
            raise ValueError("selected logits must be finite")
        return left - right

    return Comparison(tuple(bare), tuple(contextual), margin(bare), margin(contextual))


def toy_encode(text):
    """Tiny, explicit segmentation rules for the offline example."""
    pieces = {"shade:": [0], "amber": [1], "violet": [2],
              "shade: amber": [0, 3], "shade: violet": [0, 4]}
    return pieces[text]


if __name__ == "__main__":
    result = compare(toy_encode, "shade:", ("amber", "violet"), [0, 7, 4, 2, 8])
    print(f"Standalone IDs {result.standalone_ids}, margin {result.standalone_margin:+g}")
    print(f"Continuation IDs {result.continuation_ids}, margin {result.continuation_margin:+g}")
    print(f"Decision changed: {result.changed}")
