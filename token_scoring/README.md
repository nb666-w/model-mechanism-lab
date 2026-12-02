# Prompt-boundary scoring audit

A multiple-choice evaluator can read the wrong output logit when it encodes a label in isolation. For example, a tokenizer may assign different IDs to an isolated word and to the same word after a space. This module extracts the boundary check and paired margin comparison from an earlier vision-language evaluation audit. The demonstration uses a fabricated tokenizer and five hand-set logits; it requires only Python's standard library.

Run from the repository root:

```sh
python -m token_scoring.audit
python -m unittest discover -s token_scoring -p 'test_*.py'
```

The demonstration reports IDs (1, 2) in isolation and (3, 4) after the prompt, with corresponding first-minus-second margins +3 and -6. The same prediction scores yield opposite decisions when the evaluator indexes different positions in the vocabulary.

To check a real tokenizer, pass an encoding function with special tokens disabled, the exact prompt, two labels, the final-position vocabulary logits, and the exact continuation separator. Use the actual chat or multimodal input pipeline to verify that the prompt used to obtain the logits is represented by those same token IDs. For an already-loaded text tokenizer, the callback can be `lambda text: tokenizer.encode(text, add_special_tokens=False)`.

The report distinguishes a positive margin, a negative margin and a tie. It rejects candidate encodings that change the prompt prefix, collide or use multiple continuation tokens. Those cases require a task-specific scoring protocol (for example, full continuation likelihoods). This diagnostic alone does not measure model accuracy or the frequency of scoring errors on any benchmark.
