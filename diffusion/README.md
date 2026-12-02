# Diffusion LM intervention readout

This is a standalone extraction of the scoring and evaluation logic used in a masked diffusion language-model intervention experiment. For each directed intervention, the experiment measured whether committing a token at one position changed the most probable token at another position. The module compares a frozen margin-only logistic predictor with a margin-plus-attention predictor. A reverse-attention control swaps the direction in which the attention weight is read, using the same fitted coefficients.

Run from the repository root with Python 3.8 or newer. The module uses the standard library and runs offline.

~~~sh
python diffusion/response_eval.py
python -B -m unittest discover -s diffusion -p 'test_*.py'
~~~

The default example contains six invented records and illustrative coefficients. It exercises the calculation. The reported values belong only to the example. Summaries of real experiments, article text, fitted research coefficients, model weights, and training data are outside this release.

To evaluate your own exported measurements, pass both --rows observations.csv and --fits fits.json. The CSV header is margin,attention,reverse_attention,flip. The margin is the cached probability difference between the two highest-ranked tokens at the receiving position. Attention is the cached receiver-to-source weight averaged over layers and heads; reverse_attention is the source-to-receiver weight. All three features range from 0 to 1. The outcome flip equals 1 when the receiver's fresh argmax changes, and 0 otherwise.

The JSON object has two predictor entries, margin_only and margin_plus_attention; see demo() for an executable schema example. Column indices 0 and 1 select the logarithms of margin and attention. Each fit supplies the column indices, training means, training scales, coefficients, and intercept. Fit these on separate inputs before scoring held-out records. The feature floor (1e-8) and probability clipping for log loss (1e-12) follow the original evaluator.

Outputs include AUROC (null for a single-class set), Brier score and binary log loss on the same rows. Lower Brier and log loss indicate better probability predictions. A flip measures a change in the model's decision; successful text reconstruction or useful intervention selection needs a separate outcome measure. Multiple rows can come from the same source text, so row counts should not be interpreted as counts of independent texts.
