# copy-map

Experiments in finding residual stream directions that control token copying in transformers.

## What this is

When a transformer sees repeated (A, B) bigrams in context and then sees A at the end, it predicts B (via induction heads). We extract the residual stream direction responsible for this and test whether injecting it into unrelated contexts causes B's probability to increase selectively.

## Key findings so far

- A simple difference-in-means direction (pattern contexts minus control contexts) works as a steering vector for token copying. At alpha=1.0, it pushes the target token to rank 1 out of 50k with ~53% selectivity.
- **Layer 9 is the best intervention point**, not the final layer. It has the highest P(B), Δlogit, and selectivity. Layers 10–11 have higher direction norms but lower selectivity — later layers dilute the signal.
- The copy signal appears sharply at layers 6–7 (matching known induction head locations), but peak steering effectiveness lags by 2 layers.
- The apparent gap between random and naturalistic contexts is a softmax artifact — Δlogit is comparable or higher on real text.

See `summary.md` for a detailed briefing.

## Notebooks

- `residual_stream_copy.ipynb` — initial experiment: extract copy direction at the final layer, compare raw average vs. difference direction, test on random and naturalistic contexts
- `layer_sweep.ipynb` — extract and intervene at every layer (0–11), find the best layer for steering
- `multi_token.ipynb` — scale to 100 B tokens (with varying A), study geometry of copy directions vs. W_U/W_E, PCA, pairwise similarity

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch transformer_lens jupyter ipykernel
jupyter notebook
```

## See also

- `summary.md` — 8-point briefing on setup and results for people familiar with transformers
- `log.md` — chronological record of what's been done
