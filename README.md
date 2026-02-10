# copy-map

Experiments in finding residual stream directions that control token copying in transformers.

## What this is

When a transformer sees repeated (A, B) bigrams in context and then sees A at the end, it predicts B (via induction heads). We extract the residual stream direction responsible for this and test whether injecting it into unrelated contexts causes B's probability to increase selectively.

## Current state

One notebook (`residual_stream_copy.ipynb`) that:
- Builds contexts with repeated (A, B) pairs using GPT-2 small
- Extracts and averages the final-layer residual stream
- Compares a naive "raw average" direction vs. a "difference" direction (pattern contexts minus control contexts)
- Tests both via activation patching on random and naturalistic sentences
- Measures selectivity (how much of the probability boost lands on B vs. other tokens)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch transformer_lens jupyter ipykernel
jupyter notebook residual_stream_copy.ipynb
```

## See also

- `log.md` — chronological record of what's been done
