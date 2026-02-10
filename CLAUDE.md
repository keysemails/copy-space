# Instructions for Claude

## Project

Mechanistic interpretability experiments on token copying in transformers. We're trying to find and isolate residual stream directions that cause the model to predict specific tokens, starting with induction (in-context copying of bigrams).

## Environment

- Python venv at `.venv/`. Always use `.venv/bin/pip` or activate it before running anything.
- Main notebook: `residual_stream_copy.ipynb`
- Model: GPT-2 small via TransformerLens (HookedTransformer)
- Runs on MPS (Apple Silicon) or CPU

## Conventions

- Token pairs are called A (trigger) and B (target). A=" good", B=" dog" is the current pair.
- "Raw average" = mean residual stream from pattern contexts (ending with A)
- "Difference direction" = raw average minus control average (control = same patterns but ending with random token)
- Intervention = adding a direction to `blocks.{last_layer}.hook_resid_post` at the final token position via TransformerLens hooks
- Selectivity = fraction of total positive Δp that lands on TOKEN_B

## Style

- Jupyter notebooks, not scripts
- Comment thoroughly — this is research code meant to be read and understood
- Keep all hyperparameters in a single config cell at the top
- When adding new experiments, add them as new numbered sections in the notebook
- Update `log.md` when significant new results or experiments are added

## What's been done

See `log.md` for full history. The current notebook covers:
- Extracting raw average and difference directions from the final layer
- Intervention via activation patching
- Alpha sweeps
- Selectivity comparison (raw avg vs. difference)
- Testing on random and naturalistic contexts

## Likely next directions

- Try different (A, B) pairs to see if the direction generalizes or is pair-specific
- Extract directions at intermediate layers, not just the final one
- Look at attention patterns (which heads are induction heads)
- More sophisticated baselines (e.g., contexts with A at the end but no prior A→B pairs)
- Project onto the B-vs-not-B logit direction for a more targeted intervention
