# Copy-map: story so far

Briefing for people familiar with transformers, residual streams, and induction heads.

- **Setup**: We build contexts with 20 repeated (A, B) bigrams (A=" good", B=" dog") interspersed with random filler, ending with A. GPT-2 small predicts B at ~50% via induction. We extract the final-position residual stream (`hook_resid_post`) from these "pattern" contexts, subtract the average from matched "control" contexts (same structure but ending with a random token instead of A), and use the difference as a steering vector.

- **It works**: Adding this difference direction to the residual stream of unrelated contexts (no A or B present) at alpha=1.0 pushes B to rank 1 by probability increase out of 50k tokens. On random-filler contexts, P(B) goes from ~0.008% to ~27%. The direction is selective — ~53% of all positive probability mass lands on B alone, with most of the rest going to semantically related tokens (Dog, dogs, canine).

- **Layer 9 is the sweet spot, not layer 11**: Sweeping extraction and intervention across all 12 layers, layer 9 dominates every metric — highest P(B) after intervention (0.27 vs 0.18 at layer 11), highest Δlogit (+11.0), and highest selectivity (52.7% vs 36.6% at layer 11). Layers 10–11 have higher direction norms but lower selectivity, suggesting later layers add components that dilute the copy signal.

- **Sharp onset at layers 6–7**: Layers 0–5 are essentially dead for steering (Δlogit < 1, rank > 300). Layer 6 is the first layer with a meaningful effect (Δlogit +2.2, rank 78). Layer 7 is where B first reaches rank 1 in the logit lens. This aligns with known induction head locations in GPT-2 small (heads 5.5, 6.9, etc.).

- **The logit lens tells a clean story**: The difference direction doesn't decode to B at all in early layers (rank ~6000–13000). At layer 7 it suddenly jumps to rank 1 and stays there. But peak *intervention* effectiveness lags by 2 layers (layer 9), meaning the direction becomes legible to the unembedding before it's maximally useful for steering. Later layers likely refine the signal.

- **The random vs. naturalistic gap is a softmax artifact**: On naturalistic English sentences, P(B) after intervention is much lower than on random contexts (0.05 vs 0.36 at layer 9). But the Δlogit is actually *higher* for naturalistic contexts (+12.1 vs +10.5 at layer 9). The probability gap is entirely due to the prior — naturalistic contexts have stronger competing predictions that eat probability mass, but the additive logit boost is comparable or larger.

- **Direction norm grows monotonically across layers** (33 at layer 0, 176 at layer 11) but effectiveness is non-monotonic. The direction at layer 9 (norm 111) outperforms layer 11 (norm 176). Raw magnitude is not the story.

- **Scales to 100 tokens**: We extract layer-9 copy directions for 100 randomly sampled B tokens (varying A across contexts to wash out A-specific signal). Mean Δlogit is +9.86 (std 1.65). 82/100 tokens reach rank ≤5; 37/100 reach rank 1. One outlier ("quickShip", a non-word fragment) fails completely. Rare tokens get larger Δlogit boosts than common ones — the mechanism is consistent but effectiveness varies with token frequency.

- **Copy directions are not unembedding columns**: Mean cosine similarity between a token's copy direction and its W_U column is only 0.35. Embedding alignment is even lower (0.23). Yet cos(W_E) correlates with intervention Δlogit (r=0.44) more than cos(W_U) (r=0.13) — embedding similarity predicts steering success better than unembedding similarity.

- **The copy subspace is moderately high-dimensional and distinct from W_U**: PCA on the 100 copy directions shows no sharp elbow — 15 PCs for 50% variance, 56 PCs for 90%. Pairwise cosine similarity averages 0.37, with semantically related tokens clustering together (" making"×" make" 0.72). Subspace overlap with W_U is low (0.16 at k=50 PCs vs 0.001 chance). The model's copy mechanism operates in a representational space distinct from the unembedding matrix.
