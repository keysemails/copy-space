# Log

## 2025-02-09

### Initial experiment: residual stream direction for token copying

Created `residual_stream_copy.ipynb`. The experiment:

1. **Setup**: GPT-2 small via TransformerLens, token pair A=" good", B=" dog".
2. **Pattern contexts**: 20 (A, B) bigrams interspersed with random filler tokens, ending with A. Model predicts B at ~50% probability (induction works).
3. **Raw average direction**: Average the final-layer residual stream (pre-LN) across 10 pattern contexts. Injecting this at alpha=1.0 boosts P(B) ~200x on random contexts. B ranks #1 by probability increase.
4. **Difference direction**: Also average residual streams from control contexts (same patterns, but ending with a random token instead of A). Subtract control from pattern. This isolates the "A was just seen → predict B" component. Much more selective — at alpha=1.0 on a single context, B jumps to rank #1 with P(B) ~4%.
5. **Head-to-head comparison** (section 11): Both directions unit-normalized, same alpha, same test contexts. Selectivity metric = fraction of positive probability mass landing on B.
6. **Average effect comparison** (section 12): Both directions (unnormalized, alpha=1.0) tested on 20 random + 8 naturalistic English sentences. Reports mean P(B) boost, selectivity, and rank for each.

Key finding: the difference direction is substantially more selective than the raw average. The raw average works but leaks probability to many other tokens. The difference direction concentrates the boost on B and semantically related tokens (Dog, dogs, canine, etc.).

### Layer sweep notebook

Created `layer_sweep.ipynb`. Extracts the difference direction at every layer (0–11) and intervenes at that same layer. Uses truly random filler tokens (uniform from full vocab, no curated pool). Reports per-layer: P(B), Δlogit(B), selectivity, rank, logit lens decoding, and random vs. naturalistic breakdown.

Key findings:
- **Layer 9 dominates**: highest P(B) (0.27), Δlogit (+11.0), and selectivity (52.7%). Not the final layer.
- **Sharp onset at layers 6–7**: layers 0–5 are dead for steering. Layer 7 is where B first hits rank 1 in the logit lens, consistent with induction heads at layers 5–7.
- **Peak intervention lags logit lens by 2 layers**: B is legible at layer 7 but steering is best at layer 9. Layers 7–9 refine the signal.
- **Layers 10–11 degrade**: higher direction norm but lower selectivity (46%, 36.6%). Later layers add noise.
- **Random vs. nat gap is a softmax artifact**: Δlogit is actually higher for naturalistic contexts (+12.1 vs +10.5 at layer 9). The probability gap comes from stronger competing predictions in real text.
- **Truly random filler improved rank**: uniform vocab sampling → rank 1 at layers 9–11 (was rank 3 with curated pool).

### Multi-token geometry notebook

Created `multi_token.ipynb`. Extracts copy directions for 100 different B tokens at layer 9. Key design change: A varies across contexts (different random A per context, sampled from a pool of ~500 word tokens). This washes out the A-specific component so the direction captures only "copy B."

Token pool: B tokens sampled randomly from all qualifying word tokens in the vocab (leading space, lowercase alpha, 3–8 chars), not biased toward common/low-ID tokens. This gives a mix of common and rare tokens.

Key results:

**Intervention validation (section 3):**
- Works on 89/100 tokens at rank ≤10. 82/100 reach rank ≤5. 37/100 reach rank 1.
- Mean Δlogit: +9.86 (std 1.65). Higher than the common-token-only run (+8.86) because rare tokens have lower baselines to push against.
- Mean multiplier: 16,130x (median 6,004x). Huge variance driven by baseline P(B) — rare tokens get enormous multipliers.
- One clear outlier: "quickShip" (Δlogit +2.95, rank 30260) — a non-word fragment the model can't copy reliably. Top performers are rare tokens ("iu" +13.95, "FILE" +13.55, "IPP" +13.02).

**Geometry (sections 4–7):**
- **cos(copy_dir, W_U[:, B])**: mean 0.35, range 0.27–0.43. Moderate but not high — the copy direction is NOT just the unembedding column. There's substantial additional structure.
- **cos(copy_dir, W_E[B, :])**: mean 0.23, lower than W_U. Embedding is less aligned than unembedding.
- **Correlation with effectiveness**: cos(W_E) correlates with Δlogit (r=0.44) more than cos(W_U) (r=0.13). Surprising — embedding similarity predicts intervention success better than unembedding similarity.
- **PCA**: no sharp elbow. 15 PCs for 50% variance, 56 PCs for 90%. The copy directions occupy a moderately high-dimensional subspace — not rank-1 (no single "copy gate") but not fully independent either.
- **Pairwise cosine similarity**: mean 0.37, range 0.08–0.72. Most similar pairs are semantically related (" making"×" make" 0.72, " better"×" more" 0.67, " mil"×" million" 0.64). There's meaningful shared structure, but also substantial token-specific variation.
- **Subspace overlap with W_U**: low. At k=50 PCs, overlap is only 0.16 (chance is 0.0013). The copy subspace is distinct from the W_U subspace — the model is NOT just writing unembedding vectors into the residual stream. The copy mechanism operates in a different representational space that gets projected to token predictions downstream.
