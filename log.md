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

Created `multi_token.ipynb`. Extracts copy directions for 100 different B tokens at layer 9. Key design change: A varies across contexts (different random A per context, sampled from a pool of ~500 word tokens). This washes out the A-specific component so the direction captures only "copy B." Includes intervention validation on all 100 tokens, cosine similarity with W_U and W_E columns, PCA on the 100 directions, pairwise similarity matrix, and subspace overlap between the copy PCA and W_U PCA.
