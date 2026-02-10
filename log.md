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
