Modern language models use a context embedding $\lambda$ to predict a distribution over next tokens. Tokens have a canonical representation in the output space defined by the model's unembedding matrix $\Gamma$ (where each token corresponds to a row of $\Gamma$). The predicted distribution for a context $\lambda$ is then given by $p(\gamma_i | \lambda) = \text{softmax}(\gamma_i \lambda)$.

While the logits are computed as the dot product between the context embedding $\lambda$ and the unembedding for each token $\gamma_i$, there is reason to believe that these representations do not live in the same space. In fact, the unembeddings can be thought of as linear functionals operating on the embedding space $\Lambda$. These notions of separate spaces can be formalized through the lens of the information geometry of exponential families; the context embedding $\lambda$ is the natural parameter of the softmax distribution over tokens, and the unembedding $\gamma_i$ is the sufficient statistic.

Information geometry equips us with a sense of duality, where the natural parameters (the context embeddings) and the mean parameters (the unembeddings) can both be used to parameterize the same softmax distribution. In our case, the context embedding $\lambda$ is the hidden state of a language model (which we will refer to as the *primal space*), and the mean parameters are a weighted combination of the unembeddings $\mathbb{E}[\gamma_i | \lambda]$ (which we will refer to as the *dual space*).

The token unembeddings live in the dual space, and the unembedding vector corresponding to each token can be thought of as the canonical representation in the dual space. While we *can* map vectors from the dual space back to the primal space, this requires us to use the inverse covariance $\text{Cov}[\gamma_i | \lambda]^{-1}$. Notably, this covariance matrix is context dependent so the canonical dual space representation of each token changes depending on the current location in the model's hidden state.

However, we observe that models have a well-studied mechanism for doing fairly naive copying of arbitrary tokens: induction heads. Induction heads are able to complete sequences of the form $[A] [B] \ldots [A] \rightarrow [A] [B] \ldots [A] [B]$. We might expect that the model has learned a primal representation of most of the tokens in its vocabulary that nearly always unembeds to the target token regardless of the context given the success of induction heads.

## Experimental setup

To explore this, we construct synthetic contexts that activate induction heads in GPT-2 small (12 layers, $d_\text{model} = 768$, 50k vocab). Each context contains 20 repeated $(A, B)$ bigrams interspersed with random filler tokens, and ends with $A$:

$$[\text{filler}] \; A \; B \; [\text{filler}] \; A \; B \; \ldots \; [\text{filler}] \; A$$

The model predicts $B$ at the final position with roughly 50% probability via induction.

We extract the hidden state $\lambda$ at the final position (just before the prediction of $B$) from these *pattern contexts*. We also extract hidden states from matched *control contexts* that are identical except the final token is a random filler token instead of $A$. The control contexts have the same $(A, B)$ bigrams in the body, so the model has seen the same induction patterns; only the final-position trigger is absent.

The difference in means, $\delta_B = \mathbb{E}[\lambda_\text{pattern}] - \mathbb{E}[\lambda_\text{control}]$, isolates the component of the hidden state that is specifically responsible for "I just saw $A$, so predict $B$." Crucially, this subtraction removes the large context-dependent background, leaving only the copy signal.

To test whether $\delta_B$ is a genuine primal-space representation of "copy $B$," we inject it into the hidden state of unrelated contexts where neither $A$ nor $B$ has appeared. If $\delta_B$ carries a context-independent primal representation of $B$, this injection should cause $B$'s probability to increase selectively.

### Varying $A$ to isolate the $B$-specific signal

In our multi-token experiments, we use a different $A$ token for each context in which we extract $\delta_B$. Over $C = 10$ contexts per $B$ token, 10 different $A$ tokens are used. Averaging over these washes out the $A$-specific component so that $\delta_B$ captures only the "copy $B$" signal, not the "I just saw this particular $A$" signal.

## Results

### The difference direction works as a steering vector

Adding $\delta_B$ (at layer 9) to unrelated contexts pushes $B$ to rank 1 out of 50k tokens. On random-filler contexts, $P(B)$ goes from $\sim$0.008% to $\sim$27%. The direction is selective: $\sim$53% of all positive probability mass lands on $B$ alone, with most of the rest going to morphologically or semantically related tokens (*Dog*, *dogs*, *canine* for $B$ = " dog").

### Layer 9 is the optimal intervention point

Sweeping extraction and intervention across all 12 layers, layer 9 dominates every metric: highest $P(B)$ after intervention (0.27 vs 0.18 at layer 11), highest $\Delta$logit (+11.0), and highest selectivity (52.7% vs 36.6% at layer 11). Layers 10--11 have higher direction norms but lower selectivity, suggesting later layers add components that dilute the copy signal.

The copy signal appears sharply at layers 6--7 (consistent with known induction head locations in GPT-2 small), but peak steering effectiveness lags by 2 layers. The direction becomes legible to the unembedding at layer 7 but is maximally useful for causal intervention at layer 9. This suggests layers 7--9 refine the primal copy representation.

### The mechanism generalizes across 100 tokens

We extract $\delta_B$ at layer 9 for 100 randomly sampled $B$ tokens (with varying $A$). The mechanism is consistent: mean $\Delta$logit is +9.86 (std 1.65), 82/100 tokens reach rank $\leq$ 5, and 37/100 reach rank 1. Rare tokens receive larger logit boosts than common ones, because their baseline probability is lower and there is less competition. One outlier token ("quickShip", a non-word fragment) fails entirely, suggesting the induction mechanism is not equally reliable for all tokens in the vocabulary.

### Copy directions are not dual-space representations

This is the central finding. If the copy mechanism worked by writing the dual-space (unembedding) representation of $B$ into the hidden state, we would expect high cosine similarity between $\delta_B$ and $\gamma_B$ (the column of $\Gamma$ corresponding to $B$). Instead, we find:

- $\cos(\delta_B, \gamma_B)$: mean 0.35 across 100 tokens. The copy direction is moderately aligned with the unembedding column but far from identical.
- $\cos(\delta_B, e_B)$ where $e_B$ is the embedding row: mean 0.23, even lower.
- Correlation with effectiveness: $\cos(\delta_B, e_B)$ correlates with intervention $\Delta$logit ($r = 0.44$) more strongly than $\cos(\delta_B, \gamma_B)$ ($r = 0.13$). Embedding similarity, not unembedding similarity, predicts how well the steering works.

### The copy subspace is distinct from the unembedding subspace

PCA on the 100 copy directions reveals a moderately high-dimensional subspace: 15 PCs explain 50% of variance, 56 PCs for 90%. There is no sharp elbow, ruling out a single shared "copy gate" direction (rank-1) as well as fully independent per-token directions (rank-100).

Pairwise cosine similarity between copy directions averages 0.37. Semantically related tokens cluster together (" making" $\times$ " make": 0.72, " better" $\times$ " more": 0.67, " mil" $\times$ " million": 0.64), indicating the shared structure is at least partially semantic.

Most importantly, the subspace spanned by the top PCs of the copy directions has very low overlap with the subspace spanned by the top PCs of the corresponding unembedding columns. At $k = 50$ PCs, the overlap is 0.16 (chance level is 0.001). The model's copy mechanism operates in a region of primal space that is largely orthogonal to the structure of the unembedding matrix.

## Interpretation

These results support the information-geometric picture: the primal and dual spaces are genuinely distinct. The copy directions $\delta_B$ are not simply the unembedding vectors $\gamma_B$ (dual representations) written into the residual stream. They are primal-space objects that the model has learned to produce via induction heads, and that the remaining layers of the network transform into the correct logit pattern through a nontrivial computation.

The moderate cosine similarity ($\sim$0.35) with the unembedding column suggests that the copy direction has *some* component along $\gamma_B$ -- it does partially "point toward" $B$ in the dual sense -- but the majority of its structure lies elsewhere. The fact that the copy subspace is nearly orthogonal to the $\Gamma$ subspace suggests that this "elsewhere" is not just noise: the model is using dimensions of the hidden state that the unembedding matrix does not primarily occupy, and relying on the downstream layers to route this signal appropriately.

The correlation between embedding similarity and effectiveness ($r = 0.44$) compared to unembedding similarity ($r = 0.13$) is suggestive. One interpretation is that the OV circuits of induction heads operate on the input embeddings: the copy direction is closer to a transformed version of $e_B$ than of $\gamma_B$, consistent with the information flow $e_B \rightarrow W_{OV} \rightarrow \delta_B \rightarrow \text{later layers} \rightarrow \gamma_B^\top \delta_B$.

## Questions for you

hi Victor! Todd and I were talking about the whole residual stream vs. unembedding space, primal/dual idea and I realized that LLMs penchant for copying might help us residual stream vectors that select a specific tokens. So to test this, we used the models habit of repeating previous $[A][B]$ sequences to isolate a 'write [B]' vector by subtracting the average hidden state of contexts from random strings from the average hidden state ofcontexts that include many $[A][B]$ pairs and end with $[A]$. We call these 'copy vectors' (denoted $\delta$, but maybe you have a better notation idea) and they consistently select the target token as the top-1, when added to the hidden state of unrelated contexts (without scaling, i.e., $\alpha=1$). Feels like they might have some relation to a kind of token-basis for the primal space? Or maybe I'm being naive.

This seems interesting for multiple reasons. For instance: if a model needs to select between tokens $X$ and $Y$, will it sometimes output $Z$ because $\delta_X$ and $\delta_Y$ aren't fully orthogonal? Can we predict in advance when and how it will make these mistakes?

A few other questions this might connect to. First, are these copy vectors actually primal-space representations, or do they just tee up MLP computations in the downstream layers that do the real selecting? Second, what lives in the null space of the matrix of all copy vectors? Essentially, do the copy vectors represent how the model stores its 'guess' with the null space being a workspace that gets factored out in the final layers? Third, does any of this connect to token entanglement in the subliminal learning literature? Maybe subliminal learning is caused by weak off-target correlation?

Anyway, just wanted to loop you in since I'm running some experiments to find copy vectors and explore them, but I feel like you'd have better ideas of what to do with them and and how to conceptualize them in your dual space framework. If this seems interesting let's talk sometime, but no worries if it doesn't.


