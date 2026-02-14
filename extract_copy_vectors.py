#!/usr/bin/env python3
"""
Extract copy vectors (δ_B) for every token in GPT-2's vocabulary at every layer.

For each target token B, we build C pattern contexts (ending with trigger A,
after many A→B bigrams) and C matched control contexts (ending with a random
token). The copy direction is mean(pattern_resids) − mean(control_resids).

Output: a .pt file with:
  - "directions": tensor (d_vocab, n_layers, d_model)
  - "metadata":   dict with all config for reproducibility

Supports checkpointing and resume: if the output file already exists, tokens
whose row is non-zero are skipped.

Usage:
    python extract_copy_vectors.py --batch-size 64 --output copy_vectors.pt
"""

import argparse
import random
import time

import torch
from tqdm import trange
from transformer_lens import HookedTransformer


# ---------------------------------------------------------------------------
# Context construction (matches multi_token.ipynb exactly)
# ---------------------------------------------------------------------------

def build_word_token_pool(model):
    """
    Collect all single-token words: leading space + lowercase alpha, 3–8 chars.
    """
    pool = []
    for token_id in range(model.cfg.d_vocab):
        decoded = model.to_string(token_id)
        if (
            decoded.startswith(" ")
            and decoded[1:].isalpha()
            and decoded[1:].islower()
            and 3 <= len(decoded) <= 8
        ):
            pool.append(token_id)
    return pool


def random_filler(n, exclude, d_vocab):
    """Sample n token IDs uniformly from [0, d_vocab), excluding `exclude`."""
    tokens = []
    while len(tokens) < n:
        t = random.randint(0, d_vocab - 1)
        if t not in exclude:
            tokens.append(t)
    return tokens


def build_pattern_context(a_id, b_id, num_pairs, num_filler, d_vocab):
    """
    [filler][A B][filler][A B]...[filler][A B][filler][A]
    Ends with A so the model should predict B.
    """
    exclude = {a_id, b_id}
    tokens = []
    for _ in range(num_pairs):
        tokens.extend(random_filler(num_filler, exclude, d_vocab))
        tokens.append(a_id)
        tokens.append(b_id)
    tokens.extend(random_filler(num_filler, exclude, d_vocab))
    tokens.append(a_id)
    return tokens


def build_control_context(a_id, b_id, num_pairs, num_filler, d_vocab):
    """
    Same as pattern but ends with a random token instead of A.
    """
    exclude = {a_id, b_id}
    tokens = []
    for _ in range(num_pairs):
        tokens.extend(random_filler(num_filler, exclude, d_vocab))
        tokens.append(a_id)
        tokens.append(b_id)
    tokens.extend(random_filler(num_filler, exclude, d_vocab))
    tokens.append(random_filler(1, exclude, d_vocab)[0])
    return tokens


# ---------------------------------------------------------------------------
# Memory-efficient residual extraction via hooks
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_final_resids(model, input_ids, n_layers, d_model):
    """
    Run model on input_ids and return hook_resid_post[:, -1, :] at every layer.
    Uses hooks instead of run_with_cache to avoid storing full (batch, seq, d_model).
    Returns: tensor (batch, n_layers, d_model) on CPU.
    """
    resids = torch.zeros(input_ids.shape[0], n_layers, d_model)

    def make_hook(layer_idx):
        def hook_fn(activation, hook):
            resids[:, layer_idx, :] = activation[:, -1, :].detach().cpu()
        return hook_fn

    hooks = [
        (f"blocks.{l}.hook_resid_post", make_hook(l))
        for l in range(n_layers)
    ]
    model.run_with_hooks(input_ids, fwd_hooks=hooks)
    return resids


def extract_final_resids_batched(model, input_ids, batch_size, n_layers, d_model):
    """
    Run extract_final_resids in sub-batches of batch_size.
    input_ids: (N, seq_len) on CPU. Moved to model device internally.
    Returns: (N, n_layers, d_model) on CPU.
    """
    device = next(model.parameters()).device
    n = input_ids.shape[0]
    all_resids = torch.zeros(n, n_layers, d_model)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = input_ids[start:end].to(device)
        all_resids[start:end] = extract_final_resids(model, batch, n_layers, d_model)
    return all_resids


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Extract copy vectors for every token at every layer."
    )
    p.add_argument("--batch-size", type=int, default=64,
                   help="Contexts per forward pass (controls GPU memory)")
    p.add_argument("--contexts-per-token", type=int, default=10,
                   help="C: pattern/control pairs per B token")
    p.add_argument("--num-pairs", type=int, default=20,
                   help="(A,B) bigrams per context")
    p.add_argument("--num-filler", type=int, default=10,
                   help="Random filler tokens between pairs")
    p.add_argument("--output", type=str, default="copy_vectors.pt",
                   help="Output file path")
    p.add_argument("--model", type=str, default="gpt2",
                   help="HuggingFace model name")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed")
    p.add_argument("--dtype", type=str, default="float32",
                   choices=["float32", "float16"],
                   help="Storage dtype for output tensor")
    p.add_argument("--checkpoint-every", type=int, default=1000,
                   help="Save intermediate results every N tokens")
    return p.parse_args()


def main():
    args = parse_args()

    # --- Seed ---
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # --- Device ---
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Device: {device}")

    # --- Load model ---
    print(f"Loading model: {args.model}")
    model = HookedTransformer.from_pretrained(args.model, device=device)
    model.eval()

    d_vocab = model.cfg.d_vocab
    n_layers = model.cfg.n_layers
    d_model = model.cfg.d_model
    print(f"Vocab: {d_vocab}, Layers: {n_layers}, d_model: {d_model}")

    # --- Build A pool ---
    a_pool = build_word_token_pool(model)
    print(f"A pool size: {len(a_pool)}")

    # --- Expected context length ---
    ctx_len = args.num_pairs * (args.num_filler + 2) + args.num_filler + 1
    print(f"Context length: {ctx_len} tokens")

    # --- Allocate or load checkpoint ---
    storage_dtype = torch.float32 if args.dtype == "float32" else torch.float16
    skipped = 0

    try:
        checkpoint = torch.load(args.output, weights_only=True)
        directions = checkpoint["directions"].float()  # work in float32
        # Count already-computed tokens (non-zero rows)
        computed_mask = directions.abs().sum(dim=(1, 2)) > 0
        skipped = computed_mask.sum().item()
        print(f"Loaded checkpoint from {args.output}: {skipped}/{d_vocab} tokens already computed")
    except FileNotFoundError:
        directions = torch.zeros(d_vocab, n_layers, d_model)
        print("Starting fresh (no checkpoint found)")

    # --- Metadata ---
    metadata = {
        "model": args.model,
        "seed": args.seed,
        "contexts_per_token": args.contexts_per_token,
        "num_pairs": args.num_pairs,
        "num_filler": args.num_filler,
        "context_length": ctx_len,
        "d_vocab": d_vocab,
        "n_layers": n_layers,
        "d_model": d_model,
        "dtype": args.dtype,
        "a_pool_size": len(a_pool),
        "batch_size": args.batch_size,
    }

    # --- Main loop ---
    C = args.contexts_per_token
    t0 = time.time()
    computed_this_run = 0

    for b_id in trange(d_vocab, desc="Extracting copy vectors"):
        # Skip if already computed (checkpoint resume)
        if directions[b_id].abs().sum() > 0:
            continue

        # Sample C different A tokens, excluding B
        pool = [t for t in a_pool if t != b_id]
        if len(pool) < C:
            # Not enough A tokens — skip (shouldn't happen with ~2000+ pool)
            continue
        a_samples = random.sample(pool, k=C)

        # Build 2C contexts: C pattern + C control, paired by A
        all_contexts = []
        for a_id in a_samples:
            pat = build_pattern_context(a_id, b_id, args.num_pairs, args.num_filler, d_vocab)
            ctrl = build_control_context(a_id, b_id, args.num_pairs, args.num_filler, d_vocab)
            all_contexts.append(pat)
            all_contexts.append(ctrl)

        # Stack into tensor: (2C, ctx_len)
        input_ids = torch.tensor(all_contexts, dtype=torch.long)

        # Extract residuals at final position for all layers: (2C, n_layers, d_model)
        resids = extract_final_resids_batched(
            model, input_ids, args.batch_size, n_layers, d_model
        )

        # Split into pattern (even indices) and control (odd indices)
        pattern_resids = resids[0::2]  # (C, n_layers, d_model)
        control_resids = resids[1::2]  # (C, n_layers, d_model)

        # Difference direction: mean(pattern) - mean(control)
        directions[b_id] = pattern_resids.mean(dim=0) - control_resids.mean(dim=0)
        computed_this_run += 1

        # Checkpoint
        if computed_this_run % args.checkpoint_every == 0:
            save_dict = {
                "directions": directions.to(storage_dtype),
                "metadata": metadata,
            }
            torch.save(save_dict, args.output)
            elapsed = time.time() - t0
            print(f"\n  Checkpoint: {skipped + computed_this_run}/{d_vocab} done, "
                  f"{elapsed:.0f}s elapsed")

    # --- Final save ---
    elapsed = time.time() - t0
    save_dict = {
        "directions": directions.to(storage_dtype),
        "metadata": metadata,
    }
    torch.save(save_dict, args.output)
    print(f"\nSaved to {args.output}")

    # --- Summary stats ---
    print(f"\nTotal time: {elapsed:.1f}s ({elapsed/60:.1f}m)")
    print(f"Tokens computed this run: {computed_this_run}")
    print(f"Tokens from checkpoint: {skipped}")

    norms = directions.norm(dim=2)  # (d_vocab, n_layers)
    zero_tokens = (norms.sum(dim=1) == 0).sum().item()
    print(f"Zero-direction tokens: {zero_tokens}")

    print("\nMean direction norm per layer:")
    # Only over non-zero tokens
    nonzero_mask = norms.sum(dim=1) > 0
    if nonzero_mask.any():
        nonzero_norms = norms[nonzero_mask]  # (N, n_layers)
        for layer in range(n_layers):
            mean_norm = nonzero_norms[:, layer].mean().item()
            print(f"  Layer {layer:2d}: {mean_norm:.4f}")


if __name__ == "__main__":
    main()
