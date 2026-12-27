"""
decoding.py — Four decoding strategies for Part 3

All use model.forward() only — model.generate() is BANNED.

Strategies:
  1. greedy_decode  — argmax at each step
  2. topk_decode    — sample from top-k candidates
  3. topp_decode    — nucleus (top-p) sampling
  4. beam_search    — beam search with width 1, 2, or 4
"""

import time
from typing import List, Tuple

import torch
import torch.nn.functional as F


# ────────────────────────────────────────────────────────────────────
# 1. Greedy decoding
# ────────────────────────────────────────────────────────────────────

@torch.no_grad()
def greedy_decode(model, input_ids: torch.Tensor, max_new_tokens: int,
                  eos_id: int, **kwargs) -> List[int]:
    """Pick the highest probability token at every step."""
    ids = input_ids.clone()
    past_kv = None

    for _ in range(max_new_tokens):
        if past_kv is None:
            out = model.forward(input_ids=ids, use_cache=True)
        else:
            out = model.forward(input_ids=ids[:, -1:], past_key_values=past_kv, use_cache=True)

        logits = out.logits
        past_kv = out.past_key_values
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, next_token], dim=1)

        if next_token.item() == eos_id:
            break

    return ids[0].tolist()


# ────────────────────────────────────────────────────────────────────
# 2. Top-k sampling
# ────────────────────────────────────────────────────────────────────

@torch.no_grad()
def topk_decode(model, input_ids: torch.Tensor, max_new_tokens: int,
                eos_id: int, k: int = 50, temperature: float = 1.0,
                **kwargs) -> List[int]:
    """Sample from the top-k highest probability tokens."""
    ids = input_ids.clone()
    past_kv = None

    for _ in range(max_new_tokens):
        if past_kv is None:
            out = model.forward(input_ids=ids, use_cache=True)
        else:
            out = model.forward(input_ids=ids[:, -1:], past_key_values=past_kv, use_cache=True)

        logits = out.logits[:, -1, :] / max(temperature, 1e-8)
        past_kv = out.past_key_values

        # Keep only top-k, zero everything else
        topk_logits, topk_indices = logits.topk(k, dim=-1)
        probs = F.softmax(topk_logits, dim=-1)
        sampled_pos = torch.multinomial(probs, num_samples=1)
        next_token = topk_indices.gather(-1, sampled_pos)

        ids = torch.cat([ids, next_token], dim=1)
        if next_token.item() == eos_id:
            break

    return ids[0].tolist()


# ────────────────────────────────────────────────────────────────────
# 3. Top-p (nucleus) sampling
# ────────────────────────────────────────────────────────────────────

@torch.no_grad()
def topp_decode(model, input_ids: torch.Tensor, max_new_tokens: int,
                eos_id: int, p: float = 0.9, temperature: float = 1.0,
                **kwargs) -> List[int]:
    """Sample from the smallest set of tokens whose cumulative probability >= p."""
    ids = input_ids.clone()
    past_kv = None

    for _ in range(max_new_tokens):
        if past_kv is None:
            out = model.forward(input_ids=ids, use_cache=True)
        else:
            out = model.forward(input_ids=ids[:, -1:], past_key_values=past_kv, use_cache=True)

        logits = out.logits[:, -1, :] / max(temperature, 1e-8)
        past_kv = out.past_key_values
        probs = F.softmax(logits, dim=-1)

        # Sort descending, compute cumulative sum
        sorted_probs, sorted_indices = probs.sort(dim=-1, descending=True)
        cumulative = sorted_probs.cumsum(dim=-1)

        # Mask out tokens beyond the nucleus
        mask = (cumulative - sorted_probs) >= p
        sorted_probs[mask] = 0.0
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)

        sampled_pos = torch.multinomial(sorted_probs, num_samples=1)
        next_token = sorted_indices.gather(-1, sampled_pos)

        ids = torch.cat([ids, next_token], dim=1)
        if next_token.item() == eos_id:
            break

    return ids[0].tolist()


# ────────────────────────────────────────────────────────────────────
# 4. Beam search
# ────────────────────────────────────────────────────────────────────

@torch.no_grad()
def beam_search(model, input_ids: torch.Tensor, max_new_tokens: int,
                eos_id: int, beam_width: int = 4,
                length_penalty: float = 1.0, **kwargs) -> List[int]:
    """
    Beam search maintaining beam_width hypotheses at each step.
    Score = cumulative_log_prob / len^length_penalty
    """
    device = input_ids.device
    prompt = input_ids[0].tolist()

    # (cumulative_log_prob, sequence, finished)
    beams = [(0.0, prompt, False)]
    completed = []

    for _ in range(max_new_tokens):
        if not beams:
            break

        candidates = []
        for score, seq, finished in beams:
            if finished:
                candidates.append((score, seq, True))
                continue

            inp = torch.tensor([seq], dtype=torch.long, device=device)
            out = model.forward(input_ids=inp)
            logits = out.logits[0, -1, :]
            log_probs = F.log_softmax(logits, dim=-1)

            # Expand with top-beam_width tokens
            top_lp, top_ids = log_probs.topk(beam_width)
            for lp, tid in zip(top_lp.tolist(), top_ids.tolist()):
                new_seq = seq + [tid]
                new_score = score + lp
                is_eos = (tid == eos_id)
                candidates.append((new_score, new_seq, is_eos))

        # Sort by length-normalized score
        candidates.sort(
            key=lambda x: x[0] / (len(x[1]) ** length_penalty),
            reverse=True
        )

        beams = []
        for cum_lp, seq, finished in candidates:
            if finished:
                completed.append((cum_lp / (len(seq) ** length_penalty), seq))
            else:
                beams.append((cum_lp, seq, False))
            if len(beams) >= beam_width:
                break

        # Early stop if best completed > best active
        if completed and beams:
            best_active = max(s / (len(sq) ** length_penalty) for s, sq, _ in beams)
            best_done = max(s for s, _ in completed)
            if best_done >= best_active:
                break

    # Add remaining active beams to completed
    for s, seq, _ in beams:
        completed.append((s / (len(seq) ** length_penalty), seq))

    _, best_seq = max(completed, key=lambda x: x[0])
    return best_seq


# ── Timing helper ──────────────────────────────────────────────────

def timed_decode(decode_fn, *args, **kwargs) -> Tuple[List[int], float]:
    """Run decoding and return (tokens, elapsed_seconds)."""
    t0 = time.perf_counter()
    result = decode_fn(*args, **kwargs)
    return result, time.perf_counter() - t0
