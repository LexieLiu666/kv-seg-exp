"""Shadow a decode eviction on the same cache without modifying the live trajectory."""
import copy

import torch

from kv_eviction import AttentionScoreCollector


@torch.inference_mode()
def score_recent_queries(model, cache, token_ids, logical_end):
    """Replay a contiguous, unpruned decode suffix; each row has its own causal mask."""
    width = len(token_ids)
    if not 1 <= width < cache.get_seq_length():
        raise ValueError("The decode probe needs a nonempty cached prefix")
    # Qwen3 DynamicLayer.update concatenates into new tensors. Copy layer objects
    # so their assignments and subsequent disposal cannot affect the live cache.
    replay = copy.copy(cache)
    replay.layers = [copy.copy(layer) for layer in cache.layers]
    for layer in replay.layers:
        layer.keys = layer.keys[:, :, :-width]
        layer.values = layer.values[:, :, :-width]
    device = replay.layers[0].keys.device
    ids = torch.tensor([token_ids], device=device)
    pos = torch.arange(logical_end - width, logical_end, device=device)[None]
    with AttentionScoreCollector(model, width) as window, AttentionScoreCollector(model, 1) as last:
        model(input_ids=ids, position_ids=pos, past_key_values=replay, use_cache=True, logits_to_keep=1)
    scores, control = window.get_scores(), last.get_scores()
    if scores is None or control is None or scores.numel() != cache.get_seq_length():
        raise RuntimeError("Missing or misaligned shadow scores")
    return scores, control


def compare_selections(positions, pinned, baseline, window, control):
    def mask(indices):
        kept = torch.zeros_like(pinned)
        kept[indices] = True
        return kept

    base, alt, last = map(mask, (baseline, window, control))
    if not (baseline.numel() == window.numel() == control.numel()):
        raise RuntimeError("Shadow selections used different budgets")
    union = ((base | alt) & ~pinned).sum().item()
    inter = ((base & alt) & ~pinned).sum().item()
    return {
        "eligible_keep_union": union, "eligible_keep_intersection": inter,
        "w8_only": positions[alt & ~base].tolist(),
        "w1_only": positions[base & ~alt].tolist(),
        "replay_w1_swaps": int((last & ~base).sum().item()),
    }
