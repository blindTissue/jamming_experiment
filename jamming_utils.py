import math
from typing import Literal

import torch
import torch.nn.functional as F


def _resolve_focus_layers(
    num_layers: int, focus_layers: list[int] | Literal["all", "mid_late"] | None
) -> list[int]:
    if focus_layers is None or focus_layers == "all":
        return list(range(num_layers))
    if focus_layers == "mid_late":
        start = int(0.60 * num_layers)
        end = max(start + 1, int(0.80 * num_layers))
        return list(range(start, min(end, num_layers)))
    return [i for i in focus_layers if 0 <= i < num_layers]


def _compute_layer_scores(
    query_values: dict[str, torch.Tensor],
    keys: list[torch.Tensor],
    values: list[torch.Tensor],
    clip_quantiles: tuple[float, float] = (0.01, 0.99),
    normalize_v: bool = True,
) -> torch.Tensor:
    """
    Compute robust token scores per layer.
    Returns shape: (num_layers, token_num)
    """
    per_layer_scores: list[torch.Tensor] = []

    for i in range(len(keys)):
        q = query_values[f"layer{i}_query"].to(torch.float32)  # (1, 1, hidden_dim)
        k = keys[i].to(device=q.device, dtype=torch.float32)  # (T, 8, 128)
        v = values[i].to(device=q.device, dtype=torch.float32)  # (T, 8, 128)

        # Qwen3-0.6B GQA: q_heads=16, kv_heads=8, head_dim=128
        q = q.view(16, 128)
        k = k.view(k.shape[0], 8, 128).repeat_interleave(2, dim=1)  # (T, 16, 128)
        v = v.view(v.shape[0], 8, 128).repeat_interleave(2, dim=1)  # (T, 16, 128)

        if normalize_v:
            # Prevent raw value-vector magnitude from dominating token rank.
            v = F.normalize(v, dim=-1)

        logits = torch.einsum("hd,thd->th", q, k) / math.sqrt(128.0)  # (T, 16)

        # Keep ranking while avoiding exp overflow.
        logits = logits - logits.max()
        weights = torch.exp(logits)  # <= 1

        contrib = (weights.unsqueeze(-1) * v).norm(dim=-1)  # (T, 16)

        lo = torch.quantile(contrib, clip_quantiles[0])
        hi = torch.quantile(contrib, clip_quantiles[1])
        contrib = contrib.clamp(min=lo, max=hi)

        token_score = contrib.mean(dim=-1)  # (T,)

        # Per-layer robust scaling: make layers comparable.
        median = token_score.median()
        mad = (token_score - median).abs().median().clamp_min(1e-6)
        token_score = (token_score - median) / mad
        token_score = torch.nan_to_num(token_score, nan=0.0, posinf=0.0, neginf=0.0)

        per_layer_scores.append(token_score)

    min_tokens = min(s.shape[0] for s in per_layer_scores)
    return torch.stack([s[:min_tokens] for s in per_layer_scores], dim=0)


def find_jamming_tokens_robust(
    query_values: dict[str, torch.Tensor],
    keys: list[torch.Tensor],
    values: list[torch.Tensor],
    top_k: int = 20,
    focus_layers: list[int] | Literal["all", "mid_late"] | None = "mid_late",
    trim_layer_frac: float = 0.10,
    clip_quantiles: tuple[float, float] = (0.01, 0.99),
    normalize_v: bool = True,
    return_layer_scores: bool = False,
):
    """
    Robust jamming-token finder with:
    1) outlier suppression via winsorization,
    2) optional focus on selected layers.
    """
    layer_scores = _compute_layer_scores(
        query_values=query_values,
        keys=keys,
        values=values,
        clip_quantiles=clip_quantiles,
        normalize_v=normalize_v,
    )

    selected_ids = _resolve_focus_layers(layer_scores.shape[0], focus_layers)
    selected = layer_scores[selected_ids]

    if selected.shape[0] >= 5 and trim_layer_frac > 0:
        cut = max(1, int(selected.shape[0] * trim_layer_frac))
        sorted_layers, _ = selected.sort(dim=0)
        agg = sorted_layers[cut : selected.shape[0] - cut]
        final_scores = agg.mean(dim=0) if agg.shape[0] > 0 else selected.mean(dim=0)
    else:
        final_scores = selected.mean(dim=0)

    final_scores = torch.nan_to_num(final_scores, nan=0.0, posinf=0.0, neginf=0.0)
    k = min(top_k, final_scores.numel())
    top_scores, top_idx = torch.topk(final_scores, k=k)

    if return_layer_scores:
        return top_idx, top_scores, final_scores, layer_scores
    return top_idx, top_scores, final_scores


def rank_layers_by_separation(
    query_values: dict[str, torch.Tensor],
    keys: list[torch.Tensor],
    values: list[torch.Tensor],
    top_frac: float = 0.01,
    background_quantile_band: tuple[float, float] = (0.2, 0.8),
    clip_quantiles: tuple[float, float] = (0.01, 0.99),
    normalize_v: bool = True,
) -> list[dict[str, float | int]]:
    """
    Rank layers by how strongly they separate high-jamming tokens from background.

    Metric:
      separation = (mean(top tokens) - mean(background)) / std(background)
    where scores are robust-z normalized per layer.
    """
    layer_scores = _compute_layer_scores(
        query_values=query_values,
        keys=keys,
        values=values,
        clip_quantiles=clip_quantiles,
        normalize_v=normalize_v,
    )  # (L, T)

    layer_stats: list[dict[str, float | int]] = []
    lq, hq = background_quantile_band

    for layer_idx in range(layer_scores.shape[0]):
        s = layer_scores[layer_idx]
        num_tokens = s.numel()
        top_n = max(1, int(num_tokens * top_frac))

        top_vals, _ = torch.topk(s, k=top_n)
        q_low = torch.quantile(s, lq)
        q_high = torch.quantile(s, hq)
        bg = s[(s >= q_low) & (s <= q_high)]
        if bg.numel() < 2:
            bg = s

        bg_mean = bg.mean()
        bg_std = bg.std(unbiased=False).clamp_min(1e-6)
        top_mean = top_vals.mean()
        separation = (top_mean - bg_mean) / bg_std
        peak_ratio = top_vals.max() / (bg_std + 1e-6)

        layer_stats.append(
            {
                "layer": int(layer_idx),
                "separation": float(separation.item()),
                "top_mean": float(top_mean.item()),
                "bg_mean": float(bg_mean.item()),
                "bg_std": float(bg_std.item()),
                "peak_ratio": float(peak_ratio.item()),
            }
        )

    layer_stats.sort(key=lambda x: x["separation"], reverse=True)
    return layer_stats
