"""Cached, numerically identical replacement for common_utils.lt_modulated_vector_add_new_direction (week7_report.md §3).

The official hook recomputes, at EVERY forward call (every generated token, every hooked layer), each head's restoration
direction: a Python loop over all 175 heads and over the masked spans, each step a one-hot vector of size 149*175 pushed
through the Linear layer. Generation during training-time checkpoint selection then costs ~50 s per example.

This version computes the same per-head unit directions with the SAME operations (one-hot -> head_out_intervention,
weighted sum in the same order, same normalisation), but only once per (case, weight version), then applies the
per-token part exactly as the official code (same expressions, same per-head loop order). dx noise, when given, is drawn
by the official DX_privacy at the same point and in the same head order, so the numpy RNG stream is unchanged.
Checked: generation 3/3 identical (scripts/w7_check_fasthook.py); MC scoring with noise vs official test_mc (week7 §3).
"""
import re

import torch
from einops import rearrange

_CACHE = {}


def _directions(llamaModel, restore_evidences, re_evi_attention, device):
    w = llamaModel.model.head_out_intervention.weight
    key = (tuple(restore_evidences), tuple(float(a) for a in re_evi_attention), w.data_ptr(), w._version)
    hit = _CACHE.get(key)
    if hit is not None:
        return hit
    if len(_CACHE) > 64:
        _CACHE.clear()
    per_layer = {}
    for hid, flattened_idx in enumerate(llamaModel.model.intervention_heads):
        layer, head = llamaModel.flattened_idx_to_layer_head(flattened_idx, llamaModel.config.num_attention_heads)
        all_direction = 0
        for idx, evidence in enumerate(restore_evidences):
            eid = llamaModel.model.evidences2id[evidence]
            direction_pick = torch.zeros(llamaModel.model.evidences_len * llamaModel.model.interHead_len).to(device)
            direction_pick[eid * llamaModel.model.interHead_len + hid] = 1
            direction = llamaModel.model.head_out_intervention(direction_pick.unsqueeze(0)).squeeze(0)
            all_direction += direction * re_evi_attention[idx]
        unit_all_direction = all_direction / torch.norm(all_direction, p=2, dim=-1)
        per_layer.setdefault(int(layer), []).append((int(head), unit_all_direction))
    _CACHE[key] = per_layer
    return per_layer


def make_fast(official_fn):
    def fast(head_output, layer_name, llamaModel, restore_evidences=None, re_evi_attention=None, multiplier=None,
             dx_privacy=None):
        per_layer = _directions(llamaModel, restore_evidences, re_evi_attention, head_output.device)
        head_output = rearrange(head_output, 'b s (h d) -> b s h d', h=llamaModel.config.num_attention_heads)
        tmp_layer = eval(re.search(r'\d+', layer_name).group())
        for head, unit_all_direction in per_layer.get(tmp_layer, []):
            new_head_output = head_output[:, :, head, :].detach()
            norm_2 = torch.norm(new_head_output, p=2, dim=-1, keepdim=True) * multiplier
            new_unit_all_direction = unit_all_direction.detach()
            coff = torch.sum(new_head_output * new_unit_all_direction.unsqueeze(0).unsqueeze(0), dim=-1, keepdim=True)
            final_direction = unit_all_direction.unsqueeze(0).unsqueeze(0) * norm_2 * coff
            if dx_privacy != None:  # noqa: E711  (same test and same per-head call order as the official hook)
                final_direction = dx_privacy.add_noise_to_embedding(final_direction)
            head_output[:, :, head, :] += final_direction
        head_output = rearrange(head_output, 'b s h d -> b s (h d)')
        return head_output
    return fast


def per_head_payload(llamaModel, restore_evidences, re_evi_attention, device):
    """The per-head unit directions the official test-path hook uses, as one flat vector (the payload a client would have
    to send for the server to run the test path without seeing span names). Order: per_layer sorted by layer, then the
    official head order inside the layer. Returns (flat tensor, list of (layer, head))."""
    per_layer = _directions(llamaModel, restore_evidences, re_evi_attention, device)
    keys, vecs = [], []
    for layer in sorted(per_layer):
        for head, u in per_layer[layer]:
            keys.append((layer, head))
            vecs.append(u)
    return torch.cat(vecs), keys


def payload_hook(head_output, layer_name, llamaModel, per_layer=None, multiplier=None):
    """Official per-token steering (same expressions as the test path) from given per-head directions, no extra noise."""
    head_output = rearrange(head_output, 'b s (h d) -> b s h d', h=llamaModel.config.num_attention_heads)
    tmp_layer = eval(re.search(r'\d+', layer_name).group())
    for head, unit_all_direction in per_layer.get(tmp_layer, []):
        new_head_output = head_output[:, :, head, :].detach()
        norm_2 = torch.norm(new_head_output, p=2, dim=-1, keepdim=True) * multiplier
        coff = torch.sum(new_head_output * unit_all_direction.detach().unsqueeze(0).unsqueeze(0), dim=-1, keepdim=True)
        head_output[:, :, head, :] += unit_all_direction.unsqueeze(0).unsqueeze(0) * norm_2 * coff
    return rearrange(head_output, 'b s h d -> b s (h d)')


def install():
    """Patch the name used by llama.modeling_llama (intervention_generate / intervention_infer_mc_score)."""
    import llama.modeling_llama as mm
    if getattr(mm.lt_modulated_vector_add_new_direction, "_w7_fast", False):
        return
    fast = make_fast(mm.lt_modulated_vector_add_new_direction)
    fast._w7_fast = True
    mm.lt_modulated_vector_add_new_direction = fast
