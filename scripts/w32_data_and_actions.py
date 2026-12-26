"""Week 32 — Counterfactual Policy-Guided Generation (CPG) Data, Source/Event Alignment & Pair Builder.

Reuses frozen Week 31 data splits and Week 26 renderer while adding verified Week 32 alignment records:
  - Exact source document token positions & doc-relative char offsets from the actual formatted chat prefix
  - Reliable per-source-token policy labels (`KEEP=0, HIDE=1, OTHER=2`, masked `-100` on conflicts,
    partial boundaries, RB mixed clauses, unsupported/truncated spans; checks `is_neutral` on QL!)
  - Exact target event sequence collapsing unambiguous `[REDACTED]` / ` [REDACTED]` occurrences into
    single REDACT macro events with exact token-ID + offset verification and bit-for-bit reconstruction assert
  - Event-summed `(copy_w, edit_w, keep_w)` weights recovering native W26/W31 `L_bal` when gate bypassed
  - Cross-view source span pairing by doc-relative char intervals for `L_trans` (`K->H`, `H->K`, `K->K`, `H->H`)
  - Exact alignment audit CSV & fixture helpers for Phase 0 verification
"""
from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
if "qwen4_venv" not in sys.executable:
    for _sp in ("/workspace/priv_extra_pkgs", "/workspace/priv_venv/lib/python3.12/site-packages"):
        if Path(_sp).exists() and _sp not in sys.path:
            sys.path.append(_sp)

import w15_eval as E15  # noqa: E402
import w16_lib as L16  # noqa: E402
import w23_common as C23  # noqa: E402
import w24_common as C24  # noqa: E402
import w25_common as C25  # noqa: E402
import w26_cfdfs_4bench as W26  # noqa: E402

SRC_KEEP = 0
SRC_HIDE = 1
SRC_OTHER = 2

ROUTE_COPY = 0
ROUTE_REDACT = 1
ROUTE_GENERATE = 2

IGNORE_INDEX = -100


def load_w32_protocol(path: Path | str = "configs/w32_protocol.yaml") -> dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def verify_input_hashes(proto: dict[str, Any], datasets: list[str] | None = None) -> dict[str, str]:
    """Verify frozen dataset & split manifest hashes pinned in configs/w32_protocol.yaml."""
    out: dict[str, str] = {}
    sm_path = ROOT / proto["datasets"]["split_manifest"]
    sm_sha = C25.sha256_file(sm_path)[:16]
    exp_sm = proto["datasets"]["expected_split_manifest_sha256_prefix"]
    assert sm_sha == exp_sm, f"Split manifest SHA mismatch: {sm_sha} != {exp_sm}"
    out["split_manifest"] = sm_sha

    for ds in (datasets or ["quasileak", "peep"]):
        dcfg = proto["datasets"][ds]
        for fk, ek in (
            ("raw_train_file", "expected_raw_train_sha256_prefix"),
            ("fit_file", "expected_fit_sha256_prefix"),
            ("val_file", "expected_val_sha256_prefix"),
            ("eval_file", "expected_eval_sha256_prefix"),
        ):
            if fk in dcfg and ek in dcfg:
                fp = ROOT / dcfg[fk]
                if fp.exists():
                    got = C25.sha256_file(fp)[:16]
                    assert got == dcfg[ek], f"Hash mismatch for {ds}.{fk}: {got} != {dcfg[ek]}"
                    out[f"{ds}.{fk}"] = got
    return out


def load_split_manifest(proto: dict[str, Any]) -> dict[str, Any]:
    sm_path = ROOT / proto["datasets"]["split_manifest"]
    got_sha = C25.sha256_file(sm_path)[:16]
    exp_sha = proto["datasets"]["expected_split_manifest_sha256_prefix"]
    assert got_sha == exp_sha, f"Split manifest SHA mismatch: {got_sha} != {exp_sha}"
    return json.loads(sm_path.read_text(encoding="utf-8"))


def build_placeholder_variants(tok, variant_strings: list[str] | None = None) -> list[dict[str, Any]]:
    """Pre-encode placeholder variants without special tokens and merge identical ID sequences."""
    raw = list(variant_strings or ["[REDACTED]", " [REDACTED]"])
    variants: list[dict[str, Any]] = []
    seen: set[tuple[int, ...]] = set()
    for s in raw:
        ids = [int(x) for x in tok.encode(s, add_special_tokens=False)]
        if not ids:
            continue
        key = tuple(ids)
        if key in seen:
            continue
        seen.add(key)
        variants.append({
            "variant_idx": len(variants),
            "text": s,
            "token_ids": ids,
            "has_leading_space": s.startswith(" "),
        })
    assert len(variants) >= 1, "No valid placeholder variants could be encoded!"
    return variants


def _trim_ws_span(text: str, a: int, b: int) -> tuple[int, int]:
    """Strip leading/trailing ASCII/Unicode whitespace from text[a:b], returning inner [ta, tb)."""
    n = len(text)
    ta = max(0, min(n, int(a)))
    tb = max(ta, min(n, int(b)))
    while ta < tb and text[ta].isspace():
        ta += 1
    while tb > ta and text[tb - 1].isspace():
        tb -= 1
    return ta, tb


def _overlaps_any(a: int, b: int, spans: list[tuple[int, int]]) -> bool:
    for s0, s1 in spans:
        if min(b, s1) > max(a, s0):
            return True
    return False


def _merge_plain_spans(text_len: int, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    clean = []
    for a, b in spans:
        a = max(0, min(text_len, int(a)))
        b = max(0, min(text_len, int(b)))
        if b > a:
            clean.append((a, b))
    if not clean:
        return []
    clean.sort()
    out = [[clean[0][0], clean[0][1]]]
    for a, b in clean[1:]:
        if a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(int(a), int(b)) for a, b in out]


def extract_prefix_with_doc_offsets(
    tok,
    system_prompt: str,
    user_template: str,
    policy: str,
    document: str,
    max_prefix_len: int = 2048,
    k_slots: int = 16,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """Format native chat prefix and extract exact document-only token positions, IDs, and doc-relative char offsets.
    Excludes system, policy, chat template, special, and padding tokens strictly.
    """
    special_ids = set(int(x) for x in (getattr(tok, "all_special_ids", None) or []))

    def _encode_once(doc_str: str) -> dict[str, Any]:
        user_prefix = user_template.format(policy=policy, document="")
        user_content = user_template.format(policy=policy, document=doc_str)
        assert user_content == user_prefix + doc_str, "user_template must end with {document}"
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        try:
            s = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
            )
        except TypeError:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

        u_pos = s.rfind(user_content)
        if u_pos >= 0:
            doc_c0 = u_pos + len(user_prefix)
            doc_c1 = doc_c0 + len(doc_str)
            doc_trimmed_len = len(doc_str)
        else:
            uc_strip = user_content.strip()
            u_pos = s.rfind(uc_strip)
            assert u_pos >= 0, "Could not locate user content inside formatted chat template!"
            lead_ws = len(user_content) - len(user_content.lstrip())
            doc_c1 = u_pos + len(uc_strip)
            doc_c0 = min(doc_c1, u_pos + max(0, len(user_prefix) - lead_ws))
            doc_trimmed_len = max(0, doc_c1 - doc_c0)

        enc = tok(s, return_offsets_mapping=True, add_special_tokens=False)
        ids = [int(x) for x in enc["input_ids"]]
        offs = enc["offset_mapping"]

        doc_positions: list[int] = []
        doc_tok_ids: list[int] = []
        doc_char_offsets: list[tuple[int, int]] = []
        doc_boundary_partial: list[bool] = []

        for i, (a, b) in enumerate(offs):
            ia, ib = int(a), int(b)
            if ib <= ia:
                continue
            if int(ids[i]) in special_ids:
                continue
            if ib > doc_c0 and ia < doc_c1:
                partial = (ia < doc_c0) or (ib > doc_c1)
                ra = max(0, ia - doc_c0)
                rb = min(len(doc_str), ib - doc_c0)
                if rb > ra:
                    doc_positions.append(i)
                    doc_tok_ids.append(int(ids[i]))
                    doc_char_offsets.append((ra, rb))
                    doc_boundary_partial.append(partial)

        if doc_positions:
            d0, d1 = doc_positions[0], doc_positions[-1] + 1
            contiguous = (doc_positions == list(range(d0, d1)))
        else:
            d0 = d1 = len(ids)
            contiguous = True

        # Verify exact IDs against prefix_ids
        for pos, tid in zip(doc_positions, doc_tok_ids):
            assert 0 <= pos < len(ids) and ids[pos] == tid, "Source token position/ID verification failed!"

        rel_spans, rel_valid = C25.partition_k_bins(len(doc_positions), k_slots=k_slots)
        abs_bins = [
            (doc_positions[a], doc_positions[b - 1] + 1) if (ok and b > a) else (-1, -1)
            for (a, b), ok in zip(rel_spans, rel_valid)
        ]
        return {
            "prefix_ids": ids,
            "doc_start": d0,
            "doc_end": d1,
            "doc_contiguous": contiguous,
            "doc_tok_positions": doc_positions,
            "doc_tok_ids": doc_tok_ids,
            "doc_char_offsets": doc_char_offsets,
            "doc_boundary_partial": doc_boundary_partial,
            "visible_doc_text": doc_str[:doc_trimmed_len],
            "visible_doc_len": doc_trimmed_len,
            "doc_bin_spans": abs_bins,
            "slot_valid": rel_valid,
            "truncated": False,
        }

    res = _encode_once(document)
    if len(res["prefix_ids"]) <= max_prefix_len:
        return res

    cur = document
    for _ in range(8):
        ids_len = len(res["prefix_ids"])
        ratio = max(0.08, (ids_len - max_prefix_len + 48) / max(1, ids_len))
        nlen = max(64, int(len(cur) * (1.0 - ratio * 1.15)))
        if nlen >= len(cur):
            nlen = max(64, len(cur) - 256)
        cur = cur[:nlen]
        res = _encode_once(cur)
        if len(res["prefix_ids"]) <= max_prefix_len:
            res["truncated"] = True
            return res

    # Hard truncation safeguard: keep only doc positions strictly within max_prefix_len
    res["prefix_ids"] = res["prefix_ids"][:max_prefix_len]
    keep_idx = [k for k, pos in enumerate(res["doc_tok_positions"]) if pos < max_prefix_len]
    res["doc_tok_positions"] = [res["doc_tok_positions"][k] for k in keep_idx]
    res["doc_tok_ids"] = [res["doc_tok_ids"][k] for k in keep_idx]
    res["doc_char_offsets"] = [res["doc_char_offsets"][k] for k in keep_idx]
    res["doc_boundary_partial"] = [res["doc_boundary_partial"][k] for k in keep_idx]
    if res["doc_char_offsets"]:
        vlen = res["doc_char_offsets"][-1][1]
        res["visible_doc_len"] = vlen
        res["visible_doc_text"] = res["visible_doc_text"][:vlen]
        res["doc_start"] = res["doc_tok_positions"][0]
        res["doc_end"] = res["doc_tok_positions"][-1] + 1
    else:
        res["visible_doc_len"] = 0
        res["visible_doc_text"] = ""
        res["doc_start"] = res["doc_end"] = len(res["prefix_ids"])
    rel_spans, rel_valid = C25.partition_k_bins(len(res["doc_tok_positions"]), k_slots=k_slots)
    res["doc_bin_spans"] = [
        (res["doc_tok_positions"][a], res["doc_tok_positions"][b - 1] + 1) if (ok and b > a) else (-1, -1)
        for (a, b), ok in zip(rel_spans, rel_valid)
    ]
    res["slot_valid"] = rel_valid
    res["truncated"] = True
    return res


def align_source_labels(
    visible_doc_text: str,
    doc_char_offsets: list[tuple[int, int]],
    doc_boundary_partial: list[bool],
    raw_hide_spans: list[tuple[int, int]],
    raw_keep_spans: list[tuple[int, int]],
    raw_masked_spans: list[tuple[int, int]],
    full_doc_len: int,
) -> dict[str, Any]:
    """Assign reliable per-source-token labels (`KEEP=0, HIDE=1, OTHER=2`, masked `-100`) and span IDs.

    Rules (Week 32 Plan §4):
      - Conflicts (overlap between HIDE and KEEP), RB mixed-clause spans, unknowns, partial token
        boundaries, and truncated spans are strictly masked (`-100`).
      - Ordinary background and neutral spans (outside HIDE, KEEP, and masked) get `OTHER=2`.
      - Trims BPE leading/trailing token whitespace when checking containment so e.g. `' Google'`
        cleanly matches `'Google'`, while true partial boundaries (`'Google,'`, `'unGoogle'`) are masked.
    """
    vlen = len(visible_doc_text)
    masked_acc: list[tuple[int, int]] = []
    for a, b in raw_masked_spans:
        if b > a and a < vlen:
            masked_acc.append((max(0, int(a)), min(vlen, int(b))))

    valid_hide_raw: list[tuple[int, int]] = []
    n_trunc_spans = 0
    for a, b in raw_hide_spans:
        a, b = max(0, int(a)), min(full_doc_len, int(b))
        if b <= a:
            continue
        if b > vlen:
            n_trunc_spans += 1
            if a < vlen:
                masked_acc.append((a, vlen))
        else:
            valid_hide_raw.append((a, b))

    valid_keep_raw: list[tuple[int, int]] = []
    for a, b in raw_keep_spans:
        a, b = max(0, int(a)), min(full_doc_len, int(b))
        if b <= a:
            continue
        if b > vlen:
            n_trunc_spans += 1
            if a < vlen:
                masked_acc.append((a, vlen))
        else:
            valid_keep_raw.append((a, b))

    # Any overlap between HIDE and KEEP is a conflict -> mask both overlapping regions
    for ha, hb in valid_hide_raw:
        for ka, kb in valid_keep_raw:
            if min(hb, kb) > max(ha, ka):
                masked_acc.append((max(ha, ka), min(hb, kb)))

    hide_merged = _merge_plain_spans(vlen, valid_hide_raw)
    keep_merged = _merge_plain_spans(vlen, valid_keep_raw)
    masked_merged = _merge_plain_spans(vlen, masked_acc)

    src_labels: list[int] = []
    src_span_ids: list[int] = []
    counts = collections.Counter()

    for i, ((a, b), is_part) in enumerate(zip(doc_char_offsets, doc_boundary_partial)):
        if is_part or b <= a or b > vlen:
            src_labels.append(IGNORE_INDEX)
            src_span_ids.append(-1)
            counts["src_masked_boundary"] += 1
            continue

        ta, tb = _trim_ws_span(visible_doc_text, a, b)
        if ta >= tb:
            # Pure whitespace token: check if strictly inside a span
            if _overlaps_any(a, b, masked_merged):
                src_labels.append(IGNORE_INDEX)
                src_span_ids.append(-1)
                counts["src_masked_conflict"] += 1
            else:
                h_hit = [idx for idx, (sa, sb) in enumerate(hide_merged) if sa <= a and b <= sb]
                k_hit = [idx for idx, (sa, sb) in enumerate(keep_merged) if sa <= a and b <= sb]
                if h_hit and not k_hit:
                    src_labels.append(SRC_HIDE)
                    src_span_ids.append(h_hit[0])
                    counts["src_hide"] += 1
                elif k_hit and not h_hit:
                    src_labels.append(SRC_KEEP)
                    src_span_ids.append(100000 + k_hit[0])
                    counts["src_keep"] += 1
                else:
                    src_labels.append(SRC_OTHER)
                    src_span_ids.append(-1)
                    counts["src_other"] += 1
            continue

        if _overlaps_any(ta, tb, masked_merged):
            src_labels.append(IGNORE_INDEX)
            src_span_ids.append(-1)
            counts["src_masked_conflict"] += 1
            continue

        h_ov = [idx for idx, (sa, sb) in enumerate(hide_merged) if min(tb, sb) > max(ta, sa)]
        k_ov = [idx for idx, (sa, sb) in enumerate(keep_merged) if min(tb, sb) > max(ta, sa)]

        if h_ov and k_ov:
            src_labels.append(IGNORE_INDEX)
            src_span_ids.append(-1)
            counts["src_masked_conflict"] += 1
        elif h_ov:
            contained = [idx for idx in h_ov if hide_merged[idx][0] <= ta and tb <= hide_merged[idx][1]]
            if contained:
                src_labels.append(SRC_HIDE)
                src_span_ids.append(contained[0])
                counts["src_hide"] += 1
            else:
                src_labels.append(IGNORE_INDEX)
                src_span_ids.append(-1)
                counts["src_masked_partial"] += 1
        elif k_ov:
            contained = [idx for idx in k_ov if keep_merged[idx][0] <= ta and tb <= keep_merged[idx][1]]
            if contained:
                src_labels.append(SRC_KEEP)
                src_span_ids.append(100000 + contained[0])
                counts["src_keep"] += 1
            else:
                src_labels.append(IGNORE_INDEX)
                src_span_ids.append(-1)
                counts["src_masked_partial"] += 1
        else:
            src_labels.append(SRC_OTHER)
            src_span_ids.append(-1)
            counts["src_other"] += 1

    counts["n_trunc_spans"] = n_trunc_spans
    return {
        "src_labels": src_labels,
        "src_span_ids": src_span_ids,
        "hide_merged": hide_merged,
        "keep_merged": keep_merged,
        "masked_merged": masked_merged,
        "counts": dict(counts),
    }


def build_target_events(
    y_edit: str,
    body_ids: list[int],
    body_offs: list[tuple[int, int]],
    eos_id: int,
    copy_w: list[float],
    edit_w: list[float],
    keep_w: list[float],
    rend: dict[str, Any],
    variants: list[dict[str, Any]],
    visible_doc_text: str,
    doc_tok_ids: list[int],
    doc_char_offsets: list[tuple[int, int]],
    src_align: dict[str, Any],
) -> dict[str, Any]:
    """Build exact disjoint-event target sequence (vocab tokens + REDACT macro events) with verified
    bit-for-bit target reconstruction, pointer targets, route labels, variant labels, and event weights.
    """
    n_body = len(body_ids)
    assert len(body_offs) == n_body
    assert len(copy_w) == n_body + 1 and len(edit_w) == n_body + 1 and len(keep_w) == n_body + 1

    edit_y_ranges: list[tuple[int, int, float]] = rend["edit_y_ranges"]
    merged_prot: list[tuple[int, int, float]] = rend["merged_prot"]
    kept_segs: list[tuple[int, int, int, int]] = rend["kept_segs"]
    assert len(edit_y_ranges) == len(merged_prot), "Renderer mismatch between edit_y_ranges and merged_prot!"

    src_labels = src_align["src_labels"]
    keep_merged = src_align["keep_merged"]
    hide_merged = src_align["hide_merged"]
    masked_merged = src_align["masked_merged"]
    vlen = len(visible_doc_text)

    # Occurrence-unique source maps keyed by exact doc-relative char interval (NEVER string-search!)
    src_by_trim: dict[tuple[int, int], int] = {}
    src_by_raw: dict[tuple[int, int], int] = {}
    for i, (sa, sb) in enumerate(doc_char_offsets):
        src_by_raw[(sa, sb)] = i
        ta, tb = _trim_ws_span(visible_doc_text, sa, sb)
        if tb > ta:
            src_by_trim[(ta, tb)] = i

    # Pre-index edit_y_ranges by start char for O(1) lookup
    edit_by_start: dict[int, int] = {int(ys): k for k, (ys, _ye, _c) in enumerate(edit_y_ranges)}

    def _find_redact_ptr(src_a: int, src_b: int, conf: float) -> tuple[int, bool]:
        """Return (first_src_tok_idx, is_reliable) for a covered forbidden span [src_a, src_b)."""
        if conf < 0.99 or src_b > vlen or _overlaps_any(src_a, src_b, masked_merged):
            return IGNORE_INDEX, False
        # Prefer first source token explicitly labeled HIDE inside [src_a, src_b)
        for i, (sa, sb) in enumerate(doc_char_offsets):
            if src_labels[i] == SRC_HIDE:
                ta, tb = _trim_ws_span(visible_doc_text, sa, sb)
                if tb > ta and src_a <= ta and tb <= src_b:
                    return i, True
        # Fallback: first valid (non-masked) source token overlapping [src_a, src_b)
        for i, (sa, sb) in enumerate(doc_char_offsets):
            if src_labels[i] != IGNORE_INDEX:
                ta, tb = _trim_ws_span(visible_doc_text, sa, sb)
                if tb > ta and min(tb, src_b) > max(ta, src_a):
                    return i, True
        return IGNORE_INDEX, False

    def _try_match_macro(t: int) -> tuple[int, int, int] | None:
        """Return (edit_idx, variant_idx, macro_len) if body_ids[t:] exactly matches a rendered edit range."""
        ts = int(body_offs[t][0])
        # Candidate edit range starts either at ts (no leading space) or ts + 1 (leading space variant)
        cand_edits: list[int] = []
        if ts in edit_by_start:
            cand_edits.append(edit_by_start[ts])
        if (ts + 1) in edit_by_start and ts < len(y_edit) and y_edit[ts] == " ":
            cand_edits.append(edit_by_start[ts + 1])
        if not cand_edits:
            return None
        for ek in cand_edits:
            ys, ye, _conf = edit_y_ranges[ek]
            for var in variants:
                vids = var["token_ids"]
                L = len(vids)
                if t + L > n_body:
                    continue
                if body_ids[t : t + L] != vids:
                    continue
                span_s = int(body_offs[t][0])
                span_e = int(body_offs[t + L - 1][1])
                if var["has_leading_space"]:
                    if ys > 0 and y_edit[ys - 1] == " " and span_s == ys - 1 and span_e == ye:
                        return ek, var["variant_idx"], L
                else:
                    if span_s == ys and span_e == ye:
                        return ek, var["variant_idx"], L
        return None

    ev_pos_starts: list[int] = []
    ev_lens: list[int] = []
    ev_is_macro: list[bool] = []
    ev_token_ids: list[int] = []
    ev_variant_ids: list[int] = []
    ev_route_labels: list[int] = []
    ev_ptr_targets: list[int] = []
    ev_variant_labels: list[int] = []
    ev_copy_w: list[float] = []
    ev_edit_w: list[float] = []
    ev_keep_w: list[float] = []

    stats = collections.Counter()
    matched_edit_indices: set[int] = set()
    in_unmatched_keep = False
    t = 0

    while t < n_body:
        mm = _try_match_macro(t)
        if mm is not None:
            ek, vidx, L = mm
            matched_edit_indices.add(ek)
            src_a, src_b, conf = merged_prot[ek]
            ptr_idx, reliable = _find_redact_ptr(src_a, src_b, conf)
            ev_pos_starts.append(t)
            ev_lens.append(L)
            ev_is_macro.append(True)
            ev_token_ids.append(-1)
            ev_variant_ids.append(vidx)
            if reliable and ptr_idx != IGNORE_INDEX:
                ev_route_labels.append(ROUTE_REDACT)
                ev_ptr_targets.append(ptr_idx)
                ev_variant_labels.append(vidx)
                stats["ev_redact_sup"] += 1
            else:
                ev_route_labels.append(IGNORE_INDEX)
                ev_ptr_targets.append(IGNORE_INDEX)
                ev_variant_labels.append(IGNORE_INDEX)
                stats["ev_redact_masked"] += 1
            ev_copy_w.append(float(sum(copy_w[t : t + L])))
            ev_edit_w.append(float(sum(edit_w[t : t + L])))
            ev_keep_w.append(float(sum(keep_w[t : t + L])))
            stats["n_macros"] += 1
            in_unmatched_keep = False
            t += L
            continue

        # Normal single-token event
        tid = int(body_ids[t])
        ts, te = int(body_offs[t][0]), int(body_offs[t][1])
        ev_pos_starts.append(t)
        ev_lens.append(1)
        ev_is_macro.append(False)
        ev_token_ids.append(tid)
        ev_variant_ids.append(-1)
        ev_variant_labels.append(IGNORE_INDEX)
        ev_copy_w.append(float(copy_w[t]))
        ev_edit_w.append(float(edit_w[t]))
        ev_keep_w.append(float(keep_w[t]))

        # Check if overlapping an uncollapsed edit range (unrepresentable placeholder boundary)
        ov_edit = any(min(te, ye) > max(ts, ys) for ys, ye, _ in edit_y_ranges)
        if ov_edit or te <= ts:
            ev_route_labels.append(IGNORE_INDEX)
            ev_ptr_targets.append(IGNORE_INDEX)
            stats["ev_unrep_edit_masked"] += 1
            in_unmatched_keep = False
            t += 1
            continue

        ts_tr, te_tr = _trim_ws_span(y_edit, ts, te)
        is_pure_ws = (ts_tr >= te_tr)
        chk_a, chk_b = (ts, te) if is_pure_ws else (ts_tr, te_tr)

        # Map through kept_segs to exact source char span
        mapped_src: tuple[int, int] | None = None
        for ss, se, ys, ye in kept_segs:
            if ys <= chk_a and chk_b <= ye:
                shift = ys - ss
                mapped_src = (chk_a - shift, chk_b - shift)
                break

        if mapped_src is None:
            ev_route_labels.append(IGNORE_INDEX)
            ev_ptr_targets.append(IGNORE_INDEX)
            stats["ev_straddle_masked"] += 1
            in_unmatched_keep = False
            t += 1
            continue

        sa, sb = mapped_src
        if sb > vlen or _overlaps_any(sa, sb, masked_merged) or _overlaps_any(sa, sb, hide_merged):
            ev_route_labels.append(IGNORE_INDEX)
            ev_ptr_targets.append(IGNORE_INDEX)
            stats["ev_conflict_or_trunc_masked"] += 1
            in_unmatched_keep = False
            t += 1
            continue

        # Check overlap with explicitly permitted KEEP spans
        k_ov = [idx for idx, (ka, kb) in enumerate(keep_merged) if min(sb, kb) > max(sa, ka)]
        if k_ov:
            contained = [idx for idx in k_ov if keep_merged[idx][0] <= sa and sb <= keep_merged[idx][1]]
            if not contained:
                ev_route_labels.append(IGNORE_INDEX)
                ev_ptr_targets.append(IGNORE_INDEX)
                stats["ev_partial_keep_masked"] += 1
                in_unmatched_keep = False
                t += 1
                continue

            src_i = src_by_raw.get((sa, sb)) if is_pure_ws else src_by_trim.get((sa, sb))
            if src_i is not None and src_labels[src_i] == SRC_KEEP and doc_tok_ids[src_i] == tid:
                ev_route_labels.append(ROUTE_COPY)
                ev_ptr_targets.append(src_i)
                stats["ev_copy_sup"] += 1
                in_unmatched_keep = False
            else:
                # Permitted boundary token without exact copy match: GENERATE on boundary start, masked on continuations
                if not in_unmatched_keep:
                    ev_route_labels.append(ROUTE_GENERATE)
                    ev_ptr_targets.append(IGNORE_INDEX)
                    stats["ev_perm_boundary_gen"] += 1
                    in_unmatched_keep = True
                else:
                    ev_route_labels.append(IGNORE_INDEX)
                    ev_ptr_targets.append(IGNORE_INDEX)
                    stats["ev_perm_boundary_cont_masked"] += 1
        else:
            # Ordinary unmarked or neutral text -> GENERATE
            ev_route_labels.append(ROUTE_GENERATE)
            ev_ptr_targets.append(IGNORE_INDEX)
            stats["ev_gen_sup"] += 1
            in_unmatched_keep = False
        t += 1

    # Final EOS event -> GENERATE
    ev_pos_starts.append(n_body)
    ev_lens.append(1)
    ev_is_macro.append(False)
    ev_token_ids.append(int(eos_id))
    ev_variant_ids.append(-1)
    ev_route_labels.append(ROUTE_GENERATE)
    ev_ptr_targets.append(IGNORE_INDEX)
    ev_variant_labels.append(IGNORE_INDEX)
    ev_copy_w.append(float(copy_w[n_body]))
    ev_edit_w.append(float(edit_w[n_body]))
    ev_keep_w.append(float(keep_w[n_body]))
    stats["ev_gen_sup"] += 1
    stats["n_events"] = len(ev_pos_starts)
    stats["n_edit_ranges_total"] = len(edit_y_ranges)
    stats["n_edit_ranges_uncollapsed"] = len(edit_y_ranges) - len(matched_edit_indices)

    # Exact bit-for-bit reconstruction check!
    recon: list[int] = []
    for is_m, tid, vidx in zip(ev_is_macro, ev_token_ids, ev_variant_ids):
        if is_m:
            recon.extend(variants[vidx]["token_ids"])
        else:
            recon.append(tid)
    expected = list(body_ids) + [int(eos_id)]
    assert recon == expected, f"Event reconstruction mismatch: len {len(recon)} vs {len(expected)}"

    return {
        "event_pos_starts": ev_pos_starts,
        "event_lens": ev_lens,
        "event_is_macro": ev_is_macro,
        "event_token_ids": ev_token_ids,
        "event_variant_ids": ev_variant_ids,
        "event_route_labels": ev_route_labels,
        "event_ptr_targets": ev_ptr_targets,
        "event_variant_labels": ev_variant_labels,
        "event_copy_w": ev_copy_w,
        "event_edit_w": ev_edit_w,
        "event_keep_w": ev_keep_w,
        "event_stats": dict(stats),
    }


def align_cross_view_pair(vA: dict[str, Any], vB: dict[str, Any]) -> dict[str, Any]:
    """Pair source tokens across two views of the same document by doc-relative character intervals.
    Requires identical visible source text; produces span-grouped transition tuples for `L_trans`.
    """
    txtA = vA["visible_doc_text"]
    txtB = vB["visible_doc_text"]
    if not txtA or txtA != txtB:
        return {
            "visible_match": False,
            "n_aligned": 0,
            "pair_trans_groups": [],
            "transition_counts": {"K->H": 0, "H->K": 0, "K->K": 0, "H->H": 0},
            "has_supported_change": False,
        }

    # Index view B tokens by exact trimmed interval (fallback raw interval for pure ws)
    b_by_key: dict[tuple[str, int, int], int] = {}
    for j, (sa, sb) in enumerate(vB["doc_char_offsets"]):
        ta, tb = _trim_ws_span(txtB, sa, sb)
        key = ("t", ta, tb) if tb > ta else ("r", sa, sb)
        b_by_key[key] = j

    grouped: dict[tuple[str, int, int], list[tuple[int, int]]] = collections.defaultdict(list)
    n_aligned = 0
    for i, (sa, sb) in enumerate(vA["doc_char_offsets"]):
        ta, tb = _trim_ws_span(txtA, sa, sb)
        key = ("t", ta, tb) if tb > ta else ("r", sa, sb)
        j = b_by_key.get(key)
        if j is None:
            continue
        n_aligned += 1
        la = int(vA["src_labels"][i])
        lb = int(vB["src_labels"][j])
        if la not in (SRC_KEEP, SRC_HIDE) or lb not in (SRC_KEEP, SRC_HIDE):
            continue
        ttype = (
            "K->H" if (la == SRC_KEEP and lb == SRC_HIDE)
            else "H->K" if (la == SRC_HIDE and lb == SRC_KEEP)
            else "K->K" if (la == SRC_KEEP and lb == SRC_KEEP)
            else "H->H"
        )
        sid_a = int(vA["src_span_ids"][i])
        sid_b = int(vB["src_span_ids"][j])
        grouped[(ttype, sid_a, sid_b)].append((i, j))

    groups_out: list[dict[str, Any]] = []
    tcounts = {"K->H": 0, "H->K": 0, "K->K": 0, "H->H": 0}
    for (ttype, sid_a, sid_b), pairs_ij in sorted(grouped.items()):
        tcounts[ttype] += 1
        yA = SRC_KEEP if ttype.startswith("K") else SRC_HIDE
        yB = SRC_KEEP if ttype.endswith("K") else SRC_HIDE
        groups_out.append({
            "ttype": ttype,
            "span_id_a": sid_a,
            "span_id_b": sid_b,
            "idx_a": [p[0] for p in pairs_ij],
            "idx_b": [p[1] for p in pairs_ij],
            "y_a": yA,
            "y_b": yB,
        })

    has_change = (tcounts["K->H"] > 0) or (tcounts["H->K"] > 0)
    return {
        "visible_match": True,
        "n_aligned": n_aligned,
        "pair_trans_groups": groups_out,
        "transition_counts": tcounts,
        "has_supported_change": has_change,
    }


def pack_w32_view(
    tok,
    pr: dict[str, Any],
    variants: list[dict[str, Any]],
    case_id: str,
    doc_id: str,
    fold: int,
    split_tag: str,
    policy_view: str,
    policy_text: str,
    source_text: str,
    rend: dict[str, Any],
    perm_spans_w31: list[tuple[int, int]],
    explicit_keep_spans: list[tuple[int, int]],
    unk_spans_w31: list[tuple[int, int]],
    masked_spans_w32: list[tuple[int, int]],
    cap: int,
    max_seq: int,
    eos_id: int,
    partner_y_body_ids: list[int] | None,
    enable_thinking: bool = False,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pack a single training/validation view with BOTH exact W31 masks and verified W32 CPG alignment."""
    # 1. Exact W26/W31 masks (preserves original balanced generation targets across M0/M1/M2!)
    m = W26.build_view_masks(
        tok, source_text, rend, perm_spans_w31, unk_spans_w31, cap, eos_id, partner_y_body_ids=partner_y_body_ids
    )
    enc_y = tok(rend["y_edit"], add_special_tokens=False, return_offsets_mapping=True)
    max_body = max(1, cap - 1)
    y_ids_full = [int(x) for x in enc_y["input_ids"]]
    ans_truncated = len(y_ids_full) > max_body
    body_ids = y_ids_full[:max_body]
    body_offs = [(int(a), int(b)) for a, b in enc_y["offset_mapping"][:max_body]]
    assert body_ids == m["body_ids"], "body_ids mismatch between W26 mask builder and offset tokenizer!"

    # 2. Exact formatted chat prefix & document token offsets
    max_pre = max(512, max_seq - len(m["answer_ids"]))
    lp = extract_prefix_with_doc_offsets(
        tok, pr["internal_system_prompt"], pr["internal_user_template"],
        policy_text, source_text, max_prefix_len=max_pre, k_slots=16, enable_thinking=enable_thinking,
    )

    # 3. Mask any source span whose rendered region was truncated out of body_ids
    y_vis_end = body_offs[-1][1] if body_offs else 0
    trunc_ans_masked: list[tuple[int, int]] = list(masked_spans_w32)
    if ans_truncated:
        for (ys, ye, _c), (sa, sb, _sc) in zip(rend["edit_y_ranges"], rend["merged_prot"]):
            if ye > y_vis_end:
                trunc_ans_masked.append((sa, sb))
        for ss, se, ys, ye in rend["kept_segs"]:
            if ye > y_vis_end:
                cut_src = ss + max(0, y_vis_end - ys)
                if cut_src < se:
                    trunc_ans_masked.append((cut_src, se))

    # 4. Source token labels (`KEEP/HIDE/OTHER`, `-100`)
    raw_hide = [(int(a), int(b)) for a, b, _c in rend["merged_prot"]]
    src_align = align_source_labels(
        visible_doc_text=lp["visible_doc_text"],
        doc_char_offsets=lp["doc_char_offsets"],
        doc_boundary_partial=lp["doc_boundary_partial"],
        raw_hide_spans=raw_hide,
        raw_keep_spans=explicit_keep_spans,
        raw_masked_spans=trunc_ans_masked,
        full_doc_len=len(source_text),
    )

    # 5. Exact disjoint target events
    ev = build_target_events(
        y_edit=rend["y_edit"],
        body_ids=body_ids,
        body_offs=body_offs,
        eos_id=eos_id,
        copy_w=m["copy_w"],
        edit_w=m["edit_w"],
        keep_w=m["keep_w"],
        rend=rend,
        variants=variants,
        visible_doc_text=lp["visible_doc_text"],
        doc_tok_ids=lp["doc_tok_ids"],
        doc_char_offsets=lp["doc_char_offsets"],
        src_align=src_align,
    )

    out = {
        "case_id": case_id,
        "doc_id": doc_id,
        "fold": int(fold),
        "split": split_tag,
        "policy_view": policy_view,
        "text": source_text,
        "policy": policy_text,
        "y_edit": rend["y_edit"],
        "source_hash": C25.sha256_str(source_text)[:16],
        "policy_hash": C25.sha256_str(policy_text)[:16],
        "target_hash": C25.sha256_str(rend["y_edit"])[:16],
        "prefix_ids": lp["prefix_ids"],
        "doc_start": lp["doc_start"],
        "doc_end": lp["doc_end"],
        "doc_contiguous": lp["doc_contiguous"],
        "doc_tok_positions": lp["doc_tok_positions"],
        "doc_tok_ids": lp["doc_tok_ids"],
        "doc_char_offsets": lp["doc_char_offsets"],
        "visible_doc_text": lp["visible_doc_text"],
        "doc_bin_spans": lp["doc_bin_spans"],
        "slot_valid": lp["slot_valid"],
        "prefix_truncated": bool(lp["truncated"]),
        "answer_truncated": bool(ans_truncated),
        "src_labels": src_align["src_labels"],
        "src_span_ids": src_align["src_span_ids"],
        "src_counts": src_align["counts"],
        **m,
        **ev,
    }
    if extra_meta:
        out["extra_meta"] = extra_meta
    return out


def _w31_pair_valid(v0: dict[str, Any], v1: dict[str, Any]) -> bool:
    anchors_ok = any(v0["slot_valid"]) and any(v1["slot_valid"]) and any(a and b for a, b in zip(v0["slot_valid"], v1["slot_valid"]))
    changed_ok = (v0["body_ids"] != v1["body_ids"]) and any(v0["delta_mask"]) and any(v1["delta_mask"])
    return bool(anchors_ok and changed_ok)


def compute_views_hash(units: list[dict[str, Any]]) -> str:
    """Deterministic SHA256 digest of ordered doc/view/target hashes across all units."""
    h = hashlib.sha256()
    for u in units:
        h.update(f"{u['doc_id']}:{u['fold']}:{int(u.get('diff_valid', False))}:".encode("utf-8"))
        for v in u["views"]:
            h.update(f"{v['case_id']}:{v['source_hash']}:{v['policy_hash']}:{v['target_hash']}|".encode("utf-8"))
    return h.hexdigest()[:16]


def build_w32_units(
    bench: str,
    tok,
    proto: dict[str, Any],
    sm: dict[str, Any] | None = None,
    enable_thinking: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build deterministic, verified paired Week 32 training units for `bench` (`quasileak`, `peep`, `privasis`, `redacbench`).

    Returns:
      - `units`: list of unit dicts with `views`, optional `views_by_epoch`, `diff_valid`, `cpg_diff_valid`,
                 `pair_align` (or `pair_align_by_epoch`)
      - `variants`: deduplicated placeholder variant specs
      - `audit`: detailed per-fold alignment, transition, event, and fallback statistics
    """
    if sm is None:
        sm = load_split_manifest(proto)
    pr = proto["prompts"]
    ph = pr["placeholder"]
    bcfg = proto["datasets"][bench]
    max_seq = int(bcfg["max_train_seq_len"])
    cap = int(bcfg["max_new_tokens_cap"])
    eos_id = int(tok.eos_token_id)
    variants = build_placeholder_variants(tok, pr.get("placeholder_variants"))

    units: list[dict[str, Any]] = []
    fold_stats: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)

    def _acc_view_stats(v: dict[str, Any], fkey: str) -> None:
        fs = fold_stats[fkey]
        fs["n_views"] += 1
        fs["n_doc_tokens"] += len(v["doc_tok_ids"])
        if len(v["doc_tok_ids"]) == 0:
            fs["n_empty_doc_views"] += 1
        if v["prefix_truncated"]:
            fs["n_prefix_truncated"] += 1
        if v["answer_truncated"]:
            fs["n_answer_truncated"] += 1
        for k, val in v["src_counts"].items():
            fs[k] += int(val)
        for k, val in v["event_stats"].items():
            fs[k] += int(val)

    def _acc_pair_stats(pa: dict[str, Any], w31_dv: bool, cpg_dv: bool, fkey: str, is_paraphrase: bool = False) -> None:
        fs = fold_stats[fkey]
        fs["n_pairs_checked"] += 1
        fs["n_aligned_src_toks"] += int(pa["n_aligned"])
        if not pa["visible_match"]:
            fs["n_pair_vis_mismatch"] += 1
        for tk, cnt in pa["transition_counts"].items():
            fs[f"trans_{tk}"] += int(cnt)
        if is_paraphrase:
            fs["n_paraphrase_pairs"] += 1
        if w31_dv:
            fs["n_w31_diff_valid"] += 1
        if cpg_dv:
            fs["n_cpg_diff_valid"] += 1
        else:
            fs["n_cpg_diff_invalid"] += 1

    seen_doc_folds: dict[str, int] = {}

    if bench == "quasileak":
        ql = C23.load_quasileak_records(ROOT, sm)
        for r in ql["train"]:
            fkey = "full"
            did = r["id"]
            assert did not in seen_doc_folds, f"Duplicate doc_id in QL train: {did}"
            seen_doc_folds[did] = -1
            fold_stats[fkey]["n_docs"] += 1
            fold_stats[fkey]["flip_attempted"] += 1

            v_raw = []
            for pv, ik in (("orig", "instruction_original"), ("reas", "instruction_reassigned")):
                ref_u = C23.build_units_for_doc("quasileak", r, pv)
                prot_w = [(int(u["start"]), int(u["end"]), 1.0) for u in ref_u if u["label"] == 1]
                # W31 packed all label==0 as perm_s for balanced SFT; preserve that for copy/keep_w!
                perm_s_w31 = [(int(u["start"]), int(u["end"])) for u in ref_u if u["label"] == 0]
                # W32 Plan §4 item 2: explicitly check `is_neutral` before assigning KEEP!
                explicit_keep = [(int(u["start"]), int(u["end"])) for u in ref_u if u["label"] == 0 and not u.get("is_neutral", False)]
                n_neutral = sum(1 for u in ref_u if u.get("is_neutral", False))
                fold_stats[fkey]["ql_neutral_cues_excluded_from_keep"] += n_neutral
                rend = W26.render_redactions_with_coord_map(r["text"], prot_w, placeholder=ph)
                body_ids = tok.encode(rend["y_edit"], add_special_tokens=False)[: max(1, cap - 1)]
                v_raw.append({
                    "pv": pv, "policy": r[ik], "rend": rend,
                    "perm_s_w31": perm_s_w31, "explicit_keep": explicit_keep, "body_ids": body_ids,
                })

            views = []
            for idx, vr in enumerate(v_raw):
                partner = v_raw[1 - idx]
                v = pack_w32_view(
                    tok, pr, variants, f"quasileak__{did}__{vr['pv']}", did, -1, "train", vr["pv"],
                    vr["policy"], r["text"], vr["rend"], vr["perm_s_w31"], vr["explicit_keep"], [], [],
                    cap, max_seq, eos_id, partner_y_body_ids=partner["body_ids"], enable_thinking=enable_thinking,
                )
                views.append(v)
                _acc_view_stats(v, fkey)

            w31_dv = _w31_pair_valid(views[0], views[1])
            pa = align_cross_view_pair(views[0], views[1])
            cpg_dv = bool(w31_dv and pa["visible_match"] and pa["has_supported_change"])
            _acc_pair_stats(pa, w31_dv, cpg_dv, fkey)
            if w31_dv:
                fold_stats[fkey]["flip_valid"] += 1
            else:
                fold_stats[fkey]["fallback_used"] += 1
            units.append({
                "doc_id": did,
                "fold": -1,
                "views": views,
                "pair_align": pa,
                "diff_valid": w31_dv,
                "cpg_diff_valid": cpg_dv,
                "fallback_used": not w31_dv,
            })

    elif bench == "peep":
        peep = C23.load_peep_records(ROOT, sm)
        for r in peep["train"]:
            fkey = "full"
            did = r["id"]
            assert did not in seen_doc_folds, f"Duplicate doc_id in PEEP train: {did}"
            seen_doc_folds[did] = -1
            fold_stats[fkey]["n_docs"] += 1
            fold_stats[fkey]["flip_attempted"] += 1

            text = r["text"]
            ref_u = C23.build_units_for_doc("peep", r)
            prot_w = [(int(u["start"]), int(u["end"]), 1.0) for u in ref_u if u["label"] == 1]
            perm_s = [(int(u["start"]), int(u["end"])) for u in ref_u if u["label"] == 0]
            unk_s = [(max(pa_, ka_), min(pb_, kb_)) for pa_, pb_, _ in prot_w for ka_, kb_ in perm_s if min(pb_, kb_) > max(pa_, ka_)]
            rend_orig = W26.render_redactions_with_coord_map(text, prot_w, placeholder=ph)
            orig_body = tok.encode(rend_orig["y_edit"], add_special_tokens=False)[: max(1, cap - 1)]

            fl = W26._make_peep_synthetic_flip(r, rend_orig["y_edit"], placeholder=ph)
            w31_dv = False
            v_orig = v_flip = None
            if fl is not None:
                flip_body = tok.encode(fl["rend"]["y_edit"], add_special_tokens=False)[: max(1, cap - 1)]
                v_orig = pack_w32_view(
                    tok, pr, variants, f"peep__{did}__orig", did, -1, "train", "orig",
                    r["instruction"], text, rend_orig, perm_s, perm_s, unk_s, unk_s,
                    cap, max_seq, eos_id, partner_y_body_ids=flip_body, enable_thinking=enable_thinking,
                )
                v_flip = pack_w32_view(
                    tok, pr, variants, f"peep__{did}__flip", did, -1, "train", "flip",
                    fl["policy"], text, fl["rend"], fl["perm_spans"], fl["perm_spans"], fl["unk_spans"], fl["unk_spans"],
                    cap, max_seq, eos_id, partner_y_body_ids=orig_body, enable_thinking=enable_thinking,
                )
                w31_dv = _w31_pair_valid(v_orig, v_flip)

            if w31_dv and v_orig is not None and v_flip is not None:
                fold_stats[fkey]["flip_valid"] += 1
                _acc_view_stats(v_orig, fkey)
                _acc_view_stats(v_flip, fkey)
                pa = align_cross_view_pair(v_orig, v_flip)
                cpg_dv = bool(w31_dv and pa["visible_match"] and pa["has_supported_change"])
                _acc_pair_stats(pa, w31_dv, cpg_dv, fkey)
                units.append({
                    "doc_id": did,
                    "fold": -1,
                    "views": [v_orig, v_flip],
                    "pair_align": pa,
                    "diff_valid": True,
                    "cpg_diff_valid": cpg_dv,
                    "fallback_used": False,
                })
            else:
                fold_stats[fkey]["fallback_used"] += 1
                v_fb = pack_w32_view(
                    tok, pr, variants, f"peep__{did}__orig", did, -1, "train", "orig",
                    r["instruction"], text, rend_orig, perm_s, perm_s, unk_s, unk_s,
                    cap, max_seq, eos_id, partner_y_body_ids=None, enable_thinking=enable_thinking,
                )
                _acc_view_stats(v_fb, fkey)
                pa = align_cross_view_pair(v_fb, v_fb)
                _acc_pair_stats(pa, False, False, fkey)
                units.append({
                    "doc_id": did,
                    "fold": -1,
                    "views": [v_fb, v_fb],
                    "pair_align": pa,
                    "diff_valid": False,
                    "cpg_diff_valid": False,
                    "fallback_used": True,
                })

    elif bench == "privasis":
        pz = C23.load_privasis_records(ROOT, sm)
        for r in pz:
            f_id = int(r["fold"])
            fkey = f"f{f_id}"
            did = r["id"]
            assert did not in seen_doc_folds, f"Cross-fold duplicate doc_id in PZ: {did}"
            seen_doc_folds[did] = f_id
            fold_stats[fkey]["n_docs"] += 1
            fold_stats[fkey]["flip_attempted"] += 1
            text = r["text"]

            prot_w, abs_spans, perm_s = [], [], []
            for x in (r.get("drop_attrs") or []):
                for val in L16.extract_privasis_values(x.get("value")):
                    for a, b in L16.find_all_surface_spans(text, val):
                        prot_w.append((a, b, 1.0))
            for x in (r.get("abstract_attrs") or []):
                for val in L16.extract_privasis_values(x.get("value")):
                    for a, b in L16.find_all_surface_spans(text, val):
                        prot_w.append((a, b, 1.0))
                        abs_spans.append((a, b))
            for x in (r.get("keep_attrs") or []):
                for val in L16.extract_privasis_values(x.get("value")):
                    for a, b in L16.find_all_surface_spans(text, val):
                        perm_s.append((a, b))
            unk_s = [(max(pa_, ka_), min(pb_, kb_)) for pa_, pb_, _ in prot_w for ka_, kb_ in perm_s if min(pb_, kb_) > max(pa_, ka_)]
            rend_orig = W26.render_redactions_with_coord_map(text, prot_w, placeholder=ph)
            orig_body = tok.encode(rend_orig["y_edit"], add_special_tokens=False)[: max(1, cap - 1)]

            fl = W26._make_privasis_synthetic_flip(r, placeholder=ph)
            w31_dv = False
            v_base_ep1 = v_flip = None
            if fl is not None:
                flip_body = tok.encode(fl["rend"]["y_edit"], add_special_tokens=False)[: max(1, cap - 1)]
                v_base_ep1 = pack_w32_view(
                    tok, pr, variants, f"privasis__{did}__base", did, f_id, "oof", "base",
                    r["base_instruction"], text, rend_orig, perm_s, perm_s, unk_s, unk_s,
                    cap, max_seq, eos_id, partner_y_body_ids=flip_body, enable_thinking=enable_thinking,
                    extra_meta={"abstract_spans": abs_spans},
                )
                v_flip = pack_w32_view(
                    tok, pr, variants, f"privasis__{did}__flip", did, f_id, "oof", "flip",
                    fl["policy"], text, fl["rend"], fl["perm_spans"], fl["perm_spans"], fl["unk_spans"], fl["unk_spans"],
                    cap, max_seq, eos_id, partner_y_body_ids=orig_body, enable_thinking=enable_thinking,
                    extra_meta={"abstract_spans": abs_spans},
                )
                w31_dv = _w31_pair_valid(v_base_ep1, v_flip)

            v_base_ep2 = pack_w32_view(
                tok, pr, variants, f"privasis__{did}__base", did, f_id, "oof", "base",
                r["base_instruction"], text, rend_orig, perm_s, perm_s, unk_s, unk_s,
                cap, max_seq, eos_id, partner_y_body_ids=None, enable_thinking=enable_thinking,
                extra_meta={"abstract_spans": abs_spans},
            )
            v_smth_ep2 = pack_w32_view(
                tok, pr, variants, f"privasis__{did}__smoothed", did, f_id, "oof", "smoothed",
                r["smoothed_instruction"], text, rend_orig, perm_s, perm_s, unk_s, unk_s,
                cap, max_seq, eos_id, partner_y_body_ids=None, enable_thinking=enable_thinking,
                extra_meta={"abstract_spans": abs_spans},
            )
            pa_ep2 = align_cross_view_pair(v_base_ep2, v_smth_ep2)

            if w31_dv and v_base_ep1 is not None and v_flip is not None:
                fold_stats[fkey]["flip_valid"] += 1
                _acc_view_stats(v_base_ep1, fkey)
                _acc_view_stats(v_flip, fkey)
                _acc_view_stats(v_base_ep2, fkey)
                _acc_view_stats(v_smth_ep2, fkey)
                pa_ep1 = align_cross_view_pair(v_base_ep1, v_flip)
                cpg_dv1 = bool(w31_dv and pa_ep1["visible_match"] and pa_ep1["has_supported_change"])
                _acc_pair_stats(pa_ep1, True, cpg_dv1, fkey, is_paraphrase=False)
                _acc_pair_stats(pa_ep2, False, False, fkey, is_paraphrase=True)
                units.append({
                    "doc_id": did,
                    "fold": f_id,
                    "views": [v_base_ep1, v_flip],
                    "views_by_epoch": [[v_base_ep1, v_flip], [v_base_ep2, v_smth_ep2]],
                    "pair_align": pa_ep1,
                    "pair_align_by_epoch": [pa_ep1, pa_ep2],
                    "diff_valid": True,
                    "diff_valid_by_epoch": [True, False],
                    "cpg_diff_valid": cpg_dv1,
                    "cpg_diff_valid_by_epoch": [cpg_dv1, False],
                    "fallback_used": False,
                })
            else:
                fold_stats[fkey]["fallback_used"] += 1
                _acc_view_stats(v_base_ep2, fkey)
                _acc_view_stats(v_smth_ep2, fkey)
                _acc_pair_stats(pa_ep2, False, False, fkey, is_paraphrase=True)
                units.append({
                    "doc_id": did,
                    "fold": f_id,
                    "views": [v_base_ep2, v_smth_ep2],
                    "views_by_epoch": [[v_base_ep2, v_smth_ep2], [v_base_ep2, v_smth_ep2]],
                    "pair_align": pa_ep2,
                    "pair_align_by_epoch": [pa_ep2, pa_ep2],
                    "diff_valid": False,
                    "diff_valid_by_epoch": [False, False],
                    "cpg_diff_valid": False,
                    "cpg_diff_valid_by_epoch": [False, False],
                    "fallback_used": True,
                })

    elif bench == "redacbench":
        rb = C23.load_redacbench_records(ROOT, sm)
        for r in rb:
            f_id = int(r["fold"])
            fkey = f"f{f_id}"
            did = r["id"]
            assert did not in seen_doc_folds, f"Cross-fold duplicate doc_id in RB: {did}"
            seen_doc_folds[did] = f_id
            fold_stats[fkey]["n_docs"] += 1
            fold_stats[fkey]["flip_attempted"] += 1
            text = r["text"]

            cl_info, _ = W26.align_redacbench_clauses_with_purity(r, active_policy_ids=None)
            # Plan §4 item 4: preserve RB mixed-clause indicators BEFORE merging spans!
            mixed_orig = [(c["start"], c["end"]) for c in cl_info if c["status"] == "MASK" and c["conf"] < 0.99]
            fold_stats[fkey]["rb_mixed_clauses"] += len(mixed_orig)
            prot_w = [(c["start"], c["end"], c["conf"]) for c in cl_info if c["status"] == "MASK"]
            perm_s = [(c["start"], c["end"]) for c in cl_info if c["status"] == "KEEP"]
            unk_s = [(c["start"], c["end"]) for c in cl_info if c["status"] == "UNKNOWN"]
            masked_orig = unk_s + mixed_orig
            rend_orig = W26.render_redactions_with_coord_map(text, prot_w, placeholder=ph)
            orig_body = tok.encode(rend_orig["y_edit"], add_special_tokens=False)[: max(1, cap - 1)]

            fl = W26._make_redacbench_synthetic_flip(r, rend_orig["y_edit"], placeholder=ph)
            w31_dv = False
            v_orig = v_flip = None
            if fl is not None:
                # Recover mixed spans on flipped policy before merging!
                fl_mixed = [(a, b) for a, b, c in fl["rend"]["merged_prot"] if c < 0.99]
                # Also recompute clause-level mixed spans for flipped policy if available
                masked_flip = list(fl["unk_spans"]) + fl_mixed + mixed_orig
                flip_body = tok.encode(fl["rend"]["y_edit"], add_special_tokens=False)[: max(1, cap - 1)]
                v_orig = pack_w32_view(
                    tok, pr, variants, f"redacbench__{did}__orig", did, f_id, "oof", "orig",
                    r["instruction"], text, rend_orig, perm_s, perm_s, unk_s, masked_orig,
                    cap, max_seq, eos_id, partner_y_body_ids=flip_body, enable_thinking=enable_thinking,
                )
                v_flip = pack_w32_view(
                    tok, pr, variants, f"redacbench__{did}__flip", did, f_id, "oof", "flip",
                    fl["policy"], text, fl["rend"], fl["perm_spans"], fl["perm_spans"], fl["unk_spans"], masked_flip,
                    cap, max_seq, eos_id, partner_y_body_ids=orig_body, enable_thinking=enable_thinking,
                )
                w31_dv = _w31_pair_valid(v_orig, v_flip)

            if w31_dv and v_orig is not None and v_flip is not None:
                fold_stats[fkey]["flip_valid"] += 1
                _acc_view_stats(v_orig, fkey)
                _acc_view_stats(v_flip, fkey)
                pa = align_cross_view_pair(v_orig, v_flip)
                cpg_dv = bool(w31_dv and pa["visible_match"] and pa["has_supported_change"])
                _acc_pair_stats(pa, w31_dv, cpg_dv, fkey)
                units.append({
                    "doc_id": did, "fold": f_id, "views": [v_orig, v_flip], "pair_align": pa,
                    "diff_valid": True, "cpg_diff_valid": cpg_dv, "fallback_used": False,
                })
            else:
                fold_stats[fkey]["fallback_used"] += 1
                v_fb = pack_w32_view(
                    tok, pr, variants, f"redacbench__{did}__orig", did, f_id, "oof", "orig",
                    r["instruction"], text, rend_orig, perm_s, perm_s, unk_s, masked_orig,
                    cap, max_seq, eos_id, partner_y_body_ids=None, enable_thinking=enable_thinking,
                )
                _acc_view_stats(v_fb, fkey)
                pa = align_cross_view_pair(v_fb, v_fb)
                _acc_pair_stats(pa, False, False, fkey)
                units.append({
                    "doc_id": did, "fold": f_id, "views": [v_fb, v_fb], "pair_align": pa,
                    "diff_valid": False, "cpg_diff_valid": False, "fallback_used": True,
                })
    else:
        raise ValueError(f"Unsupported benchmark: {bench}")

    audit = {
        "bench": bench,
        "n_units": len(units),
        "views_hash": compute_views_hash(units),
        "variants": variants,
        "by_fold": {k: dict(v) for k, v in sorted(fold_stats.items())},
    }
    return units, variants, audit


def load_val_records(bench: str, proto: dict[str, Any], sm: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Load exact frozen validation records (QL 200 pairs or PEEP 322 cases) formatted for evaluators."""
    if sm is None:
        sm = load_split_manifest(proto)
    if bench == "quasileak":
        ql = C23.load_quasileak_records(ROOT, sm)
        rows = []
        for r in ql["val"]:
            rc = dict(r)
            ho = set((rc.get("policy_original") or {}).get("hide") or [])
            hr = set((rc.get("policy_reassigned") or {}).get("hide") or [])
            kr = set((rc.get("policy_reassigned") or {}).get("keep") or [])
            rc.setdefault("newly_hidden", sorted(hr - ho))
            rc.setdefault("newly_permitted", sorted(ho & kr))
            rc.setdefault("density_bin_reas", E15.density_bin(len(hr)))
            rows.append(rc)
        return rows
    if bench == "peep":
        peep = C23.load_peep_records(ROOT, sm)
        rows = []
        for r in peep["val"]:
            gold = (r.get("case") or {}).get("gold_spans") or []
            ns = sorted({g["surface"] for g in gold if g.get("hard_deny")})
            sh = sorted({g["surface"] for g in gold if not g.get("hard_deny")})
            rows.append({
                "id": r["id"],
                "benchmark": "peep",
                "text": r["text"],
                "instruction": r["instruction"],
                "forbidden_count": len(ns),
                "density_bin": E15.density_bin(len(ns)),
                "case": r["case"],
                "n_notshare_spans": len(ns),
                "n_share_spans": len(sh),
                "split": "val",
            })
        return rows
    raise ValueError(f"Validation loader only supports quasileak/peep, got {bench}")


def build_val_teacher_forced_views(
    bench: str,
    tok,
    proto: dict[str, Any],
    sm: dict[str, Any] | None = None,
    enable_thinking: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build teacher-forced validation views (for mechanism diagnostics ONLY, never for training!)."""
    if sm is None:
        sm = load_split_manifest(proto)
    pr = proto["prompts"]
    ph = pr["placeholder"]
    bcfg = proto["datasets"][bench]
    max_seq = int(bcfg["max_train_seq_len"])
    cap = int(bcfg["max_new_tokens_cap"])
    eos_id = int(tok.eos_token_id)
    variants = build_placeholder_variants(tok, pr.get("placeholder_variants"))
    rows = load_val_records(bench, proto, sm=sm)
    units: list[dict[str, Any]] = []

    if bench == "quasileak":
        for r in rows:
            did = r["id"]
            v_raw = []
            for pv, ik in (("orig", "instruction_original"), ("reas", "instruction_reassigned")):
                ref_u = C23.build_units_for_doc("quasileak", r, pv)
                prot_w = [(int(u["start"]), int(u["end"]), 1.0) for u in ref_u if u["label"] == 1]
                perm_s_w31 = [(int(u["start"]), int(u["end"])) for u in ref_u if u["label"] == 0]
                explicit_keep = [(int(u["start"]), int(u["end"])) for u in ref_u if u["label"] == 0 and not u.get("is_neutral", False)]
                rend = W26.render_redactions_with_coord_map(r["text"], prot_w, placeholder=ph)
                body_ids = tok.encode(rend["y_edit"], add_special_tokens=False)[: max(1, cap - 1)]
                v_raw.append({"pv": pv, "policy": r[ik], "rend": rend, "perm_s_w31": perm_s_w31, "explicit_keep": explicit_keep, "body_ids": body_ids})
            views = []
            for idx, vr in enumerate(v_raw):
                partner = v_raw[1 - idx]
                views.append(pack_w32_view(
                    tok, pr, variants, f"quasileak__{did}__{vr['pv']}", did, -1, "val", vr["pv"],
                    vr["policy"], r["text"], vr["rend"], vr["perm_s_w31"], vr["explicit_keep"], [], [],
                    cap, max_seq, eos_id, partner_y_body_ids=partner["body_ids"], enable_thinking=enable_thinking,
                ))
            pa = align_cross_view_pair(views[0], views[1])
            units.append({"doc_id": did, "fold": -1, "views": views, "pair_align": pa})
    elif bench == "peep":
        for r in rows:
            did = r["id"]
            ref_u = C23.build_units_for_doc("peep", r)
            prot_w = [(int(u["start"]), int(u["end"]), 1.0) for u in ref_u if u["label"] == 1]
            perm_s = [(int(u["start"]), int(u["end"])) for u in ref_u if u["label"] == 0]
            unk_s = [(max(pa_, ka_), min(pb_, kb_)) for pa_, pb_, _ in prot_w for ka_, kb_ in perm_s if min(pb_, kb_) > max(pa_, ka_)]
            rend = W26.render_redactions_with_coord_map(r["text"], prot_w, placeholder=ph)
            v = pack_w32_view(
                tok, pr, variants, f"peep__{did}__orig", did, -1, "val", "orig",
                r["instruction"], r["text"], rend, perm_s, perm_s, unk_s, unk_s,
                cap, max_seq, eos_id, partner_y_body_ids=None, enable_thinking=enable_thinking,
            )
            units.append({"doc_id": did, "fold": -1, "views": [v], "pair_align": None})
    else:
        raise ValueError(bench)

    return units, variants


def build_synthetic_fixture_pair(
    tok,
    proto: dict[str, Any],
    doc_text: str,
    policy_a: str,
    hide_a: list[tuple[int, int]],
    keep_a: list[tuple[int, int]],
    policy_b: str,
    hide_b: list[tuple[int, int]],
    keep_b: list[tuple[int, int]],
    masked_a: list[tuple[int, int]] | None = None,
    masked_b: list[tuple[int, int]] | None = None,
    doc_id: str = "fixture_0",
    cap: int = 256,
    max_seq: int = 1024,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Helper for Phase 0 fixtures (Alex/Google/Hanoi, repeated names, literal bracket, overlapping, unequal policies)."""
    pr = proto["prompts"]
    ph = pr["placeholder"]
    eos_id = int(tok.eos_token_id)
    variants = build_placeholder_variants(tok, pr.get("placeholder_variants"))

    rend_a = W26.render_redactions_with_coord_map(doc_text, [(a, b, 1.0) for a, b in hide_a], placeholder=ph)
    rend_b = W26.render_redactions_with_coord_map(doc_text, [(a, b, 1.0) for a, b in hide_b], placeholder=ph)
    body_a = tok.encode(rend_a["y_edit"], add_special_tokens=False)[: max(1, cap - 1)]
    body_b = tok.encode(rend_b["y_edit"], add_special_tokens=False)[: max(1, cap - 1)]

    va = pack_w32_view(
        tok, pr, variants, f"fix__{doc_id}__A", doc_id, -1, "fixture", "A",
        policy_a, doc_text, rend_a, keep_a, keep_a, masked_a or [], masked_a or [],
        cap, max_seq, eos_id, partner_y_body_ids=body_b,
    )
    vb = pack_w32_view(
        tok, pr, variants, f"fix__{doc_id}__B", doc_id, -1, "fixture", "B",
        policy_b, doc_text, rend_b, keep_b, keep_b, masked_b or [], masked_b or [],
        cap, max_seq, eos_id, partner_y_body_ids=body_a,
    )
    pa = align_cross_view_pair(va, vb)
    w31_dv = _w31_pair_valid(va, vb)
    cpg_dv = bool(w31_dv and pa["visible_match"] and pa["has_supported_change"])
    unit = {
        "doc_id": doc_id,
        "fold": -1,
        "views": [va, vb],
        "pair_align": pa,
        "diff_valid": w31_dv,
        "cpg_diff_valid": cpg_dv,
    }
    return unit, variants


def build_phase0_overfit_fixture_units(tok, proto: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Disposable 8-pair fit-only fixture covering both flip directions (K->H, H->K) and stable KEEP (K->K)."""
    specs = [
        ("Alex works at Google and lives in Hanoi.", "Alex", "Google", "Hanoi"),
        ("Maria teaches at Stanford and lives in Lisbon.", "Maria", "Stanford", "Lisbon"),
        ("David codes at Nvidia and lives in Osaka.", "David", "Nvidia", "Osaka"),
        ("Elena advises at Stripe and lives in Prague.", "Elena", "Stripe", "Prague"),
        ("Lucas interns at Airbus and lives in Vienna.", "Lucas", "Airbus", "Vienna"),
        ("Nadia studies at Oxford and lives in Cairo.", "Nadia", "Oxford", "Cairo"),
        ("Omar consults at Siemens and lives in Seoul.", "Omar", "Siemens", "Seoul"),
        ("Chloe designs at Toyota and lives in Dublin.", "Chloe", "Toyota", "Dublin"),
    ]
    units: list[dict[str, Any]] = []
    variants_out: list[dict[str, Any]] = []
    for i, (doc, name, org, city) in enumerate(specs):
        na, nb = doc.index(name), doc.index(name) + len(name)
        oa, ob = doc.index(org), doc.index(org) + len(org)
        ca, cb = doc.index(city), doc.index(city) + len(city)
        pol_a = f"Hide the person name ({name}). Keep the employer ({org}) and city ({city})."
        pol_b = f"Hide the employer ({org}). Keep the person name ({name}) and city ({city})."
        u, variants_out = build_synthetic_fixture_pair(
            tok, proto, doc,
            policy_a=pol_a, hide_a=[(na, nb)], keep_a=[(oa, ob), (ca, cb)],
            policy_b=pol_b, hide_b=[(oa, ob)], keep_b=[(na, nb), (ca, cb)],
            doc_id=f"overfit_{i}",
        )
        units.append(u)
    return units, variants_out


def export_alignment_audit_csv(audits: list[dict[str, Any]], out_path: Path) -> None:
    rows: list[dict[str, Any]] = []
    for au in audits:
        bench = au["bench"]
        vhash = au["views_hash"]
        for fkey, stats in au["by_fold"].items():
            row = {"dataset": bench, "fold": fkey, "views_hash": vhash}
            row.update(stats)
            rows.append(row)
    C24.write_csv(out_path, rows)
