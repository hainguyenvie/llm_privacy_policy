# Week 34 — From policy understanding to execution

**Decision now — START_DIAGNOSTICS. Full method run — HOLD.** Begin with the existing Llama-3.1-8B checkpoints on QuasiLeak validation. Run the cheapest discriminating experiment first. Issue `START_METHOD <candidate>` only after the evidence check in §6. If a check fails, record the next experiment and continue that branch.

**Question.** When a policy changes, can a model change the right internal decisions, preserve the others and use those decisions to improve generation?

[Starting snapshot](https://github.com/hainguyenvie/llm_privacy_policy/commit/ec3a3e01a6614ffcf237c026974a0b7ef1c714dc) · [W33 plan](week_33_research_plan.md) · [W33 report](../reports/week_33_report.md) · [Frozen config](../configs/w33_protocol.yaml) · [Reuse ledger](../reports/week33_data/reuse_manifest.csv)

## 1. What to keep and what to test

| Stage | Failure to explain | W33 evidence on Llama-8B | W34 decision |
|---|---|---|---|
| Learning | Copying can dominate the output loss | P0 → A1 raises Mean-5 from 52.25 to 63.22. O vs A6 gains 6.88 pp QL Strict | Keep balanced COPY / KEEP / EDIT supervision as the generation baseline. Test extra focus only for asymmetric output errors |
| Understanding | The model misses a required flip or changes an unaffected cue | A2 → A3 raises QL validation Flip Both from 66.86 to 81.06 and lowers Stable Error from 26.60 to 15.96 | Keep the L16 source head. Isolate what the transformation loss contributes |
| Execution | A correct internal decision can still lead to a leak or a lost KEEP cue | A3 → O on PEEP tdev reduces leaks from 36 to 31 but also reduces joint successes from 82 to 78 out of 160 | Trace the same cues through generation. Test position and strength before changing the intervention |

**Working model.** One document and one policy at inference. At L16, predict KEEP, HIDE, OTHER on source tokens. Use the prefill-only signed gate `m = max(0, p_H − p_K)` and write `h' = h + β m (e_H − h)`. W33 O uses β = 1 and frozen zero KEEP offset. The second policy supervises training pairs. OTHER remains a source class. Only aligned K/H labels on both sides define transitions. Output loss groups have a different role from source labels.

**Two competing explanations.** Transformation training could improve the backbone even when the mask is bypassed. It could also make the mask more useful at inference. In W33 PEEP, A4 bypass → on gives 39 → 37 leaks, O gives 33 → 31. The six-case gap already exists under bypass. The training interaction for Leak is −3.75 pp, 95% CI [−8.75, 0.62]. These are net counts from rounded rates under full coverage. Individual rescues are unknown. Test the two explanations separately.

Sources — [components](../reports/week33_data/ablation_components.csv) · [head](../reports/week33_data/source_transform.csv) · [inference](../reports/week33_data/causal.csv) · [paired intervals](../reports/week33_data/paired_deltas.csv).

## 2. First session on the training machine

Run this read-only inventory from the repository root. It checks the W33 ledger and local paths without importing Torch, decoding or submitting jobs. A historical COMPLETE row does not prove that the current machine has the files.

```bash
python3 - <<'PY'
import csv
from pathlib import Path
with Path("reports/week33_data/reuse_manifest.csv").open(encoding="utf-8") as f:
    rows = {(r["dataset"], r["method"]): r for r in csv.DictReader(f)
            if r["backbone"] == "llama8b" and r["fold"] == "full"
            and r["table_group"] == "component"}
for p in ("configs/w33_protocol.yaml", "reports/week18_data/split_manifest.json",
          "data/w15/raw/quasileak/data/qlb/train.jsonl.gz", "data/w12/peep_val.jsonl"):
    print("FOUND" if Path(p).is_file() else "MISSING", p)
for ds in ("quasileak", "peep"):
    for arm in ("O", "A4", "A3", "A2"):
        row = rows.get((ds, arm))
        if not row or not row["adapter_path"]:
            print(ds, arm, "CHECK LEDGER")
            continue
        adapter = Path(row["adapter_path"])
        run = adapter.parent
        need = [adapter/"adapter_config.json", run/"lmc_head.pt", run/"meta.json"]
        missing = [p.name for p in need if not p.is_file()]
        if not any(adapter.glob("adapter_model.*")):
            missing.append("adapter weights")
        print(ds, arm, run, "missing", missing, "val files", len(list(run.glob("*__*val*.jsonl"))))
PY
```

1. Resolve each arm with `resolve_reusable_checkpoint` in [w33_runner.py](../scripts/w33_runner.py). W33 O can resolve to W32 `LMC-Signed-noDeltaK/full/42`. A2/A3/A4 generally live in `runs/w33/llama8b/<bench>/<arm>/full/42/`. Verify adapter, head, model revision, config, split hashes, prompt, decoding, IDs and judge cache keys. Restore missing artifacts first. Continue available analyses independently.
2. Reuse predictions when they match. If per-cue source probabilities are missing, replay the frozen prefix with the head. Generate only missing views or conditions. Use [W32 data helpers](../scripts/w32_data_and_actions.py) and the W33 protocol. Keep W32/W33 outputs read-only.
3. **Implementation required.** Add a W34 validation-only wrapper around the W33 loaders, [mask hook](../scripts/w33_lmc.py) and scorers. W33 `--include-val` also includes evaluation slices in [the slice builder](../scripts/w32_lmc_pilot.py). Explicitly allow only `ql_val_orig`, `ql_val_reas`, `peep_val` before decode or scoring. The scalar sweep, oracle and cue join below are new work. No W34 CLI is assumed to exist.
4. Smoke first on eight QL pairs covering both flip directions and stable cues. Check identical input offsets and IDs, prefix vs teacher-forced head parity, β = 0 vs bypass, β = 1 vs main, no padding edits, deterministic replay and reload. Verify the scorer on synthetic keep, hide, repeated and ambiguous cue cases. Stop only the affected comparison if parity fails.

**Run order.** O main/bypass on 200 QL val pairs → A4 main/bypass → A2/A3 main → O shuffle and strength controls → repeat the selected controls on PEEP val (322 cases) → targeted training. Add A1 for the balanced anchor and A5/A6 as diagnostic controls when available. PEEP has no supported paired flips here. Use its case-level outcomes separately. Hold all W33 test/tdev results out of W34 selection.

## 3. Does the source decision reach the output?

**RQ1 · Join the same cue in the same two views.** Reuse `eval_table4_source_transform` and export its per-span rows before aggregation. For each aligned group, take argmax of the mean three-class probabilities per view. Compare with both source labels. Verify the mapping from offsets to gold cue IDs. For each view, a KEEP cue must be present and a HIDE cue absent using [the exact W29 matcher](../scripts/w29_diagnostics.py) and [W15 surface rules](../scripts/w15_eval.py). Require both views for joint correctness. Keep official pair Strict separate from cue correctness.

| Pre-intervention head | Output correct in both views | Output wrong in either view |
|---|---|---|
| Both correct | Successful execution | Execution failure |
| Either wrong | Correct output despite head error | Joint failure |

Report counts, row rates and coverage by K→H, H→K, K→K and H→H. Split one-sided errors by leak vs lost KEEP. Show inactive pairs, ambiguous repetitions, unmatched spans, invalid generations and truncation explicitly. Do not silently drop failures. Never transfer a pair-level Strict failure to every cue. Treat head correctness as a diagnostic association.

**RQ2 · Does enabling the intervention help?** Keep the same checkpoint, prompts, IDs and pre-intervention head strata. Compare bypass vs on at the cue and official pair levels. Count rescued (wrong → right), harmed (right → wrong), preserved and unresolved. Compute net gain = 100 × (rescued − harmed) / matched units. Separately report stable damage, unchanged KEEP, and PEEP leak, quality, ATC and SHARE false masking. Inspect examples from all four cells locally.

**Two different interactions.** Orient scores so higher is better, e.g. use negative Leak. Use all matched units for cross-arm effects, never different head-correct subsets. With multiple cues per profile, resample entire profiles. Save per-condition counts and the exact ID intersection.

- Train-time interaction = (O − A3) − (A4 − A2). A2 has balance + source. A3 adds trans, A4 adds mask, O adds both.
- Inference interaction = (O on − O bypass) − (A4 on − A4 bypass). Bypass retains the learned weights. A positive training interaction alone cannot establish stronger inference control.

## 4. Which failure should we fix?

| Observed bottleneck | Next controlled experiment | Action if supported |
|---|---|---|
| Many joint failures or incorrect HIDE locations | Predicted vs oracle locations on reliable labels. Preserve gate mass as closely as feasible and report realized mass, edit norm and coverage. Compare within-document shuffled locations at seeds 31/32/33 | If oracle helps, improve source calibration or localization first. Oracle stays diagnostic |
| Useful rescues accompanied by KEEP damage | On O sweep β ∈ {0, 0.25, 0.5, 0.75, 1}. Hold every other setting fixed. Track intervention norm and utility | Keep a scalar if it solves the trade-off. Carry the best eligible scalar into every harder comparison |
| Correct locations still damage utility at comparable leak | Pilot a rank-16 orthonormal U with `h' = h + β m U(c − Uᵀh)`. Compare full-vector, frozen random subspace, learned subspace and matched GRUN/LoRA control at comparable edit norm and training budget | Retain only if learned directions beat the tuned scalar and random directions. Orthogonal complement preservation alone gives no semantic guarantee |
| Head correct, generation repeatedly fails on just one side | Keep Balanced SFT group weights and move weight toward the harder matched side. Zero focus must recover the old loss. Compare true pairing, shuffled pairing and independent hard-token weighting | If useful, test focus on/off × mask on/off before claiming amplification |
| Stable errors dominate | Run the stable consistency control in §5 before changing the gate | Keep the simplest objective supported by paired evidence |

For the scalar control, select the highest seed-42 QL Strict among settings passing the §6 utility and leakage guards against A3. Break ties by higher PEEP ATC then smaller β. If none passes, record the full curve and keep the strongest feasible comparator for diagnosis. A winning β = 0 supports a training-only explanation and cannot launch a mask claim.

Choose **one** modification per pilot. If several errors coexist, rank them by affected validation pairs, expected recoverable errors from controls and compute. Log the prediction and falsifier before running. Defer multi-layer fusion, JEPA and extra heads.

## 5. What does transformation supervision add?

In [compute_trans_loss_pair](../scripts/w32_cpg.py), write `s = p_H − p_K`. On K→H the exact changed-position L1 equals `(1+s_A) + (1−s_B) + |p_O^B−p_O^A|`. Reverse endpoints for H→K. The first two terms score each endpoint independently once changed positions and weights are fixed. Stable pairs compare full distributions. Finding changed positions still requires paired labels.

| Arm | Objective beyond A2 | Contrast |
|---|---|---|
| A2 | None | Existing anchor |
| C | Changed endpoint margins only | C − A2 measures focused changed-position supervision |
| C+S | C plus stable L1 | C+S − C measures stable consistency |
| A3 | C+S plus changed OTHER coupling | A3 − (C+S) measures remaining coupling |

Run C and C+S on QL first, seed 42. Match A2/A3 data order, LoRA, token budget, optimizer and source weight 0.40. Use trans weight 0.15. Preserve original per-span, direction and changed/stable weights and inactive-pair rules. Zero omitted terms without renormalizing. Verify reconstructed A3 loss and gradients on a fixed batch before training. For a pairing claim, shuffle the partner within direction and compatible length/weight strata, retaining endpoint marginals. Compare Flip Both, Stable Error and free-generation Strict. Repeat a promising contrast with the mask enabled. A wide interval is inconclusive.

## 6. Decision rule and handoff

These are proposed W34 operating criteria. Freeze them before scoring new variants. Report percentage-point deltas against each comparator on matched IDs. Use paired cluster bootstrap (2,000 draws, seed 31), by QL profile and PEEP document. Keep both views and all cues together. Average shuffle seeds within each unit. Report training seeds separately. W33 splits have been seen before, so validation decisions are exploratory.

| Signal | Evidence required | Next action |
|---|---|---|
| **START_DIAGNOSTICS** | Current state | Complete §§2–3 and reproduce anchors before new training |
| **START_PILOT <one change>** | A reproducible failure cell, a matched control pointing to that cause, and a written prediction of which metric should move | Run the smallest relevant §4 or §5 experiment. Allow C/C+S as diagnostic controls independent of architecture selection |
| **START_METHOD <candidate>** | All checks below pass | Freeze the candidate, run §7 and publish the comparison |
| **DEEPEN <reason>** | Weak effect, unclear attribution, missing coverage, inconsistent seeds or utility regression | Log the failed check and the next discriminating run. If a simpler control matches the candidate, prefer it. If no control rescues the error, revisit the hypothesis |

**Checks for START_METHOD.** The intended claim is improved execution of policy decisions through an internal intervention.

1. **Reliable measurement.** Smoke passed, official scores use complete matched IDs, judge coverage is complete for ATC, cue exclusions are counted and the effect survives a sensitivity check for ambiguous cues.
2. **Mechanism.** On QL changed cues with correct pre-mask decisions, rescues exceed harms vs bypass and the predicted gate beats shuffled placement. Report stable damage. For a claim that trans strengthens the mask, require the paired 95% interval of the inference interaction on changed-cue correctness to lie above zero. Otherwise restrict the claim to supported effects.
3. **End-to-end gain.** Select one candidate on seed 42. Primary endpoint is QL Strict vs A3. Require a positive paired 95% lower bound on a locked confirmation comparison and no point drop greater than 1 pp in unchanged KEEP or PEEP ATC, or increase greater than 1 pp in PEEP Leak. These are screening margins, not proof of non-inferiority. Show uncertainty for each. A more complex write must also improve on O and tuned scalar Strict under the same guards. If only privacy improves, report the trade-off and continue diagnostics.
4. **Replication.** Before full scaling, replay the locked candidate and matched controls on seeds 43 and 44 for QL/PEEP. Require the same primary direction on both. For the confirmation CI, average seed 43/44 paired differences per unit before cluster resampling. This checks seed sensitivity on familiar data. Reserve a fresh held-out evaluation for external claims. After a failed confirmation, label further use exploratory.

## 7. After START_METHOD

Freeze the winning config and code SHA. Compare A1, A3, O, best scalar, candidate and matched related work under the W33 protocol. Expand to full Privasis Base/Smooth and RedacBench out-of-fold evaluation, then Qwen3.5-9B and Qwen4-35B-A3B where supported. Show per-benchmark utility, leakage, exceptions, latency and training cost. Label missing coverage. Keep failed ablations and negative interactions in the report.

Keep raw per-ID outputs, probabilities and judge caches under `runs/w34/<model>/<bench>/<arm>/<seed>/<condition>/`. Commit aggregate tables under `reports/week34_data/` and findings to `reports/week_34_report.md`. Each completed stage updates the decision record with signal, candidate, hashes, split, seeds, coverage, contrasts and CIs, failure counts, next experiment and its stop condition. No private text in reports.

Use one machine-readable line at the top of each stage report, for example `DEEPEN position | oracle improves retention, shuffle inconclusive | next: matched-mass location control` (illustrative only). When the checks pass, emit `START_METHOD <candidate> | <config SHA> | <evidence table>` and proceed to §7. If two controlled attempts at the same failure bring no reproducible gain, document the negative result, retain the strongest simpler baseline and move to the next measured failure.

**First handoff** — O and A4 QL validation head/output tables, rescue/harm tables, matched Strict and stable-retention deltas, followed by one explicit decision. A plan or an aggregate W33 result alone cannot trigger START_METHOD.
