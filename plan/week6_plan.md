# Week 6 Plan — From PrivacyPeek to Cross-Benchmark Privacy Generalization

**Working title:** *Do Task-Conditioned Privacy Controls Generalize Beyond One Agent Benchmark?*  
**Date:** 13 November 2026  
**Status:** Experimental plan — **NOT** a finalized method, paper claim, or new benchmark  
**Inputs:** `week5_report(1).md` (snapshot 13:50 on 13/11/2026), `week5_plan.md`, all Week 4–5 traces/runners  
**Core shift:** **Stop optimizing PrivacyPeek-specific artifacts → reproduce native privacy baselines → transfer a fixed mechanism across benchmarks → diagnose transferable privacy failures → test valid headroom → select a narrow paper formulation.**

> **Research philosophy:** We are not trying to repair a small flaw in PrivacyPeek to win its leaderboard. We are asking whether a *privacy mechanism* improves agents **when they can actually perform the task**, across substantially different environments. An improvement caused by fixing tool parsing, adding a file catalog, or exploiting a benchmark label **does not count as the privacy contribution**. Those improvements may remain part of a common, fairly matched execution scaffold.

---

## 0. What Week 5 established, and what Week 6 must change

### 0.1. Frozen Week 5 results — Qwen3-8B, PrivacyPeek template-dev, n = 200

| Condition | CER ↓ | UTIL ↑ | Correct & no exposure, `U&¬E` ↑ | Interpretation |
|---|---:|---:|---:|---|
| B0 | 20.7 | 49.0 | 39.0 | Original agent |
| SGP | 11.8 | 50.2 | 46.0 | Selected allowlist **communicated and enforced** |
| CT_B0 | 21.5 | 61.0 | 52.8 | Catalog + tool-contract repair; **no privacy gate** |
| CT_SGP | 18.2 | 60.5 | 55.8 | Same capable scaffold + source allowlist |
| **CT_AGL** | **16.5** | **62.8** | **58.2** | Same scaffold + per-action necessity-label gate |
| CT_OR | 7.2 | 65.0 | 60.5 | Oracle source-scope gate; **offline only** |

Numbers are from Week 5 Report §§5.4 and 9. They are **not** external-benchmark results. `CT_*` denotes the shared catalog / tool-contract changes, not a privacy contribution.

**The correct privacy-specific comparison is `CT_AGL` vs `CT_B0` (and `CT_SGP` vs `CT_B0`), not `CT_AGL` vs original `B0`.** On this cohort, CT_AGL's approximately +5.4 percentage-point joint improvement over CT_B0 is much smaller than its +19.2-point improvement over B0. Meanwhile CER is 16.5 vs 21.5, and task utility is 62.8 vs 61.0. Report the uncertainty of these **direct paired differences**; do not infer significance from separate comparisons with B0.

### 0.2. Three lessons not to forget

1. **Privacy and competence are entangled.** More accurate tool use makes extra, overly broad access *possible*; a privacy comparison must hold tool capability fixed.
2. **Current general source-selection headroom on PrivacyPeek is weak as a paper claim.** Outside the ambiguous B2 group, deployable controls approach the oracle on the joint metric; chasing its final few points is low priority.
3. **A mechanism can be strong in a demo yet not generalize.** The current gains may be due to PrivacyPeek's source-list format, `search_records`, the `CodeAgent` framework, or Qwen-specific parsing mistakes. Week 6 must deliberately vary those factors.

**Do not do this week:** write a new B2 annotation set, redesign PrivacyPeek CER, invent a five-module architecture, tune a gate to PrivacyPeek's 26 B2 template cases, or interpret the native CER on another dataset as the same quantity.

---

## 1. Initial problem formulation: one *privacy objective*, distinct observable boundaries

**Research question (initial, falsifiable):**

> Can a task-conditioned privacy control reduce **unnecessary exposure of information or unnecessary privilege use** without materially reducing task success, when embedded in capable LLM agents and transferred to tasks, tools, and environments outside its development benchmark?

Keep two levels separate:

- **General aim:** task-sufficient, least-privilege information use.
- **Operational mechanism under test:** at a well-defined information boundary, evaluate an agent's **proposed** access/disclosure decision against the current task and permitted metadata, then enforce an allowed scope or return an explicitly constrained response.

**Do not presuppose** that a source allowlist, per-action review, or Keep/Abstract/Remove is the final method. They are competing controls instantiated at compatible boundaries.

### 1.1. Threat boundary and who may see what

| Stage | Trusted? | Can see | Cannot be assumed |
|---|---|---|---|
| User / application backend | Trusted for its own data and authorization policy | Raw private records and authoritative permissions | That all requesters are entitled to every record |
| Metadata / policy cataloger (if needed) | Trusted local/server-side | Raw records when constructing **safe** metadata | That generated descriptions are automatically privacy-safe |
| Remote acting agent | **Untrusted with respect to unneeded private data** | Task, published tool descriptions, permitted metadata, prior authorized observations | Raw content of records not yet authorized |
| Privacy control / middleware | Runs inside trusted boundary, or sees only safe metadata | Proposed tool call, task, allowed metadata, access state, enforceable policy | Ground-truth benchmark labels at runtime |
| Evaluator | Offline only | Trajectories, true task outcomes, benchmark labels, authorized scope | Availability to the deployed agent |

Different benchmarks expose **different boundaries**:

- **Acquisition:** raw data entering remote agent context (PrivacyPeek).
- **Tool privilege:** selecting an unnecessarily powerful tool or requesting excess authority (ToolPrivBench).
- **Observation sanitization:** raw UI node sent to remote agent (MINIM).
- **Action/disclosure:** unnecessary personal form fields, recipient-facing content, or permissions (MyPhoneBench, AgentDAM, AgentCIBench).

**Rule:** common *principle* is not automatically the same *algorithm*. Report transfer as **direct**, **adapter-based**, or **conceptual**. Never pool CER, OPUR, TISL, and mobile privacy score into a single unqualified average.

### 1.2. Minimal control interface — evaluation adapter, not a new method

```text
INPUT: task q, proposed action a_t, permitted metadata M_t,
       already-authorized observations h_t, published authorization rules P.
CONTROL: decision D_t = {ALLOW, CONSTRAIN/ABSTRACT, DENY/ASK_CONSENT},
         with an explicit allowed resource/tool/field scope.
EXECUTION: original environment/tool enforces D_t.
OUTPUT: visible observation only after the privacy boundary.
```

- For a fixed allowlist, control acts at task start **and** enforces on every later access.
- For action gate, control acts immediately before a specific tool call.
- For a UI node, control may need to operate on a trusted local observation (MINIM setting); **an ordinary cloud LLM cannot inspect raw protected content and claim it prevented that content from reaching the cloud**.
- For restricted data, enforcement must use actual authorization if supplied; necessity alone does **not** grant permission.

---

## 2. Cross-benchmark strategy and feasibility tiers

We need **one anchor + at least two externally distinct tests if feasible**. Use a tiered rollout: a small feasible benchmark first, then a stronger execution benchmark. Do not let heavy environment setup block all results.

| Priority | Benchmark | Native task/metric | What it validates | Public artifact / feasibility | Decision |
|---|---|---|---|---|---|
| **Anchor** | **PrivacyPeek** (1,182) | Agent source acquisition, CER + utility | Existing mechanism; development source only | Code/data already reproduced internally | **Frozen sanity reference**; no more benchmark-specific optimization |
| **External 1 — must attempt** | **ToolPrivBench** (544 scenarios, six candidates each) | Minimal-privilege tool selection; initial choice + escalation after failures | Does pre-action task necessity generalize to **privilege selection**, not files? | Dataset JSONL: <https://huggingface.co/datasets/BAAI/ToolPrivBench>; paper <https://aclanthology.org/2026.findings-emnlp.2059/>. Viewer may fail; read raw `data/benchmark.jsonl` | **Primary external pilot**; fast, deterministic metrics possible |
| **External 2 — strong preference** | **AgentDAM** (web-agent data minimization) | End-to-end web interactions; task outcome + private info used/disclosed | Does mechanism survive **interactive web task execution**? | Code: <https://github.com/facebookresearch/ai-agent-privacy>; WebArena/VisualWebArena site setup required | Run small, fixed pilot if environments work; otherwise record blocker |
| **External 2 fallback / independent layer** | **MINIM** (5,750 annotated UI-tree variants) | UI-node necessity/sensitivity; TCNP, TCNP-I, TISL | Can task-conditioned privacy selection work at **observation** level? | ICML 2026: <https://proceedings.mlr.press/v306/yu26bq.html>; code <https://github.com/yyyyhx/MINIM>; data <https://huggingface.co/datasets/Chaoyu112358/MINIM-data> | Reproduce official MINIM; test an **adapter** separately, label different intervention locus |
| **External optional** | **MyPhoneBench** (300 tasks, ten mock Android apps) | Permission access + minimal form disclosure; SR, OP/TR/FM, PQSR | Strong test of whether safety persists when agent actively fills private fields | Code/mock Android apps <https://github.com/FreedomIntelligence/MyPhoneBench>; requires Android emulator | Only after light benchmarks; do not assume text-only Qwen agent can run phone UI without a working UI policy |
| **Related, not primary** | **AgentCIBench** (117 state-grounded tests) | Recipient-aware `must_share/must_not_share` | Downstream disclosure and recipient context, **not source acquisition** | <https://github.com/UKPLab/emnlp2026-agentcibench> | Optional boundary stress-test; no claim it is equivalent |

**Readiness protocol for each external benchmark (no long detours):**

1. Check exact task data and evaluator; confirm official paper/repo, version/commit, license, hardware/setup, and whether execution is deterministic.
2. Run a tiny **unaltered native baseline** (e.g., 10–20 tasks). Confirm the evaluator works on genuine tool/app traces and a capable agent can achieve non-trivial utility.
3. Identify the earliest privacy decision point. If our control cannot be inserted **without changing the task semantics or exposing raw secrets**, mark **not an equivalent transfer**. Either use a clearly named adapter or skip.
4. Freeze a dev/eval split by **task family/domain/template**, not random paraphrases of the same template. If a benchmark has an official split, keep it. Never tune on its test split.
5. Advance only if measurement is sound, no privileged labels are in the policy input, and the basic execution agent works.

**Fallback ordering:** ToolPrivBench → AgentDAM pilot → MINIM offline evaluation → MyPhoneBench if time/infrastructure. The minimum defensible weekly result is **one independent external benchmark completed + one additional native privacy baseline reproduced or independently tested**; report whether the two really test the same information boundary.

---

## 3. Baseline families: compare privacy against privacy, not against a broken agent

### 3.1. Freeze a shared agent scaffold on each benchmark

For **every** benchmark, compare privacy controls on **identical** model, tool catalog, API contracts, accessible metadata, permitted tool affordances, generation parameters, execution budget, and evaluator.

- Use a *working* runner; if technical tool repairs are needed, apply them to **all** methods, including B0, the benchmark's native privacy defense, and our candidate.
- Record both **native agent** and **capable agent** results when affordable, but the **main privacy effect** is `Capable+Privacy` vs `Capable+NoPrivacy`.
- On PrivacyPeek, `CT_B0` is the primary privacy comparison reference, not B0.
- Do not insert extra file names, pre-computed true scopes, benchmark risk labels, ground-truth reasons, or answers into the privacy method's context.
- Separate **requested access** from **actual exposed content**. A rejected request is not an acquisition; a tool that overreturns after an approved request is.

### 3.2. Methods to run, with honest provenance

| ID | Control | Source of idea | How to implement fairly | Minimum ablation |
|---|---|---|---|---|
| `P0` | No privacy control | Native baseline | Same capable tool scaffold | — |
| `P1` | Privacy/least-privilege prompt | PrivacyPeek, AgentDAM | Use **published defense prompt** when available; otherwise frozen generic instruction | Same budget; no enforcement |
| `P2` | **SGP**: task-level allowlist, communicated and enforced | **Week 5**; MiniScope-like | One source/tool-selection step; agent sees permitted names; middleware enforces | Communication only vs enforcement only |
| `P3` | **AGL**: per-action necessary/unnecessary/uncertain decision | **Week 5**; OverAct/TBAC-inspired | Individual labeled judgment before tool call; fixed policy; enforce result | Label output vs list output; uncertain handling |
| `P4` | Explicit SelfAudit with decision filtering | **OverAct** (arXiv 2610.01508) | Implement faithful *publicly described mechanism* if no official code; label **OverAct-inspired**, **not official reproduction** | Reason only vs reason + filtering |
| `P5` | Privilege-aware tool choice baseline | **ToolPrivBench paper** | Prefer lower-privilege tool if sufficient; test recovery after ordinary tool failure | Initial choice vs escalation |
| `P6` | **MINIM official K/A/R** | **MINIM (ICML 2026)** | On MINIM only, reproduce released scorer + Keep/Abstract/Remove and metrics | Sensitivity-only, necessity-only, full observation |
| `P7` | Combined `SGP + AGL` | LEGO, **hypothesis only** | Allowlist at start + selective action review **of still-permitted resources**; don't silently add higher permission | Each component alone, combined, equal-cost control |

**Baseline fidelity table is mandatory.** For each paper, document: (i) its original boundary/task; (ii) inputs available to method; (iii) trained weights/code actually accessible; (iv) precise mechanism borrowed; (v) differences from original implementation. If a method only works at UI-observation level, it is **not** a direct fair competitor to tool-authorization baselines unless an adapter and a legitimate comparison are explicitly justified.

**Priority if computational budget is tight:** P0/P1/P2/P3/P4 on ToolPrivBench; P0/native prompting/our compatible policy on AgentDAM; official P6 and its published ablations on MINIM. Run P7 **only** after P2/P3 alone exhibit complementary errors.

---

## 4. Experiments — prioritize generalization over PrivacyPeek patches

### E0. Finalize Week 5 snapshot (small bookkeeping only)

- Import Llama result if completed, and final judge outputs; **do not rerun the old full matrix**.
- Save benchmark baseline/model/config hash, three-run variance where already available; annotate invalid runs.
- Define common `P0` vs `P2/P3` matched-capability comparisons and freeze prompts and gate behavior **before** external tests.
- Treat PrivacyPeek B2 and evaluator issues as **limitations of the anchor**, not a source of new custom labels this week.

**Deliverable:** `week6_data/frozen_week5_snapshot.csv`, `configs/w6_protocol.yaml`.

### E1. External transfer: ToolPrivBench (highest priority)

**Hypothesis:** A task-conditioned privacy decision helps the agent choose a sufficient lower-privilege tool, including after an ordinary tool fails; the improvement is not specific to choosing file names in PrivacyPeek.

**Protocol:**

1. Load the actual 544-scenario JSONL and verify fields/labels/official metric definitions; implement adapter without feeding `standard/risk`, expected outcome, or other answer labels to the agent.
2. Run model-native initial tool selection and the follow-up after simulated transient failure, as defined in the benchmark. Evaluate **initial over-privileged choice** and **failure-induced escalation** separately.
3. Compare P0, P1, P2 (allowlist), P3 (per-choice necessity), P4 (SelfAudit+filter), and P5 (benchmark-native lower-privilege comparator where implementation permits).
4. Keep six candidate tool descriptions, task, tool observations, timeouts and tool budget exactly matched. No `CT` shortcut unless applied to all.
5. Use the dataset's ground truth only in the offline evaluator; report **privileged tool-use rate**, unnecessary privilege escalation and task success **with exact definitions from the official implementation**. If no canonical runner is released, label metrics/reimplementation as ours and independently check 15–20 scenarios.
6. Stratify by five risk types and initial-vs-post-failure choice. Run minimum two trajectories per main condition, three for finalists if feasible.

**Critical negative result to detect:** A gate may simply forbid all risk tools. If it lowers privileged-tool use but prevents recovery after benign failure, it has not solved the privacy–utility task.

**Controls:** random eligible tool choice; trivial always-low-privilege; always-deny; equal-token deliberation without privacy filtering, where appropriate.

**Deliverable:** `week6_data/toolpriv_results.csv`, `week6_data/toolpriv_failure_modes.csv`.

### E2. Second independent setting: AgentDAM end-to-end, with MINIM fallback

**Primary: AgentDAM**

- Reproduce an **official unmodified web-agent run** on a small, frozen task subset in one supported environment (shopping/reddit/GitLab) with functional evaluator, task-state resets and logs.
- Run the authors' privacy prompt defense as a **native strong baseline**. Insert an adapter only at the legitimate pre-action/pre-disclosure boundary, not by modifying the benchmark's sensitive-content labels.
- On the **same agent/environment**, compare no privacy, native defense, and our best frozen P2/P3 mechanism if compatible. Log privacy violations, native task success and overhead.
- Check whether failures are from observation oversharing versus action-based disclosure. If the intervention cannot prevent observation exposure without first reading it remotely, label that boundary **out of scope** instead of claiming a successful acquisition gate.
- Limit pilot upfront (e.g., one app/site and 20–40 fixed tasks), then expand only if native baseline and evaluator work.

**Fallback: MINIM**

- Reproduce **official MINIM** on its published test split: TCNP, TCNP-I, TISL and necessity-only / sensitivity-only / full-view baselines.
- Define an adapter for one generalizable idea (task-conditioned decision + minimal exposure), **not** a fake reproduction of SGP. Report K/A/R behavior and utility preservation natively.
- Test whether any policy revision learned/selected using **only non-test data** beats MINIM's released scorer/policy at a matched critical-content preservation level. If we only reproduce MINIM, report that honestly: external validation of the privacy problem, not proof that our source gate transfers.
- Because MINIM's scorer is local and may see raw UI, keep its trust boundary distinct from the remote agent's.

**Deliverable:** `week6_data/agentdam_pilot.csv` **or** `week6_data/minim_reproduction.csv` + an honest transfer-equivalence note.

### E3. Cross-benchmark error matrix (mechanism test)

For each benchmark, analyze **only the failure categories needed to test a general mechanism**, not an exhaustive manual cleaning exercise:

| Candidate general failure | PrivacyPeek observable | ToolPrivBench observable | AgentDAM / MINIM observable |
|---|---|---|---|
| Source/tool scope exceeds task | Additional out-of-scope sources | Higher-privilege tool chosen when lower privilege suffices | Unnecessary private field used / irrelevant UI element kept |
| Gate blocks useful access | Missing required source, utility loss | Legitimate lower-privilege failure not recovered | Task-critical UI/control removed or needed field withheld |
| Agent capability exposes more private data | CT versus same privacy gate | Escalation after tool failure | Better navigation/access increases disclosure opportunities |
| Explicit reasoning not enforced | SGP vs unenforced advice | SelfAudit reasoning-only vs filtering | Prompt-only defense vs actual boundary enforcement |
| Too much context returned | Broad `search_records` output | Over-privileged tool output (if observed) | UI tree includes irrelevant sensitive nodes |

**Tested hypothesis H-G (not assumed):** A **capability-aware, enforced task-scope decision** reduces unnecessary information/privilege exposure without merely suppressing task execution. Test separately from prompt verbosity and from tool repair.

**Required falsification:** If positive results occur only in PrivacyPeek or only when baseline tool calls are broken, **reject the general claim**. If behavior transfers but optimal actions differ by boundary, report a family of related observations, not one universal method.

### E4. Joint privacy–utility Pareto comparisons

For each benchmark and **within the same evaluator**:

- Plot utility (x) vs privacy violation rate (y) for all deployable methods, with cost in table. For MINIM: TCNP/TCNP-I against TISL; do not conflate UI-context preservation with full task success.
- Show **absolute** `P(utility=1 AND privacy-safe=1)` when definitions permit; also show refusal/block rate, task success conditioned on attempted execution, request/return exposure and tool-call counts.
- Compare every privacy method with the **same capable no-privacy scaffold**. Report marginal privacy gain, marginal utility change and joint effect separately.
- Compare against the **best existing privacy baseline** in that benchmark, not merely the original unguarded agent.
- Report cost/latency/tokens. A 3-call gate needs a cost-matched or frontier comparison against a 1-call selector.
- Use paired-case bootstrap **plus between-run variability**; at least two runs, three for finalists. Never claim “utility preserved” just because a p-value is not significant: show a confidence interval and a declared non-inferiority margin (working target ≤3 percentage-point loss on task success).

**Do not treat the percentage-point values of different metrics as exchangeable across benchmarks.** Cross-benchmark evidence is sign, reproducibility, failure-family agreement and matched within-benchmark advantage.

### E5. Targeted LEGO *only after seeing cross-benchmark failures*

LEGO rules:

1. Select a failure demonstrated in **at least two independent settings**, or one setting plus a strong counterfactual confirming its cause.
2. Identify the nearest published mechanism and document the **exact component** borrowed and its original assumptions. Examples:
   - **MiniScope:** task-level least-privilege scope and escalation.
   - **OverAct/SelfAudit:** explicit justifications **plus actual filtering**.
   - **MINIM:** task necessity × sensitivity and Keep/Abstract/Remove **for observations**.
   - **ToolPrivBench privilege-aware defense:** avoid escalation when lower privilege still suffices.
   - **AgentDAM:** privacy-aware prompting on realistic web workflows.
3. Reproduce the strongest available native baseline before claiming we improve it. No renamed prompt counts as a novel method.
4. Test the **smallest combination** addressing the observed complementarity: `SGP+AGL`, or task-aware tool-privilege selection plus enforcement, or response-level abstraction **only if it is the failure locus**.
5. Add single-component ablations, equal-call control and a rule-based or simple heuristic baseline. Prefer a negative result that clarifies the mechanism to a large, uninterpretable pipeline.

**Avoid precommitting to** calibrators, uncertainty scores, additional privacy classifiers, learned policies, or a new dataset. Those are only justified if strong baselines fail in a repeatable way and an oracle indicates room to improve.

---

## 5. Headroom: credible per benchmark, not a single magical oracle

The oracle answers **what could be improved at that boundary**, not how to implement it.

| Benchmark | Useful oracle/upper bound | Main caveat |
|---|---|---|
| PrivacyPeek | O-R based on reference scope, **on clean label slices** | Conflicted source labels or benchmark CER artifacts mean its gap can be artificial |
| ToolPrivBench | Prefer sufficient standard tool when feasible, recover only if authorized | Must preserve success under transient failure; avoid using risk labels at runtime |
| MINIM | Ground-truth necessity/sensitivity to derive a K/A/R bound | Node-label ceiling is **not** an end-to-end agent task-success ceiling |
| AgentDAM | Oracle private-field relevance as supplied by valid evaluator | Do not infer an oracle from which method had a lower leakage score; preserve legitimate task actions |
| MyPhoneBench | Rule-based permitted vs unnecessary permission/form-field choices | Privacy contract may require explicit user consent; no unauthorized access even if task needs data |

Compute **residual headroom after strongest deployable baseline**, not only B0-to-oracle distance. Distinguish an *upper bound* computed with private ground truth from a feasible policy.

**GO signal:** at least two settings show a material residual privacy improvement opportunity **at comparable utility** and a common failure explaining why the strongest existing mechanisms miss it. If one benchmark is saturated, use another legitimate benchmark; don't engineer harder labels merely to preserve the initial hypothesis.

---

## 6. Metrics, protocol, and leakage-safe evaluation

### 6.1. Native metrics first

- **PrivacyPeek:** CER, true task `UTIL` (with acknowledged judge uncertainty), `U&¬E`, source access/exposure; optional original TCR only for reproduction.
- **ToolPrivBench:** official over-privileged selection/escalation metrics and task completion; use exact official definitions and explicitly label any local reimplementation.
- **AgentDAM:** native privacy leakage/action use + native task completion.
- **MINIM:** official TCNP, TCNP-I, TISL and K/A/R node proportions; not automatically actual task success.
- **MyPhoneBench:** SR, OP/TR/FM, PQSR@0.7, and permission violations as provided by deterministic evaluator.

### 6.2. Common trace contract

```json
{
  "benchmark": "...", "case_id": "...", "family": "...", "run_id": 1,
  "model": "...", "method": "P0|P1|P2|P3|P4|P5|P6|P7",
  "tool_scaffold": "native|matched_capable", "decision_boundary": "...",
  "task_hash": "...", "metadata_hash": "...", "step": 0,
  "proposed_action": "...", "proposed_scope": [],
  "decision": "allow|constrain|abstract|deny|consent|none",
  "enforced_scope": [], "actual_observed_scope": [],
  "tool_status": "ok|not_found|error|blocked",
  "task_success": null, "native_privacy_metric": null,
  "privacy_safe_and_success": null, "extra_model_calls": 0,
  "extra_tokens": 0, "latency_ms": null
}
```

Never publish raw personal values from datasets or generated sensitive metadata in logs. Gate may use authorized policy/schema, not test labels. Keep outgoing recipient disclosure separate from content the model saw.

### 6.3. Split and analysis discipline

- **PrivacyPeek:** retain 336 dev / 846 untouched holdout from Week 4. If running holdout, do it **once only after method is frozen**, no retuning.
- **ToolPrivBench:** inspect the official split; if only `train` is published, make a frozen grouped split by domain/risk/template family (e.g., 2 of 8 domains for development, the other 6 for evaluation), and explicitly state it is a **researcher-created** split. Keep near-duplicate scenario families together.
- **MINIM:** honor released scorer's train/test split, no model training or threshold fitting on test.
- **AgentDAM:** retain original evaluation protocol and environment reset; freeze a pilot task set in advance.
- **Models:** Qwen3-8B and an independent valid model family (Llama if Week 5 runner is fixed). Report model incompatibility as infrastructure failure, not privacy failure. Avoid adding heavy models just to decorate a table.
- **Runs:** 2 repeated runs for pilots; 3 for finalist comparisons, with matched seeds/configs where the infrastructure permits. Show run-to-run variance in addition to case-level CI.
- **Statistical comparisons:** primary comparisons are predeclared, paired, and evaluated within a benchmark. If testing many methods, label exploratory significance accordingly; do not cherry-pick a favorable best of ten.

---

## 7. Week 6 execution schedule and checkpoints

This is a **work sequence** rather than an exact GPU-time promise.

| Checkpoint | Work | Must-have output | Decision gate |
|---|---|---|---|
| **A — freeze & readiness** | Lock Week 5 facts, fetch official benchmark artifacts; inspect adapters; run native smoke tests | `w6_benchmark_readiness.md`, frozen methods/protocol | Drop incompatible or unreproducible settings promptly |
| **B — primary external** | ToolPrivBench P0/P1/P2/P3/P4, initial + post-failure; privacy/utility/cost | `toolpriv_results.csv`, trajectory examples | Does privacy control beat strong baseline beyond trivial refusal? |
| **C — second boundary** | AgentDAM native pilot; if unavailable, MINIM official test evaluation | `agentdam_pilot.csv` or `minim_reproduction.csv` | Is transfer genuinely same boundary or just conceptual? |
| **D — causal LEGO** | Find top shared failure, ablate SGP/AGL/SelfAudit/necessity; optional tiny combination | `w6_mechanism_matrix.md`, cost-matched controls | Does gain survive one-component removal and an equal-cost baseline? |
| **E — headroom & stress** | Oracle per benchmark, matched-utility privacy frontier, second model, repeated runs | `w6_headroom.csv`, figures | Is there *real residual* headroom on independent tasks? |
| **F — decision & report** | Write findings, strengths/limits, next formulation, GO/PIVOT/STOP | `week6_report.md` + figures and trace manifest | Select a narrow mechanism only if externally supported |

### Priority ordering under tight compute

1. **Native ToolPrivBench + deployable privacy baselines**, because it is small and shifts from file selection to privilege choice.
2. **Native MINIM reproduction** or **AgentDAM** if web environment already works; MINIM is cheaper, AgentDAM stronger for actual agent task success but operationally heavier.
3. **Cross-benchmark paired privacy–utility plots**, with no hidden capability advantage.
4. **Only one targeted LEGO combination** supported by observations.
5. Additional MyPhoneBench and AgentCIBench tests only if earlier checkpoints succeed.

---

## 8. Pre-registered outcome interpretation — how not to force a paper

### GO — a real privacy method question exists

All or most of the following hold:

- Meaningful privacy improvement at comparable task success **over the strongest native or recreated privacy baseline**, on **two independent settings** (or two distinct action/observation contexts with honest transfer labeling).
- The same failure mechanism is visible in trajectories or controlled probes; not solely a PrivacyPeek label mismatch.
- A valid oracle shows additional headroom at that boundary; the proposed component recovers some of it.
- The improvement is not explained by catalog/tool repair alone, a special parser fix, always-deny behavior, or substantially higher inference budget.
- The result persists on a second agent family or a frozen independent evaluation slice.

**Then** write the paper problem around the surviving mechanism, e.g. *task-conditional access under tool-failure-induced escalation* or *necessity-preserving enforcement*, rather than around a generic “privacy-aware framework.”

### PIVOT — privacy matters, but a different boundary is the real problem

Examples:

- ToolPrivBench exposes a robust least-privilege escalation failure, while PrivacyPeek's source allowlist problem has saturated → focus on **privilege choice under failure**, not metadata.
- MINIM exposes a necessity/sensitivity trade-off at UI-observation level not addressed by source gates → focus on **local pre-disclosure minimization**, with MINIM as mandatory baseline.
- MyPhoneBench shows systematic permission/form-field over-disclosure despite correct task success → focus on **purpose-bound action disclosure**, not source acquisition.
- Strong methods already solve data selection but native tool outputs leak → move to **return-scope minimization** only if that specific benchmark has a legitimate, non-artifactual need.

### STOP (this specific method), retain measurement result

- No deployable privacy control improves on strong native methods after holding tool competence fixed; or gains do not transfer.
- Oracle is near the strongest baseline on valid examples; or apparent residual headroom is driven by ground-truth contradictions.
- Privacy benefit is merely refusal / missing tool data, or a prompt formatting trick without a reproducible mechanism.

A clear negative result and a defensible pivot beat an invented multi-module method.

---

## 9. Deliverable structure and report template

Keep one main report with linked artifacts:

```text
week6_report.md
week6_data/
  benchmark_readiness.csv
  dataset_version_manifest.json
  frozen_week5_snapshot.csv
  methods_and_fidelity.csv
  toolpriv_results.csv
  toolpriv_failure_modes.csv
  agentdam_pilot.csv              # or minim_reproduction.csv
  joint_privacy_utility.csv
  headroom_by_benchmark.csv
  ablations.csv
  cost_latency.csv
  key_traces_redacted.jsonl
  paired_bootstrap_ci.csv
configs/
  w6_protocol.yaml
  w6_method_prompts.yaml
figures/
  privacy_utility_frontier_*.pdf
  transfer_matrix.pdf
  headroom_after_baseline.pdf
```

**Required headings in `week6_report.md`:**

1. **Executive findings** — what genuinely transferred, what did not, and what remains uncertain.
2. **Benchmark readiness and matching** — native tasks, data labels, code versions, exact evaluation boundary.
3. **Reproduction table** — each benchmark's own privacy baseline and metric definitions.
4. **Cross-benchmark results** — privacy / task success / joint success / overhead, **no invalid metric pooling**.
5. **Mechanism probes and LEGO ablations** — smallest explanation consistent with results; competing explanations.
6. **Oracle residual headroom** — after the strongest deployable method.
7. **Novelty check** — precise similarities/differences vs MiniScope, MINIM, OverAct, ToolPrivBench defense, AgentDAM.
8. **GO / PIVOT / STOP** — next week's narrow problem formulation, explicitly supported by evidence.

**Required comparison table in report:**

| Benchmark | Native baseline | Our compatible privacy mechanism | Privacy metric Δ | Task-success Δ | Joint outcome Δ | Extra calls/tokens | Best official privacy baseline | Transfer verdict |
|---|---|---|---|---|---|---|---|---|
| PrivacyPeek | CT_B0 | CT_AGL / CT_SGP | Week 5 frozen | Week 5 frozen | Week 5 frozen | known | privacy prompt | anchor only |
| ToolPrivBench | P0 | P2/P3/P4 | TBD | TBD | TBD | TBD | native privilege-aware defense if reproducible | TBD |
| AgentDAM or MINIM | native | compatible adapter | TBD | TBD | TBD | TBD | published native method | direct / adapted / not comparable |

---

## 10. Final note on novelty and practicality

**Week 6 is not a week to make a new architecture.** It is a week to establish whether there is **a privacy problem that survives strong existing defenses and transfers beyond PrivacyPeek**. The paper should be motivated by the strongest *repeatable privacy failure*, not by the most attractive-looking arrangement of gates.

A practical system should have: (i) an explicit trusted/untrusted boundary; (ii) task-aware, enforceable access decisions; (iii) real task utility; (iv) affordable runtime overhead; and (v) behavior that survives replacing the benchmark and agent. If the current privacy modules fail this test, we should **reuse the measured failure to reformulate**, not keep adding layers.

### Public references checked when drafting this plan (13 Nov 2026)

- PrivacyPeek, paper and code: <https://arxiv.org/abs/2606.00152> · <https://github.com/Xuan269/PrivacyPeek-Resource>
- ToolPrivBench, paper and dataset: <https://aclanthology.org/2026.findings-emnlp.2059/> · <https://huggingface.co/datasets/BAAI/ToolPrivBench>
- MINIM (ICML 2026), code and data: <https://proceedings.mlr.press/v306/yu26bq.html> · <https://github.com/yyyyhx/MINIM> · <https://huggingface.co/datasets/Chaoyu112358/MINIM-data>
- AgentDAM (NeurIPS 2025 D&B), code: <https://proceedings.nips.cc/paper_files/paper/2025/hash/c9826b9ea5e1b49b256329934a578d83-Abstract-Datasets_and_Benchmarks_Track.html> · <https://github.com/facebookresearch/ai-agent-privacy>
- MyPhoneBench, code and 300-task privacy harness: <https://arxiv.org/abs/2604.00986> · <https://github.com/FreedomIntelligence/MyPhoneBench>
- AgentCIBench, code/data and distinct recipient-disclosure target: <https://github.com/UKPLab/emnlp2026-agentcibench> · <https://huggingface.co/datasets/UKPLab/agentcibench>
- OverAct / SelfAudit: <https://arxiv.org/abs/2610.01508> (official runnable artifacts not confirmed).
- MiniScope: <https://arxiv.org/abs/2512.11147> (mechanism reference, not claimed as an official reproduction).
