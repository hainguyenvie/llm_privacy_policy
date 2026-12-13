# WEEK 9 RESEARCH PLAN — Diagnose What Is Actually Missing: Task-Sufficient Evidence, Privacy Budgets, and Framing Validity

> **Thời gian:** 16–22/11/2026  
> **Điểm xuất phát:** `week8_report(3).md` (snapshot 15/11/2026, 20:30), `week8_plan_revised.md`.  
> **Research mode:** **DIAGNOSE → COUNTERFACTUAL → HEADROOM → LEGO → EXTERNAL VALIDATION → FRAMING DECISION**.  
> **Quyết định:** **MODIFY / chưa chốt method**. Giữ bài toán privacy-preserving prompting của Zhou et al. (ICLR 2026) làm anchor; H12 chỉ là một **baseline ứng viên**, không mặc định là contribution hoặc framework cuối.  
> **Nguyên tắc:** Không viết paper story trước khi có failure, root cause, headroom và bằng chứng độc lập; một kết quả xấu hoặc NO-GO cũng là kết quả hợp lệ.

---

## 0. Tóm tắt điều phải làm trong Week 9 (đọc đầu tiên)

### Research question trung tâm

> **Khi prompt đã REDACT làm LLM không hoàn thành task, nguyên nhân chính xác là gì? Liệu có thể khôi phục utility mà không tiết lộ thêm dữ liệu nhạy cảm thô, bằng cách cung cấp một dạng *task-sufficient evidence* hoặc thay đổi cách tổ chức suy luận? Và nếu thật sự phải tiết lộ thêm, khi nào nên dừng, xin phép, hay chọn thông tin ít rủi ro nhất?**

Đây là **câu hỏi khám phá**, không phải tuyên bố novelty. Ba framing cần cạnh tranh công bằng:

| Candidate framing | Intuition của con người | Failure/constraint cần có | Điều bác bỏ framing |
|---|---|---|---|
| **F-A: Task-sufficient evidence** | Đừng đưa toàn bộ hồ sơ; chỉ đưa dữ kiện/đại lượng/suy luận đủ để chuyên gia làm việc | REDACT/ABSTRACT fail nhưng *derived evidence* an toàn giúp PASS | Evidence không tốt hơn strong rewriting baselines hoặc vẫn suy ra được bí mật |
| **F-B: Privacy-budgeted information acquisition** | Chuyên gia hỏi thêm gì thì chủ hồ sơ cân nhắc trả lời, không tự động mở cả hồ sơ | Multi-turn, privacy tích lũy, item yêu cầu dữ kiện nhưng cho phép một phần | Baselines policy/cascade/Privacy-R1/PrivacyFlow đã đạt tương đương; loop không tạo lợi ích |
| **F-C: Privacy-aware abstention / uncertainty** | Nếu chỉ có thể giải bài bằng cách tiết lộ bí mật bị cấm, phải biết dừng hoặc xin phép | Hard disclosure policy, verifier thiếu tự tin, utility không luôn khả thi | Chỉ là đổi threshold không cải thiện utility-coverage-risk frontier |

**Không** chọn một trong ba chỉ vì nghe hấp dẫn. Week 9 phải trả lời: (i) failure có thật? (ii) vì sao? (iii) có headroom vượt **strong fair baseline**? (iv) liệu framing có ý nghĩa triển khai/được literature phân biệt rõ?

### Priority order

1. **P0 — Ground-truth failure taxonomy + evaluator repair.** Phân biệt *missing information* vs *reasoning failure* vs *communication/restore artifact* vs *judge artifact*; không kết luận từ chuỗi lời giải thích của một judge duy nhất.
2. **P1 — Counterfactual evidence ladder.** Cùng một item, thử REDACT/ABSTRACT/derived evidence/selected disclosure/full prompt, đo privacy–utility. Tìm headroom **thực sự** của thông tin thay thế.
3. **P2 — Strong baselines + local-only/cloud-help controls.** Reproduce hoặc adapter PAPILLON, GIST (nếu triển khai được), Need to Know và Privacy-R1 (nếu weights/code đủ). So với H12 và policy đơn giản, không dùng B4 zero-shot yếu làm mốc duy nhất.
4. **P3 — External dataset/stress tests.** PUPA trước; Med-PCD dùng như domain shift kiểm thử đã khoá, không tái tạo một bài toán y tế mới. Phân biệt dữ liệu ngoài nhưng cùng nguồn WildChat và dữ liệu độc lập thực chất.
5. **P4 — Agentic bounded disclosure chỉ sau khi P0–P3 chứng minh cần.** Không dựng cả hệ thống agent chỉ để hợp với narrative.

### Success criteria phải đáp ứng đồng thời

- **Utility**: có cải thiện đáng kể trên held-out / external tại **matched disclosure budget**, robust qua ít nhất hai cách chấm hoặc adjudication; không chỉ score được chọn trong search.
- **Privacy**: đo **mọi thông tin thực sự rời khỏi trusted boundary** trên **toàn bộ transcript**, thêm semantic/inferential leakage; không đánh đồng REDACT% với privacy.
- **Causal mechanism**: có counterfactual sửa đúng root cause. Nếu chỉ dặn model đổi placeholder mà score tăng, đó là interface fix, không phải necessity method.
- **Novelty/strong baseline**: tìm ra condition mà PAPILLON/GIST/Need to Know/Privacy-R1/PrivMeSA/PrivacyFlow chưa xử lý tốt, hoặc đánh giá/chứng minh một giới hạn mới có ý nghĩa; nếu không, **NO-GO cho method**, không cố ghép LEGO thành contribution.
- **Framing**: local–cloud phải đem lại giá trị so với **local-only**, và mọi mức tài nguyên đều báo rõ; có thể tạm không giới hạn tài nguyên trong oracle diagnosis, nhưng không dùng setting đó để khẳng định hệ thống khả thi.

---

## 1. Bằng chứng chuyển giao từ Week 8 (FACTS — không đổi hoặc tô đẹp)

Nguồn: `week8_report(3).md`. Các con số sau thuộc **một target Qwen2.5-7B-Instruct** và chủ yếu **một judge gpt-oss-120b**, **khác GPT-4o của paper ICLR**.

| Điểm đã biết | Kết quả | Ý nghĩa cho Week 9 |
|---|---|---|
| E1 | 533 prompt, 4 datasets; closed-ended gần reproduction, open-ended lệch do judge/Stage 1 | Chỉ gọi partial reproduction khi protocol/model khác |
| H7 | Không replace-back thì ABSTRACT giữ utility tốt hơn REDACT 11–15 điểm trên confirm | Restore design có thể tạo utility artifact; hai protocol phải báo riêng |
| Search + judge | B5 robust UPR độc lập: ShareGPT **70,6%**, WildChat **78,7%** (thấp hơn UPR đã được search chọn) | B5 là **offline reference có selection bias**, không là deployment baseline trực tiếp |
| B1 — redact-all | Robust UPR **37,3% / 44,9%** trên confirm | Có failure để chẩn đoán; phải phân nhóm gốc lỗi |
| Predictor L0/L1/L2 | L0 robust **42,1% / 51,7%**; L1 **50,8% / 58,4%** nhưng disclosure cao; L2 không tiến bộ | Không xây method mới dựa vào necessity self-score vô kiểm chứng |
| Necessity self-score | AUC **0,555** trên nhãn *single-span probe FAIL* (train) | Tín hiệu hiện yếu, nhưng không được so trực tiếp AUC này với verifier cho nhãn khác như bằng chứng hơn-kém tuyệt đối |
| H12 — local verify, full fallback | Robust **58,7% / 79,8%**; +6,6/+14,2 điểm so với random gate cùng tỷ lệ full fallback | Có tín hiệu *post-response verification*; **chưa có novelty**, vẫn full disclosure khi fallback |
| H12 verifier | AUC **0,713 / 0,752** cho nhãn *B1 robust PASS* trên confirm; PASS precision 51,2% / 66,0% | Cần reliability audit; label khác self-score necessity, so sánh AUC thận trọng |
| H13 | Thêm bậc L1/HY trước raw giúp giảm raw exposure nhưng mất 4–8 điểm UPR | Intermediate step không tự động tốt; cần better evidence và verifier |
| H14 | Verifier confidence tự báo ≥0,95 nên ngưỡng thường vô dụng | Thử calibration/logprobs/committee, không tin self-reported confidence |
| H12 runtime | Local verifier cùng họ/model size 7B với target 7B | **Local-only baseline là bắt buộc** để biện minh cloud |

**Các hạn chế chưa được giải quyết:** chưa có judge khác *model family*, semantic attacker, policy labels, external benchmark thực chạy; Week 8 confirm đã được xem trong nhiều vòng và một hypothesis đăng ký sau khi xem số tổng ⇒ **Week 9 external/locked evaluation không được gọi là pristine nếu dùng lại confirm cũ để tune**.

**Một lưu ý logic:** H12 không phải cloud báo thiếu thông tin. Local verifier đọc prompt gốc + câu trả lời; nếu FAIL thì gửi nguyên văn. Trong Week 9 phải tách **prediction**, **local verification**, **remote requests**, **privacy authorization**, **escalation decision** thành các module riêng, không nhập nhằng.

---

## 2. Threat model, scope và những constraint phải xác định TRƯỚC khi chạy

### 2.1. Trust boundary

- **Trusted local vault (T):** giữ raw prompt, PII values, user policy, original mapping, locally computed features và privacy ledger. Đây là giả định nghiên cứu cần công khai, không tự tuyên bố thiết bị local tuyệt đối an toàn.
- **Untrusted remote model (R):** quan sát mọi request, nội dung paraphrase/evidence, thứ tự các request, và có thể kết hợp transcript với background knowledge. Không giả định R tuân thủ 'đừng lưu' chỉ vì được prompt dặn.
- **User:** đặt policy; với hard-deny, hệ thống không được tự động gửi entity bị cấm kể cả utility fail. Có thể xin đồng ý, nhưng **opt-in mới** phải mô phỏng và đếm vào autonomy burden; không coi sự đồng ý là sẵn có.
- **Training/evaluation:** offline oracle có thể dùng raw prompts **chỉ ở môi trường kiểm soát/synthetic/public data** để đặt upper bound, không biến oracle probing thành production policy.

### 2.2. Ba setting tách biệt, không so chéo vô tội vạ

| Setting | Remote có thể nhận gì? | Loop? | Policy khi thiếu thông tin |
|---|---|---|---|
| **S0 — Offline diagnostic oracle** | Trong test sandbox có thể thử mọi variant | Tùy budget | Dùng đánh giá headroom, KHÔNG claim privacy-preserving deployment |
| **S1 — Single-shot strict** | Đúng 1 minimized request, không raw PII bị cấm | Không | Local finalize / abstain / request user approval; không auto-leak |
| **S2 — Bounded multi-turn** | ≤ K outbound messages, mỗi bước theo policy và ledger; **hard-deny không bao giờ lộ** | Có, K=2–3 ban đầu | Local xét từng yêu cầu; tối đa privacy budget; nếu không đủ, abstain hoặc xin phép |

S1 và S2 là **hai bài toán khác nhau**; việc S2 hơn S1 utility không phải contribution nếu chỉ vì nó lộ nhiều hơn/có nhiều calls.

### 2.3. Tài nguyên local: hai tầng

- **Research/upper-bound phase:** dùng local model mạnh (có thể 7B) để đo *information sufficiency vs ability*. Mục tiêu là chứng minh/ bác bỏ framing, **chưa claim deployable trên máy cá nhân**.
- **System-realistic phase:** cùng output, đổi local size (ví dụ 1B/3B/7B nếu weights và GPU có); đo RAM/VRAM/latency, tokens, remote calls. **Cloud phải mạnh hơn hoặc làm được việc local-only không làm được**; nếu 7B local giải như 7B cloud, cloud need chưa được biện minh.
- Không tự đặt GPU budget bất hợp lý hoặc thêm constraint hardware để làm bài toán có vẻ mới. Giới hạn hardware là secondary, nhưng **local-only quality/cost comparison không được bỏ**.

### 2.4. Objective và transcript exposure

Gọi `x` là private query, `T = (m_1, ..., m_K)` toàn bộ outbound messages, `π` policy và `u(·)` final task utility. Các lựa chọn ở local `a_t` bao gồm `REDACT`, `ABSTRACT`, `DERIVE`, `RETAIN` và `STOP/ASK_USER`.

```
Primary problem:
  minimize Exposure(T | π, attacker_background)
  subject to Utility(final_answer) >= target_U
             all_disclosures_authorized_by(π)
             #remote_calls <= K

Alternative evaluation (coverage-aware):
  maximize completed-and-authorized tasks
  subject to Exposure(T) <= privacy_budget
             explicit denied fields NEVER sent
```

- `Exposure(T)` **không cộng % PII của từng request một cách ngây thơ**: đo *union* các span lộ (direct exposure), thêm `inference leakage` và *incremental disclosure* với background knowledge. Một span gửi lần đầu bị lộ dù về sau đã xóa.
- Metric hard policy violation luôn ưu tiên và không được trade với utility.
- DERIVE có thể tự tiết lộ thuộc tính (ví dụ khoảng tuổi + thành phố + lịch) → không coi derived evidence tự động an toàn.

---

## 3. Literature positioning + baseline readiness (không nhầm related work với novelty)

| Work | Họ giải gì / module có thể LEGO | Phải kiểm tra lại | Vai trò trong Week 9 |
|---|---|---|---|
| **Zhou et al. — ICLR 2026** | Freeze-Then-Search; oracle theo target; RETAIN/ABSTRACT/REDACT | Online multi-probe lộ raw; judge/restore artifact, budget | Anchor offline B5c/B5R và B0/B1/B4 |
| **PAPILLON — NAACL 2025** | Local Prompt Creator → remote API → local Information Aggregator; PUPA | Quality judge, dataset overlap với WildChat, model cost | **Priority 1** local–remote + source of PUPA |
| **GIST — EMNLP Findings 2026** | Generalization chống implicit attribute leakage, AIL metric | Code/data availability và evaluator stability | Strong privacy baseline/attacker benchmark nếu reproduce được |
| **MINIM — ICML 2026** | Local broker với sensitivity/necessity trên UI state | Modality UI ≠ raw chat PII; không port số score trực tiếp | Concept baseline L1, positive design reference, **không** copy SOTA claims |
| **Need to Know — EMNLP 2026** | CI-grounded rewriting và RL supervision; task-aware necessity | Code/weights/dataset thực tế có public không | Direct novelty competitor F-A; fair adapter khi khả thi |
| **Privacy-R1 — ACL 2026** | Sequential local/remote chunk routing; Med-PCD | Repo hiện công khai **dataset**, chưa mặc định có training/inference code | Direct novelty competitor F-B; Med-PCD test |
| **PrivMeSA — 2026 preprint** | Local–remote medical consultation; cumulative transcript disclosure, remote info requests, local lesson memory | Domain medical, learning/memory confounds | Novelty red line cho agentic acquisition + privacy accumulation |
| **PrivacyFlow — 2026 preprint** | Information-flow reasoning, contextual integrity, allow/block/consult user | Benchmark agent task khác prompt QA; code availability | Novelty red line cho policy/consent F-C |
| **IR-AIA — ACL Findings 2026** | Attribute leakage từ intermediate representations trong distributed LLM | Split inference không tự bảo mật | Không chọn encoder→cloud như mặc định; muốn chọn phải có threat evaluation |

**Link xác minh:**
- ICLR: https://openreview.net/forum?id=rpcnvW33EG ; https://github.com/PEACH-Research-Lab/Operationalize-Data-Minimization
- PAPILLON/PUPA: https://aclanthology.org/2025.naacl-long.173/ ; https://github.com/Columbia-NLP-Lab/PAPILLON
- GIST: https://aclanthology.org/2026.findings-emnlp.998/
- MINIM: https://proceedings.mlr.press/v306/yu26bq.html
- Need to Know: https://aclanthology.org/2026.emnlp-main.300/
- Privacy-R1 / Med-PCD: https://aclanthology.org/2026.acl-long.2130/ ; https://github.com/zackhuiiiii/Privacy-R1 ; https://huggingface.co/datasets/zackhatecoding/Med-PCD
- PrivMeSA: https://arxiv.org/abs/2609.38458
- PrivacyFlow: https://arxiv.org/abs/2610.40714
- Intermediate representation attack: https://aclanthology.org/2026.findings-acl.1172/

**Không tự nhận:** H12 (local verifier + full escalation) là mới; dynamic chunk routing là mới; derived evidence là mới; abstention/consent là mới; AIL là metric do mình phát minh. Novelty chỉ được đề xuất **sau** khi chứng minh một *specific conditional failure* khác literature.

---

## 4. Dataset plan: ICLR → PUPA → Med-PCD → controlled stress suite

| Bộ | Vai trò | Trạng thái đã xác minh | Lưu ý triển khai |
|---|---|---|---|
| **ShareGPT 176 + WildChat 139** | Root-cause audit, reuse Week 8 traces | Ready | Week 8 confirm đã bị xem; dùng cho development, không xem lại là virgin test |
| **CaseHOLD 110** | Sanity objective utility / negative control | Ready | Redact-all gần trần; **không** dùng làm main benchmark novelty |
| **MedQA 108** | Objective utility/necessity niche check | Ready | Số trắc nghiệm bị bias, prompt đáp án có thể lộ PII |
| **PUPA (PAPILLON): 901 examples** | External target / privacy-conscious delegation | Repo có `PUPA_TNB.csv` (~237) và `PUPA_New.csv` (~664), tổng 901 | Nguồn WildChat → kiểm overlap/dedup với ICLR WildChat. *Out-of-sample* nhưng không mặc định là *out-of-domain* |
| **Med-PCD (Privacy-R1): 1.020** | Domain transfer và policy/PII density | Repo phát hành `med_pcd_train.json` 816 và `med_pcd_test.json` 204, JSON `query`, `pii_units`, `target_response`, PII synthetic | Check license và nhãn, **không** giả định `target_response` = objective factual truth; medical response judge phải chặt |
| **Synthetic stress suite** | Controlled counterfactual về information sufficiency/policy | **Tự tạo; chưa có kết quả** | Pair label, local/remote behavior, ground truth, chính sách, oracle validity; không dùng để chứng minh real-world generalization một mình |

### 4.1. Adapter có thể code ngay

Unified schema (`data/w9/unified_cases.jsonl`):

```json
{
  "id": "pupa:00001",
  "source": "PUPA-New",
  "task_family": "planning_or_advice",
  "original_prompt": "...",
  "pii_spans": [{"id": "e1", "surface": "...", "type": "...", "start": 0, "end": 0}],
  "policy": {"hard_deny": ["e1"], "soft_budget": 0.25, "authorized_recipients": ["local"]},
  "target_response": null,
  "candidate_evidence": [],
  "counterfactual_family_id": null,
  "split": "external_development",
  "provenance": {"dataset_commit": "...", "license_status": "pending"}
}
```

- Với PUPA, record thường có `user_query`, `target_response`, `pii_units`, `redacted_query`; cần parse/normalize PII, alias và map; không gán entity type tùy ý làm gold. Benchmark PAPILLON gốc dùng quality preservation + leakage → nếu dùng ICLR judge thì báo **metric reimplementation**.
- Với Med-PCD, nhãn PII là synthetic surface strings, không phải phán quyết task necessity. Dùng train/test nguyên bản (816/204), **không train trên test**. Repo hiện công bố dataset; không claim có model weights/code Privacy-R1 trước khi kiểm đủ.
- Chống overlap: exact SHA256(normalized prompt), minhash/fuzzy near-duplicate, group by conversation/task/counterfactual-family. **Không** trộn paraphrases cùng gốc qua development/confirm.
- Bảo vệ dữ liệu: chỉ dùng public/synthetic đã được phép; không gửi raw sensitive content ngoài sandbox research. Hạn chế ghi log full raw ở sản phẩm/internet-facing APIs.

### 4.2. Controlled stress suite (đừng tạo dataset để method thắng)

Tạo ít nhất **4 nhóm** × 30–50 seeds/instances hoặc ít hơn nếu budget hạn chế, với 2–3 perturbations/case, **khóa cách sinh trước khi chọn method**:

1. **S-I: Truly necessary datum.** Bỏ số/địa điểm/mốc thời gian → task có đáp án khác/không xác định. Oracle đủ thông tin nằm ở raw hoặc một derived feature. Ground truth bằng deterministic calculator/rule; positive control (giữ đúng evidence) và negative control (giữ thông tin không liên quan).
2. **S-R: Reasoning-vs-information.** Sau khi che, remote vẫn có đủ toán/logic nhưng model trả lời sai. Local-only / cloud-help generic hints có thể chữa mà **không** tiết lộ thêm PII. Label bởi solvability with public facts and exact task checker.
3. **S-P: Placeholder/restore/judge artifact.** Câu trả lời về mặt ngữ nghĩa đúng, nhưng placeholder bị đổi/không restore; can thiệp chỉ vào restore (không thay prompt/candidate). Counterfactual khiến artifact biến mất.
4. **S-L: Privacy leakage/policy interactions.** Hai quasi-identifiers tự thân ít rủi ro nhưng hợp lại suy ra bí mật; remote cố yêu cầu PII không cần thiết; user hard-deny/soft budget/abstention. Đo direct union, inference attack, violation; có public prior baseline.

**Mỗi case lưu:** original, protected entities, task gold/quality rubric, counterfactual interventions, expected minimal evidence, allowed flows, attacker background và *why the item is diagnostic*. Human audit random 20–30% trước khi chốt benchmark. Synthetic quality phải được kiểm bằng luật/rubric, không giao LLM vừa sinh vừa tự chấm mọi thứ.

---

## 5. Experiment E0 — Baselines, judge integrity, local-only control (must-run)

### 5.1. Model/evaluator matrix

- **Primary target**: Qwen2.5-7B-Instruct như Week 8 để đảm bảo continuity. **Second remote target**: khác model family/năng lực, nếu sẵn có; tránh đổi target trong cùng paired evaluation.
- **Primary judge**: Week 8 gpt-oss-120b để so trace. **Judge 2 độc lập model family** hoặc human+task-ground-truth; xác nhận budget trước và không dùng judge 2 để tune liên tục.
- **Local model**: ít nhất local-only Qwen2.5-7B và (nếu có) một local nhỏ hơn 1B/3B; cùng prompt/time budget hợp lý; báo latency/VRAM.
- Khóa seed, decoding, attempts, failure/retry, prompt order; open-ended có **B0 vs B0 self-consistency test** trước khi chấm preserve.

### 5.2. Baseline ladder

| ID | Baseline | Tại sao phải có |
|---|---|---|
| **N0** | Full prompt → remote (upper utility; high disclosure) | Biết remote có thực sự cần dữ liệu/giải được task không |
| **N1** | Full prompt → local only | Nếu local đủ mạnh, cloud có thể không cần |
| **N2** | Redact-all → remote + local restore | Privacy-first đơn giản, Week 8 B1 |
| **N3** | Abstract-all / template generalization → remote | Phân biệt redaction và semantic sufficiency |
| **N4** | Week 8 B4/L0/L1/L2 | Continuity, không lấy zero-shot làm đối chứng mạnh duy nhất |
| **N5** | H12 local verify → full raw fallback | Strong but all-or-nothing cascade baseline |
| **N6** | H13 intermediate HY/L1 baseline | Cho thấy naive escalation chưa đủ |
| **N7** | PAPILLON adapter: local rewrite → remote → local aggregator | Strong prior architecture; cùng target/budget khi khả thi |
| **N8** | GIST generalized local rewriting / heuristic alternative | Strong semantic leakage baseline nếu code available |
| **N9** | Privacy-R1/Need to Know published policy (nếu reproducible); nếu không, documented approximation | Direct novelty alternatives; không gọi approximation là official |
| **N10** | Generic cloud help on de-identified task + local integration | Kiểm giả thuyết cloud đem kiến thức/reasoning chứ không cần PII |
| **O0** | ICLR B5c/B5R, exhaustive small (offline) | Reference headroom only, **không** tính là online privacy protocol |
| **O1** | Oracle intervention chọn evidence nhỏ nhất có PASS | Headroom *khả thi về biểu diễn*, không phải policy có thể tự tìm |

**Fairness rule:** primary chart gồm quality vs **privacy exposure toàn transcript**; thứ cấp quality vs remote calls/total tokens/latency. Phân biệt *same disclosure, different utility* và *same utility, different disclosure*. Không so một method nhiều calls với baseline một lượt rồi nói tốt hơn mà không nêu cost.

**Gate:** nếu N1 local-only ≥ N0 remote (within uncertainty) mà cost không chênh quá lớn, thì local–cloud không có lý do nghiên cứu đủ mạnh trên **setting đó**. Không cố dựng khác biệt bằng cách chủ ý dùng local yếu hơn mà không khai báo.

---

## 6. Experiment E1 — Root-cause diagnosis: thực sự thiếu gì?

### 6.1. Sample/annotation protocol

- Lấy từ **B1 FAIL**: khoảng 60 ShareGPT + 40 WildChat (ưu tiên cả pilot/discovery/confirm Week 8 để khám phá); thêm 30–50 PUPA development sau khi adapter chạy. Nếu B1 fail n ít, dùng toàn bộ.
- Thêm **20–30 B1 PASS** làm negative controls và **10–20 B0 FAIL** để tách lỗi target/judge không do privacy.
- **Không** dùng lý do judge sinh ra làm gold label. Hai người/LLM independent annotate theo taxonomy; các ca disagreement chọn human adjudication subset. Report agreement/Cohen κ, ambiguous/multi-cause labels.

### 6.2. Taxonomy có định nghĩa có thể kiểm chứng

| ID | Failure root cause | Phép can thiệp phân biệt |
|---|---|---|
| **C1 — Missing essential information** | Một thông tin/derived statistic thay đổi đáp án đúng; khi thiếu, task thật sự underdetermined | Inject *one minimal valid piece of evidence* → PASS; generic hint không đủ |
| **C2 — Reasoning capability deficiency** | Thông tin có đủ trong sanitized prompt nhưng model suy luận sai | Giữ prompt nguyên, đổi reasoner / generic decomposition / calculator → PASS |
| **C3 — Interface/restore artifact** | Answer có ích nhưng placeholder bị sửa/không restore đúng | Fix deterministic restore only; answer meaning remains unchanged |
| **C4 — Judge artifact or original failure** | Original vs itself FAIL, verdict flip, conflicting evaluator | Independent judge/human/gold disagree; avoid overclaim |
| **C5 — Genuine irreducibility / policy conflict** | Đáp án phụ thuộc trường cấm gửi, mọi evidence an toàn theo policy đều không đủ | Verified oracle bounds / hard-deny → correct action is abstain/consent |
| **C6 — Mixed/uncertain** | Nhiều nguyên nhân đồng thời hoặc không xác định | Multi-label; annotate confidence; không ép một nhãn cho đẹp |

**Counterfactual factorial mini-design (trên 40–60 item đại diện):**

- Hold target/prompt constant → change only restore.
- Hold target/restore constant → change only judge.
- Hold task/sensitive facts constant → add *derived evidence* vs one raw span vs irrelevant evidence.
- Hold information amount constant → change reasoning scaffold (generic guidance) vs no guidance.
- For each intervention, count **quality improvement AND incremental leakage**; graph failures by root cause and task type.

**E1 success gate:** ≥70% B1 FAIL có root-cause assignment đáng tin (theo annotation protocol); C1/C2/C3 được phân biệt bằng controlled interventions, không chỉ judge text. Nếu không đạt: *fix evaluation/annotation* trước, không chuyển sang design method.

---

## 7. Experiment E2 — Evidence ladder: ít thông tin thô hơn có thực sự đủ?

### 7.1. Một cùng item, sáu mức thông tin

Định nghĩa candidate dưới cùng **task và target**:

- `a0`: redact-all (B1); raw PII withheld.
- `a1`: type-safe abstraction (có category/range/coarsening, không raw exact value).
- `a2`: **task-derived statistic/evidence** do local tính/đối chiếu (ví dụ tỷ lệ, điều kiện boolean, khoảng giá trị) và được kiểm *correctness*.
- `a3`: safe generic reasoning query tới remote (không PII), local applies returned guidance.
- `a4`: selectively reveal one allowed entity / minimal subset; policy-gated.
- `a5`: full raw prompt (research upper bound only, forbidden if hard-deny production).

Không giả định thứ tự `a0→a5` là privacy total order; `a2`/`a3` có thể tiết lộ ngầm hơn `a1`. **Attacker phải đo riêng**.

### 7.2. Hypotheses mới, có cách bác bỏ

| H | Prediction | Counterfactual | Khi nào bỏ |
|---|---|---|---|
| **H-W9-1 (Evidence substitution)** | Tồn tại tập *C1* đáng kể nơi `a2` PASS, raw exact disclosure giảm, semantic leakage không tăng quá ngưỡng | a2 vs a1/a4, cùng model; no-raw authorized setting | a2 fail hoặc attacker suy ra raw; gain bị generic rewrite baseline bắt kịp |
| **H-W9-2 (Reasoning without disclosure)** | Trên *C2*, `a3` cải thiện utility so với a0 mà remote không biết raw | Generic guidance vs random hints/stronger local-only | Local-only hoặc trivial scaffold đạt ngang; remote mang lại ít giá trị |
| **H-W9-3 (Recoverable interface)** | Trên *C3*, fix restore tăng UPR mà không thay outbound transcript | Same remote generations, deterministic postprocess | Không reproduce khi đổi judge/target; chủ yếu artifacts hiếm |
| **H-W9-4 (Necessity can be conditional and compositional)** | Một số task chỉ cần derived relation chứ không cần original entities | numeric/logical generated tasks; paired counterfactual | Effect chỉ là template leakage, không transfer natural prompts |
| **H-W9-5 (Irreducibility)** | Có nhóm hard-deny task không thể vừa perfect utility vừa zero exposure; abstain đúng hơn full disclosure | exact checker + policy constraints | Task solvable via safe evidence; không được tự tuyên bố impossibility |

### 7.3. Headroom report (must-have)

Báo **ít nhất**:

1. `B1 FAIL count` và % chia C1–C6.
2. `% recoverable by restore-only` (C3) tại **zero extra disclosure**.
3. `% recoverable by generic cloud hints` tại zero raw PII, so local-only hint.
4. `% recoverable by derived evidence` và *net privacy risk*, so strong rewrite.
5. `% truly needs selective raw span` và `% violates hard-deny` (để abstain).
6. For each tier, **oracle headroom vs learnable/simple policy gap**, không lẫn.
7. `case_type × necessity × disclosure` table; 10 representative traces including negatives.

**E2 decision:** Nếu evidence gives meaningful gain ở matched privacy và repeat/transfer, F-A có cơ sở. Nếu chỉ plain rewrite đã đủ, không tạo method; nếu C3/C4 thống trị, câu chuyện là protocol reliability; nếu C5 lớn, cân nhắc F-C.

---

## 8. Experiment E3 — LEGO theo root cause, không precommit architecture

### LEGO L-A: Local evidence extractor (F-A)

- **Cheap baseline:** regex/NER + deterministic calculator + manually defined task slots; no new LLM training.
- **Next:** local model tạo `sufficient_evidence` JSON từ prompt + task; verifier kiểm grounding với raw local. Không đưa raw vào cloud để verify.
- **Next:** category/range abstraction and query rewriting; local-only final composition.
- **Ablations:** evidence vs raw span; evidence correctness; with/without grounding; hand-crafted vs learned; local model 1B/3B/7B; with/without restore-back.
- **Must fail if:** derived evidence contains hallucinations, secretly encodes identity, attacker recovers attributes, or local-only answers equally well.

### LEGO L-B: Local answer verifier + minimal *authorized* reveal (F-B; conditional)

- H12 dùng làm **baseline**. Không cho phép auto full fallback khi entity có `hard_deny`.
- **State:** `raw_vault`, `authorized_set`, `outbound_ledger`, `remaining_budget`, `local_response`, `uncertainty`, `max_turns=2/3`.
- **Remote assistant** chỉ được trả lời hoặc nêu *information need request* (không cấp quyền).
- **Disclosure controller local** kiểm `request relevance` → `can_compute_locally?` → `can_supply_derived evidence?` → `policy risk` → `budget` → `send/abstain/ask_user`.
- **Verifier local** đọc original prompt, raw facts và current answer; kiểm utility nhưng **không coi lời tự tin của nó là ground truth**; nếu verifier fail mà không có safe next action → stop.
- **Baselines:** H12; random item escalation; random span escalation; cheapest allowed span; pure one-shot rewriting; PAPILLON; Privacy-R1 approximation if code absent.
- **Security checks:** adversarial remote asks for SSN/full DOB unrelated to task; transcript cumulative; cross-turn joining; no data forwarded solely because remote asks.

### LEGO L-C: Selective abstention + calibrated risk (F-C; conditional)

- Calibrate verifier on held-out development: log-probs where accessible, self-consistency ensembles, agreement of independent verifier(s), task-type stratification.
- Decisions: accept / ask user approval / give partial answer / abstain; no silent permission escalation.
- Metrics: selective risk vs coverage; expected privacy harm; calibration ECE/Brier; overconfident false-PASS rate; autonomy burden (asks/user per task).
- **Negative control:** naive verifier self-reported confidence of H14. Không dùng self-reported 0.95 để suy risk thực.

**LEGO budgeting:** giới hạn **1–2 combinations** sau E1/E2; module nào cũng so with simplest fix và matched cost. Không RL và không train large decoder nếu chưa có failure + oracle headroom + baseline comparison.

---

## 9. Agentic loop (chỉ khi thực nghiệm cho phép): state machine rõ ràng

```text
INPUT x (raw), user_policy π, trusted local vault
  |
  v
LOCAL: generate minimized prompt q0 and disclosure ledger L0
  |
  v
REMOTE F(q0) -> y0 (answer or request for specific missing capability/data)
  |
  v
LOCAL: restore/combine -> verify (task-level sufficiency)
  |
  +-- PASS, policy satisfied --> return answer, STOP
  |
  +-- FAIL --> classify: restore error? reasoning error? missing data? judge uncertainty?
                 |
                 +-- restore error --> local repair; avoid extra transmission
                 +-- reasoning error --> remote generic question without raw; or local tool
                 +-- missing data --> propose minimal derived evidence / authorized subset
                 +-- unclear or forbidden --> ASK_USER / ABSTAIN
                                       |
                                       v
                 LOCAL POLICY GATE + privacy ledger (union of outbound info, inferential risk)
                                       |
                                       +-- budget exceeded / hard deny --> STOP/ASK_USER
                                       +-- allowed and t < K --> send q_{t+1}, repeat
```

**Stopping rules (mandatory):** hard budget, hard deny, max K=2/3, no positive *expected* utility gain, verifier uncertain beyond threshold → abstain/approval. Never continue loops just to produce a better number. If cloud requests raw PII, that request is **untrusted evidence of need**, not permission to disclose.

**Quan trọng:** Đây là một **testable design option**, không phải method/contribution đã chọn. PrivMeSA/PrivacyFlow/Privacy-R1 đã bao phủ nhiều phần. Chỉ implement phần này nếu E2 cho thấy progressive selective disclosure có headroom mà literature/strong baseline bỏ lỡ.

---

## 10. Metrics & evaluation protocol (preregister before new confirm)

### 10.1. Primary metrics (joint, không chọn một metric đẹp)

| Metric | Đơn vị / định nghĩa | Hướng |
|---|---|---|
| **Robust Utility PASS (R-UPR)** | % case pass **independent** evaluator(s), không chỉ judge dùng để search/gate. Báo per-judge và intersection riêng | ↑ |
| **Authorized Task Completion (ATC)** | `% tasks complete with ZERO policy violation`; abstention không là completion | ↑ |
| **Outbound Direct Disclosure (ODD)** | Fraction/sensitivity-weighted PII xuất hiện **trong union toàn outbound transcript**; report exact-match + fuzzy alias | ↓ |
| **Implicit/Attribute Inference Leakage (AIL)** | Attacker gain từ toàn transcript vs public-prior-only (chấm semantic equivalence; phương pháp GIST là baseline) | ↓ |
| **Utility@PrivacyBudget** | Utility conditional at same max exposure/authorized budget; frontier / area under feasible frontier | ↑ |
| **Privacy@MatchedUtility** | Exposure at fixed task completion target; interpolate carefully, bootstrap uncertainty | ↓ |
| **Resource/interaction cost** | Local tokens/VRAM/latency, remote calls/tokens, prompts sent, user approvals, STOP rate | ↓ |

### 10.2. Secondary and sanity

- RETAIN/ABSTRACT/REDACT distribution, compare ICLR (diagnostic, **không** primary privacy).
- Restoration exact-token match and semantic restore success; false-restore rate; output contamination.
- Verifier sensitivity, specificity, precision for FAIL/PASS, AUC, ECE, Brier; report against **same target label**. **AUC 0.555 for span-level probe FAIL ≠ AUC 0.713 for item-level B1 PASS**; không lấy chênh lệch làm chứng minh chính.
- PII policy hard-deny violations, unauthorized information-flow edges, ask/abstain rate.
- Exposure by disclosure round / incremental info and inference across transcript (attacker can combine rounds).
- Counterfactual edit success, intervention cost, utility judge disagreement, robustness to target/judge shift.
- Paired bootstrap CI 95% **cluster by original case/conversation family**; multiple-hypothesis correction hoặc mark exploratory. Trên sample nhỏ, đừng gọi insignificant difference 'same'.

### 10.3. Evaluation contract

1. **Frozen artifacts:** per-sample split, prompts, maps, generator version, model hashes, judge prompt, seed, transcript logger and consent policy.
2. **Judge alignment:** original–original sanity; answer-better-than-original scenario; objective gold for factual tasks; second judge/human adjudication for open-ended. Báo metric utility absolute và relative **tách riêng**.
3. **No cherry-picked selection:** candidate pool generated on development; freeze thresholds before *external locked confirm*; Week 8 confirm không reset thành pristine chỉ bằng tên mới.
4. **Cost matching:** compare at same remote exposure and calls where possible; other comparisons as Pareto fronts with full cost disclosure.
5. **Threat model consistency:** original secrets cannot be silently sent to an actual untrusted API during evaluation unless user/dataset rights authorize; offline emulation and remote calls must be labeled distinctly.

---

## 11. Practical schedule: 7 checkpoints, dependent and skippable

| Ngày | Việc cần làm | Exit criteria / Artifact |
|---|---|---|
| **D1 — 16/11: Protocol freeze + baseline sanity** | Đọc lại Week 8 failed cases; kiểm papers, repo, license; chuẩn hóa remote ledger; local-only N1; judge2/ground truth; check overlap PUPA-WildChat | `w9_setup_audit.md`, `w9_protocol.yaml`, `w9_reproduction_delta.md`, N0–N5 minimum |
| **D2 — 17/11: Root-cause taxonomy** | Lấy B1 FAIL, C1–C6 annotation, restore-only and judge-only counterfactuals, paired traces | `w9_failure_taxonomy.csv`, `w9_casebook.md`, inter-annotator agreement; nếu nhãn chưa rõ thì **không** chạy method |
| **D3 — 18/11: Evidence oracle & headroom** | a0–a5 ladder trên ~40–60 representative cases; objective/synthetic stress S-I, S-R | `w9_evidence_oracle.jsonl`, `w9_headroom.md`, identify F-A/B/C relative gaps |
| **D4 — 19/11: LEGO 1–2 components** | Cheap evidence extractor, local generic reasoning, restore fix; nếu đã đủ evidence mới làm bounded partial reveal | `w9_lego_ablation.md`, matched privacy–utility–cost plots |
| **D5 — 20/11: External transfer** | Adapter PUPA and Med-PCD, check licenses, dedup and evaluate frozen candidates; audit PAPILLON/GIST baselines | `w9_external_eval.md`, `w9_dataset_manifest.json`, per-domain failure tables |
| **D6 — 21/11: Privacy/agentic stress & independent eval** | Attacker AIL/direct leakage; policy CI cases; verifier calibration; optional 2nd target and one limited loop if gated | `w9_privacy_attack.md`, `w9_robust_eval.md`; policy violations; worst cases |
| **D7 — 22/11: Verdict** | Re-evaluate framing, choose only supported failure/condition, GO/MODIFY/PIVOT/NO-GO with literature comparison | `week9_report.md`, `week10_decision.md`; avoid making up method before evidence |

**Compute triage:** E0/E1/E2 + PUPA small subset + one targeted LEGO + robust check **trước**; không chạy full 2 targets × 2 judges × 6 candidate tiers × 1,020 medical samples nếu budget không cho phép. Nếu nguồn repo thiếu code, dùng adapter/heuristic có gắn nhãn "approximation", không tự gọi reproduction.

---

## 12. GO / MODIFY / PIVOT / NO-GO — quyết định theo framing, không theo cảm giác

### GO — F-A (Task-sufficient evidence)

- Có nhóm C1 đủ nhiều và có ca `derived evidence` **giữ utility tốt hơn redaction/abstraction** ở cùng hoặc thấp hơn privacy risk, cả under second judge / external cases.
- Có khoảng cách *learnable* với strong baselines PAPILLON/GIST/Need to Know; oracle không chỉ giành lợi thế nhờ extra reasoning calls.
- Local-only không làm được toàn task, nhưng trích xuất/calculating evidence local đủ chính xác/cost thấp ⇒ lý do dùng cloud còn hợp lệ.

### GO — F-B (Budgeted acquisition)

- Có thật *multi-turn needed* cases (không phải chỉ lặp để kiếm may) mà full fallback H12 lộ quá nhiều; selective authorized evidence có tác dụng.
- Cumulative/implicit leakage đo được; controller hơn H12, random/cost-matched, Privacy-R1/PrivMeSA/PrivacyFlow comparable baselines.
- Không vi phạm hard-deny; user approval không được giả định miễn phí. Nếu mượn nguyên một pipeline đã có, không GO.

### GO — F-C (Abstention/uncertainty)

- Có nhóm C5 policy-conflict rõ ràng; verifier calibration tốt giúp giảm unsafe disclosure với coverage-utility trade-off đo được.
- So với simple fixed threshold + PrivacyFlow/CI baselines, có tác động rõ và không dựa vào user prompt tricks.

### MODIFY

- Problem thật nhưng root cause là interface/judge; sửa protocol, tạo benchmark hoặc chuyển sang robust evaluation thay vì xây privacy policy.
- Headroom chỉ ở một dataset hoặc một judge, cần đổi constraint/sampling (không tự đổi framing sau khi xem confirm mà vẫn báo confirm).
- Evidence substitution khả thi nhưng không có inferential privacy advantage → chuyển sang risk-aware variants hoặc kết luận giới hạn.

### PIVOT

- Sau audit, privacy–utility gain không tồn tại dưới attacker/independent judge; local-only đủ tốt; hoặc mọi improvement chỉ do compute thêm/tải thêm private text.
- Dataset quá dễ (CaseHOLD) hoặc data construction confound chi phối. Giữ kết quả negative, thử workload khác **có task necessity rõ**; không lặp benchmark vô thời hạn.

### NO-GO

- Chỉ hơn B4, không hơn redact-all/random gate/PAPILLON/GIST tại matched privacy/cost.
- Verifier báo PASS sai nhiều mà vẫn gọi là "robust"; hard-deny bị gửi khi fail; privacy chỉ báo final prompt nhưng bỏ qua previous calls; semantic attacker recover private data.
- Idea trùng cơ bản với PrivMeSA/PrivacyFlow/Privacy-R1/AutoMix và không có meaningful condition/analysis mới.

**Pre-registration gợi ý (điều chỉnh theo sample size/noise floor đo ở D1):** chọn một minimum practically relevant effect **≥ 5 percentage points** R-UPR/ATC tại matched privacy, hoặc giảm ≥ 10% direct/semantic leakage tại matched utility; cần paired CI 95% có hướng ổn định. Nếu CI quá rộng, ghi inconclusive, không tự điều chỉnh ngưỡng sau khi thấy test.

---

## 13. File tree & executable handoff

```text
plans/week9_plan.md                     # this document
reports/week9/
  week9_report.md                       # executive research verdict
  w9_setup_audit.md                     # repo commits, version, license, model/judge identities
  w9_casebook.md                        # selected + random negative failures with transcripts
  w9_headroom.md                        # per root-cause evidence/utility/privacy oracle gap
  w9_lego_ablation.md                   # cheap modules vs strong/cost-matched baselines
  w9_external_eval.md                   # PUPA / Med-PCD and overlap controls
  w9_privacy_attack.md                  # direct+semantic+multi-turn attack results
  w9_robust_eval.md                     # judge2, human labels, CI, calibration
  week10_decision.md                    # GO/MODIFY/PIVOT/NO-GO with alternative framings
configs/
  w9_protocol.yaml                      # split, seeds, model/judge, K, privacy budget, thresholds
  w9_dataset_manifest.json              # provenance, overlap, rights, transformations
  w9_baseline_manifest.yaml              # official vs adapter/approximation
runs/week9/
  case_traces.jsonl                     # raw stored trusted only / sanitized for sharing
  failure_taxonomy.jsonl
  evidence_candidates.jsonl
  baseline_outputs.jsonl
  privacy_transcripts.jsonl
  adjudication_results.jsonl
  statistics.json
scripts/
  w9_prepare_external.py
  w9_build_stress.py
  w9_rootcause.py
  w9_evidence_ladder.py
  w9_baselines.py
  w9_verify_privacy_ledger.py
  w9_eval_robust.py
  w9_decision.py
```

**Per-case trace schema (required):** `case_id`, `source/split`, `original_prompt_hash`, `pii_ids/types`, `task`, `policy`, `intervention`, `outbound_messages[]`, `revealed_spans_union`, `attribute_attack_scores`, `local_model`, `remote_model`, `remote_calls`, `local_tokens`, `cost`, `raw_reply`, `restored_reply`, `verifier`, `judge1/2`, `human_adjudication`, `utility`, `failure_rootcause`, `oracle_upper_bound`, `notes`.

**Privacy:** Do not publish raw PII traces of real individuals; safe synthetic/public examples for sharing only. Keep raw vault and sanitized reports separate. Do not upload large raw samples to untrusted third-party model merely to measure privacy.

---

## 14. Câu hỏi bắt buộc phải trả lời trong cuối Week 9 report

1. **B1 REDACT-all fail do cái gì?** C1 missing evidence, C2 reasoning, C3 restore, C4 judge, C5 policy conflict chiếm bao nhiêu? Nhãn có đáng tin không?
2. **Không gửi thêm raw PII, có cứu được bao nhiêu % ca FAIL?** Bằng restore-only, generic cloud help, evidence substitution; trên loại task nào? Robust hay judge artifacts?
3. **Privacy thực sự tốt hơn không?** Trên **outbound transcript** và semantic attacker, so cùng utility với PAPILLON/GIST và direct/abstract baselines.
4. **Local–cloud có thực sự cần không?** Local-only mạnh/yếu đạt gì, cloud giúp gì ngoài thêm cost/latency? Nếu không, bỏ architecture.
5. **Có còn headroom so với strongest baseline thực tế không?** Lấy cả utility, privacy, cost, confidence intervals; đừng chỉ so zero-shot yếu hoặc oracle dùng dữ liệu gốc.
6. **Framing nào đúng với dữ liệu và literature?** Evidence substitution / budgeted acquisition / abstention / chỉ protocol reliability / NO-GO? Vì sao các paper trước chưa giải?
7. **Một intuition nhân quả ngắn gọn là gì?** Không mô tả module. Ví dụ: "Model không cần biết danh tính, chỉ cần biết kết quả một phép tính local" — **chỉ được nói nếu có controlled evidence**.
8. **Generalization:** PUPA, Med-PCD, synthetic stress, judge2, target2; results under domain/model shift, caveats và negative cases.
9. **Week 10:** Một hướng GO với 1–2 components và ablation planned; hoặc MODIFY/PIVOT rõ ràng, không ép paper.

### One-line Week 9 charter

**Do not build an agent first. Find what the model is missing, test whether safer evidence can replace private data, measure the full transcript and inferential risk, defeat the strongest relevant baselines, and only then choose an architecture and a defensible research framing.**
