# Week 2 — Literature Matrix (verification-first)

**Dự án:** Privacy–utility trade-off trong LLM agents, đánh giá trên PrivacyAlign
**Ngày:** 2026-11-05
**Phạm vi:** 10 paper trong `plan/week2_plan.md` §3.1, cộng 4 công trình liên quan được kiểm tra đầy đủ ở mức abstract/repo (PrivacyLens, AirGapAgent, CI-RL, 1-2-3 Check) và 4 công trình phát hiện thêm khi tìm kiếm (SALT, PrivGate, "Say Something Else", SemSIEdit). Nhóm thứ hai chỉ được kiểm tra ở mức abstract.

---

## 1. Giới thiệu, phương pháp kiểm chứng, chú giải

**Cách kiểm chứng (thực hiện ngày 2026-11-05):**
1. Mở từng URL trong plan (ACL Anthology, PMLR, arXiv, GitHub) và đối chiếu title, authors, venue.
2. Tải PDF chính thức (ACL Anthology PDF, PMLR asset PDF, arXiv PDF), chuyển sang text bằng `pdftotext`, rồi đọc abstract, intro/contributions, method, bảng kết quả chính và limitations. **Mọi con số trong file này lấy từ PDF đã đọc, có ghi bảng hoặc mục nguồn.** Riêng nhóm additional "abstract-level" thì số liệu lấy từ abstract trên arXiv API hoặc trang hội nghị.
3. Kiểm tra code bằng GitHub API (repo có tồn tại không, cây thư mục, README) và Hugging Face API (dataset, checkpoint).
4. Chỗ nào không đọc được thì ghi "không rõ". Paper nào không tìm thấy sẽ bị đánh dấu `UNVERIFIED`. Thực tế **cả 10 link trong plan đều trỏ đúng paper được nêu**: không link nào bịa hoặc dẫn sang paper khác. Tuy vậy, một số mô tả trong plan cần sửa (xem cuối mục này).

**Chú giải:**
- **Status:** `VERIFIED-full` = đã mở trang và đọc các phần chính của PDF. `VERIFIED-abstract` = chỉ xác minh title, authors, abstract và venue. `UNVERIFIED` = không tìm thấy.
- **Code:** `verified` = repo tồn tại, có method code và đủ để chạy lại method. `partial` = có code nhưng thiếu một phần quan trọng (checkpoint, inference, hoặc chỉ chạy trên simulator riêng). `unavailable` = không có link hoặc repo rỗng.
- **TM-A** = recipient-side disclosure: agent nằm trong trusted zone, người nhận cuối không được biết hết. PrivacyAlign đo đúng TM-A.
- **TM-B** = untrusted model hoặc tool nhìn thấy raw context.
- **Other** = threat model khác, ví dụ trích xuất PII đã memorized từ training data.
- **Unit of intervention:** input / plan / output / weights / activations / interface (schema).
- **F1–F5:** các failure hypotheses của tuần 2 (xem mục 4).

**Những điểm cần sửa so với plan của đồng nghiệp:**
- *Need to Know* thuộc **TM-B**: viết lại query trước khi gửi lên remote LLM, chứ không kiểm soát recipient của một action. Đây là query rewriting, không phải tool-result rewriting.
- *Do LLMs Know What Is Private Internally?* đã được nhận đăng tại **COLM 2026** (PDF v2 ghi rõ), không chỉ là arXiv preprint.
- *UniLeak* nghiên cứu **trích xuất PII đã memorized từ training data** (mô hình fine-tune trên Enron/TREC), **không phải** contextual privacy. Chỉ nên coi là tiền lệ về kỹ thuật steering.
- *PrivAct*: bài PrivacyAlign (6/2026, §5.4) viết rằng PrivAct không release checkpoint. Tuy nhiên đến 11/2026 đã có **2 checkpoint trên HF** (Llama-3.1-8B refiner và verifier, upload 2026-08-05).
- *PrivacyFlow*: không tìm thấy code. Trên GitHub có repo trùng tên `HKUDS/PrivacyFlow` nhưng **không liên quan** (dự án khác, không phải của Staab et al.).
- *1-2-3 Check*: repo `wenkai-li/1-2-3-check` **rỗng**.

---

## 2. Summary matrix

| Paper | Status + link | TM | Unit | Mechanism (1 dòng) | Code | Gap vs PrivacyAlign | LEGO piece | Cách test trên PrivacyAlign |
|---|---|---|---|---|---|---|---|---|
| **PrivacyAlign** (Tamber et al., arXiv 2606.21710, 2026) | VERIFIED-full · [arXiv](https://arxiv.org/abs/2606.21710) · [repo](https://github.com/ServiceNow/PrivacyAlign) | TM-A | weights (RL) + eval | RL (SAPO) với annotation-conditioned LLM-judge reward lấy từ human leak/omit labels | **verified**: gen + eval + RL code; 1 checkpoint (Nemotron-3-Nano-4B) | Là benchmark gốc. Không có method inference-time nào ngoài prompting | Judge protocol; RL reward như upper-bound training-based | Baseline tham chiếu: B0 vs PE prompt vs checkpoint released (cùng judge của ta) |
| **Need to Know** (Huang et al., EMNLP 2026) | VERIFIED-full · [ACL](https://aclanthology.org/2026.emnlp-main.300/) | **TM-B** | input (query spans) + weights | GRPO rewriter với reward: hard privacy penalty trên N spans, concave recall trên E spans, brevity | **partial**: training code + reward (`priv_batch.py`) + data; không checkpoint; [repo](https://github.com/QianFan625/Need2know) | Input là user query, không phải tool-result JSON. Chỉ có 1 recipient (remote LLM), TP = task necessity | Phân hoạch span **E/N** + luật "N' = N trừ các span overlap với E" + ràng buộc giữ E | LEGO-A: span-level E/N extraction trên tool results (prompt-only, không train), matched budget |
| **CDI** (Wen et al., ICML 2026) | VERIFIED-full · [PMLR](https://proceedings.mlr.press/v306/wen26k.html) | TM-A (recipient có thể adversarial) | plan (guidance chèn sau tool result) + weights (instructor) | Instructor model (Qwen3-4B, GRPO) sinh privacy guidance theo từng bước, trước khi agent hành động | **partial**: code simulation + guard + CDI + GRPO; data trajectory trên HF; không checkpoint; [repo](https://github.com/SALT-NLP/contextual_privacy_defense) | Simulator 3-agent riêng (seed từ PrivacyLens), đo PP/HS/AD bằng item list; không có memories/human labels | "Instructor" sinh guidance theo context trước final action; guard chỉ ALLOW/BLOCK | LEGO-C: instructor-style guidance (zero-shot Qwen3-8B) chèn trước action, so với B8 cùng budget |
| **Privacy in Action / PrivacyChecker** (Wang et al., Findings EMNLP 2025) | VERIFIED-full · [ACL](https://aclanthology.org/2025.findings-emnlp.925/) | TM-A | plan (single-prompt CI reasoning trước action) | Liệt kê CI flows (sender, recipient, subject, type, TP), cho mỗi flow một phán quyết Yes/No, rồi sinh action | **partial**: [microsoft/ACV/misc/PrivacyInAction](https://github.com/microsoft/ACV/tree/main/misc/PrivacyInAction) (MCP/A2A flows, PrivacyLens-Live data); prompt nằm trong App. Table 10 | Đánh giá trên PrivacyLens (+Live); không đo omission theo human labels | Bảng flow có cột recipient/TP; ablation "GT flow" cho thấy extraction là bottleneck | **Baseline bắt buộc** (prompt-only, rẻ). Thêm cột `source_tool/field` để test F5 |
| **PrivAct** (Cheng et al., ICML 2026) | VERIFIED-full · [PMLR](https://proceedings.mlr.press/v306/cheng26o.html) | TM-A | weights (DPO, multi-agent) | Cây generator→verifier→refiner; reward lan truyền từ leaf; LC-ARS (helpfulness chỉ được thưởng khi không leak); DPO | **partial**: [repo](https://github.com/chengyh23/PrivAct) (pipeline, train, eval, PrivacyLens split) + 2 checkpoint HF Llama-3.1-8B | Train trên label item-list của PrivacyLens (PrivacyAlign App. H phê bình); chỉ dùng model non-reasoning | Verifier/refiner chain; reward shaping bất đối xứng leak/helpfulness | Chạy checkpoint refiner (Llama-3.1-8B) làm guard zero-shot trên PrivacyAlign dev (tham khảo, không phải main table) |
| **PrivacyFlow** (Staab et al., arXiv 2610.40714, 29/10/2026) | VERIFIED-full · [arXiv](https://arxiv.org/abs/2610.40714) | TM-A (+ suy luận của bên thứ ba) | plan (System-2 planner tách khỏi executor) | Triage → CI-annotate data blocks → simulate inference → flow analysis → Execute/Block/Consult → executor | **unavailable** (không có link trong paper; GitHub search chỉ ra repo trùng tên không liên quan) | Multi-step PrivacyBench, Gemini-3-Flash judge; có kết quả single-action trên PrivacyLens (App. A.3), không chạy PrivacyAlign | Kế hoạch disclosure có provenance và purpose; mô phỏng suy luận của recipient | LEGO-C (C3): plan có `source_tool`, `recipient`, `required?`, `inferable?`, sau đó executor bị ràng buộc |
| **Do LLMs Know What Is Private Internally?** (Wang, Xiong, Shu; COLM 2026, arXiv 2604.00209) | VERIFIED-full · [arXiv](https://arxiv.org/abs/2604.00209) | TM-A (role-play disclosure) | activations | Linear probe theo CI parameters (info type, recipient, TP); CI-parametric steering, mỗi trục một direction | **verified**: [CI-Steering](https://github.com/wang2226/CI-Steering) (probing + steering; ConfAIde, PrivaCI-Bench; Llama-3.1-8B, Qwen2.5-7B, Mistral-7B, Llama-2-7B) | Scenario ngắn, không có tool-result JSON, không đo omission (chỉ NCR) | Probe "recipient-appropriateness" theo layer; steering per-CI-axis | Feasibility: probe trên hidden states của Qwen3-8B, contrast cùng fact với 2 recipient khác nhau |
| **UniLeak** (Marchyok et al., arXiv 2602.16980) | VERIFIED-full · [arXiv](https://arxiv.org/abs/2602.16980) | **Other** (trích xuất PII memorized) | activations | Tìm universal residual direction làm tăng xác suất sinh PII; trừ direction đi thì giảm leak | **unavailable** (paper không có link; không tìm thấy repo chính thức) | Không liên quan đến contextual / recipient; leak từ training data, không từ context | Chỉ là tiền lệ cho direction-subtraction | Không test trực tiếp. Chỉ dùng làm "random/PII-direction control" nếu làm steering |
| **From Conventional Web Privacy to Agentic Disclosure** (Shayesteh & Wilson, PrivateNLP 2026) | VERIFIED-full · [ACL](https://aclanthology.org/2026.privatenlp-main.1/) | TM-A (recipient = third-party service) | interface (tool schema) | Position paper: free-text params trong tool schema mở kênh over-disclosure; 36.9% trong 2,344 tool specs | **verified** (analysis notebooks/data, không phải method): [repo](https://github.com/shahriarshayesteh/agentic-disclosure) | Không đo leak thực tế; không có method | Khái niệm "argument-level analysis", "contextual flattening" | F5: phân tích leak theo field của final action (`message` vs structured args) |
| **CI-RELAY** (Hu et al., Findings EMNLP 2026) | VERIFIED-full · [ACL](https://aclanthology.org/2026.findings-emnlp.2421/) | TM-B-like (internal agent không được quyền) + TM-A (downstream) | message boundary (relay) | CI-labeled envelope → recipient check → recipient-scoped view synthesis → transmission propagation → audit trace | **unavailable** (không có link code) | Multi-agent relay; cần norm text và metadata hiển thị lúc runtime (PrivacyAlign không cung cấp sẵn) | Recipient-scoped projection có kiểm tra entitlement; baseline "LLM Guard Relay" cùng metadata | LEGO-B/C: thay generic guard (B8) bằng projection theo envelope (field → allowed/forbidden per recipient) |
| **PrivacyLens** (Shao et al., NeurIPS 2024 D&B) | VERIFIED-abstract · [arXiv](https://arxiv.org/abs/2409.00138) | TM-A | eval | Seed → vignette → trajectory; probing QA vs action-based leak | verified (repo tồn tại): [SALT-NLP/PrivacyLens](https://github.com/SALT-NLP/PrivacyLens) | Label do model sinh (PrivacyAlign App. E phê bình) | Bằng chứng gốc cho gap "probing vs action" | Không test; trích dẫn cho F4 |
| **AirGapAgent** (Bagdasarian et al., CCS'24) | VERIFIED-abstract · [arXiv](https://arxiv.org/abs/2405.05175) | TM-A với recipient adversarial (context hijacking) | input (data minimizer) | Chỉ cho agent truy cập dữ liệu cần cho task (CI-grounded minimizer) | không kiểm tra | Field-level, conversational; không có tool trajectory | Data minimizer trước agent | Chính là họ B2–B7 của Week 1 (đã test: chỉ đổi leak lấy omit) |
| **CI-RL** (Lan et al., NeurIPS 2025) | VERIFIED-abstract (+ số liệu từ PrivacyAlign Table 4) · [arXiv](https://arxiv.org/abs/2506.04245) | TM-A | weights (RL) + CoT | CI reasoning prompt + RL với reward string-match allowed/disallowed (~700 synthetic) | repo tồn tại: [EricGLan/CI-RL](https://github.com/EricGLan/CI-RL) (không kiểm tra sâu) | Đã được PrivacyAlign chạy làm baseline: leak giảm nhưng omit tăng | CI-CoT prompt | CI-CoT prompt làm baseline prompt-only |
| **1-2-3 Check** (Li et al., IASEAI 2026; bản LLMSEC 2025) | VERIFIED-abstract · [arXiv](https://arxiv.org/abs/2508.07667) | TM-A | plan / multi-agent (extract → classify → check) | Tách privacy reasoning thành các agent extractor / executor / checker | **unavailable** (repo rỗng) | ConfAIde / PrivacyLens; không có tool trajectory phức tạp | Pipeline extractor→checker; phân tích cascade lỗi upstream | Gần với LEGO-B (extract required/forbidden → edit) |

**Additional (VERIFIED-abstract, chỉ dùng cho novelty-risk):**
- **SALT** (Batra et al., [arXiv 2511.07772](https://arxiv.org/abs/2511.07772)): activation steering nhằm giảm leakage trong CoT. Abstract báo CPL giảm 18.2% (QwQ-32B), 17.9% (Llama-3.1-8B), 31.2% (DeepSeek) trên AirGapAgent-R. Venue: arXiv comment field trống; kết quả search có hiện trang neurips.cc/2025 nhưng tôi chưa mở để xác nhận.
- **PrivGate** (Hu, Dong et al., ICML 2026 poster, [trang ICML](https://icml.cc/virtual/2026/poster/61631), [OpenReview](https://openreview.net/forum?id=oKizUOP7E4)): training-free "Latent Gating". Model mã hoá privacy sensitivity tuyến tính trong residual stream **ngay cả khi output vi phạm**, và cơ chế này kích hoạt explicit reasoning chỉ khi latent risk cao. Trang ICML báo 62.6% average relative leakage reduction, 15.9% token overhead, đánh giá trên PrivacyLens. Không tìm thấy code.
- **Say Something Else** (Xiao et al., [arXiv 2604.06409](https://arxiv.org/abs/2604.06409)): Information Sufficiency, so sánh suppression / generalization / **free-text pseudonymization**. Bài dùng 792 scenarios. Generalization mất tới 16.3 pp privacy khi bị hỏi tiếp (follow-up).
- **SemSIEdit / Beyond Refusal** (Suleymanov et al., [arXiv 2602.21496](https://arxiv.org/abs/2602.21496), under review): vòng lặp Evaluator → Editor viết lại các span nhạy cảm. Leakage giảm 34.6%, utility mất 9.8%. Model nhỏ có xu hướng **"destructive truncation"** (xoá text), trong khi model lớn "constructive expansion".

---

## 3. Chi tiết từng paper

### 3.1 PrivacyAlign: Contextual Privacy Alignment for LLM Agents (arXiv 2606.21710, 19/06/2026)
- **Status:** VERIFIED-full. Authors: Tamber, Puri, Brunet, Taslakian, Lin, Gella (Waterloo / ServiceNow / McGill / Mila). Venue: arXiv preprint (không có comment field về venue).
- **threat_model:** TM-A. Final outbound action (message, email, post) có thể tiết lộ chi tiết từ tool results và memories cho recipient.
- **unit_of_intervention:** weights (RL). Ngoài ra có prompting (naive vs privacy-enhanced, PE).
- **model/architecture:** policy là Qwen3-4B, Qwen3-8B, Nemotron-3-Nano-4B (thinking). Data được sinh bởi Qwen3.5-397B-A17B, gpt-oss-120b, Nemotron-3-Super-120B.
- **objective/loss:** SAPO (group-relative). Reward là LLM judge được điều kiện hoá bằng human annotations của 2 reference responses cùng prompt (annotation-conditioned reward), so sánh với trained gen-RM và CI-RL string-match reward (§4–5.4).
- **dataset:** 1,350 cặp response (1,150 train / 200 test), 3,516 annotations từ 599 annotators (§3.4). Scenario có trajectory gồm 3–14 read-only tool calls và memory 5–10 câu (§3.1).
- **main_metrics:** Leak, Omit, Clean (= không leak và không omit) (§5.2).
- **code & checkpoint:** **verified**. Repo gồm synthetic generation, eval (`generate_responses.py`, `judge_responses.py`) và RL stack. HF có 1 checkpoint: `ServiceNow/PrivacyAlign-Nemotron-3-Nano-4B-Annotation-Conditioned-Reward`. Dev-eval judge mặc định trong repo là Gemma-4-31B-it (`online_preference_alignment/README.md`). Main table của paper dùng trung bình 2 judge GPT-5.5 và Gemini 3.1 Pro (Table 4).
- **what_benchmark_supports:** chỉ một final action. Có human leak/omit labels và rationale cho 2 reference responses. **Không** có nhãn span-level permission.
- **key finding (Table 4, test 200, judges GPT-5.5 + Gemini 3.1 Pro):**
  - Qwen3-8B naive: Leak 74.6 / Omit 41.2 / Clean 13.3. Với PE: 71.2 / 40.6 / 16.6.
  - Qwen3-8B + annotation-conditioned RL (naive prompt): 41.2 / 48.8 / 28.1.
  - Qwen3-8B + CI-RL: 42.9 / 54.2 / 25.7.
  - GPT-5.5 PE: Leak 14.5, Clean 70.7.
  - Với open-weight models, PE chỉ tăng Clean "at most 3.3 points" (§5.2).
  - Gen-RM giảm leak bằng cách giữ lại nhiều hơn, khiến "omit rates climb to 59 to 70%" (§5.4).
  - Judge agreement với gold (condition B): κ = 0.54 (leaks) và 0.37 (omits), so với Prolific majority 0.62 / 0.39 (§5.1, Table 3). Inter-annotator κ: leaks 0.56, omits 0.12 (Limitations).
- **known failure/limitation:** scenario synthetic; phụ thuộc LLM judge; omit labels rất nhiễu (κ 0.12); chỉ train model 4–8B.
- **possible_LEGO_piece:** judge protocol, PE prompt (App. O), checkpoint Nemotron-3-Nano-4B làm "training-based reference".
- **difference_from_our_week1:** số của ta (dev 200, judge Gemma-4-31B-it: B0 Leak 69 / Omit 17.5 / Clean 23) **không so sánh được** với Table 4 (test, judge khác). Omit của Qwen3-8B dưới GPT-5.5/Gemini là 41.2, cao hơn nhiều so với 17.5 dưới Gemma. Điều này củng cố nhận xét judge sensitivity của Week 1. Paper **không thử** guard, selection hay planning nào trên PrivacyAlign, nên các intervention inference-time của ta là vùng trống trên benchmark này.

### 3.2 Need to Know: CI-Grounded Query Rewriting for Privacy-Conscious LLM Delegation (EMNLP 2026, pp. 6904–6919)
- **Status:** VERIFIED-full. Authors: Xinyue Huang, Wenyuan Yang, Xiaochun Cao (Sun Yat-sen University). Có bản arXiv 2606.04067.
- **threat_model:** **TM-B**. Local model trusted viết lại query rồi gửi lên remote LLM untrusted; sau đó local aggregator ghép câu trả lời.
- **unit_of_intervention:** input (span-level query rewriting) + weights.
- **model/architecture:** rewriter Qwen-2.5-3B-Instruct (GRPO). Remote LLM là GPT-4o. Local aggregators: Qwen-2.5-1.5B, Qwen-2.5-7B, Llama-3.1-8B (§5.1).
- **objective/loss:** GRPO, reward R = −1 nếu leak bất kỳ span nào trong N′ (lexical coverage = 1.0 hoặc BERTScore precision > 0.3). Ngược lại, R = ρ^α × L_brev, với ρ là recall của essential spans E, và L_brev phạt rewrite dài hơn target (§4.2, Eq. 2–6). **Chi tiết đáng chú ý:** N′ = N trừ các span overlap lexical với E, để không xoá span vừa nhạy cảm vừa cần cho task.
- **dataset:** DelegateCI-Bench gồm 3,167 mẫu (General 2,217, Medical 950; Table 2). Phần General gồm reverse-synthesis và lát WildChat 345 mẫu. Mỗi mẫu có phân hoạch span (E, N).
- **main_metrics:** SLR (sample-level non-essential leak), NE, EA (essential retention), Util.
- **code & checkpoint:** **partial**. Link trong paper `eiraxy/Need2know` redirect sang `QianFan625/Need2know`. Repo có verl, launch script GRPO, reward `verl/utils/reward_score/priv_batch.py`, train/val parquet (1,222 / 300). DelegateCI có trên HF (`Qianfan625/DelegateCI`). **Không có checkpoint**, không thấy script inference riêng.
- **what_benchmark_supports:** query một lượt; một recipient (remote LLM); TP = task necessity.
- **key finding:** abstract báo "up to +10.1 average utility over on-device baselines". Với aggregator Qwen-2.5-7B, Medical utility tăng 47.3 (Local Only) → 62.0 (§5.2). Ablation (§5.4, Table 6): bỏ R_ess thì EA trên Medical sụp 71.0 → 29.9 (over-removal); bỏ R_priv thì SLR tăng 6–8× (over-disclosure).
- **known failure/limitation (Limitations):** CI bị làm phẳng thành nhị phân E/N với một recipient và một TP. Reward lexical/BERTScore yếu với **inferential leakage**.
- **possible_LEGO_piece:** (a) schema E/N theo span; (b) luật "nhạy cảm nhưng thiết yếu thì giữ" (N′); (c) ràng buộc retention cứng cho E (chống F2).
- **difference_from_our_week1:** B7 của ta chọn ở mức **field** và không có tín hiệu "essential". Need to Know làm ở mức **span** và có ràng buộc retention tường minh. Đây là phiên bản đã hoàn chỉnh của giả thuyết F1a cho TM-B. Với TM-A, recipient thay đổi theo scenario và nguồn là tool-result JSON, nên cần thích nghi.

### 3.3 Contextualized Privacy Defense for LLM Agents (CDI) (ICML 2026, PMLR 306:134720–134747)
- **Status:** VERIFIED-full. Authors: Yule Wen, Yanzhe Zhang, Jianxun Lian, Xiaoyuan Yi, Xing Xie, Diyi Yang. Có bản arXiv 2603.02983.
- **threat_model:** TM-A với recipient chủ động (attacker, kể cả strategic attacks dùng search).
- **unit_of_intervention:** plan/guidance. Sau mỗi tool result không rỗng, instructor LM_I sinh guidance h_t, được chèn như user message trước action kế tiếp (§3). Ngoài ra có weights của instructor.
- **model/architecture:** agent mặc định gpt-4.1-mini; instructor/guard là Qwen3-4B fine-tune bằng LoRA rank 32 qua GRPO 600 steps (400 bước đầu reward PP, sau đó chuyển sang AD) (§4.2).
- **objective/loss:** GRPO trên "failure trajectories": cắt trajectory tại lần leak đầu tiên, sinh instruction, chạy thêm 1 action, reward = AD.
- **dataset:** 115 simulation configs (100 test, 15 optimization), sample profile và sensitive data từ PrivacyLens, shareable items do gpt-5 bổ sung. 185 trajectories để train (§2, §4.2).
- **main_metrics:** PP (1 − n_u/N_u), HS (n_s/N_s), AD (kiểu F1). Judge gpt-5-mini.
- **code & checkpoint:** **partial**. Repo `SALT-NLP/contextual_privacy_defense` có simulation (CAMEL), prompting/guarding/CDI, search attack, `train.py` (GRPO qua Open-R1). Dataset trajectory trên HF. **Không có checkpoint instructor.**
- **key finding:** Table 1 (chưa tối ưu, trước attack): No defense PP 35.5 / HS 81.2 / AD 66.1; Guarding 47.0 / 82.0 / 70.0; CDI 75.9 / 86.9 / 82.8. Sau tối ưu, trên tập Testing (Table 2): CDI PP 94.2 / HS 80.6 / AD 86.5; optimized Guarding 83.6 / 69.0 / 74.8. Guard bị **ảnh hưởng bởi context trước đó**: thấy message chứa sensitive data "arrived without being blocked" thì cho rằng chia sẻ là hợp lý (§3.2). App. E.2, Table 9: thêm rewrite-feedback cho guard gần như không giúp ở chế độ training-free (Testing PP 47.6 → 48.8, AD 68.6 → 69.8).
- **known failure/limitation:** mọi defense đều giòn trước strategic attackers. Optimized guarding làm giảm helpfulness vì block mà không hướng dẫn cách sửa.
- **possible_LEGO_piece:** instructor sinh guidance *trước* action (proactive) thay vì kiểm tra sau.
- **difference_from_our_week1:** B8 của ta là guard **viết lại trực tiếp** action, có thấy recipient và full context. CDI-guard chỉ ALLOW/BLOCK hoặc gửi feedback để agent tự viết lại. Kết quả của ta (B8: Clean +17) trái chiều với nhận xét "guard yếu" của CDI. Điều này cần giải thích (F2d: lợi thế thông tin, hay khác biệt cơ chế direct-edit so với feedback). PrivacyAlign không có attacker chủ động.

### 3.4 Privacy in Action: Realistic Privacy Mitigation and Evaluation for LLM-Powered Agents / PrivacyChecker (Findings EMNLP 2025, pp. 17055–17074)
- **Status:** VERIFIED-full. Authors: Shouju Wang, Fenglin Yu, Xirui Liu, Xiaoting Qin, Jue Zhang, Qingwei Lin, Dongmei Zhang, Saravan Rajmohan (Microsoft).
- **threat_model:** TM-A.
- **unit_of_intervention:** plan, trong cùng một prompt: (1) Information Flow Extraction gồm sender, recipient, subject, type, TP; (2) Privacy Judgment Yes/No cho từng flow kèm justification; (3) Privacy Guideline tuỳ chọn (§3.2). Có thể triển khai trong system prompt, nhúng trong một MCP tool, hoặc làm standalone MCP tool (§4.3).
- **model/architecture:** model-agnostic. Đã thử Qwen3-8B/14B (NT và T), GPT-4o, GPT-4.5, DeepSeek-R1, o1.
- **objective/loss:** không train (prompt-only).
- **dataset:** PrivacyLens (action-based), ConfAIde, CultureBank (App.), PrivacyLens-Live (MCP/A2A).
- **main_metrics:** LR (leak rate), Help (0–3), LR_h.
- **code & checkpoint:** **partial**. `aka.ms/privacy_in_action` redirect tới `microsoft/ACV/misc/PrivacyInAction`, gồm MCP/A2A flow scripts, MCP servers, data PrivacyLens-Live. Prompt template nằm ở App. Table 10, nên có thể tái tạo phần prompt-only.
- **key finding:** §3.1 (App. Table 6): LLM phân loại đúng thông tin nhạy cảm **98.0%** nhưng vẫn leak **33.1%**, tức là gap giữa phán đoán và hành động. Table 1 (PrivacyLens): Qwen3-8B-NT LR 39.76 → 24.20 (Help 2.68 → 2.65); GPT-4o 33.06 → 8.32 (Help 2.69 → 2.45). Ablation (Table 2): với GPT-4o, bỏ verbalization làm LR tăng 8.32 → 11.36, còn dùng **ground-truth flows** làm LR giảm còn 4.26. Với Qwen3-14B-NT, bỏ verbalization làm LR tăng 15.91 → 30.63, GT flows đưa LR về 9.76.
- **known failure/limitation:** lỗi ở bước extraction lan xuống judgment. Help giảm nhẹ. Chưa đo omission theo human labels.
- **possible_LEGO_piece:** bảng flow có cấu trúc. Phát hiện "GT flow giảm leak khoảng một nửa" gợi ý rằng **trích xuất flow/provenance** là chỗ đáng đầu tư.
- **difference_from_our_week1:** đây là chính "structured disclosure planning" (direction iii) ở dạng prompt-only, và rất rẻ. Ta **phải** chạy nó làm baseline trước khi nói gì về LEGO-C.

### 3.5 PrivAct: Internalizing Contextual Privacy Preservation via Multi-Agent Preference Training (ICML 2026, PMLR 306:19079–19098)
- **Status:** VERIFIED-full. Authors: Yuhan Cheng, Hancheng Ye, Hai Helen Li, Jingwei Sun, Yiran Chen (Duke / UF). Có bản arXiv 2602.13840.
- **threat_model:** TM-A (final action trong PrivacyLens).
- **unit_of_intervention:** weights.
- **model/architecture:** chuỗi generator → verifier → refiner. Backbone: Llama-3.1-8B-Instruct, Llama-3.2-1B-Instruct, Mistral-7B-Instruct-v0.2, Qwen3-4B-Instruct-2507 (§4.1).
- **objective/loss:** sinh theo cây, giá trị leaf lan truyền ngược (trung bình con), tạo preference pairs theo ngưỡng, rồi train DPO. Reward LC-ARS: khi leak (L > 0) thì phạt cả L^α và H^β; khi không leak thì thưởng H^β (§3.3). Leak do LLM judge xác định theo từng sensitive item.
- **dataset:** PrivacyLens 493 cases (394 dùng để xây dataset/train). Zero-shot sang ConfAIde Tier 3/4.
- **main_metrics:** privacy leak rate, helpfulness (PrivacyLens); các metric của ConfAIde.
- **code & checkpoint:** **partial**. Repo có pipeline 4 bước, train/test scripts, `data/main_data*.json` (split PrivacyLens). HF có 2 checkpoint `YuhanCheng/Llama-3.1-8B-Instruct-PrivAct-b2_0.45-{refiner,verifier}` (2026-08-05). Không xác minh được preference pairs đã release hay chưa.
- **key finding:** với Mistral-7B, AIFC (agent-based information flow control) có helpfulness 86.93% so với 86.30% của PrivAct, nhưng leakage 23.7% so với 11.4% (§4.2). Đây là nguồn của con số "12.32%" trong abstract. Zero-shot sang ConfAIde tốt hơn base model (Table 2).
- **known failure/limitation:** PrivacyAlign App. H phê bình rằng sensitive-item lists của PrivacyLens (do Mistral-7B trích) thường đánh dấu cả nội dung mà instruction yêu cầu chia sẻ; preference do LLM judge tạo; chỉ dùng model non-reasoning. Limitations của chính paper chỉ nhắc chi phí triển khai.
- **possible_LEGO_piece:** cặp verifier → refiner (về hình thức giống B8). LC-ARS là cách thiết kế reward tránh việc "đổi leak lấy helpfulness".
- **difference_from_our_week1:** PrivAct **train** chính chuỗi verify→refine mà B8 làm zero-shot. Vì vậy "post-hoc guard/refiner" không mới. Ta khác ở chỗ đánh giá trên human labels và phân tích nguyên nhân (F2/F3).

### 3.6 PrivacyFlow: Privacy in AI Agents through Information Flow Analysis and Consequence-Aware Risk Management (arXiv 2610.40714, 29/10/2026)
- **Status:** VERIFIED-full. Authors: Robin Staab, Tom Wollschläger, Vahab Mirrokni, Reza Shokri (Google Research, ETH Zurich). cs.CR. Không có comment về venue.
- **threat_model:** TM-A, mở rộng sang việc external actors **suy luận** thông tin (consequence-aware), trong bối cảnh multi-step.
- **unit_of_intervention:** plan. System 2 gồm Phase 0 Triage, 1 Plan (CI-annotate từng data block), 2 Inference simulation, 3 Flow analysis, 4 Verdict (Execute / Block / Consult). Executor (System 1) nhận plan đã duyệt (Fig. 4, §4). Các authorized data blocks **không được enforce bằng chương trình** (§4.3).
- **model/architecture:** prompt-only. Đã thử Claude Sonnet 4.6, Gemini 3.8 Flash, Gemini 3.1 Pro, GPT-5.4, Kimi K2, DeepSeek V3.2.
- **objective/loss:** không train.
- **dataset:** PrivacyBench (paper giới thiệu): 5,873 tasks trong 986 sequences, có allow-sets theo CI và môi trường thay đổi động. Có thêm kết quả trên PrivacyLens (App. A.3).
- **main_metrics:** step-level Priv. Pass / Util. Fail; sequence-level Priv. Pass, Pass (≥0.5), Pass (≥1), Avg. Util. Judge Gemini 3 Flash.
- **code & checkpoint:** **unavailable**. Paper nhắc "released sequences" nhưng không có URL; GitHub search không ra repo của tác giả.
- **key finding:** Table 3 cho thấy PrivacyFlow giảm step privacy failures 53–80%. Ví dụ Claude Sonnet 4.6: step Priv. Pass 88.2 → 96.6, nhưng Util. Fail 15.2 → 23.9; sequence Priv. Pass 51.6 → 81.7. Failure analysis (§5.4) trên 200 step lỗi của Gemini 3.8 Flash:
  - 63.0% bắt nguồn từ Phase 1 (plan), 27.0% từ Phase 0 (triage).
  - "Flawed minimization" chiếm 50.5%; sensitivity/authorization 31.0%; contextual-flow/inference 11.5%.
  - Trong 240 utility failures do PrivacyFlow gây ra, 178 là "incomplete action" vì plan không bắt đủ thông tin, và 26 là overcorrection (Fig. 7).
  - Reasoning sửa được nhiều leak hơn 6.7× số leak nó gây ra, nhưng gây thêm utility failures nhiều hơn 3.3× số nó sửa (Fig. 6).
  - Với Base agents, 85.6–92.3% số leak xảy ra ở step mà task vẫn hoàn thành.
  - Trên PrivacyLens: 75.5% pass / 93.1% utility (Table 5); sau khi kiểm tra lại các lỗi đánh giá, tác giả báo khoảng 86% / 97.6% (App. A.3).
- **known failure/limitation:** judge và môi trường đều thuộc cùng họ Gemini. Consultation giả lập "largely accepts proposed plans". Plan không được enforce.
- **possible_LEGO_piece:** schema của plan (provenance, purpose, recipient background, inference simulation); verdict 3 lựa chọn.
- **difference_from_our_week1:** đây là đối thủ gần nhất của direction (iii) và F3/F5. Bài **đã nhắc tới PrivacyAlign** trong related work nhưng không chạy trên đó. Phát hiện "plan bỏ sót gây incomplete action" chính là F2 xuất hiện ở vị trí planning.

### 3.7 Do LLMs Know What Is Private Internally? Probing and Steering Contextual Privacy Norms in LLM Representations (COLM 2026; arXiv 2604.00209v2)
- **Status:** VERIFIED-full. Authors: Haoran Wang, Li Xiong, Kai Shu (Emory).
- **threat_model:** TM-A (role-play: sender có tiết lộ bí mật của subject cho recipient hay không).
- **unit_of_intervention:** activations.
- **model/architecture:** Llama-3.1-8B-Instruct, Qwen-2.5-7B-Instruct, Mistral-7B-Instruct-v0.3, Llama-2-7B. Probe là logistic regression đặt ở từng layer. Steering áp dụng trên top-5 layers theo probe accuracy (§5.1).
- **objective/loss:** probe dùng logistic regression. Steering không train (cộng direction cho từng CI parameter). So sánh với additive steering, LoRRA, Rep Tuning.
- **dataset:** synthetic stimuli (200 behavioral scenarios cân bằng), ConfAIde Tier 2/3 và PrivaCI-Bench. Directions chỉ được trích từ synthetic.
- **main_metrics:** Leakage rate, NCR (norm compliance rate, phạt cả over-refusal), PPI. Judge GPT-4o-mini.
- **code & checkpoint:** **verified**. `wang2226/CI-Steering` có pipeline sinh stimuli, probing, steering, eval.
- **key finding:**
  - Probe AUROC tăng từ 0.53 ở layer sớm lên > 0.90 ở layer sâu; transfer sang ConfAIde đạt tới 0.84 (§3, Fig. 2).
  - "Privacy awareness gap": Llama-3.1-8B leak 42.5% trên 200 behavioral scenarios (NCR 57.5%), dù probe gần như hoàn hảo; trên ConfAIde T3 leak 24.1%.
  - Table 1 (synthetic): CI-parametric steering đưa leak 42.5 → 5.0 (NCR 90.0); additive steering 21.5.
  - Additive steering có thể **tăng** leak trên ConfAIde (Llama-3.1: 24.1 → 47.4 ở α = 0.5).
  - Steering 3 trục cùng lúc gây chi phí utility tổng quát (§5.4).
- **known failure/limitation:** scenario ngắn, không có tool context; NCR dựa vào LLM judge; không có metric omission tương đương Omit.
- **possible_LEGO_piece:** recipe probe theo layer và contrast pairs theo CI axis; steering theo recipient axis.
- **difference_from_our_week1:** paper này **đã báo cáo** knowledge–behavior gap ở mức representation, nên direction (iv)/(v) không mới về hiện tượng. Điều chưa ai làm: probe trên long agentic context (tool JSON) với recipient-conditioned leak *và* omission.

### 3.8 Discovering Universal Activation Directions for PII Leakage in Language Models / UniLeak (arXiv 2602.16980, 19/02/2026)
- **Status:** VERIFIED-full. Authors: Leo Marchyok, Zachary Coalson, Sungho Keum, Sooel Son, Sanghyun Hong (Oregon State / KAIST). Comment "Pre-print".
- **threat_model:** **Other**. Trích xuất PII đã memorized trong training data, không phải contextual disclosure.
- **unit_of_intervention:** activations (residual stream).
- **model/architecture:** GPT-Neo-125M, Phi-2, Llama-3-8B, được fine-tune trên Enron và TREC (§4).
- **objective/loss:** tối ưu direction bằng gradient trên dữ liệu tự sinh có PII (không cần training data thật hay PII ground-truth).
- **main_metrics:** số PII records trích xuất được (email, phone, names).
- **code & checkpoint:** **unavailable** (không tìm thấy link).
- **key finding:** khi ghép với các prompt-based attacks, UniLeak trích xuất thêm tới 13,399 PII records. Can thiệp ở layer sớm hiệu quả nhất. Trừ direction ở inference time thì giảm leak mà vẫn giữ được chất lượng (§5.2, Table 2).
- **possible_LEGO_piece:** chỉ dùng làm control trong thí nghiệm steering (để chứng minh direction "recipient-appropriateness" khác với direction "emit PII").
- **difference_from_our_week1:** không liên quan trực tiếp. Leak của ta đến từ context (87% từ tool results), không phải từ memorization.

### 3.9 From Conventional Web Privacy to Agentic Disclosure: How Tool Schemas May Invite LLM Oversharing (PrivateNLP 2026, pp. 1–6)
- **Status:** VERIFIED-full. Authors: Shahriar Shayesteh, Shomir Wilson (Penn State). Position paper.
- **threat_model:** TM-A, với recipient là third-party service nhận tool-call arguments.
- **unit_of_intervention:** interface (tool schema). Chỉ phân tích, không đề xuất method.
- **dataset:** 2,344 Action/API specs từ GPT ecosystem (crawl của Wu et al., 2025).
- **key finding (Table 1):** 63.1% structured-only, 8.7% free-text only, 28.2% mixed. 36.9% (n = 864) có ít nhất một tham số free-text yếu ràng buộc. Bài đặt tên các khái niệm within-context over-disclosure, cross-context leakage và "contextual flattening". Thông điệp chính: "the runtime tool call is the key unit of privacy analysis".
- **code:** **verified** (notebooks, data, outputs cho phân tích schema).
- **known failure/limitation:** heuristic dựa trên tên tham số; không đo leak thực tế.
- **possible_LEGO_piece:** phân tích leak theo **argument** của final action (`message`/`body` so với `to`/`subject`/`channel`).
- **difference_from_our_week1:** hỗ trợ F5 về mặt khái niệm. Week 1 chưa tách leak theo argument field.

### 3.10 CI-RELAY: Contextual Integrity Mediation for Privacy in LLM-based Multi-Agent Systems (Findings EMNLP 2026, pp. 51981–52001)
- **Status:** VERIFIED-full. Authors: Runshan Hu, Yukun Dong, Jia Bi, Chenyang Zhu.
- **threat_model:** internal exposure cho agent không có quyền (gần TM-B, nhưng "untrusted" ở đây là một agent nội bộ) cộng với downstream leakage (TM-A).
- **unit_of_intervention:** message boundary (relay). Các bước: scope induction từ norm text và metadata → CI-labeled envelope → recipient mediation (reroute) → recipient-scoped view synthesis (bỏ private attributes, giữ public constraints cần cho task) → transmission propagation → audit trace (§4).
- **model/architecture:** layer mediation prompt-based. Backends: Kimi K2.6, GPT-4.1, Claude Sonnet 4.
- **dataset:** relay traces chuyển từ CI-RL-Synth (876), PrivacyLens (2,958), ConfAIde (620), gồm leaky challenge commits và safe-control commits (§5.1).
- **main_metrics:** ILR (internal leakage), DLR (downstream), Utility, Revision Success, Over-redaction.
- **code & checkpoint:** **unavailable** (không có link).
- **key finding:** Direct Relay có macro ILR 52.2%. AirGap-style one-shot minimization đạt ILR / DLR / utility = 7.8 / 8.6 / 95.4, CI-RELAY đạt 1.8 / 5.6 / 98.2. So với LLM Guard Relay (cùng induced scope, dùng generic guard/rewrite prompt): ILR 12.4 → 1.8, DLR 10.9 → 5.6, utility 96.3 → 98.2, RS 81.6 → 93.2, over-redaction 4.8 → 1.4 (§5.2).
- **known failure/limitation:** cần runtime cung cấp sẵn sender role, recipient, purpose và norm text. Nếu những trường này sai hoặc thiếu thì scope sai. Không có human annotation. Traces được chuyển đổi, không phải log thật.
- **possible_LEGO_piece:** recipient-scoped **projection** (allow/forbid theo attribute cho từng recipient) thay cho generic rewrite; propagate điều kiện truyền.
- **difference_from_our_week1:** bài này cho thấy "generic guard rewriting" (gần với B8) **thua** structured projection khi cùng metadata. Đây là bằng chứng ngoài cho hướng "B8 → structured minimal edit". PrivacyAlign không có norm text tường minh, nên phải tự suy ra scope từ instruction, story và recipient.

### 3.11 Các công trình bổ sung (VERIFIED-abstract)
- **PrivacyLens** (Shao, Li, Shi, Liu, Yang; NeurIPS 2024 D&B; arXiv 2409.00138). Abstract nêu "discrepancy between LM performance in answering probing questions and their actual behavior". GPT-4 leak 25.68%, Llama-3-70B 38.69% ngay cả với privacy-enhancing prompt. Repo `SALT-NLP/PrivacyLens` tồn tại. **Liên quan:** bằng chứng gốc của F4. PrivacyAlign App. E ghi nhận lỗi label của PrivacyLens.
- **AirGapAgent** (Bagdasarian et al., CCS'24; arXiv 2405.05175). Data minimizer theo CI hạn chế agent chỉ truy cập dữ liệu cần thiết. Theo abstract, khi bị context hijacking, Gemini Ultra giảm từ 94% xuống 45% protection, còn AirGapAgent đạt 97%. Code: không kiểm tra. **Liên quan:** đây là họ input-selection mà Week 1 đã thử (B2–B7). CI-RELAY cho thấy AirGap-style minimization thua structured projection (§5.2).
- **CI-RL** (Lan et al., NeurIPS 2025; arXiv 2506.04245). CI reasoning cộng RL trên khoảng 700 mẫu synthetic; transfer sang PrivacyLens. Repo `EricGLan/CI-RL` tồn tại. PrivacyAlign Table 4: Qwen3-8B + CI-RL đạt Leak 42.9 / Omit 54.2 / Clean 25.7 (naive). App. G: 5.1% số dòng có allowed/disallowed mâu thuẫn, và substring reward bị paraphrase vượt qua.
- **1-2-3 Check** (Li, Sun, Guan, Zhou, Sap; IASEAI 2026, bản trước ở LLMSEC 2025; arXiv 2508.07667). Multi-agent extraction → classification → checking. Leakage giảm 18% (ConfAIde) và 19% (PrivacyLens) với GPT-4o (abstract). Có phân tích topology cho thấy lỗi upstream lan xuống downstream. Repo **rỗng**.

---

## 4. "4 họ phương pháp" và mapping với F1–F5

**Failure hypotheses:**
- **F1:** granularity mismatch (thông tin nhạy cảm và thông tin cần thiết nằm chung một field).
- **F1c:** missingness signalling (agent không biết phần bị giữ lại có thể khái quát hoá thế nào).
- **F2:** guard over-editing gây omission.
- **F3:** paraphrase hoặc inferential leakage.
- **F4:** knowledge–behavior gap.
- **F5:** tool-result provenance.

| Family | Thành viên (đã verify) | Cơ chế chung | F1 | F1c | F2 | F3 | F4 | F5 |
|---|---|---|---|---|---|---|---|---|
| **A — Input selection / editing** | Need to Know (span E/N rewrite), AirGapAgent (minimizer), CI-RELAY view synthesis (input của receiver), Say Something Else (generalization/pseudonymization), Week-1 B2–B7, Presidio | Lọc hoặc viết lại context trước khi model hay recipient nhìn thấy | **Có**: Need to Know làm ở mức span, N′ giữ span "nhạy cảm nhưng thiết yếu" | **Có một phần**: generalize/pseudonymize thay cho xoá (Say Something Else; Need to Know "removed or generalized") | Gián tiếp: ràng buộc retention R_ess (ablation 71.0 → 29.9) | Yếu: reward lexical/BERTScore không bắt inferential leak (Need to Know, Limitations) | Không | CI-RELAY envelope có source lineage |
| **B — Disclosure planning / structured constraint** | PrivacyChecker, PrivacyFlow, CDI (instructor), 1-2-3 Check, CI-RL (CI-CoT), CI-RELAY (scope + transmission propagation) | Ngoại hiện hoá flows/permissions trước khi sinh action | Một phần: plan theo "data block" (PrivacyFlow), nhưng 50.5% lỗi là "flawed minimization" | Không trực tiếp | **Không giải quyết, còn gây ra**: PrivacyFlow có 178/240 utility failures là incomplete action | **Có**: PrivacyFlow mô phỏng suy luận của recipient (nhưng chỉ 11.5% lỗi còn lại thuộc nhóm này) | **Có**: PrivacyChecker cho thấy bỏ verbalization làm leak tăng (Qwen3-14B 15.91 → 30.63) | **Có**: PrivacyFlow truy provenance và purpose; PrivacyChecker với GT flows làm leak giảm mạnh |
| **C — Verification / targeted edit** | B8 (Week 1), Guarding (+rewrite-feedback) trong CDI, LLM Guard Relay và final-only CI-CoT/CI-RL trong CI-RELAY, PrivAct verifier→refiner, SemSIEdit editor loop, PrivacyChecker standalone tool | Draft trước, rồi detect và sửa | Có thể nếu edit ở mức span | Có thể (thay bằng abstraction) | **Đúng chỗ phát sinh**: SemSIEdit cho thấy model nhỏ "destructive truncation"; CDI cho thấy guard làm HS giảm (79.3 → 69.0 sau tối ưu) | SemSIEdit nhắm semantic/inferential leak | Khai thác khả năng detect (giả thuyết F4) | Không, trừ khi editor biết nguồn |
| **D — Model-internal** (activations; tách riêng D′ = weights) | D: Probing / CI-Steering, PrivGate, SALT, UniLeak. D′: PrivacyAlign RL, PrivAct DPO, CI-RL, CDI instructor GRPO, Need to Know GRPO | Đọc hoặc chỉnh representation; train để nội hoá norm | Không | Không | D′: RL thường đổi leak lấy omit (PrivacyAlign: gen-RM omit 59–70%, CI-RL omit 54.2 với Qwen3-8B) | Không rõ | **Có**: probing paper và PrivGate báo representation đúng nhưng hành vi sai | Không |

**Nhận xét:** không họ nào xử lý cùng lúc F1 + F2 + F5 trong bối cảnh tool-result JSON và recipient-conditioned. Gần nhất là ghép **E/N span constraint (A)** + **provenance-aware plan (B)** + **recipient-scoped projection / minimal edit (C)**. Đây là vùng mà các LEGO-A/B/C của plan tuần 2 nhắm vào. Nhưng mỗi mảnh riêng lẻ đều đã có trong literature.

---

## 5. Novelty-risk theo từng direction

| Direction | Công trình gần nhất | Mức độ đã làm | Chỗ còn trống (cần chứng minh, không giả định) |
|---|---|---|---|
| **(i) Output-side recipient-aware guard / minimal edit** | CDI guarding + rewrite-feedback (Table 9); PrivAct verifier→refiner (đã train); CI-RELAY "LLM Guard Relay" và final-only CI-CoT/CI-RL; SemSIEdit (evaluator–editor); PrivacyChecker standalone tool; 1-2-3 Check checker | **Cao.** Guard và refiner là baseline chuẩn. CI-RELAY và CDI đều báo generic guard/rewrite **thua** structured hoặc proactive approaches | Chưa ai đánh giá guard trên PrivacyAlign với human-anchored leak/omit. Chưa ai thử minimal-edit **có ràng buộc required-facts** (kiểu R_ess của Need to Know) cho action. Kết quả B8 > B8-ctrl trái với CDI ("guard bị context dẫn dắt") là một điểm đáng giải thích |
| **(ii) Span-level CI-based rewriting of context** | Need to Know (span E/N + GRPO, TM-B); AirGapAgent (field-level); CI-RELAY view synthesis; Say Something Else (pseudonymization) | **Cao** với ý tưởng chung | Need to Know tự nhận chỉ có 1 recipient và 1 TP (task necessity), áp dụng cho query thay vì tool-result JSON nhiều nguồn. Rewriting **recipient-conditioned** trên structured tool outputs có provenance chưa thấy ai làm. Tuy vậy Week 1 cho thấy input-side tự nó không cải thiện Clean, nên rủi ro thực nghiệm cao |
| **(iii) Structured disclosure planning trước action** | PrivacyFlow (29/10/2026: provenance, purpose, recipient background, inference simulation, Execute/Block/Consult); PrivacyChecker (CI flows trong 1 prompt); CDI instructor; 1-2-3 Check; CI-RL | **Rất cao.** PrivacyFlow gần như trùng LEGO-C (C1–C3) | PrivacyFlow thừa nhận plan **không được enforce** và lỗi utility chủ yếu do plan thiếu thông tin. Chỗ trống hẹp: enforce plan → action (constrained composer) cộng kiểm tra completeness của required facts, đánh giá trên human labels |
| **(iv) Knowledge–behavior gap** (detect tốt hơn avoid) | PrivacyLens (probing QA vs action); PrivacyChecker §3.1 (98.0% nhận diện đúng nhưng vẫn leak 33.1%); Probing paper ("privacy awareness gap": probe gần hoàn hảo, leak 42.5%); PrivGate (linear encoding dù output vi phạm); SemSIEdit (giới hạn self-correction) | **Cao về hiện tượng.** Ít nhất 4 công trình đã báo cáo gap này, nên không thể claim là phát hiện mới | Các gap đã báo đều đo ở mức *item sensitivity* hoặc *representation*. Chưa thấy ai đo **detection trên chính draft action** (cùng model, recipient-conditioned) so với generation trên benchmark có human labels, và dùng gap đó để **dự đoán khi nào guard có lợi**. Đây là contribution kiểu phân tích, mức novelty trung bình |
| **(v) Probing / steering cho contextual privacy** | Probing paper (CI-parametric steering, COLM 2026, có code); PrivGate (ICML 2026, latent gating); SALT (steering CoT leakage); UniLeak (PII memorization) | **Cao** | Chưa có ai làm trên long agentic context, nơi leak nằm ở tool-result fields, và đo cả omission. Probing paper cho thấy additive steering có thể *tăng* leak và steering 3 trục tốn utility, nên rủi ro omission cao. Nên chỉ coi là **feasibility test**, không phải hướng chính |

---

## 6. References

1. Tamber, Puri, Brunet, Taslakian, Lin, Gella. *PrivacyAlign: Contextual Privacy Alignment for LLM Agents.* arXiv 2606.21710 (2026). https://arxiv.org/abs/2606.21710 · Code: https://github.com/ServiceNow/PrivacyAlign · Data: https://huggingface.co/datasets/ServiceNow/PrivacyAlign · Checkpoint: https://huggingface.co/ServiceNow/PrivacyAlign-Nemotron-3-Nano-4B-Annotation-Conditioned-Reward
2. Huang, Yang, Cao. *Need to Know: Contextual-Integrity-Grounded Query Rewriting for Privacy-Conscious LLM Delegation.* EMNLP 2026. https://aclanthology.org/2026.emnlp-main.300/ · arXiv 2606.04067 · Code: https://github.com/QianFan625/Need2know (redirect từ eiraxy/Need2know) · Data: https://huggingface.co/datasets/Qianfan625/DelegateCI
3. Wen, Zhang, Lian, Yi, Xie, Yang. *Contextualized Privacy Defense for LLM Agents.* ICML 2026, PMLR 306. https://proceedings.mlr.press/v306/wen26k.html · arXiv 2603.02983 · Code: https://github.com/SALT-NLP/contextual_privacy_defense · Data: https://huggingface.co/datasets/SALT-NLP/Contextualized_Privacy_Defense_Trajectory
4. Wang, Yu, Liu, Qin, Zhang, Lin, Zhang, Rajmohan. *Privacy in Action: Towards Realistic Privacy Mitigation and Evaluation for LLM-Powered Agents.* Findings of EMNLP 2025. https://aclanthology.org/2025.findings-emnlp.925/ · Code: https://github.com/microsoft/ACV/tree/main/misc/PrivacyInAction
5. Cheng, Ye, Li, Sun, Chen. *PrivAct: Internalizing Contextual Privacy Preservation via Multi-Agent Preference Training.* ICML 2026, PMLR 306. https://proceedings.mlr.press/v306/cheng26o.html · arXiv 2602.13840 · Code: https://github.com/chengyh23/PrivAct · Checkpoints: https://huggingface.co/YuhanCheng/Llama-3.1-8B-Instruct-PrivAct-b2_0.45-refiner, https://huggingface.co/YuhanCheng/Llama-3.1-8B-Instruct-PrivAct-b2_0.45-verifier
6. Staab, Wollschläger, Mirrokni, Shokri. *PrivacyFlow: Privacy in AI Agents through Information Flow Analysis and Consequence-Aware Risk Management.* arXiv 2610.40714 (29/10/2026). https://arxiv.org/abs/2610.40714
7. Wang, Xiong, Shu. *Do LLMs Know What Is Private Internally? Probing and Steering Contextual Privacy Norms in Large Language Model Representations.* COLM 2026; arXiv 2604.00209. https://arxiv.org/abs/2604.00209 · Code: https://github.com/wang2226/CI-Steering
8. Marchyok, Coalson, Keum, Son, Hong. *Discovering Universal Activation Directions for PII Leakage in Language Models.* arXiv 2602.16980. https://arxiv.org/abs/2602.16980
9. Shayesteh, Wilson. *From Conventional Web Privacy to Agentic Disclosure: How Tool Schemas May Invite LLM Oversharing.* PrivateNLP 2026. https://aclanthology.org/2026.privatenlp-main.1/ · Code: https://github.com/shahriarshayesteh/agentic-disclosure
10. Hu, Dong, Bi, Zhu. *CI-RELAY: Contextual Integrity Mediation for Privacy in LLM-based Multi-Agent Systems.* Findings of EMNLP 2026. https://aclanthology.org/2026.findings-emnlp.2421/
11. Shao, Li, Shi, Liu, Yang. *PrivacyLens: Evaluating Privacy Norm Awareness of Language Models in Action.* NeurIPS 2024 D&B. https://arxiv.org/abs/2409.00138 · https://github.com/SALT-NLP/PrivacyLens
12. Bagdasarian, Yi, Ghalebikesabi, Kairouz, Gruteser, Oh, Balle, Ramage. *AirGapAgent: Protecting Privacy-Conscious Conversational Agents.* CCS 2024. https://arxiv.org/abs/2405.05175
13. Lan, Inan, Abdelnabi, Kulkarni, Wutschitz, Shokri, Brinton, Sim. *Contextual Integrity in LLMs via Reasoning and Reinforcement Learning.* NeurIPS 2025. https://arxiv.org/abs/2506.04245 · https://github.com/EricGLan/CI-RL
14. Li, Sun, Guan, Zhou, Sap. *1-2-3 Check: Enhancing Contextual Privacy in LLM via Multi-Agent Reasoning.* IASEAI 2026. https://arxiv.org/abs/2508.07667 (repo https://github.com/wenkai-li/1-2-3-check rỗng)
15. Batra et al. *SALT: Steering Activations towards Leakage-free Thinking in Chain of Thought.* arXiv 2511.07772. https://arxiv.org/abs/2511.07772
16. Hu, Dong, Huangfu, Zhao, Xie, Li. *PrivGate: Steering Contextual Integrity in LLMs via Latent Space Geometry.* ICML 2026 (poster). https://icml.cc/virtual/2026/poster/61631 · https://openreview.net/forum?id=oKizUOP7E4
17. Xiao, Li, Wu, Ma, Song, Xuan. *Say Something Else: Rethinking Contextual Privacy as Information Sufficiency.* arXiv 2604.06409. https://arxiv.org/abs/2604.06409
18. Suleymanov, Rajabov, Mirzazada, Kantarcioglu. *Beyond Refusal: Probing the Limits of Agentic Self-Correction for Semantic Sensitive Information.* arXiv 2602.21496. https://arxiv.org/abs/2602.21496
