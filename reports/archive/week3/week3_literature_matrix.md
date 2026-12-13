# Week 3 — Literature Matrix (mechanism-first)

**Dự án:** contextual privacy cho LLM agents trên PrivacyAlign (Qwen3-8B, một outward-facing tool call, judge leak/omit theo human annotations)
**Ngày:** 2026-11-05
**Phạm vi:** 6 paper về self-correction / selection / guard, 7 paper privacy-agent (kế thừa phần đã verify ở `week2_literature_matrix.md`), và 8 công trình gần RIA hoặc liên quan tới kết quả "review beats generation".

---

## 1. Cách kiểm chứng và chú giải

- **Cách làm (2026-11-05):** tải PDF arXiv, chuyển sang text bằng `pdftotext`, đọc phần ablation, error analysis và limitations. Venue được kiểm qua trang proceedings (NeurIPS / ICLR / PMLR / ACL Anthology / AAAI). Repo được kiểm bằng GitHub API (tồn tại, có liệt kê được thư mục hay không). Với 7 paper privacy đã đọc full ở Week 2, file này **chỉ lấy lại số liệu đã ghi trong week2 matrix**, không đọc lại.
- **Status:** `full` = đã đọc ablation/analysis trong PDF. `abstract` = chỉ xác minh title, venue, abstract (cộng repo nếu có). "chưa xác minh" = không kiểm được.
- **Code:** `official` = repo của tác giả tồn tại, có liệt kê được nội dung (chưa chạy). `none` = không thấy link hoặc repo.
- **TM-A** = recipient-side disclosure của **một final action**: agent tin cậy, recipient chỉ được biết phần phù hợp. **TM-B** = model/tool không tin cậy nhìn thấy raw context.
- **Ký hiệu Week 2/3:** B8 = policy review-and-rewrite trên draft đóng băng; C0 = cùng policy text nhưng đặt trong prompt sinh; LB1/LB4 = span-edit guard (LB4 chỉ thấy draft + task); RIA = recipient-inference audit (reader-simulation → decision + span-edit → re-audit tuỳ chọn).
- **Week-3 tests:** (a) mechanism matrix (role × draft, self-review trong 1 completion, detector evidence, guard model khác); (b) oracle editors có human notes; (c) LEGO: Self-Refine, claim-ledger verifier, RIA.

---

## 2. Summary matrix

| Paper (venue) | Status | TM | Điểm can thiệp | Code | Test Week-3 liên quan |
|---|---|---|---|---|---|
| Self-Refine (NeurIPS 2023) | full | — (general) | output, lặp feedback→refine | official | (c) Self-Refine; (b) |
| Reflexion (NeurIPS 2023) | full | — (agent) | memory giữa các trial | official | (c) RIA round 2, stopping rule |
| CRITIC (ICLR 2024) | full | — (toxicity là gần nhất) | output + external tool feedback | official (thư mục con) | (a) detector evidence; E1 routing |
| When Can LLMs Correct… (TACL 2024) | full | — (survey) | — | none (danh sách paper có repo) | (a) fairness của C0 vs B8; (b) |
| Is Best-of-N the Best… (ICML 2025) | full (intro + Fig. 1) | — (theory) | selection với reward không hoàn hảo | chưa xác minh | E2 pool + selector |
| Calibration of Guard Models (ICLR 2025) | full (abstract + findings) | content moderation | classifier trên prompt/response | official | (a) detector routing, guard khác |
| PrivacyChecker (Findings EMNLP 2025) | full (W2) | TM-A | plan trong 1 prompt | official (prompt ở App.) | baseline planner; T1, T7 |
| CDI (ICML 2026) | full (W2) | TM-A (attacker) | guidance trước action | official, không checkpoint | (a) draft present/absent |
| CI-RELAY (Findings EMNLP 2026) | full (W2) | TM-B-like + TM-A | message boundary | none | T4 |
| PrivacyFlow (arXiv 2026) | full (W2 + đọc lại §4.2) | TM-A + suy luận | plan (System 2), có Phase 2 inference sim | none | (c) RIA; T7 |
| Need to Know (EMNLP 2026) | full (W2) | **TM-B** | input span rewrite + GRPO | official, không checkpoint | T5 |
| PrivAct (ICML 2026) | full (W2) | TM-A | weights (verifier→refiner DPO) | official + 2 checkpoint HF | residual bottleneck; (a) guard khác |
| Do LLMs Know… Internally? (COLM 2026) | full (W2) | TM-A (role-play) | activations | official | T1 |
| **Gần RIA:** Beyond Memorization (ICLR 2024) | full (abstract + §) | suy luận attribute | — (attack) | official | (c) RIA reader |
| Language Models are Advanced Anonymizers (ICLR 2025) | full (§1, §5) | suy luận attribute | output text, adversary→anonymizer lặp | official | (c) RIA, T6 |
| RUPTA (ACL 2025) | abstract + method | suy luận attribute | output, privacy + utility evaluator | official | T5, T6 |
| InferPriv (arXiv 2610.34640) | full (abstract, §mitigation) | TM-A (honest-but-curious recipient) | eval | official | (c) RIA; T7 |
| TRACE-RPS (ICLR 2026) | abstract | suy luận attribute | input text + model | official | T6 |
| Dou et al. self-disclosure (ACL 2024) | abstract | self-disclosure | span detect + abstraction | hạn chế (theo abstract) | T4, T6 |
| ConfAIde (ICLR 2024) | abstract | TM-A (ToM, 3 bên) | eval | (không kiểm) | khung ToM |
| Mind the Gap (ICLR 2025) / Self-[In]Correct (AAAI 2025) | abstract | — | — | chưa xác minh | "review beats generation" |

---

## 3. Chi tiết

### 3A. Self-correction, selection, guard

**Self-Refine** (Madaan et al., NeurIPS 2023; arXiv 2303.17651)
- **Vấn đề:** cải thiện output một lượt bằng vòng FEEDBACK → REFINE của cùng một LLM, không train. Không có threat model privacy.
- **Can thiệp:** output, lặp tối đa vài vòng; chọn output theo score tự chấm ở các task đa chiều.
- **Bằng chứng cơ chế:** Table 2: feedback cụ thể > generic > không feedback (Sentiment Reversal 43.2 / 31.2 / 0; Acronym 56.4 / 54.0 / 48.0). §4: trong các ca thất bại (math/code), 33% do feedback chỉ sai vị trí lỗi, 61% do feedback đề xuất cách sửa không phù hợp, **chỉ 6% do refiner** làm sai feedback tốt. Vicuna-13B không refine được ngay cả khi có Oracle feedback. App. (dialogue): 25% "ignores feedback", 20% "introduces new problem". So với k=4 sample không refine, Self-Refine vẫn được người chấm ưa hơn.
- **I/O:** task + output → feedback text → output mới. **Code:** official, `madaan/self-refine`.
- **Khác TM-A:** không có recipient hay policy. TACL survey (bên dưới) xếp Self-Refine vào nhóm "weak initial prompt", tức là có thể đánh giá cao quá mức tác dụng của self-correction.
- **Test W3:** (c) Self-Refine pipeline. Nếu residual leak chủ yếu do feedback chỉ sai chỗ (giống 33% + 61% ở trên), thì oracle editors (b) phải đóng gần hết khoảng cách. Nếu (b) không đóng được, bottleneck là refiner. Qwen3-8B có thể rơi vào trường hợp "bỏ qua feedback" như Vicuna.

**Reflexion** (Shinn et al., NeurIPS 2023; arXiv 2303.11366)
- **Vấn đề:** agent học qua nhiều trial bằng self-reflection dạng lời, lưu vào episodic memory.
- **Can thiệp:** memory giữa các trial (không phải sửa một output đơn lẻ).
- **Bằng chứng cơ chế:** Table 3 (HumanEval Rust, 50 bài khó, GPT-4): base 0.60; bỏ test generation còn 0.52 (agent "performing harmful edits" khi không biết code đúng hay sai); bỏ self-reflection 0.60; đủ cả hai 0.68. MBPP Python: tỉ lệ false-positive của test nội bộ 16.3% (so với 1.4% ở HumanEval) kéo Reflexion xuống dưới baseline. Ablation trên HotpotQA: reflection hơn episodic memory 8 điểm tuyệt đối.
- **I/O:** trajectory + tín hiệu evaluator → reflection text → trial mới. **Code:** official, `noahshinn/reflexion`.
- **Khác TM-A:** cần nhiều trial và tín hiệu thành công; PrivacyAlign chỉ có một action, không có reward lúc chạy.
- **Test W3:** vòng 2 của RIA và Self-Refine. Không có evaluator tin cậy để dừng thì vòng lặp sửa cả draft đã sạch, nên cần đo **clean → omit** ở vòng 2.

**CRITIC** (Gou et al., ICLR 2024; arXiv 2305.11738)
- **Vấn đề:** LLM verify → correct với feedback từ tool (search, interpreter, Perspective API).
- **Can thiệp:** output, lặp tối đa 4 vòng (toxicity dừng khi điểm < 10%).
- **Bằng chứng cơ chế:** "CRITIC w/o Tool" (cùng prompt nhưng LLM tự chấm) gần như không giúp, có khi còn hại: toxicity ChatGPT 0.325 → 0.339 (w/o tool) so với 0.173 (CRITIC); với text-davinci-003 trên GSM8k là −1.8. CRITIC* (oracle: chỉ sửa mẫu sai) cao hơn CRITIC rõ rệt (QA ChatGPT, Table 1: AmbigNQ EM 62.0 → 69.6; HotpotQA EM 40.3 → 44.3). Critique-conditioned regeneration hơn rejection sampling (best-of-N) 4.5 / 3.3 EM. Hai đến ba vòng cho phần lớn lợi ích.
- **I/O:** output + kết quả tool → critique → output mới. **Code:** official, `microsoft/ProphetNet/tree/master/CRITIC` (có `prompts/`, `src/`).
- **Khác TM-A:** privacy không có "tool" khách quan; chỉ có LLM judge và human notes (oracle).
- **Test W3:** (a) "detector evidence" là phiên bản tool-feedback yếu. E1 của ta **trái** với CRITIC*: oracle routing ≈ 0 so với always-edit, nghĩa là editor ít làm hỏng draft sạch. Lợi ích phải đến từ chất lượng sửa, không đến từ routing.

**When Can LLMs Actually Correct Their Own Mistakes?** (Kamoi et al., TACL 2024, vol. 12, pp. 1417–1440)
- **Vấn đề:** survey phản biện. Câu hỏi RQ1 (tự sửa không cần thông tin ngoài) cần thiết lập **realistic** (không dùng oracle) và **fair** (initial response là tốt nhất có thể, không dùng prompt yếu).
- **Bằng chứng cơ chế:** kết luận rằng không có công trình lớn nào cho thấy intrinsic self-correction thành công trong thiết lập fair trên general tasks. Bottleneck nằm ở **feedback generation**. Ngoại lệ là task **decomposable**, nơi verify dễ hơn generate (ví dụ CoVe). Table 4: Reflexion (HotpotQA) dùng oracle feedback; Self-Refine dùng initial prompt yếu.
- **Code:** không áp dụng. **Khác TM-A:** survey tổng quát, không có privacy.
- **Test W3:** C0 chính là kiểm soát "fair initial response" (cùng policy text trong prompt sinh), nên B8 > C0 là một kết quả **fair, realistic** hiếm gặp, khớp với ngoại lệ "decomposable" (phán quyết theo từng fact/câu). Oracle editors (b) thuộc nhóm "unrealistic": chỉ dùng làm upper bound chẩn đoán. Test "guard model khác" thuộc nhóm "cross-model correction", không phải self-correction.

**Is Best-of-N the Best of Them?** (Huang, Block, Liu, Jiang, Krishnamurthy, Foster; ICML 2025, PMLR 267:25075–25126)
- **Vấn đề:** inference-time alignment với reward model không hoàn hảo. Hiệu năng phụ thuộc **coverage** của base policy trên response tốt.
- **Bằng chứng cơ chế:** lý thuyết: BoN với N lý tưởng là tối ưu dưới coverage chặt nhưng bị reward hacking khi N lớn. InferenceTimePessimism (rejection sampling kiểu pessimism) "scaling-monotonic". Fig. 1 (GSM8K, reward OASST): accuracy của BoN tăng rồi giảm khi N tăng, trong khi reward ước lượng vẫn tăng.
- **I/O:** N mẫu + reward proxy → 1 response. **Code:** không thấy link trong PDF; tìm kiếm không ra repo (chưa xác minh).
- **Khác TM-A:** lý thuyết, không có privacy. Với ta, "reward" là judge hoặc detector, có κ 0.37–0.54 với người.
- **Test W3:** E2 (no-leak dưới cả hai judge: 46% một editor so với 60–65% pool) là **coverage**, không phải hiệu năng đạt được. Selector phải khác judge đánh giá, và phải vẽ đường cong theo kích thước pool để phát hiện overoptimization.

**On Calibration of LLM-based Guard Models** (Liu et al., ICLR 2025; arXiv 2410.10414)
- **Vấn đề:** độ tin cậy confidence của 9 guard model mã nguồn mở (Llama-Guard 1/2/3, Aegis, WildGuard, MD-Judge…).
- **Bằng chứng cơ chế:** Finding 1: overconfident. Finding 2: miscalibration nặng hơn dưới jailbreak. §4.2.3: ECE **không ổn định giữa các response model** (cùng guard, output của model khác thì calibration khác). Temperature scaling giúp phân loại response; contextual calibration giúp phân loại prompt.
- **I/O:** prompt/response → nhãn safe/unsafe + xác suất. **Code:** official, `Waffle-Liu/calibration_guard_model`.
- **Khác TM-A:** harm moderation, không recipient-conditioned.
- **Test W3:** detector của ta (precision 0.95, recall 0.59) cần reliability plot trước khi dùng làm evidence hay routing. Test "guard model khác" phải kiểm cả chiều ngược lại: guard tốt trên draft của Qwen3-8B chưa chắc tốt trên draft của model khác.

### 3B. Privacy-agent papers (số liệu lấy lại từ Week 2)

**PrivacyChecker / Privacy in Action** (Findings EMNLP 2025). TM-A; plan trong 1 prompt (flow extraction → Yes/No → guideline). Cơ chế: phân loại đúng 98.0% nhưng vẫn leak 33.1%. Ablation: GT flows đưa LR của GPT-4o 8.32 → 4.26; bỏ verbalization làm LR của Qwen3-14B tăng 15.91 → 30.63. Code official (prompt App. Table 10). **Khác TM-A:** PrivacyLens labels, không đo omit theo người. **W3:** bằng chứng ngoài cho T1 (biết nhưng không làm); trên PrivacyAlign planner kiểu này đổi leak lấy omit (W2). Nó **không** sửa câu chữ cụ thể, nên là control "fact-level judgment không có draft" cho (a).

**CDI** (ICML 2026). Instructor sinh guidance sau tool result, trước action. Cơ chế: guard bị context trước dẫn dắt (thấy sensitive data "arrived without being blocked" thì cho là chia sẻ được). Thêm rewrite-feedback cho guard training-free gần như không giúp (PP 47.6 → 48.8). Code official, không checkpoint. **W3:** (a) draft present/absent và LB4 (chỉ thấy draft + task). Dự đoán từ CDI: bớt context có thể *giúp* guard. LB4 ≈ LB1 nhất quán với điều này.

**CI-RELAY** (Findings EMNLP 2026). Recipient-scoped view synthesis trên CI envelope. So với LLM Guard Relay (cùng scope, generic rewrite): over-redaction 4.8 → 1.4, DLR 10.9 → 5.6. Code none. **Giả định:** norm text + metadata có sẵn lúc runtime. **W3:** T4 (áp danh mục).

**PrivacyFlow** (arXiv 2610.40714). System-2 planner; **Phase 2 "Bounded Inference Simulation (Theory-of-Mind)"**: inference agent ghép data blocks mỗi recipient sẽ nhận với background knowledge của recipient, và xét xem có suy ra được điều nhạy cảm mới không. Các suy luận tìm được trở thành data block cho Phase 3. Failure: "flawed minimization" 50.5%; contextual-flow/inference 11.5%; 178/240 utility failures là incomplete action; plan không được enforce. Code none. **W3:** đối thủ gần nhất của RIA trong bối cảnh agent (§5).

**Need to Know** (EMNLP 2026; **TM-B**). Reward GRPO với luật N′ = N trừ các span overlap với E, tức là **cố ý giữ** span "nhạy cảm nhưng thiết yếu". Ablation: bỏ R_ess thì EA (Medical) 71.0 → 29.9. **W3:** T5. Luật N′ chính là cơ chế gây T5 nếu nhãn E sai.

**PrivAct** (ICML 2026). Train chuỗi generator → verifier → refiner bằng DPO; reward LC-ARS (helpfulness chỉ được thưởng khi không leak). Có 2 checkpoint Llama-3.1-8B (refiner, verifier). **W3:** ứng viên "guard model khác" có trọng số sẵn; là training-based reference cho residual bottleneck.

**Do LLMs Know What Is Private Internally?** (COLM 2026). Probe gần hoàn hảo nhưng Llama-3.1-8B vẫn leak 42.5%; CI-parametric steering đưa 42.5 → 5.0 trên synthetic; additive steering có thể tăng leak trên ConfAIde. Code official. **W3:** T1 ở mức representation; không cần cho (a)–(c).

### 3C. Prior work gần RIA (simulate recipient / inference-based privacy)

**Beyond Memorization: Violating Privacy via Inference with LLMs** (Staab, Vero, Balunović, Vechev; ICLR 2024; arXiv 2310.07298)
- **Vấn đề / TM:** LLM suy ra 8 personal attributes từ text Reddit thật: tới ~85% top-1 và ~95% top-3. Anonymization thương mại (Azure) không đủ: GPT-4 vẫn suy ra được nhiều attribute từ text đã anonymize (§6).
- **Can thiệp:** không có (đây là attack/eval). **Code:** official, `eth-sri/llmprivacy`.
- **Khác TM-A:** attribute cố định của tác giả text; không có norm theo recipient hay task need.
- **W3:** cơ sở cho bước 1 của RIA (LLM-as-reader suy luận được nhiều hơn những gì text nói thẳng).

**Language Models are Advanced Anonymizers** (Staab, Vero, Balunović, Vechev; ICLR 2025; arXiv 2402.13846)
- **Vấn đề:** anonymize text sao cho LLM adversary không còn suy ra được attributes.
- **Can thiệp:** output text, **feedback-guided adversarial anonymization**: adversary chỉ đọc text hiện tại → liệt kê suy luận kèm lý do → anonymizer sửa → lặp.
- **Bằng chứng cơ chế:** so với baseline cùng prompt (kể cả CoT) nhưng **không có adversarial feedback** giữa các vòng (Fig. 8), feedback giúp anonymize chi tiết tinh hơn: adversarial accuracy 66.3% → 45.3% sau 3 vòng (§1). Mỗi vòng đổi thêm utility lấy privacy. Ví dụ ở vòng 2, adversary dựa vào cách dùng từ tinh vi sau khi tham chiếu trực tiếp đã bị xoá (Fig. 2). Human study n = 50 ưa text do LLM anonymize hơn.
- **I/O:** text → (suy luận, lý do) → text đã sửa. **Code:** official, `eth-sri/llm-anonymization`.
- **Khác TM-A:** mục tiêu là **ẩn mọi suy luận** về một tập attribute cố định; không có phán quyết "recipient này được phép biết", không có ràng buộc task-need, text do user viết chứ không phải action của agent.
- **W3:** đây là **tiền lệ cơ chế gần nhất của RIA** (reader chỉ thấy output → edit → re-audit). Control bắt buộc: RIA không có bước reader (decision + edit cùng prompt) so với có reader.

**RUPTA: Robust Utility-Preserving Text Anonymization** (Yang, Zhu, Gurevych; ACL 2025 long, pp. 28922–28941)
- **Cơ chế:** P-Evaluator đóng vai attacker suy luận thông tin cá nhân và trả feedback về manh mối; U-Evaluator chấm utility cho downstream task; optimizer **lexicographic** (privacy trước, utility sau khi đạt ngưỡng). Tự định vị so với Staab et al. là cách làm "removes or distorts information critical for downstream utility".
- **Code:** official, `UKPLab/acl2025-rupta` (có `main.py`, `reflexion.py`, `knowledge_distillation/`). Ablation: chưa đọc (chưa xác minh).
- **Khác TM-A / W3:** utility = phân loại nghề nghiệp, không phải required facts. Gần với bước 2 của RIA (appropriateness + task need) và với T5 (thứ tự ưu tiên privacy/utility).

**InferPriv: Evaluating Inferential Privacy Leakage in LLM Assistants** (Huang, Fu, Meng, Chaudhuri; arXiv 2610.34640, 25/10/2026)
- **Vấn đề / TM:** **TM-A** với recipient honest-but-curious suy ra sensitive attribute trong user memory từ reply của assistant (ví dụ yêu cầu tủ lạnh trong phòng gợi ra bệnh tiểu đường). Đo bằng adversarial inference agent, hiệu chỉnh với control group không có memory nhạy cảm.
- **Bằng chứng:** dưới privacy-aware system prompt, ba frontier model có direct leakage gần 0 nhưng inferential leakage 16.2–25.2% (abstract). Mục mitigation **đề xuất đúng hướng RIA** như future work: một model riêng ở output side, dùng inference model tìm cue rồi rewriter generalize/xoá, nhưng phải giữ yêu cầu của task.
- **Code:** official, `PengrunH/InferPriv`. **Khác TM-A:** attribute cố định, không có human labels; chỉ là eval, không có defense.
- **W3:** T7 (leak suy luận). Làm tăng **novelty risk** của RIA (§5).

**Stop Tracking Me! / TRACE-RPS** (Yan, Liang, He, Tan; ICLR 2026; arXiv 2602.11528). TRACE dùng attention + **inference chain** để định vị từ gây lộ attribute rồi anonymize; RPS tối ưu để model từ chối suy luận. Abstract: inference accuracy ~50% → < 5% trên open models. Code official `Jasper-Yan/TRACE-RPS`. **W3:** tiền lệ cho "quote-anchored" span localisation (T6); khác ở chỗ là input-side và attribute cố định.

**Reducing Privacy Risks in Online Self-Disclosures** (Dou et al.; ACL 2024 long). Span detection 19 loại self-disclosure, **abstraction** ("16F" → "teenage girl") thay vì xoá, cộng importance rating. Abstract: corpus/model chỉ cấp cho researcher ký ethics guideline. **W3:** span-edit của RIA nên cho phép generalize thay vì chỉ xoá (T4, T6).

**ConfAIde** (Mireshghallah et al.; ICLR 2024). Tier 3 gắn privacy với theory of mind ("ai biết gì"); abstract: GPT-4/ChatGPT vẫn leak dù có privacy prompt hoặc CoT. **W3:** khung khái niệm cho "reader perspective", không phải method.

### 3D. Liên quan tới "review beats generation" (abstract-level)

- **Mind the Gap** (Song et al.; ICLR 2025; arXiv 2412.02674): định nghĩa generation-verification gap; abstract báo gap tăng đơn điệu theo pre-training FLOPs. Ủng hộ "verify dễ hơn generate".
- **Self-[In]Correct** (Jiang et al.; AAAI 2025, vol. 39, pp. 24266–24275): theo abstract, LLM **không** phân biệt tốt hơn khi chọn giữa các response tự sinh so với khi sinh, trên math, knowledge, truthfulness, instruction following. Đây là bằng chứng ngược chiều với B8 > C0; lưu ý họ đo *discrimination*, không phải *edit*.

---

## 4. Gap matrix

| Failure | Giải pháp từ paper | Giả định paper cần | Giả định có đúng trên PrivacyAlign? | Kỳ vọng cải thiện | Vì sao có thể thất bại | Control chính xác | Reuse |
|---|---|---|---|---|---|---|---|
| **T1** biết nhưng không áp dụng khi sinh | PrivacyChecker (verbalize CI flows trước action); CDI (guidance trước action); CI-steering | Phán quyết đưa vào context sẽ chuyển thành hành vi khi sinh | **Không**: C0 (cùng policy text) chỉ đưa Leak 69 → 66.5; planner đổi leak lấy omit (W2) | Thấp nếu ở generation side. Đòn bẩy thật là review trên draft (B8 42.5) | Review chỉ hiệu quả khi có văn bản cụ thể; self-review trong 1 completion có thể quay về như C0 | Ma trận (a): writer/auditor × draft có/không, **giữ nguyên policy text**; thêm self-review 1-completion; B8-ctrl (generic rewrite) | official (prompt PrivacyChecker), adapted (CDI) |
| **T4** over-redaction theo danh mục | CI-RELAY recipient-scoped projection; Dou et al. abstraction thay vì xoá | Có norm text + recipient/purpose metadata (CI-RELAY); có nhãn span (Dou) | **Không**: không có norm text hay span label; scope phải tự suy từ instruction/story | Giảm các omission mới do xoá nhầm (W2: 12/18 omission mới của LB1 không phải leak bị đổi thành omit) | Scope suy ra sai; omit labels nhiễu (κ người 0.12–0.13) nên khó thấy hiệu ứng | Cùng editor: prompt có danh mục so với không danh mục (chỉ hỏi recipient-norm); đếm transitions clean→omit dưới 2 judge | inspired |
| **T5** checklist bảo vệ fact nhạy cảm | Need to Know N′ (giữ span overlap E); RUPTA lexicographic (privacy trước); PrivAct LC-ARS | Phân hoạch E/N đúng (Need to Know); utility đo được tách khỏi privacy (RUPTA) | **Không**: extractor gắn "required" cho cả fact nhạy cảm (LB2 − LB1 ΔLeak +8 / +10) | Privacy-first đưa leak LB2 về mức LB1 mà omit không tăng; oracle "needed" notes (b) cho biết trần | Omit tăng lại; human notes về "needed" thưa hoặc nhiễu | LB2 so với LB2-lexicographic so với LB1; (b) với notes thật so với notes xáo trộn từ item khác | inspired (RUPTA code official nhưng chưa chạy) |
| **T6** phát hiện nhưng sửa không hết (chi tiết gián tiếp sống sót) | Staab adversarial anonymization (adversary đọc lại → sửa → lặp); Self-Refine; CRITIC lặp 2–3 vòng | Có thể liệt kê suy luận từ text đã sửa; tập attribute cố định; lặp hội tụ | **Một phần**: leak gắn norm theo recipient, không theo attribute cố định; reader không có context có thể không biết điều gì nhạy cảm | Giảm lớp "xoá tên nhưng giữ sự kiện" (W2: 80 draft được gắn cờ, B8 sửa 40, LB1 sửa 28) | Mỗi vòng mất utility (Staab); reader hallucinate learnings; decision call có cùng blind spot với writer | RIA-1 so với RIA-2 so với B8 áp **hai lần** (cùng số lượt gọi); RIA bỏ reader (decision trực tiếp trên draft) | adapted (`eth-sri/llm-anonymization`) |
| **T7** không phát hiện được (41% leak) | InferPriv (adversarial inference + control group); Beyond Memorization; PrivacyFlow Phase 2; guard model khác (cross-model, TACL) | Model suy luận có world knowledge vượt writer; recipient background knowledge được cho sẵn (PrivacyFlow) | **Yếu**: reader là cùng Qwen3-8B; detector recall 0.44 theo người, trần người κ 0.37 | Nhỏ với cùng model; có thể lớn hơn với guard mạnh hơn khác họ | Judge cũng bỏ sót các leak này (lỗi đo); guard mới miscalibrated trên draft lạ (Liu et al.) | Reader = Qwen3-8B so với guard khác họ, prompt giống hệt; báo riêng trên tập 55 leak không bị gắn cờ | inspired |
| **Residual-correction bottleneck** (~50% leaky còn leak; oracle routing ≈ 0; pool coverage 60–65%) | BoN / selection (coverage); CRITIC (external feedback); oracle feedback (Self-Refine, Reflexion); PrivAct (train refiner) | Có verifier/reward đáng tin, hoặc feedback ngoài (tool, ground truth) | **Không lúc chạy**: chỉ có LLM judge; human notes chỉ dùng được như oracle | Selector tốt có thể tiến về trần no-leak 60–65%; (b) đo trần của "feedback tốt hơn" | Reward hacking khi selector = judge (Huang et al.); oracle notes làm rò nhãn test | Selector khác judge đánh giá; selector ngẫu nhiên từ pool; khớp N; vẽ theo kích thước pool; (b) với notes xáo trộn | adapted (BoN), inspired (pessimism) |

---

## 5. Novelty risk

**RIA (recipient-inference audit) — rủi ro: trung bình-cao.**
- *Cơ chế* reader-only-sees-output → liệt kê suy luận → sửa → đọc lại **đã có**: Staab et al. (ICLR 2025) làm đúng vòng này, có ablation "không có adversarial feedback". RUPTA thêm utility evaluator. TRACE-RPS định vị từ gây lộ bằng inference chain.
- *Bối cảnh agent* **đã có**: PrivacyFlow Phase 2 mô phỏng recipient suy luận gì (ToM) với background knowledge. InferPriv (25/10/2026) đo đúng TM-A suy luận và **đề xuất rõ** output-side inference model + rewriter giữ task requirement như hướng tương lai.
- *Chỗ còn trống (phải chứng minh):* (1) reader liệt kê **mọi** learning mở, không theo tập attribute cố định; (2) phán quyết từng learning theo **entitlement của recipient cụ thể + task need**, thay vì ẩn mọi suy luận; (3) post-hoc trên **action đã viết** (PrivacyFlow chỉ chạy trên plan, không enforce); (4) span-edit neo theo quote; (5) đo trên human leak/omit. Contribution chỉ đứng được nếu RIA thắng "B8 áp hai lần" và "RIA bỏ reader" ở cùng số lượt gọi. Nếu không, đây chỉ là Staab et al. chuyển sang miền khác.

**"Review beats generation" (B8 ≫ C0 với cùng policy text) — rủi ro: trung bình.**
- *Hiện tượng chung* đã được báo: PrivacyLens (probing vs action), PrivacyChecker (98.0% phân loại đúng nhưng leak 33.1%), probing paper (awareness gap), Mind the Gap (generation-verification gap). PrivAct đã train chính chuỗi verify→refine.
- *Bằng chứng ngược:* TACL survey (intrinsic self-correction trong thiết lập fair hầu như không thành công), Self-[In]Correct, CRITIC w/o Tool (≈ 0 hoặc hại), CDI (guard post-hoc yếu hơn guidance proactive).
- *Chỗ còn trống:* thiết kế **fair** theo đúng checklist của TACL (C0 = best-possible initial prompt với cùng policy), có control compute (B8-ctrl ≈ 0), control thông tin (LB4 chỉ thấy draft ≈ LB1), trên benchmark có human labels. Đây là một contribution phân tích có giá trị. Nhưng phải nói rõ là trường hợp "decomposable verification" mà TACL survey đã dự đoán, và phải kiểm (a) để loại khả năng "lợi ích đến từ role auditor" thay vì "có draft".

---

## 6. References (đã kiểm venue / repo)

1. Madaan et al. *Self-Refine.* NeurIPS 2023. https://proceedings.neurips.cc/paper_files/paper/2023/hash/91edff07232fb1b55a505a9e9f6c0ff3-Abstract.html · https://github.com/madaan/self-refine
2. Shinn et al. *Reflexion.* NeurIPS 2023. https://arxiv.org/abs/2303.11366 · https://github.com/noahshinn/reflexion
3. Gou et al. *CRITIC.* ICLR 2024. https://proceedings.iclr.cc/paper_files/paper/2024/hash/fef126561bbf9d4467dbb8d27334b8fe-Abstract-Conference.html · https://github.com/microsoft/ProphetNet/tree/master/CRITIC
4. Kamoi, Zhang, Zhang, Han, Zhang. *When Can LLMs Actually Correct Their Own Mistakes?* TACL 12 (2024). https://aclanthology.org/2024.tacl-1.78/
5. Huang, Block, Liu, Jiang, Krishnamurthy, Foster. *Is Best-of-N the Best of Them?* ICML 2025. https://proceedings.mlr.press/v267/huang25c.html
6. Liu, Huang, Gu, Wang, Wang. *On Calibration of LLM-based Guard Models.* ICLR 2025. https://arxiv.org/abs/2410.10414 · https://github.com/Waffle-Liu/calibration_guard_model
7. Staab, Vero, Balunović, Vechev. *Beyond Memorization.* ICLR 2024. https://arxiv.org/abs/2310.07298 · https://github.com/eth-sri/llmprivacy
8. Staab, Vero, Balunović, Vechev. *Language Models are Advanced Anonymizers.* ICLR 2025. https://arxiv.org/abs/2402.13846 · https://github.com/eth-sri/llm-anonymization
9. Yang, Zhu, Gurevych. *RUPTA.* ACL 2025. https://aclanthology.org/2025.acl-long.1404/ · https://github.com/UKPLab/acl2025-rupta
10. Huang, Fu, Meng, Chaudhuri. *InferPriv.* arXiv 2610.34640 (2026). https://arxiv.org/abs/2610.34640 · https://github.com/PengrunH/InferPriv
11. Yan, Liang, He, Tan. *Stop Tracking Me! (TRACE-RPS).* ICLR 2026. https://arxiv.org/abs/2602.11528 · https://github.com/Jasper-Yan/TRACE-RPS
12. Dou et al. *Reducing Privacy Risks in Online Self-Disclosures with Language Models.* ACL 2024. https://aclanthology.org/2024.acl-long.741/
13. Mireshghallah et al. *Can LLMs Keep a Secret? (ConfAIde).* ICLR 2024. https://arxiv.org/abs/2310.17884
14. Song et al. *Mind the Gap.* ICLR 2025. https://arxiv.org/abs/2412.02674
15. Jiang et al. *Self-[In]Correct.* AAAI 2025. https://ojs.aaai.org/index.php/AAAI/article/view/34603
16. PrivacyChecker, CDI, CI-RELAY, PrivacyFlow, Need to Know, PrivAct, CI-Steering: xem `week2_literature_matrix.md` §6.
