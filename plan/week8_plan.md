# Week 8 Research Plan — Reproduce, Diagnose, and Stress-Test Data Minimization for Privacy-Preserving LLM Prompting

**Thời gian kế hoạch:** 15–21/11/2026  
**Experimental anchor DUY NHẤT:** Zhou, Mireshghallah & Li, *Operationalizing Data Minimization for Privacy-Preserving LLM Prompting*, **ICLR 2026**.  
**Quyết định ban đầu:** **REPRODUCE → DIAGNOSE**, chưa chọn kiến trúc hoặc method mới.  
**Phạm vi:** Data minimization cho **prompt trước khi gửi tới một target LLM**, không giả định local–cloud architecture, không train lại PrivacyRestore, không lấy medical làm benchmark chính tuần này.  
**Định hướng:** Tìm một failure/intuition có bằng chứng, có khả năng tổng quát hóa và có *actionable headroom* để một phương pháp tương lai **vượt baseline mạnh về privacy ở cùng utility**, không phải chỉ tăng một metric riêng lẻ.

## 0. Research question và điều KHÔNG được thay đổi

### 0.1. Problem formulation của paper ICLR (giữ nguyên)

Cho một prompt `x`, tập sensitive entities `D = {e_1, ..., e_n}` và target response LLM `F`, chọn cho mỗi entity một hành động trong `{RETAIN, ABSTRACT, REDACT}`. Phép biến đổi `tau(x; a)` tạo ra prompt đã giảm mức disclosure; đầu ra có thể được **restore-back tại client** theo mapping được giữ riêng. Bài toán là:

\[
\max_{a\in\{\mathrm{RETAIN},\mathrm{ABSTRACT},\mathrm{REDACT}\}^n}
\operatorname{Priv}(\tau(x;a))
\quad\text{s.t.}\quad
\operatorname{Util}(\mathcal R(F(\tau(x;a));a))\ge \gamma.
\]

Ở đây **mục tiêu là hạn chế disclosure không cần thiết mà vẫn giữ utility**, không phải bảo đảm cloud không suy ra bất cứ thuộc tính nào có quan hệ trực tiếp với đáp án. Paper triển khai privacy bằng preference comparator giữa các transformed prompts; không được đánh đồng tỉ lệ REDACT với bảo đảm không suy luận được PII.

**Baseline paper gồm hai phần khác nhau:**
1. **Search-based reference/oracle**: Stage 1 *freeze inflexible entities* bằng thử REDACT/ABSTRACT từng entity; Stage 2 *privacy-comparator priority-queue tree search*, lấy **phương án đầu tiên PASS utility** theo thứ tự search.
2. **Single-pass prediction**: đưa prompt + entity metadata cho LLM dự đoán trực tiếp RETAIN/ABSTRACT/REDACT, **không gọi utility checker trong vòng lặp**.

> Thuật ngữ **oracle** trong plan này là **search-derived reference của paper**. Không mặc định nó là optimum toàn cục: comparator có thể không bắc cầu, search có thể bị giới hạn và utility checker có thể nhiễu. Chỉ gọi *exhaustive reference* khi đã thực sự enumerate và chấm toàn bộ không gian ứng viên trong một subset khả thi.

### 0.2. Những ranh giới phải giữ trong Week 8

- **Không** đưa local encoder/cloud decoder, multi-round refinement hay task delegation vào pipeline chính. Chỉ khi có bằng chứng rằng framing ICLR cần một thành phần bổ sung mới được đề xuất hướng đó.
- **Không** lấy Pri-DDXPlus, Pri-NLICE, Med-PCD làm dataset chính ngay. Dataset y tế dành cho **external confirmation ở tuần sau**, nếu tìm được failure đáng tin.
- **Không** train LLM lớn, không RL, không thay cả objective ngay từ đầu. Ưu tiên inference-time diagnosis, counterfactual, oracle và LEGO từ literature.
- **Không** xem `accuracy cao hơn`, `REDACT rate cao hơn`, hay `ít token hơn` là thành công nếu **utility constraint không được giữ** hoặc privacy comparator/attacker không ủng hộ.
- **Không** tự tuyên bố novelty cho kết quả paper đã nêu: **prediction overshares**, **abstract-first bias**, **search outperform zero-shot** và **cross-model variance** đều đã xuất hiện trong ICLR 2026. Phải tìm **nguyên nhân, điều kiện, giới hạn, cách vượt baseline mạnh**.

## 1. Nguồn và setup gốc — audit trước khi chạy

### 1.1. Tài liệu cần đóng băng

- Paper accepted: https://openreview.net/forum?id=rpcnvW33EG
- Project: https://peach-research-lab.github.io/Operationalize-Data-Minimization/
- Code & prefiltered datasets: https://github.com/PEACH-Research-Lab/Operationalize-Data-Minimization
- Human-labeled comparator set: `human_labeled_datasets/` trong repo.
- Model privacy comparator: link Hugging Face trên README repo (kiểm tra weights, tokenizer, inference wrapper và license).

**Các số của paper để làm sanity reference, KHÔNG coi là kết quả Week 8:** ShareGPT 176 prompt; WildChat 139; MedQA 108; CaseHOLD 110; 9 target models; comparator được đánh giá trên 150 A/B pair có ≥5 human votes/pair. Paper báo các LLM single-pass nghiêng về ABSTRACT và overshare so với search-derived reference.

### 1.2. M0 — Reproducibility/readiness audit (bắt buộc, không bỏ qua)

1. `git clone`, khóa commit, hash dataset và lưu environment; kiểm license của repo, dataset và model comparator riêng.
2. Kiểm tra **thực tế các file repo**: hiện README nêu `data_minimization_pipeline_clean_anon.py`, `requirements.txt`, nhưng danh sách file root đang thấy `run_pipeline.py` và không hiện hai file đầu; xác định entry point đúng, dependencies, và ghi mọi workaround. Không giả định README chạy nguyên xi.
3. Xác định chính xác input schema: `user_message`, `pii_dict`, `variants_map`, `redact_map`, `abstract_map`; kiểm số entity, entity type, PII duplicate/overlap, tỷ lệ missing/invalid mapping và thống kê độ dài. Không thay detector/abstractor trước khi baseline đạt.
4. Kiểm comparator HF có tải và gọi được không; xác nhận output là `A/B/SAME`, tie handling, caching. Nếu không, đánh dấu **BLOCKER**; có thể làm benchmark subset bằng comparator khác nhưng phải coi là **reimplementation/deviation**, không được gọi là exact reproduction.
5. Kiểm utility evaluation theo **hai task family**:
   - **Open-ended**: model trả lời trên prompt gốc, judge đánh giá transformed output **sau local replace-back** với output gốc theo protocol paper.
   - **Closed-ended**: so câu trả lời với **gold label**, không dùng open-ended LLM judge để thay gold. Paper yêu cầu 5 independent decodes và chỉ PASS khi cả 5 đúng trong setup single-answer QA.
6. Khóa baseline, decoding, model alias/version, seed, judge prompt, search stopping, cache keys, request timeout/retry, per-sample search budget và tất cả test IDs. Không trộn mô hình/giám khảo rồi so trực tiếp với số paper.
7. **Kiểm scope của công bố:** repo Apache-2.0 không tự động cấp quyền cho dữ liệu/weights do bên thứ ba phát hành; ghi lại Terms riêng.

**Gate M0:** pipeline tạo được original response, 3 loại action, utility check, comparator result, tree trace và output final trên 5–10 mẫu. Nếu thiếu một thành phần, có deviation manifest và không dùng kết quả đó để kết luận paper gốc sai.

## 2. Experimental design: ít nhưng đúng, không đốt compute

### 2.1. Dataset & target model

- **Track A — Open-ended (ưu tiên):** ShareGPT → WildChat. Đúng bài toán data minimization với nhiều PII, cần judge utility và có thể chẩn đoán overshare/undershare.
- **Track B — Objective utility (đối chứng):** CaseHOLD, vì có gold multiple-choice để xác minh utility không phụ thuộc judge. MedQA là **dataset thứ tư trong paper**, chỉ thêm nếu thật sự cần transfer; không biến thành nghiên cứu clinical diagnosis tuần này.
- **Target model chính:** một model nằm trong danh sách paper và có thể chạy thực tế (ưu tiên `Qwen2.5-7B-Instruct` nếu hạ tầng phù hợp). **Model thứ hai** chỉ khi có ngân sách: một target mạnh hơn/khác family để kiểm transfer; giữ model identity cố định trong mỗi phép so sánh.
- **Reproduction fidelity:** Nếu không dùng đúng API/backend, phiên bản, comparator hoặc judge của paper thì chỉ gọi là **partial reproduction / controlled reimplementation**, đối chiếu xu hướng và cùng-sample deltas chứ không đòi trùng số tuyệt đối của paper.

### 2.2. Chia dữ liệu và ngân sách

- **Smoke:** 5–10 cases để kiểm end-to-end, không rút insight.
- **Pilot:** 20–30 open-ended + 15–20 closed-ended, cố định IDs trước khi chạy các phương pháp.
- **Discovery:** khoảng 50–80 cases, stratify theo dataset, số entity, entity type; dùng tìm failure/counterfactual và đặt hypothesis mới.
- **Confirmation:** phần còn lại của release/held-out IDs chưa dùng để chọn hypothesis, threshold hoặc prompt. Không chạm tới trước khi khóa protocol; nếu quá ít mẫu thì báo exploratory, không gắn nhãn confirmed.
- Giới hạn số `F` calls, `UTIL` calls, `comparator` calls và token/case ngay từ đầu; có cache theo `(case, transformation, target, seed, judge_version)`; dùng reuse traces/đáp án ở những đối chứng có cùng candidate. Không chạy full 9 models × 4 datasets × exhaustive.
- Với case khó/nhiều entity, **budgeted search** là experimental condition độc lập: báo mức budget và coverage, không so budget khác nhau một cách âm thầm.

## 3. Baseline ladder (làm trước method)

| ID | Phương pháp | Vai trò |
|---|---|---|
| B0 | Original prompt, no minimization | Utility tham chiếu; exposure cao |
| B1 | Redact-all | Privacy cao nhưng có thể fail utility |
| B2 | Abstract-all | Đối chứng abstraction-first |
| B3 | Random action map ở ngân sách disclosure tương đương | Noise/control |
| B4 | Zero-shot direct per-span prediction của paper | Baseline thực dụng bắt buộc |
| B5 | Paper freeze-then-search + privacy comparator | **Strong baseline / search-derived reference** |
| B6 | Greedy single-span utility-aware search, cùng utility-call budget | So sánh lợi ích của priority queue so với search đơn giản |
| B7 | Budget-matched shortlist/beam (chỉ khi pilot có headroom) | So sánh search policy, không tăng compute |
| O-small | Exhaustive enumeration cho case `n <= 4` (tối đa 81 action maps) | Reference hữu hạn để audit độ tối ưu của B5, **không phải method triển khai** |

Nếu baseline trong paper có thêm prediction configurations/chỉnh prompt được công bố, ưu tiên reproduce chúng trước khi tự thiết kế B6/B7. Mọi so sánh method trên **chính các case và target model giống nhau**, dùng paired statistics.

## 4. Hypotheses *khởi đầu* — không giới hạn khám phá

### H1. Predicting necessity khác với *verifying sufficiency*

**Observation từ paper:** Zero-shot action predictors thường overshare và thiên về ABSTRACT; đây **không phải phát hiện mới**.

**Câu hỏi mới cần chẩn đoán:** Overshare xảy ra vì model **tin thông tin đó là cần**, vì nó **ngại rủi ro mất utility**, vì nó **không hiểu mức trừu tượng**, hay vì dự đoán trong một lần không nhìn thấy *counterfactual feedback*?

**Thử:** lấy các span B4 chọn ABSTRACT/RETAIN nhưng B5 REDACT; đánh giá riêng việc bỏ span (utility oracle), model-predicted necessity, counterfactual verifier, và tự đánh giá sau khi được cung cấp *không lộ đáp án* một probe utility. So sánh thêm một lượt LLM trung tính cùng token/call budget.

**Có headroom khi:** một cơ chế kiểm chứng tối giản giảm overshare trên nhiều case, **không** tăng false PASS/FAIL hoặc overcall cost. **Bác bỏ khi:** đa số khác biệt là do comparator/utility judge sai hoặc baseline sau self-check cùng compute đã đạt ngang.

### H2. *Single-entity freeze* có thể sai dưới interaction/non-monotonic utility

**Giả thuyết:** Khi mỗi entity được kiểm riêng lẻ trong ngữ cảnh còn giữ đủ các entity khác, một entity có vẻ *inflexible*; nhưng masking/abstraction **đồng thời** với các entity liên quan có thể thay đổi hành vi target model. Ngược lại, masking từng entity đều PASS nhưng masking chung FAIL.

**Thử:** subset `n <= 4`: enumerate `3^n` action maps, xây `utility pass matrix`; so frozen set Stage 1 với các phương án PASS ở trạng thái nhiều entity bị sửa. Đối chứng comparator được thay bằng deterministic canonical order để tách nguồn lỗi của search.

**Dấu hiệu đáng nghiên cứu:** có số lượng đủ rõ **interaction failures**, B5 bỏ sót prompt có privacy tốt hơn cùng utility; lặp lại trên judge/seed khác. **Không kết luận** chỉ từ một counterexample hiếm hoặc một utility flip.

### H3. *Search-derived oracle* nhạy với utility checker và thứ tự privacy comparator

**Giả thuyết:** B5 trả phương án PASS đầu tiên, không phải optimum được xác minh; judge noise, comparator non-transitivity, tie-order hoặc giới hạn calls có thể làm reference thay đổi.

**Thử:** so B5 với O-small, lặp 3–5 lần utility check trên subset; dùng original comparator vs deterministic order vs đảo tie; đánh giá khoảng sai lệch, stability và `excess disclosure` theo comparator độc lập/human-held-out pairs.

**Quan trọng:** paper đã làm human validation cho comparator và judge; ta **không được** tuyên bố họ thiếu evaluation. Mục tiêu là đo **reliability dưới các điều kiện khó** hoặc thấy không có headroom.

### H4. *Privacy ordering* và *semantic leakage* không phải cùng metric

**Giả thuyết:** REDACT/ABSTRACT order có thể không tương ứng với mức attacker suy ra được PII khi contextual clues mạnh; abstraction có thể giữ utility nhưng lộ giá trị gốc theo suy luận.

**Thử:** type-wise, span-wise recovery (paper đã thử), phân tầng các trường hợp dễ suy ra do task/context, so với public prior và original prompt. Nếu model A vs B có privacy comparator preference nhưng attacker success không tương ứng, ghi nhận discrepancy và thử counterfactual.

**Chỉ gọi insight mới khi:** phân tích theo điều kiện/loại PII rõ ràng và được confirm với attacker/baseline khác; không chạy một attacker cực đoan để xây toàn bộ framing.

### H5. *Model-dependent necessity* — tác động thực hay do protocol khác nhau?

**Giả thuyết:** hai target models có necessity profiles khác nhau; một số differences là do năng lực, một số do judge/reference-answer bias, decoding hoặc prompt sensitivity.

**Thử:** một subset trên 2 target models với cùng entity maps, cùng privacy comparator, cố định utility rule; kiểm cross-model action-map transfer, invalid utility transitions và conditional effect theo task difficulty. Paper đã có cross-model overlap; novelty chỉ nằm ở **cơ chế + giải thích có đối chứng**, không phải đo Jaccard thêm một lần.

### H6. *Information needed for the task* không trùng *PII detected* và privacy labels có thể không đủ

**Giả thuyết:** có prompts mà entity được phát hiện là PII nhưng thực tế là ràng buộc thiết yếu của task (vị trí cho itinerary, mốc thời gian cho lịch, tên tổ chức cho legal reasoning); ngược lại một số bí mật có thể được suy ra từ những từ không gắn PII.

**Thử:** phân tầng task-conditioned necessity, detected entity type, slot role; counterfactual thay tên/địa điểm bằng placeholders, abstraction cùng độ chi tiết; kiểm util và leakage. Không định nghĩa lại nhãn PII tùy ý rồi báo baseline sai; đây là exploratory taxonomy.

## 5. Discovery-driven diagnosis — quan trọng ngang hypotheses

**Sau mỗi nhóm thí nghiệm, phải có vòng: OBSERVATION → FAILURE TAXONOMY → ROOT-CAUSE HYPOTHESES → COUNTERFACTUAL → ORACLE HEADROOM → LEGO → CONFIRMATION.** Không chỉ kết luận H1–H6 TRUE/FALSE.

**Các chiều phân tích tối thiểu:**
- Dataset/task: open-ended vs fixed-ground-truth, factual vs personalized, cần địa điểm/thời gian/danh tính hay không.
- PII: category, số entity, số variant, alias/overlap, mức liên hệ tới query, redaction vs abstraction.
- Utility: original correct?, transformed correct?, judge confidence, pass instability, recover-back error, factual hallucination.
- Search: số node visited, comparator calls, freeze fraction, queue depth, stopping node, tie/ordering, budget hits.
- Model: target size/family, context length, answer length, stochasticity.
- Privacy: explicit remaining PII, comparator rank, attacker recoverability, privacy of final **message actually sent**, not local mapping.

**Case-trace bắt buộc:** original → detected entities → action maps → modified prompt → target output → restored output → utility verdict → comparator verdict → expected/observed leakage. Chọn trace gồm success, false-pass, overshare, undershare-fail, counterexample và judge-disagreement. Không chỉ chọn vài case hợp narrative.

**Unexpected insights:** được phép thay/đặt H7/H8 khi có pattern mới. Nhưng mọi hypothesis phát hiện từ discovery phải có control và locked confirmation trên dữ liệu chưa dùng để lựa chọn; nếu không, ghi `exploratory`.

## 6. Metrics: phải tốt hơn cái gì và ở điều kiện nào?

### 6.1. PRIMARY — report privacy dưới ràng buộc utility

1. **Utility preservation rate (UPR)**: tỷ lệ prompt có utility PASS theo định nghĩa paper; phân tích riêng closed-ended accuracy/EM và open-ended judge PASS. Báo riêng các original prompts vốn fail, không tính chúng như “preserved” một cách ngầm định.
2. **Privacy preference win-rate tại UPR không kém**: trên paired cases mà các methods đều PASS, comparator/human eval đánh giá biến thể nào ít tiết lộ hơn; công khai denominator và các case bị loại do FAIL. **Không chỉ** báo win-rate có điều kiện để che utility failures.
3. **Overshare / Undershare+FAIL / Undershare+PASS / Fit** tương đối với search-derived reference theo định nghĩa paper; báo thêm direct matched-utility analysis và uncertainty của comparator.
4. **Effective minimal-disclosure success**: tỷ lệ case đồng thời PASS utility **và** có privacy ít nhất ngang baseline mạnh theo một comparator đánh giá độc lập. Đây là metric tổng hợp của **mình**, phải định nghĩa và kiểm validity, không gán cho paper.
5. **Efficiency**: số target calls, utility checks, comparator calls, tokens, GPU/CPU time, latency, $ nếu API; đo Pareto **privacy–utility–cost**, không chỉ privacy–utility.

### 6.2. SECONDARY / sanity

- Tỉ lệ REDACT / ABSTRACT / RETAIN (metric paper) theo entity, case, type.
- PII explicitly retained (không thay cho semantic leakage).
- Type-wise Hit@1/Hit@3 và span-wise recovery (subset có ground-truth string, attacker thấy đúng transformed text).
- Judge-human agreement và flip rate trên lặp lại.
- Search optimality gap / regret so O-small (chỉ trên enumerated subset).
- Macro breakdown theo task, PII type, số spans; CI 95% **paired bootstrap theo case**; kiểm nhiều hypothesis thì điều chỉnh multiple comparisons/đánh dấu exploratory.

**Nguyên tắc cải thiện:** mục tiêu cuối là **ít disclosure hơn B5/B4 tại utility không kém và cost hợp lý**, hoặc **cùng disclosure nhưng utility pass cao hơn**, hoặc frontier tốt hơn theo budget. Nếu B5 đã gần tối ưu trên benchmark hiện tại, việc tìm ra giới hạn đó cũng là kết quả chẩn đoán hợp lệ — không bắt buộc invent method. Chốt một **minimum practically relevant effect** trước confirmation (đề xuất ≥5 percentage points trên metric chính, CI không vượt vùng mất utility chấp nhận; điều chỉnh theo noise floor và sample size đo được).

## 7. Oracle, counterfactual và LEGO (chưa phải phát triển method)

**Oracle ladder**:
- `O-PII`: entity map hoàn hảo từ release (loại bỏ lỗi detector) — chỉ là oracle của span detection.
- `O-U`: utility checker chuẩn/đánh giá lặp lại — headroom do judge noise.
- `O-C`: comparator đáng tin trên 150 human pairs/high consensus — headroom do ordering.
- `O-small`: exhaustive 3^n trên n≤4, đo search regret thực.
- `O-budget`: search best-of-k được chọn từ một pool ứng viên **ở cùng số gọi target**, tách value of search khỏi value of compute.

**LEGO only if diagnosed**: cheap direct predictor + a few targeted verification calls; pairwise-aware freeze; utility checker calibration; smarter search/caching; risk-aware abstraction. Mỗi ý tưởng có baseline đơn giản và ablation giữ nguyên chi phí; không train model lớn ngay.

**Những kiểm tra nhân quả quan trọng:** thay **một** module mỗi lần (comparator/utility judge/search policy/PII map); dùng cùng prompt, candidate pool, target model và seeds. Nếu thay nhiều thành phần, không được gán gain cho một cơ chế.

## 8. Lịch 7 ngày theo checkpoints (không cam kết chạy lâu nếu blocker)

| Ngày | Công việc | Exit criteria / Deliverable |
|---|---|---|
| **D1 — Readiness** | Paper deep read; repo/data/comparator audit; verify dependencies, privacy/judge/target model; smoke cases | `w8_setup_audit.md`, manifest, smoke trace; M0 GO hoặc blocked rõ lý do |
| **D2 — Exact/partial reproduction** | Original / redact-all / abstract-all / zero-shot / paper search trên subset cùng target | `w8_reproduction.md`; bảng paper-vs-run với deviations |
| **D3 — Baseline strength & reliability** | Budget-match, repeat utility checks, comparator stability; O-small pilot | `w8_baseline_audit.md`, noise floor, strong baseline xác định |
| **D4 — Hypothesis-driven diagnosis** | H1/H2/H3 trước, phân tầng errors; kiểm counterfactual từng failure | `w8_hypothesis_matrix.md`, trace và initial root causes |
| **D5 — Discovery-driven & LEGO** | H4–H6 khi phù hợp; bổ sung emerging hypothesis; thử tối đa 1–2 LEGO rẻ | `w8_failure_taxonomy.md`, `w8_oracle_headroom.md`, cost table |
| **D6 — Confirmation** | Khóa chính xác phương pháp/contrast và tập holdout; chạy lặp seed/target phụ khi có thể | `w8_confirmation.md`, CI, negative results, transfer |
| **D7 — Research verdict** | Tổng hợp paper positioning, giới hạn, cost, novel vs known, GO/MODIFY/PIVOT | `week8_report.md`, `week9_decision.md` |

**Ưu tiên khi thiếu compute:** M0 → baseline reproduction trên **một** target → comparator/utility reliability → một H có headroom → confirm; bỏ mở rộng model/dataset trước khi bỏ kiểm tra độ đúng.

## 9. Quy tắc GO / MODIFY / PIVOT / NO-GO

### GO (hướng cụ thể, không phải GO toàn bộ lĩnh vực)

- Reproduction tin cậy hoặc deviations hiểu rõ; **failure xuất hiện lặp lại**, không chỉ một benchmark artifact.
- Có counterfactual tách được cơ chế và **oracle headroom đáng kể** so với **B5/search baseline**, không phải chỉ so B4/zero-shot.
- Một LEGO hoặc method nhẹ ban đầu cải thiện **privacy tại cùng UPR và budget** hoặc tăng joint valid-success; vượt strong baselines bằng paired CI, không phải đổi score do judge noise.
- Có transfer ban đầu giữa ≥2 slice/domain hoặc ≥2 model mà không overfit search reference.

### MODIFY

- Failure có thật nhưng oracle gap nhỏ; nguyên nhân nằm ở judge noise/PII map/comparator/search; cần đổi thứ tự hoặc thiết kế protocol trước khi xây method.
- Search cost quá cao; chuyển sang budget-matched approximation **trong framing gốc**, báo rõ cost–quality frontier.

### PIVOT SAU KHI ĐÃ THỬ THẬT

- Reproduce thất bại do thiếu hạ tầng / comparator/utility không thể xác minh, và substitute tạo ra task khác; không hứa exact reproduction.
- Benchmark không có headroom hoặc metric thiếu tính nhất quán ngay cả sau audit; lúc đó mới chọn dataset khác (có thể medical) **giữ cùng research question nếu phù hợp**.

### NO-GO

- Gain chỉ nhờ thêm calls/compute, evaluator leakage, cherry-picked edge cases, overfit comparator, vi phạm privacy policy hoặc thay định nghĩa task.
- Chỉ vượt zero-shot nhưng không vượt search/greedy tại cùng budget; ưu tiên viết negative-result diagnosis, không tự dựng một “method contribution”.

## 10. Output files phải có cuối Week 8

```text
reports/week8/
  week8_report.md                 # main report, executive decision
  w8_setup_audit.md               # hashes, versions, datasets, licenses, deviations
  w8_reproduction.md              # exact/partial reproduction, matched baselines
  w8_hypothesis_matrix.md         # H1..H6: prediction, contrast, evidence, verdict
  w8_failure_taxonomy.md          # conditional failures, trace IDs, controls
  w8_oracle_headroom.md           # comparator/utility/exhaustive/budget oracle
  w8_metrics_and_costs.md         # utility, privacy, leakage, latency, CI
  w8_confirmation.md              # locked holdout, no post-hoc selection
  w8_emerging_insights.md         # observation -> mechanism -> test -> next idea
  week9_decision.md               # GO / MODIFY / PIVOT + suggested Week 9
configs/
  w8_protocol.yaml                # split, seeds, model, judge, comparator, caps
  w8_dataset_manifest.json
runs/w8/
  ...jsonl                         # every prompt, action map, utility & comparator trace
```

**Câu bắt buộc trong executive report cuối tuần:**
1. Baseline gốc có reproduce được bao nhiêu, phần nào chưa?
2. Paper yếu **ở điều kiện nào**, so với baseline nào, mức tin cậy nào?
3. **Vì sao** yếu (bằng chứng từ counterfactual, không chỉ suy đoán)?
4. Oracle headroom có thể khai thác được không, hay là do noise/computation?
5. Có dấu hiệu method nào **vượt strong baseline ở cùng cost và utility** chưa?
6. Nếu chưa, **insight âm tính** nào đáng giữ và nên dừng hay đổi đâu?

## 11. Paper references và trạng thái xác minh

- **Zhou et al., ICLR 2026:** https://openreview.net/forum?id=rpcnvW33EG — paper accepted; Eq. (1) / §4 Freeze-then-Search / §5 Experiments / §6 Failure & §7 Discussion.
- **Code & datasets:** https://github.com/PEACH-Research-Lab/Operationalize-Data-Minimization — repo public, README nêu 4 datasets, comparator, human A/B preference annotations; entrypoint cần audit.
- **Project explorer:** https://peach-research-lab.github.io/Operationalize-Data-Minimization/ — tham chiếu oracle/prediction examples; không thay thế code/data.
- **Chỉ dùng khi có evidence:** paper về necessity, privacy comparison, LLM privacy sanitization trong Related Work của ICLR. Không nhập thêm một architecture mới chỉ vì literature có sẵn.

---

### One-line Week 8 charter

**Reproduce đúng framing ICLR → tìm *conditional failure* và kiểm toán “oracle” → chứng minh root cause và headroom → thử LEGO rẻ, so với strong baselines ở cùng privacy–utility–cost → chốt một insight đáng theo đuổi; chưa chuyển sang local–cloud/medical nếu chưa có lý do thực nghiệm.**
