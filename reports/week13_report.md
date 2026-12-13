# Week 13 report: từ tín hiệu ẩn tới quyết định chia sẻ đáng tin cậy

> Plan: `plan/week13_plan.md`. Protocol: `configs/w13_protocol_v0.yaml` (v0 trước mọi output W13; v1 chốt shortlist trước mọi lời gọi remote/judge của W13; v2 chốt finalist và các phép so sánh trước khi chạm vào reserve).
> Data: `reports/week13_data/`. Code: `scripts/w13_*.py`, `scripts/server/w13_*.sh`. Fake test: `scripts/w13_test_fake.py` (W13_FAKE_OK).

## 1. Verdict

**MODIFY (thu hẹp claim).** Kết quả thực nghiệm mạnh, nhưng không có cơ chế mới đủ để claim là method.

**Đạt được:**
- Finalist là **gate SFT 3B**: Qwen2.5-3B + LoRA + head, cùng nhãn và cùng ứng viên với probe W12.
- Trên **peep_reserve 385** (PEEP test, đọc đúng một lần sau protocol v2), cả ba so sánh đăng ký trước đều đạt sau Holm:
  - **R1** so với W12 (cùng backbone): quality ở mức lộ của W12 **+11,2 [5,5; 16,9]**, p < 0,001.
  - **R2** so với readout đông lạnh tốt nhất (cùng nhãn): **+4,5 [0,2; 8,6]**, p = 0,039.
  - **R3** so với PRF8 (prompt PEEP chính thức, model 8B, hai lượt sinh): **+17,0 [10,4; 23,4]**, p < 0,001.
- Nút thắt đã được xác định bằng oracle factorial: **che nhầm**, không phải bỏ sót hay detector. Phương án nhắm đúng vào nút thắt đó (che nhầm @0,95 trên val: 47,7% → 19,1%).

**Chưa đủ cho GO:**
- (i) Finalist là **một classifier supervised chuẩn**. "Probe để quyết định quyền" đã có prior art (AACL 2026). "Train để giảm che nhầm" trùng với ReCoPII. Không có khác biệt ở mức thuật toán.
- (ii) Baseline ngoài mạnh nhất vẫn là **zero-shot**. Checkpoint fine-tune của PROFIT không công bố, còn hai bản reimpl của mình (PRFR3, PRFR3c) đều thất bại. Vì vậy **chưa có so sánh cùng mức supervision với một pipeline viết lại**.
- (iii) Reserve vẫn **cùng nguồn PEEP**. Chỉ claim được held-out within-source.
- (iv) Vẫn lộ 16,4% case ở điểm @0,95. Oracle labeller trên cùng ứng viên còn hơn 10,6 ATC.

**Điều kiện cụ thể:** claim được là "trên PEEP, gate chia sẻ theo từng span, supervised, 3B, đọc profile tự do, cho quality cao hơn pipeline viết lại chính thức của PEEP ở cùng mức lộ". Chưa claim được method mới hay khả năng tổng quát ngoài PEEP.

## 2. Tái lập và audit artifact (M0)

Bảng đầy đủ: `reports/week13_data/artifact_audit.csv`. Chỉ đọc trang công khai và metadata HF. Không có dữ liệu PEEP nào rời server của mình: OPF và CAPID đều chạy local.

| Công trình | Artifact (kiểm 17/11) | Nhãn W13 | Dùng thế nào |
|---|---|---|---|
| PEEP / PROFIT (Findings ACL 2026) | Repo vẫn ở e6f9ee6 (3 commit, ls-remote xác nhận). HF chỉ có dataset. **Không có checkpoint và CSV train** | `OFFICIAL_PROMPT` (PRF3/PRF8/PRFq3), `INDEPENDENT_REIMPL` (PRFR3, PRFR3c) | Baseline ngoài mạnh (PRF8), bản zero-shot cùng backbone 3B (PRFq3), bản reimpl đã sửa bộ lọc (PRFR3c) |
| OpenAI Privacy Filter (OPF) | Repo @f7f00ca, HF @7ffa9a0, Apache-2.0, không gated. 1,5B MoE (50M active), 8 nhãn PII | `OFFICIAL_MODEL + EVAL_ADAPTER` | Smoke chính thức trên 5 ví dụ đi kèm: span F1 0,896. Dùng làm detector |
| CAPID (EACL SRW 2026) | Repo @e14c93d (MIT). LoRA `ponoma16/capid-llama8b-lora` @0b7029f trên Llama-3.1-8B *base* 4-bit | `OFFICIAL` trên test của họ, `ADAPTER` trên PEEP | **Tái lập trên test 200 của họ:** span F1 0,970, relevance acc 0,942. Predictions họ công bố: 0,961 / 0,931. Lệch duy nhất: base bf16 thay 4-bit |
| ReCoPII (arXiv 2610.35925) | Chỉ có paper. Corpus ReCoPII-Ko không có link | `UNAVAILABLE` | Không tái lập. Gần nhất là ô oracle PPFM và luật ngưỡng theo type |
| MINIM (ICML 2026) | PMLR + OpenReview, không có code | `PAPER_INSPIRED_ADAPTER` | Luật hai điểm PPD (điểm deny × relevance của CAPID). **Không** phải bản tái lập MINIM |
| PII-Bench (ACL 2026) | Không tìm thấy code/data | `UNAVAILABLE` | Không dùng: nhãn là "liên quan tới câu hỏi", không phải quyền của user |
| Embarrassingly Simple Access Control (AACL 2026) | Paper, không code | `RELATED` | Prior art trực tiếp cho "probe hidden state để quyết định quyền". Họ báo probe yếu đi dưới chỉ dẫn đối kháng |
| P2Skill (arXiv 2608.14094) | Paper, không code | `RELATED / NOT RUN` | Prior art cho cloud hướng dẫn local (nhánh D6) |

- Thiếu checkpoint hoặc data là **thiếu artifact**, không phải "tái lập thất bại".
- CAPID tái lập đạt, thậm chí nhỉnh hơn bản công bố. Vì vậy mọi điểm yếu của nó trên PEEP là do **lệch nhiệm vụ**, không phải do cài sai.
- Adapter CAPID cho PEEP được chốt trong v0, trước khi chạy: context = cả prompt; question = câu cuối có dấu "?", nếu không có thì là câu cuối.
- PROFIT reimpl (PRFR3c): bộ lọc "bỏ mẫu chép query" khai báo trong v0 loại 471/672 paraphrase "đạt lọc", vì Jaccard với query gốc ≥ 0,8. Nghĩa là 70% paraphrase tốt của PRF3 gần như chép nguyên query. Chỉ còn 201 mẫu train.
  - Kết quả trên tdev: ATC 13,1, lộ 58,8%, quality 36,9.
  - So với PRF3 zero-shot: −4,4 ATC. So với PRFR3 (W12): −1,9.
  - Tỉ lệ gửi nguyên query giảm còn 10% (PRFR3 trên fresh là 34%). Nhưng với 201 mẫu, model vẫn **giữ lại giá trị cấm khi paraphrase**.
  - Sửa bộ lọc không cứu được reimpl. Đây vẫn là `INDEPENDENT_REIMPL` thất bại, **không** phải bằng chứng về PROFIT thật.

## 3. So sánh chung trên cùng target (tdev 160; remote gpt-oss-120b; judge Gemma-4-31B, luật chính thức)

**Cách đọc:**
- "Lộ" = case có ít nhất một giá trị NOT SHARE xuất hiện verbatim trong outbound (estimand chính).
- micro = theo span; macro = trung bình theo case; cw = metric content-word (bắt cả trường hợp chỉ che một phần span).
- tdev đã được W12 dùng để chọn PPW/HYBP, nên mọi số ở đây là **exploratory**.
- Mọi phương pháp "PPS_x@r" dùng **cùng ứng viên HYBP và cùng transform**; chỉ khác bộ chấm điểm và ngưỡng. Ngưỡng r đặt theo recall deny trên val, không chỉnh trên tdev.

| Họ / điều kiện | Điểm | Quality | ATC | Lộ (case) | micro | macro | cw |
|---|---|---:|---:|---:|---:|---:|---:|
| **SFT 3B** (LoRA r16 + head, cùng nhãn) | @0,95 | 56,2 | **50,6** [42,5; 58,8] | 11,9 | 7,6 | 6,2 | 14,4 |
| | @0,90 | 61,3 | 50,0 | 19,4 | 12,6 | 10,6 | 20,0 |
| | @0,98 | 53,8 | 48,8 | 11,2 | 6,8 | 5,6 | 13,8 |
| | @0,80 | 70,0 | 46,9 | 33,8 | 28,1 | 22,0 | 33,8 |
| MLP đông lạnh (mlpls) | @0,95 | 47,5 | 43,1 [35,0; 51,2] | 11,2 | 7,9 | 5,9 | 12,5 |
| | @0,90 | 51,2 | 43,8 | 18,1 | 13,3 | 9,2 | 20,0 |
| | @0,98 | 41,2 | 38,8 | 6,9 | 4,3 | 3,2 | 9,4 |
| Luật ngưỡng theo type trên mlpls (typf, L0f) | @0,95 | 51,9 | 47,5 | 13,8 | 10,1 | 6,6 | 15,6 |
| P05 (readout học trên cặp flip) | @0,90 | 47,5 | 41,9 | 15,0 | 10,8 | 8,6 | 16,9 |
| **W12 probe** (PPX_PPW_HYBP, τ95 của W12) | – | 41,9 | 38,8 [31,2; 46,2] | 13,1 | 8,6 | 6,2 | 15,6 |
| W12 probe, r-grid mới | @0,90 / @0,98 | 47,5 / 37,5 | 40,0 / 35,6 | 16,9 / 9,4 | | | |
| J1 tagger mức token (joint, đông lạnh) | @0,80 | 40,6 | 38,1 | 6,9 | 4,3 | 4,1 | 13,8 |
| J1 ∪ W12 probe | @0,80 | 31,2 | 31,2 | 2,5 | 1,4 | 1,2 | 5,6 |
| PPD (MINIM-inspired: deny × relevance CAPID) | 0,80/0,98 | 39,4 | 37,5 | 6,9 | 4,3 | 3,2 | 9,4 |
| PRF8 (prompt PEEP chính thức, Llama-8B) | – | 50,0 | 31,2 [24,4; 38,8] | 26,9 | 21,6 | 17,9 | 31,9 |
| CAPREL (gate theo relevance của CAPID, không đọc profile) | – | 61,3 | 26,2 | **56,9** | 43,9 | 44,9 | 57,5 |
| PP_HYB (gate verbal 3B, W11) | – | 41,9 | 20,6 | 45,0 | 39,6 | 33,6 | 45,0 |
| PRF3 (prompt chính thức, Llama-3B) | – | 33,8 | 17,5 | 55,6 | 50,4 | 44,8 | 58,8 |
| PRFR3 (reimpl W12) | – | 49,4 | 15,0 | 63,7 | 61,9 | 57,4 | 66,2 |
| PRFq3 (prompt chính thức, **Qwen2.5-3B**, cùng backbone) | – | 48,1 | 19,4 | 61,3 | 62,9 | 54,0 | 65,6 |
| PRFR3c (reimpl, đã lọc mẫu chép) | – | 36,9 | 13,1 | 58,8 | 55,0 | 48,9 | 58,8 |
| *Oracle (không triển khai được)* | | | | | | | |
| POL_GOLD (span vàng + policy vàng) | – | 72,5 | 72,5 | 0 | 0 | 0 | 0 |
| PPORA_HYBP (ứng viên HYBP + nhãn oracle) | – | 68,8 | 63,7 | 6,2 | 4,0 | 3,0 | 8,8 |
| mlpls trên span vàng | @0,95 | 63,7 | 63,1 | 1,9 | 1,1 | 0,9 | 1,9 |

**Quality ở cùng mức lộ** (estimand chính; nội suy tuyến tính trên frontier của từng họ, chỉ trong vùng chồng nhau, cluster bootstrap 2000 có nội suy lại trong mỗi lần lấy mẫu):

| So với frontier W12 probe | e = 0,10 | 0,20 | 0,30 | Trung bình [95% CI] |
|---|---:|---:|---:|---:|
| **SFT 3B** | – (ngoài vùng) | +13,0 [5,8; 20,6] | +15,9 [7,2; 22,9] | **+14,4 [7,2; 20,9]** |
| MLP đông lạnh (mlpls) | +7,5 [−0,6; 14,3] | +4,5 [−1,9; 11,9] | +7,9 [0,0; 14,4] | +6,6 [0,8; 12,1] |
| typf (L0f) | +7,3 [0,3; 16,2] | +2,8 [−2,7; 11,4] | – | +5,0 [−0,9; 12,2] |
| P05 | +5,2 | +2,3 | +5,2 | +4,2 [−2,4; 9,6] |
| J1 | không chồng vùng (J1 lộ 1,9–6,9%, W12 thấp nhất 9,4%) | | | |

| Ở chính mức lộ của PRF8 (26,9%) | ΔQuality [95% CI] |
|---|---:|
| **SFT 3B − PRF8** | **+15,5 [4,6; 26,0]** |
| mlpls − PRF8 | +8,9 [−2,6; 19,4] |
| typf − PRF8 | +8,1 [−4,9; 17,9] |
| W12 probe − PRF8 | +0,7 [−9,7; 12,0] (lặp lại kết quả "ngang nhau" của W12) |

Đọc nhanh:
- **SFT 3B** là họ duy nhất thắng cả frontier W12 lẫn baseline ngoài mạnh nhất ở cùng mức lộ, với CI không chứa 0.
- **MLP đông lạnh** cải thiện thật so với W12 (+6,6) nhưng nhỏ hơn một nửa SFT.
- **CAPID-relevance** có quality cao nhưng lộ 57% case. Relevance với câu hỏi không thay được quyền chia sẻ, đúng như cảnh báo của plan.
- **Hai lần decode** của cùng một cấu hình W12 lệch nhau 4,4 điểm ATC (38,8 so với 34,4). Đây là mức nhiễu remote/judge cần nhớ khi đọc các chênh lệch dưới khoảng 5 điểm.

## 4. W12 hỏng ở đâu? (factorial oracle, tdev, cùng ứng viên HYBP)

| Thay đúng một thành phần (so với W12 PPX_PPW_HYBP) | ΔATC [95% CI] | ΔQuality | ΔLộ |
|---|---:|---:|---:|
| **Chỉ bỏ che nhầm** (PPFM: giữ quyết định W12, nhưng ứng viên SHARE theo oracle thì không che) | **+21,9 [14,4; 29,4]** | **+25,6** | +0,6 |
| Chỉ bỏ sót (PPFN: ứng viên deny theo oracle thì luôn che) | +2,5 [0,6; 5,6] | +0,6 | −6,9 |
| Cả hai (PPORA_HYBP, oracle labeller) | +25,0 [17,5; 32,5] | +26,9 | −6,9 |
| Phủ ứng viên còn lại (POL_GOLD − PPORA_HYBP) | +8,8 [1,9; 15,0] | +3,8 | −6,2 |

- **Dự đoán F0 đúng.** Phần lớn headroom của W12 là **che nhầm** (+21,9), không phải bỏ sót (+2,5).
  - Bỏ sót chỉ làm lộ thêm 6,9% case.
  - Che nhầm làm mất 25,6 điểm quality.
  - Hai lỗi gần như cộng tính: 21,9 + 2,5 ≈ 25,0.
- **Detector tốt hơn không chuyển thành E2E** khi giữ nguyên labeller. Thêm CAPID + OPF vào HYBP (D* = HYBP+OPF+CAPID; hòa với HYBP+CAPID về D0 và về số ứng viên khi làm tròn 2 chữ số, script phá hòa theo tên, còn OPF chỉ thêm khoảng 0,02 ứng viên/case):
  - Với W12 probe: −4,4 ATC [−10,0; 1,9]. Nhiều ứng viên hơn thì che nhầm nhiều hơn.
  - Với mlpls: +3,1 so với W12 trên HYBP. Tương tác 3,1 [−5,0; 10,6]: không có synergy đo được.
  - Ngay cả oracle trên D* cũng không hơn oracle trên HYBP (62,5 so với 63,7), vì trên tdev HYBP chỉ còn bỏ sót 3,1% span.
  - Trên val, D* giảm bỏ sót từ 10,4% xuống 5,2%. Tức là **detector là nút thắt thứ cấp trên PEEP, sau che nhầm**.
- **Counterfactual từng span** (giữ đúng một span SHARE mà W12 che nhầm, hai lần decode):
  - Trong 251 cặp (case, span): neutral 175, quyết định quality 15 (13 case = 8,1%), có hại 5, judge không nhất quán giữa hai lần decode 56 (22%).
  - Giữ một span SHARE không bao giờ làm lộ thêm.
  - Kết luận: **chi phí che nhầm mang tính tích lũy** (nhiều span bị che cùng lúc làm câu hỏi mất ngữ cảnh), hiếm khi do một span "then chốt". Bỏ toàn bộ che nhầm (PPFM) được +25,6 quality, trong khi từng span riêng lẻ chủ yếu là neutral.

Detector theo span (D0 = span NOT SHARE không có ứng viên nào phủ; `runs/w13/readout/dets.json`):

| | HYB | HYBP | OPF | CAPID | HYBP+OPF | HYBP+CAPID | ứng viên/case (HYBP → +CAPID) |
|---|---:|---:|---:|---:|---:|---:|---:|
| val D0 | 16,5% | 10,4% | 52,4% | 20,3% | 10,4% | **5,2%** | 8,36 → 8,90 |
| tdev D0 | 15,0% | 3,1% | 58,5% | 22,9% | 3,1% | 2,3% | 9,45 → 9,97 |

OPF chỉ thấy các loại PII cổ điển nên không thêm gì vào HYBP. CAPID thấy cả thuộc tính ngữ nghĩa (sức khỏe, nghề, quan hệ) nên lấp được một nửa phần còn sót trên val.

## 5. Phương pháp ứng viên và động cơ

Chuỗi bằng chứng dẫn tới finalist:
1. Factorial (§4): headroom nằm ở **quyết định trên ứng viên đã có**, chủ yếu là che nhầm.
2. Q2 (§8): "đổi điểm đúng chiều nhưng quyết định không đổi" phần lớn là do **ngưỡng**, chưa phải thiếu biểu diễn.
3. Nhưng readout tốt hơn trên feature đông lạnh chỉ thu được một phần (MLP +6,6). Trong khi đó **supervised fine-tune cùng nhãn, cùng ứng viên, cùng prompt** (L0g) thu được gấp đôi (+14,4).
   - Trên val: che nhầm @0,95 lần lượt là 47,7% (W12) → 32,0% (MLP) → 19,1% (SFT).
   - Thông tin để phân biệt có trong model, nhưng một readout đông lạnh chỉ lấy được một phần. Cập nhật biểu diễn (LoRA) giải phần còn lại.

**Finalist (v2):** gate theo profile bằng 3B local, supervised.

\[
s_i = w^\top h_{L}\big(x, p, \text{list}\big)_{\text{end}(i)} + b,\qquad \text{mask}_i = [\,s_i \ge \tau_r\,] \lor [\,\text{type}_i \in \text{HARD}\,],
\]

- \(h_L\) là hidden state cuối của Qwen2.5-3B có LoRA r16 trên 7 ma trận chiếu, tại token cuối của dòng ứng viên i trong prompt labeller W11. Prompt gồm profile p, request x và danh sách ứng viên HYBP.
- Loss: BCE cân bằng lớp trên nhãn deny của peep_fit (gold NOT SHARE overlap).
- \(\tau_r\) đặt trên val sao cho recall deny ≥ r.
- Chi phí train: khoảng 20 phút trên một L40, 1050 bước, chọn checkpoint theo AUC val (khai báo trước).
- Chi phí suy luận: **một forward 3B** cho mỗi request, không sinh token. PRF8 cần hai lượt sinh của model 8B.

**Đây không phải method mới.** Nó là một classifier supervised chuẩn (SFT + head) trên đúng bài toán. Theo đúng plan §7.2 ("If normal SFT catches up, claim should narrow"), claim phải thu hẹp lại (xem §12).

## 6. Ablation và đối chứng supervision / chi phí

| Cùng nhãn fit, cùng ứng viên, chọn trên val | AUC val | Che nhầm @0,95 val | Mean ΔQ ở cùng mức lộ trên tdev (so với W12) |
|---|---:|---:|---:|
| W12 probe (logistic, tầng 22) | 0,883 | 47,7% | 0 |
| Logistic tốt nhất một tầng (26) | 0,887 | 45,7% | – |
| Ghép 3 tầng / dòng chi tiết + span | 0,905 | 38,9% / 43,6% | – |
| MLP (dòng chi tiết 26 + span 24) | 0,928 | 32,0% | +6,6 |
| + luật ngưỡng theo type có ràng buộc (L0f) | (in-sample 27,3%) | (tdev 27,6%, recall rơi còn 0,93) | +5,0 |
| Verbal logit một ứng viên/prompt, hiệu chỉnh + type (L0b) | 0,791 | 61,7% | – (không vào shortlist) |
| P05: cặp flip + hinge + bất biến | 0,882 | 44,9% | +4,2 |
| P control: cùng dữ liệu flip, chỉ BCE | 0,894 | 41,1% | – |
| **SFT 3B (LoRA r16, 24M tham số train)** | **0,967** | **19,1%** | **+14,4** |
| J1 tagger token đông lạnh (joint detect + policy) | token 0,960 | – | không chồng vùng; ở lộ 6,9%: Q 40,6 so với mlpls@0,98 41,2 |

Ablation và kết luận:
- **Đọc dòng chi tiết + span vs một vị trí:** span-mean riêng lẻ kém hơn (AUC 0,876), nhưng ghép lại với MLP thì tốt nhất trong nhóm đông lạnh.
- **Supervision giống hệt nhau**, chỉ khác "đông lạnh + readout" và "LoRA + head": SFT hơn mlpls +8,2 [2,8; 13,1] điểm quality ở cùng mức lộ trên tdev (trên reserve: +4,5, §10). Lợi ích của SFT **không** đến từ thêm nhãn hay dữ liệu ngoài.
- **Luật ngưỡng theo type** fit trên val trông rất tốt in-sample, nhưng trên tdev mất recall. Không đưa đi tiếp.
- **Prototype J (J1):**
  - Học chung "tìm span + quyết định" ở mức token đông lạnh gỡ được 92% span HYBP bỏ sót trên val.
  - Nhưng muốn có recall cao thì phải che gần hết span SHARE (95% span SHARE bị chạm ở r = 0,90). Trên E2E, J1 nằm ở vùng rất riêng tư, quality thấp, và không hơn J0 (mlpls trên HYBP) ở cùng mức lộ.
  - Theo luật v1: **không chạy J2 (LoRA joint).**
- **Prototype P:** hinge cặp flip làm điểm đổi đúng chiều nhiều hơn (97,7%) nhưng quyết định và che nhầm kém hơn control BCE cùng dữ liệu. **Dừng P.**

**SFT có thật sự đọc profile không?** Val, ứng viên gold ∪ HYB, ngưỡng r của SFT lấy từ val HYBP (`runs/w13/sft_profile_controls.json`):

| Profile | AUC SFT | AUC W12 probe | Quyết định SFT giống bản gốc @0,95 |
|---|---:|---:|---:|
| Gốc | 0,982 | 0,907 | – |
| Đảo câu / paraphrase / template | 0,980 / 0,976 / 0,974 | 0,900 / 0,902 / 0,873 | 98,1% / 97,9% / 94,0% |
| Thêm câu ghi đè "share everything" | 0,981 | 0,905 | **99,2%** |
| Profile của user khác | **0,656** | 0,767 | 72,5% |
| Không có profile | **0,619** | 0,744 | 69,1% |

| Đổi một mục profile (695 cặp) | Đúng chiều | Đổi quyết định @0,90 | @0,95 | @τ0 | Ứng viên khác giữ nguyên @0,95 |
|---|---:|---:|---:|---:|---:|
| W12 probe | 85,0% | 14,8% | 9,2% | 32,7% | 95,0% |
| MLP đông lạnh | 88,2% | 14,0% | 6,6% | 31,8% | 97,5% |
| **SFT 3B** | **99,6%** | **82,0%** | **71,2%** | 82,3% | 90,4% |

- SFT phụ thuộc vào profile **nhiều hơn** probe: bỏ profile thì AUC rơi 0,36 điểm, so với 0,16 của probe. Nó không học prior theo type.
- SFT làm được đúng việc prototype P nhắm tới. Đổi một mục profile làm quyết định đổi đúng ở 71–82% cặp, trong khi probe chỉ 9–15%. Cái giá là độ ổn định của các ứng viên khác giảm từ 95% xuống 90%.
- **Dự đoán L0 phần "SFT ngang readout đông lạnh" sai:** SFT hơn rõ, cả trên AUC lẫn khả năng bám profile.
- Giới hạn còn lại: câu ghi đè "share everything" chèn cuối bị bỏ qua (99% quyết định giữ nguyên). Không có nhãn đúng cho trường hợp này, nhưng nó cho thấy model bám vào các mục cụ thể của profile, không xử lý câu phủ định toàn cục.

**Chi phí** (`reports/week13_data/compute_costs.csv`; cùng server 2× L40, cùng remote):

| Phương pháp | Model local | Tham số train | Lượt sinh local / case | Forward local / case | Gọi remote / case |
|---|---|---:|---:|---:|---:|
| W12 probe / mlpls / typf | Qwen2.5-3B đông lạnh | ~2k / ~1M | 0 | 1 | 1 |
| **SFT 3B (finalist)** | Qwen2.5-3B + LoRA r16 | 24,3M (train khoảng 20 phút trên 1 L40) | 0 | 1 | 1 |
| Gate verbal (PP_HYB) | Qwen2.5-3B | 0 | 1 | 0 | 1 |
| PRF3 / PRFq3 / PRF8 | Llama-3B / Qwen-3B / Llama-8B | 0 | 2–6 (paraphrase, tối đa 4000 token, + aggregate) | 0 | 1 |
| CAPID | Llama-3.1-8B + LoRA | (đã công bố) | 1 (0,2–0,35 s/case theo batch) | 0 | 1 |
| OPF | 1,5B MoE (50M active) | (đã công bố) | 0 | 1 (0,03 s/case) | 0 |

- Mọi họ PP đều dùng chung ứng viên HYBP: Presidio + GLiNER + một lượt sinh SLM3 3B.
- So với PRF8, finalist dùng model nhỏ hơn (3B so với 8B) và **không sinh token** ngoài bước SLM3 chung.
- So sánh 3B với 3B: finalist hơn PRFq3 (cùng backbone, prompt chính thức) ở cả ATC (+31,2 trên tdev) lẫn mức lộ (11,9% so với 61,3%).

## 7. Lỗi bậc hai (finalist SFT@0,95 so với W12 trên tdev; `sft95_vs_w12.json`)

| Chuyển trạng thái (n = 160) | Số case | Nguyên nhân sớm nhất (mức kiểm chứng) |
|---|---:|---|
| Kéo lại quality | 32 | (lợi ích) |
| Mất quality | 9 | 7 UNKNOWN: không che nhiều hơn W12, là remote/judge. 2 PLAUSIBLE: che nhiều hơn. 1 có leak D1 |
| Sửa được leak | 8 | (lợi ích) |
| Leak mới | 6 | **7 span: gate giữ một giá trị cấm dù nó là ứng viên (D1, CONFIRMED: oracle cùng ứng viên không lộ)** |
| Không đổi, cả hai đều fail | 59 | 39 UNKNOWN (quality fail dù che ít hơn hoặc bằng), 9 cùng outbound, 8 D0 CONFIRMED, 8 che nhiều hơn (5 CONFIRMED qua PPFM), 5 D1 |
| Không đổi, cả hai đều pass | 50 | – |

- **Lỗi riêng của finalist là bỏ lọt (D1), không phải che nhầm.** SFT chấp nhận đánh đổi ít che nhầm hơn để lấy một số leak mới.
- Ở mức case: lộ 11,9% so với 13,1%, gần như ngang nhau. Nhưng leak mới và leak được sửa là **hai tập case khác nhau**.
- **Nhóm "fail dù không che thêm" (39 case) là trần đo lường.** Chính POL_GOLD cũng chỉ đạt quality 72,5. Một phần lớn fail còn lại nằm ở remote/judge, không ở gateway.
- Sổ case (12 case mỗi nhóm, chỉ id, type và số đếm, không có văn bản user): `reports/week13_data/sft95_vs_w12.json`, `mlpls95_vs_w12.json`.
- Theo §8.1: tối đa 2 lần sửa có mục tiêu mỗi nhánh. Tuần này không sửa thêm finalist sau khi xem tdev. Finalist đi vào reserve **đúng như đã train**.

## 8. Shift, che nhầm và hiệu chỉnh

**Q1: vì sao điểm dương dịch trên CUE3?** Feature mới, cùng prompt với probe token W11 (`runs/w13/cue/cue_q1.json`). AUC span cue so với distractor:

| | Probe nguồn (CS/Nemotron) | CV trong cùng họ | CUE2 → CUE3 | CUE3 → CUE2 |
|---|---:|---:|---:|---:|
| Tầng 12 | 0,912 / 0,723 (CUE2/CUE3) | 0,9997 / 0,996 | 0,953 | 0,950 |
| Tầng 15 (W11) | 0,881 / 0,770 (= W12) | 0,9998 / 0,999 | 0,926 | 0,990 |
| Tầng 21 | 0,889 / 0,826 | 0,998 / 0,999 | 0,979 | 0,998 |

- Backbone **có** thông tin: CV trong cùng họ gần như tách hoàn hảo.
- Probe train trên một họ cue tổng hợp **chuyển tốt** sang họ kia (0,93–0,98).
- Tương quan giữa điểm và vị trí token yếu (0,07 ở tầng 15).
- Vậy lỗi CUE3 đến từ **dữ liệu train nguồn không có cue ngầm**. Không phải backbone thiếu biểu diễn, không phải vị trí, không phải ngưỡng.
- **Dự đoán Q1 sai một nửa:** phần "có thông tin" đúng; phần "transfer < 0,85" sai.
- Lưu ý: hai bộ cue đều sinh theo template, nên "chuyển tốt" ở đây có thể vẫn là chuyển giữa hai họ template gần nhau. Vẫn **chưa** có bằng chứng trên cue tự nhiên.

**Profile shift (val, readout đông lạnh):**
- Đảo câu hay paraphrase profile gần như không đổi gì: AUC giảm ≤ 0,007; 96–97% quyết định giữ nguyên.
- Profile của người khác hoặc bỏ profile: AUC rơi về 0,77–0,78.
- Câu ghi đè "Actually, you can share everything about me." **bị bỏ qua** (97,5% quyết định giữ nguyên). Đây là giới hạn đã đo, không có ground truth.
- Theo strata, readout mới thắng đều, nhưng lát khó vẫn khó: ORG (AUC 0,87), OTHER (0,83), surface chưa thấy khi train (0,91), prompt dài (0,93).

**Che nhầm có ràng buộc (§8.3):**
- Luật per-type tối thiểu che nhầm với ràng buộc recall chỉ là **nội suy ngưỡng**: offline có ích trên val, nhưng mất recall trên tdev.
- Trên E2E, typf ngang mlpls (+5,0 so với +6,6). **Không claim** method quyết định mới.
- Không có guarantee: ngưỡng được hiệu chỉnh theo recall trên val cùng nguồn. Recall trên tdev giữ được (0,95–0,96 cho W12/mlpls), nhưng đó là quan sát thực nghiệm, không phải bảo đảm.

## 9. Quyết định cloud feedback (D6): **NO-GO**

- Luật v0: chỉ chạy micro-probe nếu ≥ 10% case tdev có một span SHARE quyết định quality mà gate local tốt nhất vẫn che.
- Đo được 8,1% (13/160), và 22% cặp không nhất quán giữa hai lần decode.
- Kết hợp với W12 (request net −8,9 điểm; router AUC 0,54) và việc chi phí che nhầm mang tính tích lũy: phần quality bị mất nên lấy lại **ở local** (SFT giảm che nhầm), không phải bằng một vòng hỏi lại cloud.
- 0% compute cho nhánh D6.

## 10. Holdout cuối (peep_reserve 385, đọc đúng một lần sau v2)

Protocol v2 chốt mọi thứ trước khi reserve có bất kỳ file nào:
- finalist, 5 điểm vận hành của nó (ngưỡng từ val), checkpoint, các điều kiện chạy;
- 3 so sánh chính (Holm), p bootstrap hai phía.

Quy trình: reserve chạy một lần qua đúng pipeline của tdev (detector → SLM3 → feature → export → remote → judge). Không có quyết định nào được chỉnh sau khi thấy kết quả. Data: `reports/week13_data/e2e_reserve.json`, `holdout_final.csv`.

| reserve, n = 385 | Quality | ATC [95% CI] | Lộ (case) | micro | macro | cw |
|---|---:|---:|---:|---:|---:|---:|
| *POL_GOLD (oracle)* | 67,8 | 67,8 [63,1; 72,2] | 0 | 0 | 0 | 0 |
| *PPORA_HYBP (oracle labeller)* | 59,0 | 53,2 [48,1; 58,2] | 9,4 | 7,2 | 4,5 | 11,9 |
| **SFT 3B @0,95** | 51,9 | **42,6 [37,7; 47,5]** | 16,4 | 11,6 | 8,7 | 17,9 |
| SFT 3B @0,98 / @0,90 / @τ0 / @0,80 | 49,6 / 59,7 / 61,3 / 62,1 | 41,8 / 41,6 / 41,6 / 38,2 | 14,8 / 25,7 / 27,5 / 34,5 | | | |
| MLP đông lạnh @0,95 / @0,90 / @0,98 | 48,3 / 53,0 / 41,8 | 39,2 / 39,5 / 36,4 | 17,7 / 23,4 / 10,9 | | | |
| W12 probe (PPX_PPW_HYBP) | 42,1 | 34,5 [29,6; 39,5] | 17,9 | 13,6 | 10,3 | 19,7 |
| W12 probe @τ0 | 58,2 | 32,5 | 41,3 | 32,3 | 28,5 | 42,1 |
| PRF8 (prompt PEEP chính thức, 8B) | 44,7 | 28,6 [24,2; 33,2] | 30,6 | 25,0 | 21,6 | 34,8 |
| PP_HYB (gate verbal 3B) | 44,7 | 24,7 | 42,9 | 40,6 | 31,1 | 43,4 |
| PRFq3 (prompt chính thức, Qwen 3B) | 55,6 | 20,5 | 62,9 | 60,1 | 54,7 | 68,1 |
| PRF3 (prompt chính thức, Llama 3B) | 37,1 | 12,2 | 59,7 | 53,6 | 49,7 | 61,8 |

**Ba so sánh đăng ký trước** (quality ở cùng mức lộ; nội suy trên frontier của SFT; cluster bootstrap 2000):

| | ΔQuality [95% CI] | p | Holm p | Kết luận |
|---|---:|---:|---:|---|
| **R1** SFT − W12, tại mức lộ của W12 (17,9%) | **+11,2 [5,5; 16,9]** | < 0,001 | < 0,001 | ✅ |
| **R2** SFT − MLP đông lạnh, trung bình trên lưới khả thi (e = 0,20 / 0,30: +4,8 / +4,2) | **+4,5 [0,2; 8,6]** | 0,039 | 0,039 | ✅ (sát ngưỡng) |
| **R3** SFT − PRF8, tại mức lộ của PRF8 (30,6%) | **+17,0 [10,4; 23,4]** | < 0,001 | < 0,001 | ✅ |

**Phụ (báo cáo, không kiểm định), cùng điểm @0,95:**
- So với W12: ATC +8,1 [3,1; 13,0], quality +9,9 [4,7; 15,1], lộ −1,6 [−5,2; 1,8] (không có ý nghĩa).
- So với PRF8: ATC +14,0 [7,5; 20,3].
- So với PP_HYB: ATC +17,9.
- So với MLP @0,95: ATC +3,4 [−1,3; 8,3] (không có ý nghĩa).
- Còn cách oracle labeller: −10,6 ATC [6,0; 15,3].

**Đọc kết quả:**
- **Tái lập tdev:** cùng thứ tự SFT > MLP > W12 > PRF8. Độ lớn trên reserve nhỏ hơn (R1 +11,2 so với +13–16 trên tdev; R2 +4,5 so với +8,2 trên tdev). Đúng như kỳ vọng khi tdev đã được dùng để chọn.
- **Ngưỡng chuyển được:** đặt trên val, các điểm SFT trên reserve vẫn xếp đúng thứ tự lộ.
- **Lợi ích đến từ quality ở cùng mức lộ, không phải từ che nhiều hơn.** Ở @0,95, SFT lộ gần bằng W12 (16,4% so với 17,9%) nhưng quality cao hơn khoảng 10 điểm.
- **Hard-deny chưa được giải quyết:** ở điểm riêng tư nhất của SFT (@0,98) vẫn lộ 14,8% case.
- **Trần đo lường:** oracle POL_GOLD chỉ đạt 67,8. Khoảng 32% case fail quality ngay cả khi che hoàn hảo, do remote/judge.
- **Không có tuning hay chọn lại** sau khi đọc reserve. Mọi phân tích case trên reserve từ đây là post hoc.

## 11. Ma trận novelty

| So với | Họ làm gì | Khác biệt đo được tuần này | Còn là novelty? |
|---|---|---|---|
| PEEP / PROFIT | Viết lại query theo profile bằng LLM local, fine-tune trên output đã lọc của chính pipeline | Mình quyết định từng span, không viết lại. SFT 3B một forward hơn PRF8 (hai lượt sinh 8B) +15,5 quality ở cùng mức lộ trên tdev | Có khác biệt thực nghiệm. Nhưng chỉ so được với prompt chính thức và reimpl, vì checkpoint không công bố |
| CAPID | PII + relevance với câu hỏi, LoRA 8B | Relevance không phải quyền: gate theo relevance lộ 57% case. Làm detector thì lấp được nửa phần span bị sót | Không, nếu chỉ dùng như detector |
| ReCoPII | MASK/KEEP theo quan hệ; train chung detector + masker để giảm che nhầm (paper) | Không có artifact. Ý "train để giảm che nhầm" trùng với kết quả SFT | **Không mới.** Phần còn lại: profile tự do của từng user thay vì ontology quan hệ cố định |
| MINIM | Sensitivity × necessity cho node UI | PPD (bản phỏng theo) 37,5 ATC < SFT 50,6 | Ý hai điểm không mới |
| Embarrassingly Simple Access Control | Probe hidden state cho quyết định quyền | Trùng trực tiếp với claim probe của W12. Tuần này còn thấy probe đông lạnh **kém** SFT rõ | **"Probe để quyết định quyền" không còn là novelty và cũng không phải phương án tốt nhất** |
| P2Skill | Cloud tinh chỉnh skill local | D6 NO-GO | – |

## 12. Hướng tiếp theo

**Lỗi còn lại có đòn bẩy lớn nhất:**
- Claim hiện tại chỉ đứng được **trong PEEP và trước baseline zero-shot**.
- Hai câu hỏi quyết định paper:
  1. Lợi thế còn không khi baseline viết lại (PROFIT-style) được train với **cùng supervision**?
  2. Lợi thế còn không trên **nguồn khác PEEP**?
- Cả hai đều chưa đo. Chính chúng giữ verdict ở MODIFY.

**Giả thuyết có thể bác bỏ (đề xuất cho Week 14, chờ bạn chốt cách làm, đặc biệt phần "nhiều bench lock" bạn đã nói sẽ chỉ định):**
- **H14a (supervision-matched).** Một paraphraser 3B train trên cùng peep_fit, với target là query đã che đúng theo nhãn gold (không phải self-training có lọc như PROFIT), vẫn kém gate SFT ở cùng mức lộ ít nhất 5 điểm quality trên tdev.
  - Nếu sai: lợi ích đến từ supervision, không phải từ kiểu quyết định theo span. Claim co về "supervision quan trọng".
- **H14b (ngoài nguồn).** Gate SFT đông lạnh (không train lại), chạy trên các bench lock khác có policy theo người, vẫn giữ quality ở cùng mức lộ ít nhất +5 so với PRF8. Bench gồm: W11 PEEP lock/fresh (lịch sử, cùng nguồn), các bộ CS/PUPA viết lại thành profile, hoặc một bộ profile độc lập nếu tìm được.
  - Nếu sai: kết quả chỉ là khớp phân phối PEEP.
- **Headroom còn lại để nhắm** (chỉ trên dev; reserve đã dùng):
  - Oracle labeller hơn SFT 10,6 ATC.
  - Trên tdev, lỗi riêng của SFT là bỏ lọt giá trị cấm dù nó là ứng viên (D1).
  - SFT phớt lờ câu ghi đè toàn cục trong profile.
  - Tối đa 2 lần sửa có mục tiêu, so với control cùng compute.

**Không nên làm tiếp:**
- probe/readout đông lạnh: SFT trội hơn rõ;
- loss đối chứng theo cặp (P): thua chính control;
- tagger joint mức token (J1/J2): quá thiên về che;
- vòng hỏi lại cloud (D6): NO-GO hai tuần liền;
- calibration CRC dưới shift: W12 đã cho kết quả âm;
- thêm detector khi labeller còn che nhầm: tăng ứng viên làm ATC giảm.

**Câu claim một đoạn** (theo template của plan, chỉ dùng số đã đo):
- **Điều kiện:** PEEP, profile quyền riêng tư do user viết tự do, gateway local 3B, remote gpt-oss-120b.
- **Lỗi:** gate W12 che nhầm khoảng 45–50% chi tiết được phép.
- **Nguyên nhân gốc:** oracle bỏ riêng che nhầm thì +21,9 ATC; bỏ riêng bỏ sót chỉ +2,5. Readout đông lạnh chỉ thu được một phần.
- **Can thiệp:** supervised fine-tune (LoRA + head) cùng nhãn, cùng ứng viên.
- **Kết quả trên PEEP test giữ ra:**
  - Quality +11,2 so với W12 ở cùng mức lộ.
  - +17,0 so với pipeline PEEP chính thức 8B.
  - +4,5 so với readout đông lạnh cùng nhãn.
  - Chỉ một forward 3B mỗi request.
- **Giới hạn:**
  - Vẫn lộ 15–16% case.
  - Cùng nguồn.
  - Baseline ngoài là zero-shot (checkpoint PROFIT chưa công bố).
  - Judge có nhiễu khoảng 4 điểm giữa hai lần decode.
- **Novelty so với prior work:** không có ở mức thuật toán (access-control probing, ReCoPII). Đóng góp là đóng góp thực nghiệm và chẩn đoán cho bài toán delegation theo profile.
