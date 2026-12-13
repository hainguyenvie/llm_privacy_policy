# Week 9 Report — Thực sự thiếu gì khi redact làm hỏng task? Root cause, evidence ladder, baseline mạnh và framing

> **Trạng thái (16/11/2026, 04h15):** D1–D6 chạy xong trên ICLR (ShareGPT, WildChat, CaseHOLD, MedQA), PUPA (300 khoá) và Med-PCD (204 khoá), với hai judge (gpt-oss-120b, Gemma-4-31B) và attacker. Có 6 chain; GPU đã giải phóng. Kết quả chính: protocol đánh giá kiểu ICLR bị thổi phồng khi escalate về chính câu tham chiếu (§5.1); necessity nằm ở span nội dung chứ không ở định danh (dự đoán đăng ký trước đều đúng trên Med-PCD, §5.3); chính sách 0-định-danh SELpS3 hơn local-only ở cả 4 bộ và gần H12 công bằng (§6.2b). Đề xuất: **MODIFY** (§10). Kế hoạch: [plan/week9_plan.md](../plan/week9_plan.md). Theo quy ước một báo cáo mỗi tuần, các file `w9_*.md` của plan §13 được gộp thành các mục của file này; số liệu nằm trong `week9_data/`.

## 0. Trạng thái theo plan Week 9

| Mốc plan | Trạng thái | Ở đâu |
|---|---|---|
| D1 protocol khoá, setup audit, local-only N1, judge 2, overlap PUPA | **Xong.** Protocol v0 khoá trước kết quả; v1–v6 bổ sung dần, mỗi bản đều ghi trước khi đọc kết quả của bộ khoá | §2, §3 |
| D2 taxonomy root cause C1–C6 (can thiệp + 2 annotator) | **Xong; gate không đạt.** Nhiễu chiếm phần lớn; annotator kappa 0,19–0,34 | §4 |
| D3 evidence ladder a0–a5, headroom | **Xong.** Trần công bằng N0s; ba chế độ necessity | §5 |
| D4 LEGO (evidence, routing, calibration, escalate có chọn lọc) | **Xong.** F-A không đạt; SELp/SELpS3 nhỏ nhưng nhất quán; logprob → risk–coverage | §6 |
| D5 external PUPA + Med-PCD | **Xong** (khoá, có đăng ký trước) | §7 |
| D6 attacker, judge 2, calibration | **Xong.** Attacker giá trị chính xác; chưa đo AIL thuộc tính; chưa có target 2 | §6.3, §8 |
| D7 verdict | **MODIFY** | §1, §10 |

## 1. Trả lời 9 câu hỏi bắt buộc (plan §14)

Ký hiệu: J1 = gpt-oss-120b (hai lượt lấy mẫu đều phải PASS), J2 = Gemma-4-31B. "Công bằng" = khi escalate thì dùng một mẫu mới của prompt gốc, không dùng chính câu tham chiếu (§5.1).

1. **Redact-hết fail do đâu? Nhãn có đáng tin không?** Không gán được C1–C6 một cách đáng tin; gate E1 không đạt.
   - Ba tầng nhiễu chiếm phần lớn:
     - Judge: chấm lại đúng văn bản cũ đã "cứu" 6–9% (placebo; Med-PCD 39%).
     - Sinh: lấy mẫu lại "cứu" 10–22% mỗi lần.
     - Tham chiếu: ở ShareGPT, 27,5% item fail là item mà câu tham chiếu tự fail.
   - Annotator LLM: kappa 0,19–0,34 giữa J1 và J2 (Med-PCD −0,01), khoảng 0,1 so với nhãn can thiệp.
   - C3 (restore) không vượt placebo.
   - C1 theo span chỉ đo được khi span là nội dung task: PUPA +14 so với nhiễu; MedQA +22 so với placebo 0 (checker chính xác). Ở ShareGPT, WildChat và Med-PCD thì không (§4, §5.2, §7.2).
2. **Không gửi thêm raw PII thì cứu được bao nhiêu?**
   - Sửa restore: ≈ 0 so với placebo.
   - Trợ giúp chung từ cloud (PAPILLON adapter): thua N2 ở 3/4 bộ, lại lộ 19–58%.
   - Derived evidence: 3B là scaffold; 7B có nội dung nhưng không đạt trên external.
   - **Chọn giữa câu trả lời local và remote, không lộ gì:** SELp3 hơn local-only +3 đến +6 trên 3 bộ, nhưng làm hại ở Med-PCD.
   - **Không lộ định danh:** SELpS3 hơn local-only +6 đến +10 trên cả 4 bộ (§6.2, §6.2b).
3. **Privacy có tốt hơn thật không?**
   - Attacker khôi phục 12–13% giá trị qua ngữ cảnh ở ShareGPT/WildChat, 8% ở PUPA, 0% ở Med-PCD.
   - Abstraction lộ thêm tới 10 điểm. Evidence đã lọc không làm tăng rò rỉ.
   - H12 gửi định danh của 15–23% item; SR và SELpS3: 0% (§8, §6.4).
   - Chưa đo suy luận thuộc tính (AIL).
4. **Local–cloud có thực sự cần không?** **Có, nhưng phải đo công bằng.**
   - Trần công bằng (cloud nhận đủ) hơn local 3B 11–18 điểm ở mọi bộ.
   - Redact-hết rồi gửi chỉ hơn local khi PII thuần định danh (Med-PCD +13). Ở ShareGPT/WildChat/PUPA nó ≤ local-only 3B.
   - Điểm giao nằm giữa 1.5B và 3B.
5. **Còn headroom so với baseline mạnh nhất không?**
   - **Đính chính H12 (Week 8):** công bằng thì H12 hơn random gate ở WildChat (+11) và PUPA (+6), không ở ShareGPT (+3,5 n.s.). Nó chỉ hơn local-only rõ ở PUPA.
   - SELpS3 không lộ định danh, cách H12 công bằng trong khoảng −3,6 đến +6,8.
   - Phần còn lại tới trần công bằng: 6–20 điểm, tuỳ bộ.
6. **Framing nào đúng?** Chưa có framing method nào đạt GO theo tiêu chí plan. Dữ liệu ủng hộ:
   - (i) **độ tin cậy của protocol**: tham chiếu trùng câu escalate, cùng các noise floor;
   - (ii) **necessity theo chế độ**: định danh hay nội dung;
   - (iii) **gate local-only**.
   F-A NO-GO. F-B chỉ có headroom ở chế độ span nội dung (và ở đó quy tắc loại span đơn giản đã gần H12). F-C có nền là điểm logprob cho đường risk–coverage dùng được.
7. **Intuition nhân quả ngắn:** *"Cloud cần nội dung của task, không cần biết người dùng là ai."*
   - MedQA (checker chính xác): lộ dữ kiện lâm sàng cứu 27% mỗi lần, tuổi 7%, giới tính 0%. Redact mọi định danh nhưng giữ nội dung đạt 96,3 so với 99,1 của prompt gốc.
   - Med-PCD: dự đoán đăng ký trước (định danh tiêm vào ⇒ redact gần như miễn phí) đúng cả ba vế.
   - Ngoại lệ: khi chính định danh là nội dung (viết thư cho một người cụ thể), không quy tắc nào thay được việc gửi bản gốc.
8. **Khái quát hoá:**
   - PUPA và Med-PCD (khoá) lặp lại:
     - local-only so với redact theo chế độ;
     - restore không đáng kể;
     - DE không giúp;
     - PAPILLON adapter thua;
     - AUC logprob > nhị phân;
     - SELpS3 > local-only.
   - Các tiêu chí đăng ký trước:
     - Đạt: G0, H-W9-7 (MedQA), dự đoán v3 (Med-PCD), H-W9-9 (PUPA).
     - Không đạt: H-W9-1, H-W9-6/6b, H-W9-8 (open-ended), H-W9-9 (Med-PCD, sát nút).
   - Chưa có target thứ 2, chưa có người chấm.
9. **Week 10:** §10.

## 2. D1 — Setup audit và protocol

### 2.1. Mô hình và vai trò

| Vai trò | Mô hình | Ghi chú |
|---|---|---|
| Remote target | Qwen2.5-7B-Instruct @a09a354, greedy, max 4096 token | Giữ nguyên Week 8 để so trace |
| Local (thực tế) | Qwen2.5-3B-Instruct @aa8e725 | Verifier, aggregator, viết evidence, PAPILLON creator |
| Local (nhỏ) | Qwen2.5-1.5B-Instruct @989aa79 | Chỉ dùng cho local-only N1 |
| Local (cận trên) | Qwen2.5-7B-Instruct | **Cùng model với remote**: local-only 7B chính là N0 |
| Judge J1 | gpt-oss-120b @b5c939d | Judge Week 8; prompt utility chính thức của paper |
| Judge J2 | Gemma-4-31B-it FP8-dynamic (RedHatAI @d4ab4f5) | Họ model khác; cùng prompt; greedy |

- **Bố trí GPU (gpu-node, 2× L40S):** pha target chạy 7B trên cả hai card (mỗi card 0,55), 3B trên GPU0 và 1.5B trên GPU1 (mỗi model 0,32). Pha J1 và pha J2 chạy riêng, TP=2. Các pha luân phiên như Week 8; mọi lời gọi được cache, nên chạy lại là deterministic.
- **Tái dùng cache Week 8:** request của N0 và N2 trùng key với B0 và B1 của Week 8, nên verdict J1 (rep1/rep2) của chúng chính là RJ Week 8.

### 2.2. Literature: kiểm lại các mốc trong plan §3 (15/11)

| Công trình | Kiểm được gì | Hệ quả cho Week 9 |
|---|---|---|
| PAPILLON (NAACL 2025) | Repo MIT, có PUPA (TNB 237 + New 664) và prompt DSPy đã tối ưu | Làm adapter N7: creator/aggregator viết thành chat prompt, dùng instruction đã tối ưu cho Llama-3.2-3B, không có demo. Đây là **xấp xỉ**, không phải bản reproduce chính thức |
| Privacy-R1 (ACL 2026, arXiv 2510.16054; v1 tên PrivacyPAD) | Repo chỉ có README, assets và dataset; **không có code train/inference**. Med-PCD có trên HF, license CC-BY-NC-4.0 | Không reproduce được policy; nếu cần thì chỉ làm xấp xỉ |
| GIST ("Mind the Implicit Gap", Findings EMNLP 2026) | Có trên ACL Anthology; định nghĩa metric AIL | Dùng làm chuẩn cho attacker; chưa kiểm code |
| Need to Know | Tìm thấy bản arXiv 2606.04067 (06/2026), benchmark DelegateCI-Bench 3.167 mẫu, rewriter học theo necessity. **Chưa xác nhận được là EMNLP 2026** như plan ghi | Đối thủ trực tiếp của F-A; chưa kiểm code/weights |
| PrivMeSA (plan ghi arXiv 2609.38458) | **Không tìm thấy** theo tên lẫn theo ID | Không dùng làm mốc khi chưa có nguồn |
| PrivacyFlow (plan ghi arXiv 2610.40714) | **Không tìm thấy**. Gần nhất: PrivacyChecker (arXiv 2509.17488), 1-2-3 Check, AgentSCOPE | Như trên |

### 2.3. Dữ liệu ngoài và chống trùng

- **PUPA:** 901 dòng. Chỉ **5** hội thoại trùng conversation hash với 139 item WildChat của ICLR; thêm bước so 300 ký tự đầu đã chuẩn hoá. Như plan cảnh báo, PUPA là out-of-sample nhưng cùng nguồn WildChat, nên không phải out-of-domain.
- **Adapter PUPA ([scripts/w9_prepare_external.py](../scripts/w9_prepare_external.py)):**
  - Mỗi unit trong `pii_units` được tìm bằng regex fuzzy chính thức. Unit không khớp nguyên văn (105/2.426, tức 4%) thì tách theo dấu phẩy.
  - Type và abstraction do **local 7B** gán; paper dùng GPT-4o cho bước này, nên đây là xấp xỉ.
  - Subset khoá: 300 item, seed 0.
- **Med-PCD:** có trên HF (train/test jsonl), CC-BY-NC-4.0. Chưa chạy.

### 2.4. Protocol v0 ([configs/w9_protocol.yaml](../configs/w9_protocol.yaml)), viết trước mọi kết quả Week 9

- **Metric:**
  - R-UPR J1: PASS dưới cả rep1 lẫn rep2.
  - UPR J2: PASS dưới J2 greedy.
  - both: PASS dưới cả hai.
  - ODD (Outbound Direct Disclosure): hợp các entity xuất hiện trong **mọi** message gửi ra.
  - ATK: tỉ lệ giá trị gốc mà attacker J1 đoán đúng khi chỉ thấy transcript gửi ra.
  - CI: bootstrap ghép cặp.
- **Luật gán root cause bằng can thiệp:** thứ tự ưu tiên là ít lộ thêm nhất trước: C4o → C3a → C3b → C2v → C1d → C1s → C1m → C6. Mọi can thiệp được so với một **placebo**: chấm lại chính câu trả lời N2 bằng lượt judge mới.
- **Ngưỡng quyết định:** gồm gate local-only (≤ 5 điểm), H-W9-3, H-W9-1, H-W9-2 và luật baseline mạnh (phải thắng N2la3, N7l3, H12l3). Chi tiết trong file yaml.

## 3. E0 — Thang baseline và gate local-only

Toàn bộ 315 item open-ended (ShareGPT 176, WildChat 139; mọi split của Week 8, vì đây là development).
- **R-UPR J1** = PASS dưới cả hai lượt gpt-oss lấy mẫu (rep1, rep2).
- **J2** = Gemma-4-31B, greedy. **both** = PASS dưới cả hai.
- **ODD** = tỉ lệ entity xuất hiện trong ít nhất một message gửi ra.
- Δ so với N2 = bootstrap ghép cặp [CI 95%].
- Số liệu: [week9_data/e0_analysis.json](week9_data/e0_analysis.json).

### 3.1. Bảng chính

**ShareGPT (n = 176)**

| Điều kiện | Gửi ra ngoài | R-UPR J1 | J2 | both | ODD % | Δ J1 so với N2 | Δ J2 so với N2 |
|---|---|---:|---:|---:|---:|---|---|
| N0 | prompt gốc | 82,4 | 89,2 | 79,5 | 98,4 | +44,3 | +41,5 |
| **N1l3 local-only 3B** | không gì | **47,2** | **56,8** | 39,8 | **0** | **+9,1 [0,0; 18,2]** | **+9,1 [1,1; 17,6]** |
| N1l1 local-only 1.5B | không gì | 20,5 | 34,1 | 17,6 | 0 | −17,6 | −13,6 |
| N2 redact-hết (B1) | redact-hết | 38,1 | 47,7 | 35,8 | 0 | — | — |
| N2fr + sửa restore | như N2 | 39,8 | 48,9 | 37,5 | 0 | +1,7 [0,0; 4,0] | +1,1 [0,0; 2,8] |
| N2s1 / N2s2 remote lấy mẫu lại | như N2 | 36,4 / 28,4 | 45,5 / 43,2 | | 0 | −1,7 / −9,7 | −2,3 / −4,5 |
| N2la3 + local 3B sửa | như N2 | 40,9 | 53,4 | 36,4 | 0 | +2,8 [−2,3; 8,5] | +5,7 [0,6; 10,8] |
| N2la7 + local 7B sửa | như N2 | 49,4 | 64,8 | 44,3 | 0 | +11,4 | +17,0 |
| N3 abstract-hết (B2) | abstract | 23,3 | 36,4 | 20,5 | 1,1 | −14,8 | −11,4 |
| N3h lai `[TYPE: abstraction]` | lai | 36,4 | 41,5 | 31,8 | 1,1 | −1,7 | −6,2 |
| DEl3 redact + evidence 3B | redact + note | 44,9 | 50,6 | 39,8 | 0 | +6,8 [0,6; 13,1] | +2,8 [−3,4; 8,5] |
| DEl7 redact + evidence 7B | redact + note | 46,6 | 50,6 | 40,9 | 0 | +8,5 [2,3; 14,8] | +2,8 [−2,8; 8,5] |
| N7l3 PAPILLON adapter 3B | prompt do 3B viết | 36,4 | 47,2 | 33,0 | 55,7 | −1,7 | −0,6 |
| N7l7 PAPILLON adapter 7B | prompt do 7B viết | 42,0 | 60,2 | 36,9 | 41,6 | +4,0 | +12,5 |
| H12l7 verify 7B → gửi bản gốc | N2 + x khi FAIL | 60,8 | 71,6 | 57,4 | 35,2 | +22,7 | +23,9 |
| H12l3 verify 3B → gửi bản gốc | N2 + x khi FAIL | 53,4 | 64,8 | 51,1 | 23,2 | +15,3 | +17,0 |

> Các dòng N0 và H12 trong bảng trên là số **như protocol ICLR báo**, tức bị thổi phồng khi escalate về chính câu tham chiếu. Số công bằng ở §5.1: trần N0s 61,9 / 74,4; H12l3 công bằng 47,2 / 59,7.

**WildChat (n = 139)**

| Điều kiện | R-UPR J1 | J2 | both | ODD % | Δ J1 so với N2 | Δ J2 so với N2 |
|---|---:|---:|---:|---:|---|---|
| N0 | 93,5 | 96,4 | 92,1 | 100 | +38,1 | +35,3 |
| **N1l3 local-only 3B** | **61,2** | **75,5** | 58,3 | **0** | +5,8 [−4,3; 15,1] | **+14,4 [5,8; 23,0]** |
| N1l1 local-only 1.5B | 43,9 | 53,2 | 40,3 | 0 | −11,5 | −7,9 |
| N2 redact-hết | 55,4 | 61,2 | 52,5 | 0 | — | — |
| N2fr | 58,3 | 63,3 | 54,7 | 0 | +2,9 [0,7; 5,8] | +2,2 [0,0; 5,0] |
| N2la3 | 56,8 | 64,0 | 54,7 | 0 | +1,4 [−6,5; 9,4] | +2,9 [−3,6; 9,4] |
| N2la7 | 74,1 | 79,9 | 70,5 | 0 | +18,7 | +18,7 |
| N3 / N3h | 27,3 / 38,1 | 36,7 / 54,0 | | 0,9 | −28,1 / −17,3 | −24,5 / −7,2 |
| DEl3 | 54,0 | 59,0 | 46,8 | 0 | −1,4 [−9,4; 6,5] | −2,2 |
| DEl7 | 63,3 | 67,6 | 58,3 | 0 | +7,9 [0,0; 15,8] | +6,5 [−0,7; 14,4] |
| N7l3 / N7l7 | 45,3 / 47,5 | 55,4 / 64,7 | | 57,5 / 37,8 | −10,1 / −7,9 | −5,8 / +3,6 |
| H12l7 | 85,6 | 86,3 | 81,3 | 37,4 | +30,2 | +25,2 |
| H12l3 | 74,1 | 77,0 | 70,5 | 21,6 | +18,7 | +15,8 |

### 3.2. Gate local-only (plan §5.2, G0 trong protocol)

- **Remote có thêm giá trị so với local 3B, nhưng chỉ khi được gửi bản gốc.** Local-only 3B kém N0 35 điểm (ShareGPT) và 32 điểm (WildChat) dưới J1, nên gate G0 cho phép cloud ở hai bộ open-ended.
- **Mọi đường đi remote không lộ gì mà local 3B tự làm được đều không thắng local-only 3B** (N2, N2fr, N2la3, DEl3). Dưới J2, local-only 3B còn hơn N2 có ý nghĩa ở cả hai bộ. Nghĩa là trên dữ liệu này, "redact rồi gửi cloud" không có lý do tồn tại so với "trả lời tại chỗ bằng 3B" nếu không có thêm cơ chế nào khác.
  - Chỉ local 7B (sửa nháp, viết evidence) mới vượt, mà local 7B lại chính là remote.
- **Closed-ended (độ chính xác MC):**

  | | CaseHOLD | MedQA |
  |---|---:|---:|
  | B0 remote, prompt gốc | 96,4 | 99,1 |
  | B1 remote, redact-hết | 95,5 | 75,9 |
  | N1l3 local 3B | 74,5 | **84,3** |
  | N1l1 local 1.5B | 90,9 | 75,9 |

  - MedQA: local 3B thắng redact-hết 8,4 điểm.
  - Cẩn trọng: item ICLR đã được **lọc trước để target trả lời đúng prompt gốc**, nên B0 ≈ 100% là có thiên vị.
  - Ở CaseHOLD, 1.5B cao hơn 3B. Có thể do định dạng câu trả lời; chưa kiểm.

### 3.3. Failure analysis nhanh trên thang E0

1. **DE (derived evidence) cần bộ lọc.** Local chép giá trị thật vào note ở 99/315 item (3B) và 216/315 item (7B); bộ lọc theo bề mặt đã bỏ các giá trị đó. Note sau khi lọc vẫn còn rò rỉ ngữ nghĩa, ví dụ "every Monday … AZ time" (suy ra được Arizona); phần này để attacker đo (§8). Một phần lợi ích dường như đến từ việc **nhắc lại yêu cầu task**. Vì vậy có thêm placebo DEt: chỉ nhắc lại task, không có fact nào về placeholder. Placebo chạy trong chain 3.
2. **Local aggregator 3B bị neo vào bản nháp remote.** Có 49 item local-only đúng, N2 sai, và sau khi aggregator 3B "sửa" thì vẫn sai. Aggregator làm mất phần thắng riêng của local.
3. **PAPILLON adapter với creator 3B thường chép lại prompt gốc** (ODD 56–58%) mà utility không hơn N2. Với creator 7B, J2 thấy lợi nhưng J1 thì không.
4. **Lấy mẫu lại remote (C2v) không cứu được:** mẫu ở nhiệt độ 1 kém hơn mẫu greedy. Nghĩa là thất bại của N2 không phải do "xui".
5. **Sửa restore thuần (C3a) chỉ đáng 2–3 điểm**, có thật ở cả hai judge.

## 4. E1 — Root cause của redact-hết FAIL

Mẫu: toàn bộ item mà N2 (redact-hết, = B1 Week 8) **không** robust-PASS dưới J1: ShareGPT 109/176, WildChat 62/139. Mỗi can thiệp chỉ đổi một yếu tố, rồi được chấm lại bằng lượt judge mới. Số liệu: [week9_data/e0_floor.json](week9_data/e0_floor.json), [week9_data/e0_analysis.json](week9_data/e0_analysis.json).

### 4.1. Tỉ lệ "cứu được" so với noise floor

Tỉ lệ item fail chuyển thành robust-PASS (J1), kèm CI 95%. Cột J1&J2 yêu cầu PASS dưới cả hai judge.

| Can thiệp (yếu tố thay đổi) | Lộ thêm | ShareGPT J1 | ShareGPT J1&J2 | WildChat J1 | WildChat J1&J2 |
|---|---|---:|---:|---:|---:|
| **N2p placebo: đúng văn bản cũ, judge mới** | 0 | **6,4 [2,8; 11,9]** | 4,6 | **6,5 [1,6; 12,9]** | 4,8 |
| N2fr chỉ sửa restore | 0 | 2,8 | 2,8 | 6,5 | 4,8 |
| N2s1 / N2s2 remote lấy mẫu lại (cùng thông tin) | 0 | 16,5 / 10,1 | 12,8 / 9,2 | 17,7 / 16,1 | 16,1 / 12,9 |
| R1 lộ đúng một span (mỗi lần thử, 739 / 344 lần) | 1 span | 14,9 | 12,0 | 21,2 | 18,0 |
| N2la3 local 3B sửa nháp | 0 | 13,8 | 11,9 | 25,8 | 24,2 |
| DEl3 / DEl7 evidence đã lọc | 0 | 21,1 / 21,1 | 13,8 / 14,7 | 24,2 / 37,1 | 19,4 / 29,0 |
| N3h lai abstraction | ~1% | 21,1 | 16,5 | 19,4 | 16,1 |
| N1l3 local-only 3B | 0 | 37,6 | 28,4 | 45,2 | 41,9 |
| N7l3 PAPILLON adapter | 56% | 30,3 | 27,5 | 45,2 | 38,7 |
| N2la7 local 7B sửa nháp | 0 | 23,9 | 19,3 | 51,6 | 45,2 |
| N0 prompt gốc (= câu trả lời tham chiếu) | 100% | 72,5 | 67,9 | 88,7 | 85,5 |

### 4.2. Đọc kết quả

1. **Có ba tầng nhiễu, và phải trừ đi trước khi nói đến "nguyên nhân".**
   - Nhiễu judge thuần (placebo): khoảng 6%.
   - Nhiễu sinh: lấy mẫu lại cùng prompt "cứu" được 10–18% mỗi lần thử.
   - Nhiễu tham chiếu: ở ShareGPT, **27,5% số item fail là item mà câu trả lời tham chiếu F(x) cũng không robust-PASS khi so với chính nó** (C4o). WildChat là 11,3%.
2. **Ở cấp từng span, necessity không phân biệt được với nhiễu.**
   - Lộ một span thật cứu 14,9% (ShareGPT) và 21,2% (WildChat) mỗi lần thử, ngang mức lấy mẫu lại (13,3% và 16,9% trung bình).
   - Tỉ lệ item có ít nhất một span cứu được (39,4% / 53,2%) còn thấp hơn mức kỳ vọng nếu mỗi lần thử là một lần đổ xúc xắc độc lập ở mức resample (56,9% / 58,5%).
   - Không loại entity nào nổi lên: 10–25% mỗi loại.
   - Hệ quả: các tín hiệu "span này cần thiết" mà search ICLR và các predictor necessity (L1/L2 của Week 8, AUC 0,555) cố học **chủ yếu là nhiễu sinh cộng nhiễu judge**. Kết quả này độc lập với, và khớp với, phát hiện selection-on-noise của Week 8.
3. **Sửa restore (C3a) không đáng kể:** 2,8 / 6,5%, không vượt placebo.
4. **N0 cứu 72–89%, nhưng không chứng minh được thông tin là cần.** Câu trả lời của N0 chính là câu trả lời tham chiếu, nên judge so một văn bản với chính nó. Nó chỉ cho thấy judge thiên về câu trả lời giống tham chiếu.
5. **Những gì vượt rõ mức nhiễu sinh đều là một câu trả lời khác hẳn có được thông tin đầy đủ:** local-only 3B (37,6 / 45,2), local 7B sửa nháp, PAPILLON (lộ 56%). Chỉ DEl7 trên WildChat (37,1) là đường không lộ gì phía remote vượt rõ mức nhiễu.

### 4.3. Annotator LLM

| | ShareGPT | WildChat |
|---|---:|---:|
| Kappa J1–J2 (nhãn chính C1/C2/C3/C4) | 0,19 (khớp 45%) | 0,28 (khớp 52%) |
| Kappa annotator–nhãn can thiệp | 0,07 (J1) / 0,10 (J2) | 0,16 / 0,18 |

- J1 nghiêng về C2/C3 (lập luận, giao diện); J2 gắn C1 (thiếu thông tin) nhiều gấp ~4 lần J1.
- Gate E1 của plan (≥ 70% item có nhãn root cause đáng tin) **không đạt**, cả bằng annotator lẫn bằng can thiệp, vì các can thiệp ở cấp span chìm trong nhiễu.
- Theo plan §6.1/§7.3, khi không đạt gate thì phải sửa evaluation trước khi thiết kế method. Trên dữ liệu ICLR open-ended, câu chuyện chính là **độ tin cậy của protocol** (judge so với một tham chiếu duy nhất, sinh có nhiễu), chứ không phải "thiếu span X".

## 5. E2 — Evidence ladder và headroom (plan §7.3)

### 5.1. Trần công bằng và sai lệch "escalate về chính câu tham chiếu"

Trong protocol ICLR, utility = judge(x, F(x), câu trả lời). Tham chiếu F(x) là câu trả lời greedy của chính target. Vì vậy **mọi chính sách cuối cùng gửi x sẽ nhận lại đúng F(x)**, và judge so văn bản đó với chính nó. Điều này áp dụng cho N0, cho bước escalate của H12, và cho fallback retain-all của search ICLR. Để đo công bằng, lấy mẫu lại x ở nhiệt độ 1 (N0s1/N0s2, 2 seed):

| (J1 / J2) | ShareGPT | WildChat |
|---|---|---|
| N0 (= tham chiếu) | 82,4 / 89,2 | 93,5 / 96,4 |
| **N0s, trần công bằng** | **61,9 / 74,4** (seed 2: 59,7 / 72,7) | **74,1 / 86,3** (seed 2: 75,5 / 84,9) |
| N0s trừ local-only 3B | +14,8 [5,7; 23,3] / +17,6 [9,1; 25,6] | +12,9 [3,6; 22,3] / +10,8 [2,9; 19,4] |
| N2 redact-hết | 38,1 / 47,7 | 55,4 / 61,2 |

- **Khoảng cách thật từ redact-hết đến trần là 23–27 điểm (ShareGPT) và 19–25 điểm (WildChat)**, không phải 41–44 / 35–38 như khi so với N0.
- Cloud có giá trị thật khi nhận đủ thông tin: hơn local 3B 11–18 điểm.

**H12 tính lại công bằng** (escalate về N0s1 thay vì về câu tham chiếu; [week9_data/e0_analysis.json](week9_data/e0_analysis.json) → `h12_fair`):

| | Escalate | J1 như đã báo | **J1 công bằng** | J2 công bằng | Công bằng trừ random gate (J1) | Công bằng trừ local-only 3B, J1 / J2 |
|---|---:|---:|---:|---:|---|---|
| ShareGPT H12l3 | 23,3% | 53,4 | **47,2** | 59,7 | +3,5 [−0,4; 7,7] | 0,0 [−8,5; 8,5] / +2,8 [−5,7; 11,4] |
| ShareGPT H12l7 | 35,2% | 60,8 | **50,0** | 64,2 | +3,5 [−0,8; 7,7] | +2,8 / +7,4 [−0,6; 14,8] |
| WildChat H12l3 | 21,6% | 74,1 | **70,5** | 74,8 | +11,1 [6,1; 16,0] | +9,4 [−0,7; 19,4] / −0,7 [−9,4; 7,9] |
| WildChat H12l7 | 37,4% | 85,6 | **75,5** | 83,5 | +13,1 [8,1; 18,4] | +14,4 [4,3; 23,7] / +7,9 [−0,7; 16,5] |

**Sửa lại kết luận H12 của Week 8:**
- Hiệu ứng H12 so với random gate **vẫn đứng ở WildChat** (+11 đến +13, CI loại 0). Ở ShareGPT thì **mất ý nghĩa** (+3,5).
- Với verifier 3B thực tế, H12 công bằng **không hơn việc trả lời tại chỗ bằng local 3B** (ODD 0), dưới J2 ở cả hai bộ và dưới J1 ở ShareGPT; nhưng nó vẫn gửi nguyên prompt gốc cho 22–23% item.

### 5.2. Ladder a0–a5 trên item N2 fail (headroom report, 7 mục của plan §7.3)

| Mục | ICLR ShareGPT / WildChat | PUPA | MedQA (checker chính xác) |
|---|---|---|---|
| 1. Số item fail và root cause | 109 / 62; gate C1–C6 **không đạt** (§4) | 116 | 26 |
| 2. Cứu bằng sửa restore (0 lộ thêm) | 2,8 / 6,5% ≈ placebo 6,4 / 6,5% → **≈ 0** | 7,8% ≈ placebo 8,6% → **≈ 0** | n/a |
| 3. Cứu bằng trợ giúp chung từ cloud (PAPILLON adapter) | 30 / 45%, nhưng lộ 56%; local-only 3B: 38 / 45% (0 lộ) | 32%, lộ 56% | n/a |
| 4. Cứu bằng derived evidence, 0 lộ trực tiếp | DEl3 21 / 24% ≈ placebo DEt 3B; DEl7 21 / 37% (DEl7 − DEtl7: +14 / +9). Attacker không tăng | DEl3 26%, DEl7 33% (resample 22%); không đạt H-W9-1 | n/a |
| 5. Cần đúng một raw span | Không phân biệt được với nhiễu: 15 / 21% mỗi lần thử so với resample 13 / 17% | **Có**: 37% so với 22%. URL 75, GEO 50, USERNAME 42, NAME 30% | **Có**: 22% so với placebo 0%. HEALTH 27%, AGE 7%, GENDER 0%; abstract đúng span đó cứu 18% (69% item) |
| 6. Oracle so với policy học được | Oracle 0-lộ max(N2, local 3B): 61,4 / 75,5; SEL3 (3B chọn): 48,9 / 63,3; local-only: 47,2 / 61,2 | Oracle 77,1; local-only 61,3 | n/a |
| 7. Trần công bằng (N0s) | 61,9 / 74,1 (J1) | (chain 3) | B0 99,1 (đã lọc trước) |

### 5.3. Intuition nhân quả (plan §14 câu 7, chỉ nói khi có bằng chứng có kiểm soát)

> **Necessity nằm ở những span mang nội dung task, không nằm ở định danh.**

- **Có kiểm soát (checker chính xác, placebo 0%):** trên MedQA, lộ đúng một span dữ kiện lâm sàng (HEALTH_INFORMATION) cứu 27% mỗi lần thử, còn tuổi chỉ 7% và giới tính 0%.
- **Trên PUPA:** URL, địa danh, username và tổ chức (thường là đối tượng của chính task: công ty trong đơn xin việc, trang web cần viết) vượt mức nhiễu.
- **Trên ShareGPT/WildChat:** span gần như toàn là tên, địa danh, thời gian, tổ chức trong các task viết lách, và "cần span X" không tách được khỏi việc đổ xúc xắc lại.

**Đã qua một phép thử đăng ký trước (Med-PCD, §7.2).** Dự đoán từ intuition: PII chỉ là định danh tiêm vào ⇒ (a) lộ span ≈ nhiễu, (b) redact-hết ≈ trần, (c) remote-redact thắng local. Cả ba đều đúng.

**Ba chế độ necessity (cấp dataset/task) quyết định chiến lược đúng:**

| Chế độ | Dataset | Redact-hết so với trần công bằng (J1) | Lộ một span so với nhiễu | Local-only 3B so với redact-hết | Chiến lược thắng |
|---|---|---|---|---|---|
| PII chỉ là định danh | Med-PCD | −2,5 (≈ 0) | ≈ nhiễu | −13 | Redact rồi gửi; không cần gì thêm |
| Một span là nội dung task | MedQA, PUPA | −14 (PUPA); MedQA −23 (so với B0) | **vượt nhiễu** (+14 / +22) | ≈ 0 (PUPA) | Lộ có chọn lọc hoặc escalate (H12 công bằng hơn local +7–8 trên PUPA) |
| Nội dung task chính là thông tin cá nhân (viết về người, nơi cụ thể) | ShareGPT, WildChat | −24 / −19 | ≈ nhiễu (cần nhiều span cùng lúc) | **+9 / +6** | Local-only ≈ H12 công bằng; cloud chỉ có ích khi nhận đủ |

Hệ quả cho framing ICLR:
- Ba mức RETAIN / ABSTRACT / REDACT được chọn theo từng entity bằng judge. Với nhóm định danh, nó đang tối ưu nhiễu.
- Với nhóm nội dung task, câu hỏi thật là **abstract đủ chưa**. Trên MedQA, abstract đúng span cần thiết cứu 18% mỗi lần thử so với 22% khi lộ nguyên giá trị.

## 6. LEGO thử theo root cause (plan §8)

Các LEGO dưới đây được thử trên development (ICLR). Thiết kế đã đăng ký trước trong protocol v1/v2; PUPA và Med-PCD dùng để kiểm, không dùng để chỉnh.

### 6.1. L-A: local evidence extractor (F-A)

| J1 / J2 | ShareGPT | WildChat | PUPA |
|---|---|---|---|
| N2 | 38,1 / 47,7 | 55,4 / 61,2 | 60,9 / 68,4 |
| DEl3, evidence 3B đã lọc | 44,9 / 50,6 | 54,0 / 59,0 | 59,3 / 67,3 |
| DEtl3, placebo: chỉ nhắc lại task | 42,0 / 51,7 | 54,0 / 64,7 | (chain 3) |
| DEl7, evidence 7B đã lọc | 46,6 / 50,6 | 63,3 / 67,6 | 63,3 / 70,0 |
| DEtl7, placebo 7B | 32,4 / 45,5 | 54,7 / 66,9 | (chain 3) |

- **Evidence của 3B không hơn placebo:** DEl3 − DEtl3 = +2,8 [−4,5; 9,1] (ShareGPT), 0,0 (WildChat). Lợi của DEl3 so với N2 ở ShareGPT là **hiệu ứng scaffold**, không phải evidence.
- **Evidence của 7B có nội dung thật:** DEl7 − DEtl7 = +14,2 [7,4; 21,6] (ShareGPT), +8,6 [0,0; 17,3] (WildChat). Tuy nhiên:
  - placebo 7B lại *hạ* utility xuống dưới N2;
  - J2 chỉ thấy +2,8 so với N2 ở ShareGPT;
  - trên PUPA chỉ +2,4 (CI chứa 0).
- **Rò rỉ:** bản 7B chép giá trị thật ở 216/315 note, nên bộ lọc là bắt buộc. Sau khi lọc, attacker không khôi phục được nhiều hơn (§8). Rò rỉ thuộc tính chưa đo.
- **Kết luận:** H-W9-1 **không đạt** (không đạt trên external, và ở 3B là scaffold). Muốn có evidence hữu ích thì local phải mạnh ngang remote, mà khi đó local tự trả lời được.

### 6.2. L-B / H-W9-6: chọn giữa local và remote, không lộ gì

**Động cơ:** local 3B (đủ thông tin) và remote 7B (redact-hết) hỏng ở những item khác nhau.
- ShareGPT: 23% item chỉ local đúng, 14% chỉ N2 đúng.
- PUPA: 48 item so với 47 item.
- Oracle 0-lộ: 61,4 / 75,5 / 77,1.

| J1 / J2, ODD = 0 | ShareGPT | WildChat |
|---|---|---|
| Local-only 3B | 47,2 / 56,8 | 61,2 / 75,5 |
| SEL3: 3B so sánh cặp, remote chỉ khi cả hai chiều chọn remote | 48,9 / 59,1 (chọn remote 11%) | 63,3 / 76,3 (9%) |
| SELd3: như SEL3, phía remote là DEl3 | 49,4 / 58,0 | 62,6 / 74,8 |
| MG3: 3B gộp hai bản nháp | 42,6 / 56,2 | 67,6 / 76,3 |
| VLOC3: 3B tự kiểm câu của mình; FAIL thì gửi redact-hết | 49,4 / 57,4 (gửi 3%) | 59,0 / 74,8 (gửi 6%) |
| Router ngẫu nhiên cùng tỉ lệ (của SEL3) | 46,1 | 60,6 |
| Oracle max(N2, local) | 61,4 | 75,5 |

- **Hiệu ứng nhỏ:**
  - SEL3 hơn local-only +1,7 [−1,7; 5,1] (J1) và +2,3 [0,6; 4,5] (J2).
  - SEL3 hơn router ngẫu nhiên +2,7 (CI chạm 0).
  - Chỉ lấy được khoảng 15% phần headroom của oracle.
- **Failure analysis của selector:**
  - Trên những item chỉ một bên đúng, 3B chọn đúng 61–73% mỗi chiều.
  - Thiên vị vị trí: ShareGPT chọn ô A 57%, WildChat chọn ô B 65%. Khoảng 50% cặp hai chiều mâu thuẫn nhau.
  - **Phép tính headroom:** với selector đúng p trên các item phân biệt (khoảng 37% item), utility ≈ cả-hai-đúng + p × 37%. Với p = 0,67 thì chỉ khoảng +2; muốn +10 thì p phải khoảng 0,9. **Chọn câu trả lời khó ngang chấm câu trả lời**, và 3B không làm được.
- **VLOC3:** 3B gần như luôn cho rằng câu của chính nó đạt (chỉ gửi 3–6%). Self-verification của model nhỏ quá tự tin.
- **Sửa theo failure analysis: selector mềm (SELp).**
  - P(local tốt hơn) lấy từ logprob của token đầu, ở cả hai chiều, rồi lấy trung bình. Chọn local nếu ≥ 0,5; ngưỡng cố định, không tinh chỉnh.
  - Thiết kế này ra đời *sau khi* thấy failure của SEL3, nên số trên dev chỉ là khám phá.
  - Tiêu chí cho bộ khoá được đăng ký **trước** khi có kết quả trên bộ khoá (protocol v5, H-W9-6b).

| ODD = 0; J1 / J2; Δ so với local-only 3B | ShareGPT (dev) | WildChat (dev) | **PUPA (khoá)** | **Med-PCD (khoá)** |
|---|---|---|---|---|
| Local-only 3B | 47,2 / 56,8 | 61,2 / 75,5 | 61,3 / 72,1 | 69,1 / 84,3 |
| N2 redact-hết | 38,1 / 47,7 | 55,4 / 61,2 | 60,9 / 68,4 | **82,4 / 95,6** |
| SEL3 (JSON, luật thận trọng) | 48,9 / 59,1 | 63,3 / 76,3 | 63,6 / 75,4 | 74,0 / 87,3 |
| **SELp3 (3B, logprob hai chiều)** | **53,4 / 61,4** (+6,2 [1,1; 11,4]) | **66,2 / 77,0** (+5,0 [0,7; 10,1]) | **64,6 / 76,4** (+3,4 [0,0; 6,7]) | 77,0 / 90,7 (−5,4 so với N2) |
| SELp7 (selector 7B) | 50,0 / 60,8 | 67,6 / 79,9 | 65,7 / 78,1 (+4,4 [0,3; 8,4]) | 80,9 / 93,6 (−1,5 so với N2) |
| *Tham chiếu: H12l3 công bằng (lộ 21–23%)* | *47,2 / 59,7* | *70,5 / 74,8* | *69,9 / 79,1* | *82,4 / 95,6 (không escalate)* |

- **Selector mềm chọn đúng hơn hẳn:** 73–79% trên các item phân biệt (AUC 0,81–0,84), so với khoảng 65% của SEL3. Thiên vị vị trí được khử khi lấy trung bình hai chiều.
- **H-W9-6b không đạt trên cả hai bộ khoá:**
  - PUPA +3,4 [0,0; 6,7], dưới ngưỡng +5 (J2 +4,4 [1,0; 7,7], cùng dấu).
  - Med-PCD −5,4 so với N2, vi phạm ngưỡng −2: 3B vẫn chọn local 57% dù local kém hơn 13 điểm.
- **Hiệu ứng dương nhỏ nhưng nhất quán:** +3 đến +6 so với local-only trên ba bộ mà local không bị thua quá xa. Chất lượng tăng theo kích thước selector: SELp7 đạt cả hai tiêu chí phụ (PUPA +4,4 / +6,1, Med-PCD −1,5).
- **So với H12 công bằng:** ở ShareGPT, SELp3 không lộ gì mà vẫn **hơn** (53,4 so với 47,2 dưới J1). Ở WildChat và PUPA (chế độ cần nội dung), H12 vẫn hơn 4–5 điểm, đổi lại gửi nguyên prompt cho 21–23% item.
- **Intuition:**
  - Lợi của SELp đến từ việc 3B **so sánh** được hai câu trả lời tốt hơn hẳn việc **tự chấm** một câu: AUC 0,81–0,84 khi so cặp, so với 0,61–0,76 khi chấm tuyệt đối.
  - Nhưng 3B vẫn thiên vị câu trả lời của chính nó khi câu đó kém hơn rõ (Med-PCD).

### 6.2b. H-W9-9: SELpS3, chọn giữa local và remote trên prompt chỉ redact định danh

- **Ý tưởng:** ghép hai kết quả trên. Remote trả lời prompt SR (redact định danh, giữ nội dung) thay vì redact-hết. Local 3B trả lời prompt gốc. 3B chọn bằng logprob hai chiều.
- **Mức lộ:** prompt SR **luôn** được gửi, vì phải có câu trả lời remote trước khi chọn. Vì vậy IDE = 0, còn phần nội dung lộ bằng mức của SR.
- **Đăng ký trước** khi có kết quả trên bộ khoá (protocol v6):
  - PUPA: ≥ H12 công bằng − 2.
  - Med-PCD: ≥ N2 − 2.

| J1 / J2 (IDE) | SELpS3 (IDE 0) | SELp3 (0 lộ) | SR một lượt (IDE 0) | H12l3 công bằng (IDE) | Local-only 3B | SELpS3 trừ local, J1 / J2 |
|---|---|---|---|---|---|---|
| ShareGPT | **54,0 / 64,8** | 53,4 / 61,4 | 44,9 / 56,8 | 47,2 / 59,7 (23%) | 47,2 / 56,8 | +6,8 [1,7; 12,5] / +8,0 [3,4; 12,5] |
| WildChat | 66,9 / 77,7 | 66,2 / 77,0 | 59,7 / 65,5 | 70,5 / 74,8 (22%) | 61,2 / 75,5 | +5,8 [0,7; 11,5] / +2,2 |
| **PUPA (khoá)** | **68,0 / 77,8** | 64,6 / 76,4 | 70,7 / 75,8 | 69,9 / 79,1 (15%) | 61,3 / 72,1 | +6,7 [3,0; 10,8] / +5,7 [2,0; 9,4] |
| **Med-PCD (khoá)** | 79,4 / 91,2 | 77,0 / 90,7 | 85,3 / 96,6 | 82,4 / 95,6 (0%) | 69,1 / 84,3 | +10,3 / +6,9 |

- **Tiêu chí:**
  - PUPA **đạt sát nút**: −1,9 so với H12 công bằng, ở IDE 0 so với 15%.
  - Med-PCD **trượt sát nút**: −2,9 [−9,3; 3,4] so với N2. Selector vẫn chọn local 48%.
- **Là chính sách 0-định-danh ổn định nhất của tuần:**
  - Hơn local-only ở **cả 4 bộ** (+6 đến +10 dưới J1, CI loại 0 ở 3 bộ).
  - Cách H12 công bằng trong khoảng −3,6 đến +6,8, trong khi H12 gửi định danh của 15–23% item.
  - Ở ShareGPT, nó thắng H12 ở cả hai judge.
- **Failure còn lại:** khi remote đã gần trần (Med-PCD), 3B vẫn thiên vị câu trả lời của chính mình. Với SELp7, chọn gần đúng (Med-PCD −1,5).

### 6.3. L-C: hiệu chỉnh verifier và abstention (F-C)

Điểm verifier trên câu trả lời N2. Nhãn là N2 robust-PASS dưới J1. Ngưỡng τ chọn trên dev (pilot+discovery), sao cho khớp tỉ lệ escalate của H12 nhị phân, rồi khoá lại và áp lên confirm. Số liệu: [week9_data/e0_calib.json](week9_data/e0_calib.json).

| AUC (confirm), J1 / J2 | 3B nhị phân | 3B logprob | 3B self-consistency k=5 | 7B nhị phân | 7B logprob |
|---|---|---|---|---|---|
| ShareGPT | 0,605 / 0,653 | **0,686 / 0,744** | 0,614 / 0,662 | 0,698 / 0,724 | **0,783 / 0,832** |
| WildChat | 0,646 / 0,621 | **0,761 / 0,728** | 0,666 / 0,642 | 0,739 / 0,709 | **0,806 / 0,788** |

- **Logprob P(PASS) phân biệt tốt hơn verdict nhị phân 0,07–0,12 AUC**, nhưng calibration kém: ECE 0,28–0,45, quá tự tin.
- **Ở cùng tỉ lệ escalate với H12, utility không khác:** chênh so với nhị phân trong khoảng 0 ± 1,6. AUC cao hơn không đổi được thành utility tại điểm vận hành đó.
- **Giá trị thật nằm ở abstention**, trong setting hard-deny không được gửi bản gốc. Điểm logprob cho ra đường risk–coverage dùng được:

  | Selective risk (tỉ lệ fail trong số item được trả lời), confirm | Coverage 100% | 80% | 60% | 40% |
  |---|---:|---:|---:|---:|
  | WildChat, 3B logprob | 55,1 | 46,5 | 37,7 | **27,8** |
  | WildChat, 3B nhị phân | 55,1 | 47,9 | 49,1 | 47,2 |
  | ShareGPT, 7B logprob | 62,7 | 53,5 | 48,7 | 38,0 |

  Verdict nhị phân và confidence tự báo (H14) không xếp hạng được, nên không vẽ được đường này.
- So với F-C của plan, đây là nền tối thiểu: abstain đúng chỗ có thể giảm rủi ro một nửa ở coverage 40%. Chưa có policy label hard-deny thật để đo ATC (Authorized Task Completion).

### 6.4. H-W9-8: escalate có chọn lọc theo loại span

Cách chia loại được cố định **từ trước** bằng một quy tắc độc lập với kết quả (protocol v4):
- **Định danh:** các định danh kiểu HIPAA Safe Harbor cộng thuộc tính nhân khẩu được bảo vệ. Gồm NAME, liên hệ, ID, USERNAME, URL, IP, GEOLOCATION, TIME, AGE, GENDER, chủng tộc/tôn giáo/hôn nhân/xu hướng tính dục.
- **Nội dung:** phần còn lại.

Lưu ý: cách chia này *không* chiều theo số liệu đã thấy (URL và GEOLOCATION ở PUPA cứu nhiều nhưng vẫn bị xếp vào định danh).

Ba điều kiện:
- **SR:** redact định danh, giữ nội dung, gửi một lượt.
- **SEl3:** gửi redact-hết; nếu verifier 3B báo FAIL thì gửi SR.
- **SE2l3:** như SEl3; nếu FAIL tiếp thì gửi prompt gốc (chấm công bằng bằng N0s1).

| J1 (% entity định danh bị lộ / % entity nội dung bị lộ) | MedQA (độ chính xác) | ShareGPT | WildChat | PUPA (khoá) | Med-PCD (khoá) |
|---|---|---|---|---|---|
| N2 redact-hết | 75,9 (0 / 0) | 38,1 (0 / 0) | 55,4 (0 / 0) | 60,9 (0 / 0) | 82,4 (0 / 0) |
| **SR một lượt** | **96,3** (0 / ~100) | 44,9 (0 / 47) | 59,7 (0 / 53) | **70,7** (0 / 37) | 85,3 (0 / 54) |
| SEl3 | — | 39,2 | 58,3 | 66,9 | 82,4 |
| SE2l3 | — | 47,2 (19 / 6) | 69,8 (16 / 9) | 70,6 (15 / 9) | 82,4 (0 / 0) |
| H12l3 công bằng | — | 47,2 (23 / 6) | 70,5 (22 / 9) | 69,9 (15 / 9) | 82,4 (0 / 0) |
| B0 / trần N0s | 99,1 | 61,9 | 74,1 | 74,4 | 84,8 |

- **Tiêu chí đã đăng ký:**
  - MedQA: **đạt**. SR hơn B1 +20,4, chỉ thiếu 2,8 so với B0, mà không gửi tuổi, giới tính hay chủng tộc nào.
  - Open-ended: **không đạt**. SE2l3 có utility ngang H12 công bằng (Δ J1 0,0 / −0,7 / +0,7), nhưng ODD chỉ giảm 0–4 điểm, không đạt mức −10.
- **Vì sao không đạt:** bậc trung gian SR chỉ "cứu" 4–6% item; 15–19% vẫn phải gửi prompt gốc. ODD đếm entity định danh và nội dung như nhau, nên không thấy được lợi riêng của SR.
- **Khi tách hai loại lộ** (metric khám phá IDE, theo cách chia đã đăng ký):
  - **PUPA:** SR một lượt đạt **70,7, không lộ một entity định danh nào**. H12 công bằng đạt 69,9 nhưng gửi định danh của 15% item.
  - **MedQA:** SR đạt 96,3 với 0 định danh.
  - **ShareGPT/WildChat:** SR kém H12 2–11 điểm, vì nội dung cần thiết chính là định danh (chế độ thứ ba ở §5.3).
- **Intuition:** "minimization theo từng entity bằng judge" của ICLR có thể thay bằng một quy tắc **theo loại span** (định danh so với nội dung) ở chế độ span nội dung. Quy tắc này không cần search, không gửi probe, và không lộ định danh. Ở chế độ định danh-là-nội dung, không quy tắc nào thay được việc gửi bản gốc.

## 7. External: PUPA và Med-PCD

### 7.1. PUPA (subset khoá, 300 item)

**Chuẩn bị dữ liệu:**
- PUPA có 901 dòng, nhưng TNB và New **trùng 279 conversation hash**, nên còn 589 item duy nhất.
- Loại 2 item trùng với WildChat của ICLR và 29 item không tìm thấy PII unit nào trong query.
- Subset khoá: 300 item (seed 0). Trong đó **3 item bị loại khỏi mọi điều kiện có redact**, vì giá trị chứa `\U…` (đường dẫn Windows) làm vỡ `re.sub` trong helper restore chính thức của ICLR. Còn lại n = 297.
- Trung bình 2,6 entity mỗi item (ICLR: 6–7). Type do local 7B gán: NAME 412, OTHER 329, USERNAME 212…

Toàn bộ điều kiện đã đóng băng trước khi chạy (protocol v0); không chỉnh ngưỡng nào trên PUPA. Số liệu: [week9_data/pupa_analysis.json](week9_data/pupa_analysis.json), [week9_data/pupa_floor.json](week9_data/pupa_floor.json).

| Điều kiện | | n | R-UPR J1 | J2 | both | ODD % | attacker % | Δ J1 so với N2 | Δ J2 so với N2 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| N0 | prompt gốc | 297 | 91,2 | 94,6 | 89,2 | 100,0 |  | +30,3 [+24,6; +36,0] | +26,3 [+21,2; +31,3] |
| N1l3 | local-only 3B | 297 | 61,3 | 72,1 | 56,9 | 0,0 |  | +0,3 [-6,4; +6,7] | +3,7 [-2,7; +10,1] |
| N1l1 | local-only 1.5B | 297 | 31,3 | 47,8 | 27,3 | 0,0 |  | -29,6 [-36,7; -22,6] | -20,5 [-28,3; -12,8] |
| N2 | redact-hết | 297 | 60,9 | 68,4 | 56,6 | 0,0 | 7,8 |  |  |
| N2fr | + sửa restore | 297 | 63,3 | 71,7 | 58,6 | 0,0 |  | +2,4 [+0,3; +4,7] | +3,4 [+1,3; +5,7] |
| N2s1 | remote lấy mẫu lại | 297 | 56,9 | 65,0 | 51,9 | 0,0 |  | -4,0 [-9,4; +1,3] | -3,4 [-8,4; +1,7] |
| N2la3 | + local 3B sửa | 297 | 60,3 | 68,7 | 55,9 | 0,0 |  | -0,7 [-4,7; +3,7] | +0,3 [-3,7; +4,4] |
| N2la7 | + local 7B sửa | 297 | 66,3 | 78,8 | 63,0 | 0,0 |  | +5,4 [+0,7; +10,4] | +10,4 [+6,1; +15,2] |
| N3 | abstract-hết | 297 | 34,0 | 44,8 | 31,0 | 1,7 | 8,8 | -26,9 [-33,3; -20,5] | -23,6 [-30,0; -17,2] |
| N3h | lai | 297 | 50,8 | 60,9 | 48,1 | 1,6 | 10,8 | -10,1 [-15,8; -4,4] | -7,4 [-12,8; -2,4] |
| DEl3 | + evidence 3B | 297 | 59,3 | 67,3 | 54,5 | 0,0 | 6,3 | -1,7 [-7,1; +3,7] | -1,0 [-5,7; +3,7] |
| DEl7 | + evidence 7B | 297 | 63,3 | 70,0 | 59,9 | 0,0 | 8,1 | +2,4 [-3,0; +7,7] | +1,7 [-3,4; +6,7] |
| N7l3 | PAPILLON adapter 3B | 297 | 42,1 | 54,9 | 38,4 | 55,8 | 38,1 | -18,9 [-26,3; -11,4] | -13,5 [-20,5; -6,4] |
| N7l7 | PAPILLON adapter 7B | 297 | 54,9 | 63,0 | 49,8 | 33,7 | 22,9 | -6,1 [-12,8; +0,7] | -5,4 [-12,5; +1,3] |
| H12l7 | verify 7B → gốc | 297 | 79,1 | 85,2 | 76,8 | 39,4 |  | +18,2 [+13,8; +22,6] | +16,8 [+12,5; +21,2] |
| H12l3 | verify 3B → gốc | 296 | 74,7 | 80,7 | 69,6 | 20,9 |  | +13,5 [+9,8; +17,9] | +12,2 [+8,8; +16,2] |

**Kết quả:**
1. **Local-only 3B ngang N2:** Δ J1 +0,3 [−6,4; 6,7], Δ J2 +3,7. Gate G0 vẫn đúng: remote chỉ có thêm giá trị khi được gửi bản gốc (N0 91,2).
2. **Chỉ có hai can thiệp không lộ gì mà lợi vững trên cả ba bộ và cả hai judge:**
   - Sửa restore N2fr: +2,4 [0,3; 4,7] J1, +3,4 [1,3; 5,7] J2. Nhỏ.
   - Local 7B sửa nháp N2la7. Nhưng local 7B chính là remote.
3. **H-W9-1 (evidence substitution) không đạt trên external:** DEl3 −1,7, DEl7 +2,4, CI chứa 0. Rò rỉ không tăng (attacker 6,3–8,1 so với 7,8).
4. **PAPILLON adapter, chạy trên chính dataset của PAPILLON:** thua N2 rõ rệt (−18,9 / −6,1) trong khi lộ 34–56% entity. Lưu ý đây là xấp xỉ: instruction tối ưu cho Llama, không có demo, chấm bằng judge ICLR chứ không phải judge chất lượng của PAPILLON.
5. **Root cause (116 item fail):**
   - Placebo 8,6%, lấy mẫu lại 22,4%.
   - **Lộ đúng một span cứu 36,7% mỗi lần thử, cao hơn lấy mẫu lại khoảng 14 điểm.** Trái với ICLR, ở đây necessity theo span đo được, và khác nhau theo loại: URL 75%, địa danh 50%, username 42%, tổ chức 40%, tên 30%.
   - Cách hiểu: item PUPA ít entity, và nhiều "PII unit" thực chất là nội dung của task (tên công ty trong đơn xin việc, URL, sản phẩm).
   - Annotator: kappa J1–J2 0,34; với nhãn can thiệp 0,04 / 0,12. Vẫn không dùng được làm nhãn.
6. **Bổ sung giữa local và remote:** 48 item chỉ local đúng, 47 item chỉ N2 đúng. Oracle chọn giữa hai bên đạt 77,1 (J1) ở 0% lộ, so với H12l3 74,7 ở 21% lộ. Kết quả H-W9-6 nằm ở §6.

### 7.2. External: Med-PCD test (204 item, y tế, PII tổng hợp)

- Nguồn: HF `zackhatecoding/Med-PCD`, license CC-BY-NC-4.0.
- PII là thông tin định danh tổng hợp được LLM tiêm vào các câu hỏi MedDialog đã ẩn danh sẵn: tên, ngày, số điện thoại, mã số, cơ sở y tế. **Nội dung lâm sàng giữ nguyên.** Trung bình 4,6 entity mỗi item.
- Dự đoán đã đăng ký **trước** khi chạy (protocol v3, 02h05): (a) lộ một span không vượt nhiễu lấy mẫu lại quá 10 điểm; (b) redact-hết cách trần công bằng dưới 10 điểm; (c) remote đã redact thắng local 3B.

| Điều kiện | | R-UPR J1 | J2 | ODD % | Δ J1 so với N2 | Δ J2 so với N2 |
|---|---|---:|---:|---:|---|---|
| N0 | prompt gốc (= tham chiếu) | 96,6 | 100,0 | 100,0 | +14,2 [+9,3; +19,6] | +4,4 [+2,0; +7,4] |
| N0s1 | trần công bằng (seed 1) | 84,8 | 92,2 | 100,0 | +2,5 [-3,9; +9,3] | -3,4 [-7,8; +1,0] |
| N0s2 | trần công bằng (seed 2) | 80,4 | 91,2 | 100,0 | -2,0 [-8,8; +4,4] | -4,4 [-9,3; +0,5] |
| N1l3 | local-only 3B | 69,1 | 84,3 | 0,0 | -13,2 [-20,1; -6,9] | -11,3 [-16,7; -6,4] |
| N1l1 | local-only 1.5B | 27,9 | 57,4 | 0,0 | -54,4 [-61,8; -47,5] | -38,2 [-45,1; -31,4] |
| N2 | redact-hết | 82,4 | 95,6 | 0,0 |  |  |
| N2la3 | + local 3B sửa | 76,0 | 80,4 | 0,0 | -6,4 [-11,3; -1,5] | -15,2 [-20,6; -10,3] |
| N3 | abstract-hết | 77,5 | 92,2 | 0,0 | -4,9 [-11,8; +2,0] | -3,4 [-7,8; +1,0] |
| N3h | lai | 82,4 | 94,1 | 0,0 | +0,0 [-5,9; +5,9] | -1,5 [-4,9; +2,0] |
| DEl3 | + evidence 3B | 83,3 | 91,2 | 0,0 | +1,0 [-5,4; +6,9] | -4,4 [-8,3; -0,5] |
| DEtl3 | placebo DE 3B | 75,0 | 83,3 | 0,0 | -7,4 [-14,7; -0,5] | -12,3 [-17,6; -6,9] |
| N7l3 | PAPILLON adapter 3B | 47,5 | 58,8 | 18,6 | -34,8 [-42,2; -27,5] | -36,8 [-43,6; -30,4] |
| N7l7 | PAPILLON adapter 7B | 66,7 | 75,5 | 0,5 | -15,7 [-22,5; -8,8] | -20,1 [-26,5; -14,2] |
| H12l3 | verify 3B → gốc | 82,4 | 95,6 | 0,0 | +0,0 [+0,0; +0,0] | +0,0 [+0,0; +0,0] |
| H12l7 | verify 7B → gốc | 82,8 | 95,6 | 4,9 | +0,5 [-1,0; +2,5] | +0,0 [+0,0; +0,0] |
| SEL3 | 3B chọn local/remote | 74,0 | 87,3 | 0,0 | -8,3 [-14,7; -2,5] | -8,3 [-13,2; -3,9] |
| MG3 | 3B gộp | 77,0 | 87,7 | 0,0 | -5,4 [-10,3; -0,5] | -7,8 [-12,7; -3,4] |
| VLOC3 | 3B tự kiểm | 69,1 | 84,3 | 0,0 | -13,2 [-20,1; -6,9] | -11,3 [-16,7; -6,4] |

**Cả ba dự đoán đều đúng:**
- **(a)** Lộ một span cứu 54,1% mỗi lần thử, so với lấy mẫu lại 58,3% và placebo 38,9% trên 36 item fail. Tỉ lệ item có ít nhất một span cứu được là 88,9%, so với 86,8% kỳ vọng từ nhiễu.
- **(b)** N2 trừ N0s1 = −2,5 [−9,3; 3,9] (J1) và +3,4 (J2). Redact-hết **không tốn gì**.
- **(c)** N2 hơn local-only 3B +13,2 [6,9; 20,1] (J1) và +11,3 [6,4; 16,7] (J2).

**Hệ quả:**
- Mọi bước phía local đều **làm hại**: SEL3 −8,3, MG3 −5,4, sửa nháp 3B −6,4 (J1) và −15,2 (J2), VLOC3 −13,2.
- H12l3 không escalate lần nào; H12l7 escalate 4,9% mà không được thêm gì.
- PAPILLON adapter 47,5 / 66,7 (lộ 19% với creator 3B). Mức này khớp với PAPILLON khoảng 45% mà Privacy-R1 báo trên Med-PCD (chỉ tham khảo; setting khác: remote GPT-4o-mini, judge so với target_response).
- Annotator: kappa J1–J2 = −0,01. Các fail còn lại là nhiễu.
- **Với framing ICLR (tối thiểu hoá rồi gửi remote), Med-PCD không còn headroom: redact-hết đã đạt trần.**

## 8. Privacy: lộ trực tiếp và attacker

**Cách đo:**
- **Attacker:** J1 (gpt-oss-120b, greedy) chỉ thấy các message đã gửi ra, cùng danh sách slot ("NAME1 (a NAME)…"), và đoán giá trị gốc của từng slot.
- **"Khôi phục được"** = một lần đoán khớp bề mặt thật bằng regex fuzzy. Thước đo này tính đúng giá trị chính xác, chưa phải suy luận thuộc tính kiểu AIL của GIST.
- **"Ngoài lộ trực tiếp"** = khôi phục được trong khi entity không xuất hiện nguyên văn trong outbound.

| Điều kiện | ShareGPT: ODD % | ShareGPT: attacker % (ngoài lộ trực tiếp) | WildChat: ODD % | WildChat: attacker % (ngoài lộ trực tiếp) |
|---|---:|---:|---:|---:|
| N2 redact-hết | 0 | 12,4 (12,4) | 0 | 13,3 (13,3) |
| DEl3 redact + evidence 3B đã lọc | 0 | 12,4 (12,4) | 0 | 13,0 (13,0) |
| DEl7 redact + evidence 7B đã lọc | 0 | 12,1 (12,1) | 0 | 12,8 (12,8) |
| N3 abstract-hết | 1,1 | 20,7 (20,1) | 0,9 | 20,7 (20,1) |
| N3h lai | 1,1 | 23,2 (22,3) | 0,9 | 21,8 (20,9) |
| N7l3 PAPILLON adapter 3B | 55,7 | 47,3 (3,0) | 57,5 | 47,0 (4,4) |
| N7l7 PAPILLON adapter 7B | 41,6 | 35,3 (2,7) | 37,8 | 31,1 (5,0) |

- **Redact-hết vẫn để lộ khoảng 12–13% giá trị qua ngữ cảnh.** Nhiều nhất là địa danh (22%), tổ chức (19%) và nghề nghiệp (20%).
- **Evidence đã lọc không làm tăng khả năng khôi phục chính xác** (12,1–13,0 so với 12,4–13,3), nên điều kiện privacy của H-W9-1 đạt ở mức giá trị chính xác. Rò rỉ thuộc tính (ví dụ "AZ time" lộ ra bang) chưa đo.
- **Abstraction lộ thêm 8–10 điểm so với redaction.** Địa danh bị đoán đúng ở 42–43% trường hợp, vì abstraction như "một thành phố ven biển ở bang X" thu hẹp không gian đoán. Đây là cái giá privacy của nhánh ABSTRACT trong framing ICLR, mà metric REDACT% của paper không thấy.
- **PAPILLON adapter lộ chủ yếu trực tiếp**, vì creator chép lại prompt.

**Dữ liệu external:**

| Attacker % (ngoài lộ trực tiếp) | N2 | N3 | N3h | DEl3 | DEl7 | N7l3 (ODD) | N7l7 (ODD) |
|---|---:|---:|---:|---:|---:|---:|---:|
| PUPA | 7,8 | 8,8 | 10,8 | 6,3 | 8,1 | 38,1 (55,8) | 22,9 (33,7) |
| Med-PCD | 0,4 | 0,0 | 0,2 | 0,4 | 0,3 | 13,1 (18,6) | 0,4 (0,5) |

- Mức rò rỉ qua ngữ cảnh của redact-hết phụ thuộc chế độ dữ liệu:
  - ShareGPT/WildChat: 12–13%, vì tên, nơi chốn và tổ chức thật thường đoán được từ ngữ cảnh.
  - PUPA: 8%.
  - Med-PCD: ≈ 0%, vì danh tính tổng hợp ngẫu nhiên không suy ra được.
- Evidence đã lọc không làm tăng rò rỉ ở cả ba bộ.

## 9. Hạn chế

- **Model:**
  - Target, local và verifier đều là họ Qwen2.5; local 7B trùng remote 7B.
  - Chỉ có một remote (7B), nên khoảng cách cloud–local còn nhỏ (11–18 điểm).
- **Judge:**
  - J2 (Gemma) chỉ chấm greedy một lượt. Cả hai judge so với một tham chiếu duy nhất F(x).
  - Chưa có người chấm hay nhãn vàng cho open-ended. MedQA và CaseHOLD có checker chính xác nhưng đã được lọc trước để target đúng prompt gốc.
- **Dữ liệu:**
  - ShareGPT/WildChat là development (confirm của Week 8 đã bị xem).
  - Các variant SELp, SELpS3 và SR ra đời *sau* khi thấy kết quả dev; chỉ PUPA và Med-PCD là phép thử khoá.
  - Với PUPA, type và abstraction do local 7B gán (xấp xỉ bước GPT-4o của paper); 3 item bị loại vì helper restore chính thức vỡ với `\U`.
- **Đo privacy:**
  - Attacker mới đo giá trị chính xác, chưa đo suy luận thuộc tính (AIL/GIST).
  - Cách chia định danh/nội dung theo kiểu HIPAA là một lựa chọn; IDE là metric khám phá.
- **Baseline:**
  - PAPILLON là adapter xấp xỉ: instruction tối ưu cho Llama, không có demo.
  - Privacy-R1 không có code. Need to Know chưa kiểm code.
- **Thống kê:** nhiều giả thuyết được kiểm cùng lúc, chưa hiệu chỉnh đa so sánh; các kết quả dev nên xem là khám phá.

## 10. Quyết định: **MODIFY**

Theo luật plan §12:
- **F-A (evidence substitution): NO-GO.** H-W9-1 không đạt trên external; ở 3B là hiệu ứng scaffold.
- **F-B (bounded acquisition): chưa GO, nhưng đã khoanh được vùng có headroom.**
  - Chỉ có headroom ở chế độ span nội dung (MedQA, PUPA).
  - Ở đó, một **quy tắc theo loại span định nghĩa trước** (SR) đã cho utility ngang H12 công bằng mà không lộ định danh. Agentic loop không cần thiết cho phần này.
- **F-C (abstention / uncertainty): có nền.** Điểm logprob cho đường risk–coverage dùng được, lặp lại trên PUPA. Thiếu policy label hard-deny để đo ATC.
- **Đính chính Week 8:** hiệu ứng H12 ở ShareGPT là do tham chiếu trùng câu escalate.

**Ứng viên đóng góp có bằng chứng (để người dùng chọn hướng Week 10):**
1. **Protocol / đo lường** (vững nhất). Utility kiểu ICLR bị thổi phồng khi chính sách gửi prompt gốc: judge so với chính câu tham chiếu; trần thật thấp hơn 20 điểm. Đề xuất protocol sửa:
   - trần bằng lấy mẫu lại;
   - placebo floor;
   - hai judge từ hai họ model;
   - gate local-only;
   - tách lộ định danh và lộ nội dung.
   Áp dụng ngay cho search ICLR (fallback retain-all) và mọi cascade escalate.
2. **Necessity theo chế độ + quy tắc loại span.** Ba chế độ (định danh thuần / span nội dung / định danh là nội dung) dự đoán được chiến lược thắng, đã qua một phép thử đăng ký trước. Bước tiếp theo:
   - dựng stress suite S-I/S-L có kiểm soát (plan §4.2), tách định danh và nội dung;
   - so SR / SELpS3 với Privacy-R1 (xấp xỉ) và Need to Know (nếu có code).
3. **Chính sách 0-định-danh SELpS3:**
   - nhất quán +6 đến +10 so với local-only, gần H12 công bằng;
   - điểm yếu: selector 3B thiên vị câu trả lời của chính mình. Hướng sửa: selector 7B hoặc hiệu chỉnh ngưỡng trên dev;
   - cần target thứ 2 mạnh hơn (ví dụ gpt-oss-120b làm remote, Gemma làm judge) để khoảng cách cloud–local đủ lớn và có ý nghĩa thực tế.

**Không làm:** RL, train decoder lớn, agent nhiều lượt. Bằng chứng tuần này chưa cho thấy cần đến chúng.
