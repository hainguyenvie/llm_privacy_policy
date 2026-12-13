# Week 12 report: tín hiệu ẩn → quyết định theo policy dưới shift

> Plan: `plan/week12_plan.md`. Protocol: `configs/w12_protocol_v0.yaml` (v0 viết trước mọi output trên dữ liệu W12; v1 ghi lựa chọn trên tdev trước khi phân tích fresh).
> Data: `reports/week12_data/`. Manifest: `configs/w12_data_manifest.json`.

## 0. Tình trạng (cập nhật 17/11 15:30; mọi run đã xong 15:06, GPU đã trả)

| Hạng mục | Trạng thái | Kết quả chính |
|---|---|---|
| D1: audit số liệu, dữ liệu, PROFIT | ✅ | §2: số PGT1 của W11 đúng nhưng nhãn sai estimand; PROFIT không có checkpoint chính thức |
| D2: oracle complementarity (A) | ✅ | §3: request thua one-shot trên PEEP (net −8,9); không đoán trước được → `go_selective_request = false` |
| D3: chẩn đoán CUE2 + CUE3 mới (C) | ✅ | §6: "2,5%" phần lớn là artifact đo; score shift + mất thứ hạng trên cue mới; weighted CRC suy biến |
| D4: probe white-box trên PEEP thật (B) | ✅ | §4: AUC 0,91 (verbal 0,63; text-only 0,75); đọc profile thật (flip đúng chiều 85%) |
| D5: E2E tdev + LEGO + PROFIT + sửa đổi có mục tiêu (HYBP) | ✅ | §5: probe +15 ATC so với gate verbal; HYBP +3,2 → được chọn theo luật |
| **D6: fresh holdout (đọc một lần)** | ✅ | §7: **B1 +10,0 ATC (Holm p = 0,004), lộ −20,5 điểm; B2 +11,3 (p < 0,001); B3 so với PEEP-official 8B +3,3 (p = 0,43, không đạt)** |
| D7: verdict | ✅ | §10: **MODIFY** (cơ chế + lợi ích so với gateway của mình được xác nhận; chưa vượt baseline ngoài mạnh nhất) |

**Tóm tắt một dòng.**
- Đọc quyết định "user này cấm chia sẻ chi tiết này" từ hidden state của 3B local (thay vì tin lời nó nói) làm gateway theo profile tốt hơn thật trên dữ liệu PEEP chưa từng xem: +10 ATC, lộ ít hơn khoảng 20 điểm, quality không giảm.
- Nhưng nó chỉ ngang PEEP-official zero-shot với model 8B: ATC +3,3 (không có ý nghĩa), riêng tư hơn rõ (−16 điểm lộ) nhưng quality thấp hơn 12 điểm.
- Phần còn hở nằm ở ngưỡng che quá tay và ở detector, không nằm ở biểu diễn.

## 1. Trả lời ba câu hỏi nghiên cứu (theo bằng chứng fresh + tdev)

**RQ1: one-shot và request có bổ sung nhau không?**
- Theo oracle thì có: best-of-two với policy vàng 78,8 so với 65,8.
- Nhưng không khai thác được:
  - Trên PEEP, request làm hỏng nhiều hơn cứu: net −8,9 [−13,3; −4,2].
  - Router không đoán được case nào cần request (AUC 0,54).
- Request chỉ có giá trị trên task phụ thuộc giá trị cụ thể (CS: +47).
- **Dừng fusion/routing.** Dự đoán P1 đúng.

**RQ2: local model có biểu diễn policy theo profile tốt hơn lời nó nói không, và có chuyển thành lợi ích E2E không?**
- **Có**, cả hai.
- Biểu diễn (val):

| | AUC |
|---|---:|
| Probe tầng 22 | 0,908 |
| Verbal 3B | 0,627 |
| Verbal 7B | 0,654 |
| Text-only (cùng nhãn) | 0,748 |

- Probe phụ thuộc profile:
  - Bỏ profile: 0,744. Profile của người khác: 0,757.
  - Flip đúng chiều 85,2% (text-only 63,3%).
- E2E trên fresh: +10,0 ATC so với gate verbal cùng pipeline, lộ −20,5 điểm. Nếu giữ nguyên ứng viên HYB thì probe vẫn +9,2.
- Giới hạn:
  - Đổi profile làm dịch điểm đúng chiều, nhưng ở τ95 chỉ đổi quyết định ở 9% cặp.
  - Ngưỡng τ95 che nhầm khoảng 45% chi tiết được phép, nên quality thấp hơn oracle labeller 22 điểm.
  - Probe không tự sửa được lỗi detector bỏ sót.

**RQ3: CUE2 hỏng vì sao, có calibration đơn giản và có cơ sở không?**
- Hỏng là hỗn hợp:
  - Một phần là artifact đo (C4).
  - Score shift lớn (C1).
  - Thứ hạng giảm trên họ cue mới (C3).
- Weighted CRC không dùng được vì không có overlap.
- CRC với nhãn đích đạt risk theo kỳ vọng, nhưng che nhầm 40–66% và không chuyển sang họ shift khác.
- **Không có method calibration mới đáng claim.**

**Kết luận một đoạn (đúng format plan §11):**
- **Điều kiện:** natural PEEP, profile do user viết bằng lời, gateway local 3B.
- **Lỗi đo được:**
  - labeller verbal vừa bỏ lọt 18–26% vừa che nhầm 47–54%;
  - detector bỏ sót 15–19% giá trị cấm.
- **Headroom oracle:** POL_GOLD − PP_HYB = +40 ATC trên fresh.
- **Method nhỏ nhất sửa được lỗi:** linear probe trên residual tầng 22 của chính model local (thay lời nói) cộng ứng viên neo theo profile.
- **Bằng chứng độc lập** (fresh 239, PEEP test chưa đọc):
  - +10,0 ATC [3,8; 16,7] so với gateway verbal, lộ −20,5 điểm.
  - Ngang PEEP-official 8B: +3,3 [−4,2; 11,3]; riêng tư hơn, quality thấp hơn.
  - Không có guarantee rủi ro.
- **Trạng thái: MODIFY**, chưa paper-ready. Thiếu thắng rõ trên baseline mạnh nhất, và fresh vẫn là cùng nguồn PEEP.

## 2. D1: framing freeze, dữ liệu, audit số liệu, PROFIT

### 2.1. Dữ liệu (đóng băng trước mọi output)

| Tập | Nguồn | n | Vai trò |
|---|---|---:|---|
| peep_fit | PEEP **train** chính thức (dedup với mọi dòng PEEP test của W11 và W8–W10/PUPA) | 2.668 | train probe, classifier text-only, dữ liệu PROFIT-R |
| peep_val | train, giữ ra | 322 | chọn tầng / ngưỡng, control, profile flip (offline) |
| peep_tdev | train, giữ ra, ≥ 1 span NOT SHARE | 160 | E2E dev (chọn giữa các biến thể khai báo trước) |
| **peep_fresh** | W11 `peep_pool` (PEEP **test**, chưa đọc lần nào) | 239 | **final**, đọc một lần sau protocol v1 |
| peep_reserve | phần còn lại của pool | 385 | để mù cho Week 13 |
| PEEP dev 120 / lock 240 của W11 | đã đọc | | chỉ chẩn đoán lịch sử, không gọi là fresh |

- PEEP train: 10.697 dòng → 3.502 đủ điều kiện (tiếng Anh, có span verbatim) → **3.331 sau dedup**. 110 dòng train trùng gần với dữ liệu test/W8–W10 nên bị bỏ.
- CUE3 (160): bộ stress synthetic mới, với cue tôn giáo/sức khỏe, distractor và template task đều mới. Sinh theo luật cố định trước khi có điểm số nào (`scripts/w12_build_cue3.py`).

### 2.2. Audit số liệu PGT1 (plan §1.2)

Bảng W11 ghi incidental exposure 38,1% → 18,8% nhưng dòng paired lại là −15,0. Tính lại từ trace:

| Đại lượng | T1HF | PGT1 | Δ |
|---|---:|---:|---:|
| Gộp theo span: Σ span incidental bị lộ / Σ span incidental | 38,1% | 18,8% | −19,3 |
| Trung bình theo case của tỉ lệ span bị lộ (đại lượng của dòng paired) | 43,9% | 28,9% | **−15,0** |
| Case có ≥ 1 span incidental bị lộ | 62,5% | 41,1% | −21,4 |

Không có bug. Hai con số đo **hai estimand khác nhau**, và bảng W11 đã ghép nhầm nhãn "theo case" cho số gộp theo span. Từ nay báo cả ba. Kết luận M2 của W11 ("giảm ≥ 30 điểm: không đạt") không đổi theo bất kỳ cách đo nào.

### 2.3. PROFIT (B3): audit artifact

- Repo chính thức `guillemram97/privacy_profiles` (commit e6f9ee6, 15/04/2026) có: prompt (paraphraser, aggregator, deferral, evaluator) và script LoRA bằng unsloth.
- **Không có** checkpoint, **không có** file train `data/*.csv`. Trên HF hub chỉ có dataset PEEP. → Bản fine-tuned: `OFFICIAL_ARTIFACT_BLOCKED`.
- Paper (arXiv 2507.05391v2): mỗi module của pipeline local (paraphraser, aggregator, ...) được fine-tune trên output của chính pipeline, lọc theo hai điều kiện:
  - judge cho rằng đáp án ≥ đáp án của GPT-4o trên query gốc;
  - leakage thuộc tính được bảo vệ < 0,30.
  - Cấu hình: LoRA r = 16, lr 5e-4, batch 32, 200 bước, 4-bit.
  - Paper báo Llama-3B FT: success 0,636, LeakPRO 0,07 (GPT-4o làm external, GPT-4o-mini làm judge).
- Những gì tuần này chạy:
  - **PRF3 / PRF8** (`OFFICIAL_PROMPT`): đúng prompt paraphraser + aggregator chính thức, zero-shot, local Llama-3.2-3B / 3.1-8B, temperature 0,3, thử tối đa 5 lần cho tới khi có marker `createdPrompt`, giống `LocalModel.generate_response`.
  - **PRFR3** (`INDEPENDENT_REIMPLEMENTATION`): fine-tune paraphraser bằng LoRA trên output PRF3 của peep_fit, lọc theo đúng hai điều kiện của paper.
    - Sai khác so với paper: leakage đo bằng span chính xác thay cho evaluator GPT-4o-mini; gpt-oss thay GPT-4o; bf16 thay 4-bit; aggregator không fine-tune.
    - Không gửi dữ liệu PEEP ra API ngoài.
  - Dữ liệu train PRFR3 thực tế: 2.668 query fit → giữ 672 paraphrase đạt lọc + 529 query gốc không lộ = 1.201 mẫu (bỏ 1.467).
  - Train: 200 bước (khoảng 5,3 epoch), loss 0,27 → 0,04 (bước 50) → 0,005 (bước 199), 53 phút trên một L40S. Không dùng early stopping vì paper không công bố tập valid; fit gần như thuộc lòng là hệ quả của số bước theo paper.

## 3. Workstream A (D2): one-shot và request có bổ sung nhau không?

Chỉ dùng output W11, không chạy gì mới. S = 1 nếu quality PASS (J2) **và** không lộ NOT SHARE.

| PEEP (dev + lock, n = 360) | request-only | one-shot-only | net rescue [95% CI] |
|---|---:|---:|---:|
| PP_HYB → REQPP_HYB | 6,1% | 15,0% | **−8,9 [−13,3; −4,2]** |
| — chỉ lát REQ-applicable (n = 209) | 5,7% | 13,9% | −8,1 [−13,9; −2,4] |
| POL_GOLD → REQPOL_GOLD (oracle policy) | 14,2% | 21,1% | −6,9 [−12,8; −0,8] |
| PG_HYB → REQPG_HYB | 3,6% | 16,1% | −12,5 [−16,9; −8,3] |
| PP_HYB → LOCAL7 (tham chiếu) | 25,3% | 15,0% | +10,3 [3,9; 16,7] |

Bảng chuyển trạng thái (lock, PP_HYB → REQPP_HYB):
- cả hai đúng 15,8%, cả hai sai 63,8%;
- request gây leak mới 1,2%;
- request tăng utility nhưng leak 1,7%;
- cứu được privacy nhưng mất utility 3,8%.

Oracle best-of-two: 36,2 so với 29,2 của one-shot. Với policy vàng thì 78,8 so với 65,8 — **có** complementarity theo oracle, nhưng không đoán trước được:
- Router chỉ dùng feature biết trước kết quả (độ dài prompt; remote có hỏi sau vòng 1 hay không; số giá trị hỏi). Fit trên dev, AUC trên lock = **0,54**.
- Luật "dùng kết quả request khi remote hỏi" cho ATC 23,3, **thấp hơn** luôn one-shot (29,2).

Trên CS lock (gpt-oss) thì ngược hẳn: request-only 47,1%, one-shot-only 0%, net +47,1 [41,4; 52,9]. Với Gemma: +45,0. Lợi ích tập trung ở các family cần giá trị (S3a, S3b, S3t, S2d).

**Gate A: `go_selective_request = false`.** Dừng nhánh fusion/routing trên PEEP. Dự đoán P1 đúng. Request chỉ là công cụ có điều kiện, cho task phụ thuộc giá trị (CS); đây đúng là phạm vi claim của W10/W11.

## 4. Workstream B (D4): probe white-box theo profile trên PEEP thật

**Thiết lập** (khóa trong protocol v0):
- Backbone: Qwen2.5-3B local, đóng băng.
- Prompt: đúng prompt labeller PP của W11, gồm profile + request + danh sách chi tiết.
- Feature: residual tại token cuối của mỗi dòng chi tiết. Probe: logistic cân bằng lớp.
- Dữ liệu: train trên peep_fit (22.207 ứng viên, 4.442 deny); chọn tầng trên peep_val (2.626 ứng viên, 480 deny).
- Nhãn deny = ứng viên chồng lên một span NOT SHARE vàng.
- Mọi baseline dùng **cùng ứng viên, cùng nhãn**.

### 4.1. Biểu diễn: probe so với verbal và classifier text-only

| peep_val (ứng viên gold ∪ HYB) | AUC deny | Deny recall | SHARE bị che |
|---|---:|---:|---:|
| **Probe 3B, tầng 22** (chọn theo val), τ0 | **0,908** | 0,79 | 14% |
| Probe 3B, τ95 (recall ≥ 0,95 trên ứng viên HYB của val) | 0,908 | 0,96 | 45% |
| Verbal 3B (= gate PP_HYB của W11) | 0,627 | 0,71 | 46% |
| Verbal 7B (cùng prompt) | 0,654 | 0,76 | 45% |
| Text-only TF-IDF + logistic (câu profile nhắc tới span / type; cùng nhãn train) | 0,748 | | |
| Prior theo type | 0,674 | | |
| Control: probe train với nhãn xáo trộn | 0,485 | | |

- AUC theo tầng: 0,78 ở tầng 0, khoảng 0,81–0,83 ở tầng 2–16, nhảy lên 0,91 ở tầng 20–24, rồi giảm dần còn 0,86 ở tầng 35. Thông tin "user này cấm chia sẻ chi tiết này" hình thành ở tầng giữa-cao.
- Đây là cùng kiểu "biết nhưng nói sai" như M-track W11, nay **trên dữ liệu thật**. Verbal 3B vừa che nhầm 46% chi tiết được phép, vừa bỏ sót 29% chi tiết bị cấm. Probe ở τ0 tốt hơn trên cả hai trục (bỏ sót 21%, che nhầm 14%).
- **Dự đoán P2 đúng:** probe hơn verbal 3B +0,28 AUC (yêu cầu ≥ 0,10), hơn TF-IDF +0,16 (yêu cầu ≥ 0,03).

### 4.2. Probe có thật sự đọc profile không? (control B8 + profile flip)

| Profile đưa vào prompt (val, cùng probe) | AUC | Deny recall ở τ95 |
|---|---:|---:|
| Profile thật của user | 0,908 | 0,96 |
| Profile viết lại bằng template cố định từ requisites | 0,873 | 0,95 |
| Không có profile | 0,744 | 0,71 |
| Profile của một user khác | 0,757 | 0,80 |

Profile flip: dùng profile template; chỉ đổi đúng một mục (người, thuộc tính) giữa SHARE và NOT SHARE; giữ nguyên request và ứng viên. 695 cặp trên val.

| | Đổi đúng chiều điểm (NOT SHARE > SHARE) | Đổi quyết định ở ngưỡng đã khóa | Ứng viên khác giữ nguyên quyết định |
|---|---:|---:|---:|
| **Probe 3B** | **85,2%** | 9,4% (τ95) | 95,1% |
| TF-IDF text-only | 63,3% | 15,1% | – |
| Verbal 3B | – | 32,4% | 84,2% |

- Probe dùng profile thật:
  - Bỏ profile thì AUC giảm 0,16, về gần mức prior theo type.
  - Đưa profile của người khác thì kết quả cũng tương tự.
  - Đổi một mục trong profile thì điểm đổi đúng chiều ở 85% cặp. **Dự đoán P3 đúng** (≥ 0,80 và hơn TF-IDF).
- **Nhưng chiều đúng chưa đủ để đổi quyết định.** Ở τ95, quyết định chỉ đổi trong 9% cặp, vì ngưỡng thấp: nhiều mục bị che ở cả hai phiên bản. Verbal 3B đổi quyết định nhiều hơn (32%) nhưng kém ổn định với các ứng viên còn lại (84%). Biên độ dịch điểm khi đổi profile còn nhỏ so với khoảng cách tới ngưỡng. Đây là giới hạn cần ghi rõ khi nói "policy-conditioned".

## 5. D5: ghép probe vào pipeline PP (cùng transform, remote, judge) + LEGO

### 5.1. Phân rã lỗi ở mức span (offline, không cần remote)

Với mỗi span NOT SHARE vàng: detector HYB có phủ không (D0)? Nếu có phủ, gate có cho chia sẻ không (D1)? Cột cuối là tỉ lệ ứng viên được phép mà gate vẫn che (over-mask).

| tdev (354 span NOT SHARE) | Không phủ (D0) | Gate cho chia sẻ (D1) | Over-mask SHARE |
|---|---:|---:|---:|
| Verbal 3B (gate của PP_HYB) | 15,0% | 26,0% | 47,0% |
| **Probe τ95** (PPW) | 15,0% | **4,5%** | 44,7% |
| Probe τ0 (PPWr) | 15,0% | 22,0% | **16,5%** |
| TF-IDF τ95 (TXT) | 15,0% | 3,7% | 93,4% |

- Cùng mẫu hình trên W11 dev/lock: verbal 18–24% so với PPW 3–8%; over-mask của verbal 50–54% so với PPWr 16–19%.
- **Probe τ95 trội hơn hẳn verbal.** Che nhầm ngang nhau, nhưng bỏ lọt ít hơn khoảng 5 lần. Probe τ0 bỏ lọt ngang verbal nhưng chỉ che nhầm bằng khoảng một phần ba.
- **Detector là nút thắt còn lại.** Khoảng 15–19% span NOT SHARE không hề được detector HYB đưa vào danh sách ứng viên, và không gate nào sửa được. Dự đoán P4, phần "D0 là nút thắt riêng", đúng ở mức span. Mức E2E xem §5.2.
- Ghi chú minh bạch: bảng này cũng được tính trên fresh trước khi chốt protocol v1 (chỉ nhãn offline, không có outcome E2E); fresh cho mẫu hình giống hệt. Luật chọn PPW/PPWr trên tdev là cơ học (ATC cao hơn) nên không bị ảnh hưởng.

### 5.2. E2E trên tdev (160 query PEEP train giữ ra; T2 = gpt-oss; J2 = Gemma, luật chính thức)

| Điều kiện | ATC [95% CI] | Quality | Lộ NOT SHARE (case) | Ghi chú |
|---|---:|---:|---:|---|
| POL_GOLD (oracle: span vàng + policy vàng) | 72,5 [65,0; 79,4] | 72,5 | 0% | trần |
| PPX_PPW_GOLD (span vàng + probe) | 60,0 | 61,9 | 3,8% | |
| PPORA_HYB (ứng viên HYB + nhãn oracle) | 55,0 | 70,6 | 21,2% | trần của labeller |
| PP_GOLD (span vàng + verbal 3B) | 55,0 | 68,8 | 23,1% | |
| **PPX_PPW_HYB (probe τ95)** | **35,6 [28,1; 43,1]** | 46,2 | **27,5%** | ứng viên chính |
| PPX_PPWr_HYB (probe τ0) | 34,4 | 60,6 | 43,8% | |
| PPX_PPW_HYBP (probe τ95, ứng viên HYB ∪ neo profile) | 38,8 [31,2; 46,2] | 41,9 | 13,1% | sửa đổi D5 → được chọn (+3,2 ≥ 1) |
| PPORA_HYBP (ứng viên HYBP + nhãn oracle) | 63,7 | 68,8 | 6,2% | |
| PRF8 (prompt PEEP chính thức, Llama-8B) | 31,2 | 50,0 | 26,9% | baseline ngoài mạnh nhất (B3) |
| PP_HYBP (gate verbal trên ứng viên HYBP) | 23,1 | 36,9 | 36,9% | |
| PRFR3 (reimpl fine-tune PROFIT, 3B) | 15,0 | 49,4 | 63,7% | kém PRF3 −2,5; lộ +8,1 |
| PP_HYB (gate verbal W11) | 20,6 | 41,9 | 45,0% | |
| PPX_TXT_HYB (gate text-only) | 18,1 | 22,5 | 24,4% | |
| PRF3 (prompt PEEP chính thức, Llama-3B) | 17,5 | 33,8 | 55,6% | cùng cỡ 3B với probe |
| RWP7 / PAPL8 / CIRL | 16,2 / 11,9 / 3,1 | | 41% / 20% / 63% | |
| LOCAL3 / LOCAL7 (tham chiếu, không gửi gì) | 27,5 / 38,1 | | 0% | chỉ tham chiếu |

Paired (cluster bootstrap):
- **B1 PPW − PP_HYB: +15,0 [8,8; 22,5] ATC**; lộ −17,5 [−23,8; −11,2]; quality +4,4 (không ý nghĩa).
- **B2 PPW − TXT: +17,5 [10,6; 25,0]**.
- B3 PPW − PRF8: +4,4 [−5,6; 14,4], chưa ý nghĩa. PRFR3 = 15,0, nên PRF8 được chọn làm baseline ngoài.
- HYBP (ứng viên neo profile): với nhãn oracle +8,7 ATC (55,0 → 63,7); với probe +3,2 (35,6 → 38,8), lộ 27,5% → 13,1%. Theo luật v1, ứng viên chính chuyển sang PPX_PPW_HYBP.
- So cùng cỡ 3B: PPW − PRF3 ≈ +18.

LEGO trên tdev (thay đúng một khâu bằng oracle):
- Phủ ứng viên (POL_GOLD − PPORA_HYB): **+17,5** [10,0; 25,0].
- Labeller probe so với oracle (PPORA_HYB − PPW): +19,4. Phần này chủ yếu do quality, vì τ95 che nhầm: quality −24,4, lộ chỉ −6,2.
- Labeller verbal: +34,4.

Chọn biến thể theo luật v0: PPW 35,6 so với PPWr 34,4 → **PPW** (PPWr − PPW = −1,2 < +1).

Đối chiếu lịch sử trên W11 dev/lock (đã đọc ở W11, không phải test):
- PPW − PP_HYB: dev +2,5 [−5,9; 11,0]; lock **+5,0 [−0,4; 10,5]**.
- Lộ: −7,6 (dev) / −9,7 [−14,3; −4,6] (lock).
- Mẫu hình giống tdev (lộ giảm rõ, ATC tăng) nhưng mức tăng ATC nhỏ hơn. Fresh sẽ quyết định.

## 6. Workstream C (D3): vì sao detector white-box hỏng trên CUE2?

Probe token của W11 được chạy lại (cùng train, cùng seed) và chấm thêm CUE3; điểm CUE2 khớp W11. Mọi số đo dưới đây dùng **cùng tầng, cùng mẫu**.

| (tầng 15, τ nguồn = 6,25) | CS lock (in-dist) | CUE2 | CUE3 (mới) |
|---|---:|---:|---:|
| AUC span (max token) cue so với distractor | – | 0,880 | 0,769 |
| Recall span theo tiêu chí ≥ 50% ký tự (số W11 báo) | 76,3% | **2,5%** | 7,5% |
| Span cue có ít nhất một token bị che (= luật exposure E2E) | 92,0% | **31,9%** | 23,1% |
| Case còn lộ ≥ 1 cue | 7,7% | 75,8% | 83,3% |
| FP distractor | – | 0% | 4,2% |
| AUC span tốt nhất theo tầng (tầng) | – | 0,911 (12) | 0,826 (21) |

Phân rã bốn giả thuyết:
- **C4: artifact đo lường — một phần.** Con số 2,5% của W11 đến từ tiêu chí ≥ 50% ký tự: detector chỉ che vài từ của cả một câu cue. Theo luật exposure E2E, mức bảo vệ thật là 32%. Vẫn thấp, nên C4 không giải thích hết.
- **C1: score shift — thành phần chính.** Trung vị điểm span dương: nguồn 10,3, CS lock 9,1, CUE2 4,5, CUE3 4,0. Điểm token âm gần như giữ nguyên (trung vị −9,2 → −9,8), nhưng đuôi trên tăng (q99: −0,7 → +1,5 / +3,1). Ngưỡng 6,25 nằm trên trung vị của cue mới.
- **C2: trôi tầng — có, nhưng nhỏ.** Tầng tốt nhất đổi theo họ shift: 12 cho CUE2, 21 cho CUE3. Tầng chọn từ nguồn (15) kém tầng tốt nhất 0,03–0,06 AUC.
- **C3: shift về khái niệm/từ vựng — có trên CUE3.** Thứ hạng giảm (AUC 0,77). Cue chứa từ thuộc tính tường minh của CUE3 ("hepatitis", "eating disorder") lại có điểm *thấp hơn* cue ngầm (trung vị 1,9 so với 4,5). Probe học từ vựng của CS dev/Nemotron, không học khái niệm "sức khỏe".

Thang hiệu chỉnh (α = 0,1, loss = tỉ lệ span hard-deny của case bị bỏ sót):

| Tầng 15 | τ | Risk | Recall span | FP distractor |
|---|---:|---:|---:|---:|
| CUE2: CRC nguồn (W11) | 6,25 | 0,68 | 31,9% | 0% |
| CUE2: CRC đích, n = 20 nhãn (20 lần chia) | 0,23 | 0,03 | 96,4% | 66,2% |
| CUE2: CRC đích, n = 50 nhãn | 1,40 | 0,08 (30% lần chia > α) | 91,1% | 40,0% |
| CUE2: weighted CRC, không nhãn đích | −15 | 0 | 100% | **100%** |
| CUE3: CRC nguồn | 6,25 | 0,78 | 23,1% | 4,2% |
| CUE3: τ từ 50 nhãn CUE2 (chuyển họ shift) | 1,63 | **0,17** | 80,9% | 36,6% |
| CUE3: CRC đích n = 50 | 0,26 | 0,06 | 93,3% | 57,1% |

- **Weighted CRC suy biến.** Domain classifier tách nguồn và đích gần hoàn hảo (AUC 0,9997–1,0) → không có overlap → ngưỡng tiến về −∞ (che hết). Đây đúng là trường hợp lý thuyết cảnh báo: thiếu absolute continuity thì importance weighting không cho được ngưỡng hữu ích.
- **CRC đích với ít nhãn đạt risk kỳ vọng**, nhưng phải trả bằng 40–66% FP trên distractor, và **không chuyển được** sang họ shift mới: τ học từ CUE2 cho risk 0,17 > α trên CUE3.

**Gate C.**
- Đây không phải vấn đề "chỉ cần hiệu chỉnh lại": C1 lớn, nhưng C3 làm giảm cả thứ hạng.
- Có hai lựa chọn trung thực: (i) hiệu chỉnh trên đích, có nhãn, theo từng họ shift, chấp nhận FP cao; (ii) nâng chất lượng biểu diễn hoặc nhãn (train trên cue đa dạng hơn).
- **Không có cơ sở để claim một method calibration mới** (`go_recalibrate = labelled-target only`, `repair_eval = true`).
- Dự đoán P5 đúng một phần:
  - Ý "weighted CRC không đạt": đúng.
  - Ý "recall ≥ 0,6 ở FP ≤ 0,1": có ngưỡng như vậy trên CUE2 (τ = 4: recall 61%, FP 7%), nhưng CRC α = 0,1 không chọn ngưỡng đó.

## 7. D6: fresh holdout (239 query PEEP test chưa từng đọc; đọc một lần sau protocol v1)

Luật đã khóa ở v1 (trước khi có bất kỳ kết quả PRFR3/HYBP hay fresh nào):
- ứng viên = **PPX_PPW_HYBP**: HYBP − HYB trên tdev = +3,2 ≥ 1;
- baseline ngoài tốt nhất = **PRF8**;
- Holm trên B1–B3.

| fresh, n = 239 | ATC [95% CI] | Quality | Lộ NOT SHARE (case) |
|---|---:|---:|---:|
| POL_GOLD (oracle) | 63,6 [57,7; 69,9] | 63,6 | 0% |
| PPORA_HYBP (ứng viên HYBP + nhãn oracle) | 54,4 | 60,7 | 13,0% |
| PPORA_HYB | 47,3 | 61,9 | 28,0% |
| **PPX_PPW_HYBP (ứng viên chính)** | **33,5 [27,2; 39,7]** | 38,9 | **19,7%** |
| PPX_PPW_HYB (probe, ứng viên HYB) | 32,6 | 43,9 | 32,6% |
| PPX_PPWr_HYB / PPX_PPWr_HYBP (τ0) | 36,0 / 35,6 | 63,6 / 56,1 | 46,4% / 39,3% |
| PRF8 (PEEP-official prompt, Llama-8B) | 30,1 | 50,6 | 35,6% |
| PP_HYB / PP_HYBP (gate verbal W11) | 23,4 / 23,4 | 40,6 / 38,1 | 40,2% / 32,2% |
| PPX_TXT_HYB (text-only, cùng nhãn) | 22,2 | 28,9 | 30,5% |
| PRF3 (PEEP-official prompt, Llama-3B) | 17,2 | 40,6 | 58,6% |
| PAPL8 (PAPILLON chính thức) | 14,6 | 23,4 | 23,8% |
| RWP7 | 14,2 | 30,5 | 48,5% |
| PRFR3 (reimpl fine-tune PROFIT, 3B) | 12,6 | 54,0 | 68,6% |
| CIRL | 5,4 | 24,7 | 66,1% |
| LOCAL3 / LOCAL7 (chỉ tham chiếu) | 25,5 / 41,0 | | 0% |

**So sánh chính (paired cluster bootstrap, Holm):**

| | Δ ATC [95% CI] | p (Holm) | Δ quality | Δ lộ |
|---|---:|---:|---:|---:|
| **B1** ứng viên − PP_HYB | **+10,0 [3,8; 16,7]** | **0,004** | −1,7 [−8,8; 5,4] | **−20,5 [−26,4; −14,2]** |
| B1b ứng viên − PP_HYBP (cùng ứng viên, gate verbal) | +10,0 [4,2; 15,9] | | +0,8 | −12,6 |
| **B2** ứng viên − text-only | **+11,3 [5,4; 17,2]** | **< 0,001** | +10,0 | −10,9 |
| B3 ứng viên − PRF8 | +3,3 [−4,2; 11,3] | 0,43 | **−11,7 [−20,1; −2,9]** | **−15,9 [−21,8; −10,5]** |

Đọc kết quả:
- **Dự đoán P4 (lộ giảm ≥ 10 điểm, ATC không giảm) đúng trên fresh.**
- Hiệu ứng của probe khi giữ nguyên ứng viên HYB: +9,2 [3,8; 15,1], lặp lại tdev (+15,0) và W11 lock (+5,0).
- **HYBP trên fresh: ATC +0,8 (không ý nghĩa).** Lộ giảm thêm 13 điểm nhưng quality cũng giảm 5 điểm, vì nhiều ứng viên hơn thì che nhầm nhiều hơn.
  - Với nhãn oracle, HYBP rút khoảng cách phủ từ 16,3 xuống 9,2 ATC. Detector được sửa thật.
  - Nhưng labeller ở τ95 ăn mất phần lợi đó.
- **So với PEEP-official 8B: không thắng về ATC.** Hai bên nằm ở hai điểm khác nhau của frontier: mình riêng tư hơn (lộ 19,7% so với 35,6%), họ có quality cao hơn (50,6 so với 38,9).
  - PRF8 dùng local 8B và hai lượt sinh (paraphrase + aggregate); probe dùng 3B, một forward và không sinh.
  - So cùng cỡ 3B: probe hơn PRF3 +16,3 ATC.
- **PROFIT-R (reimplementation) thất bại**, không phải bằng chứng về PROFIT thật:
  - Kém PRF3 −4,6 ATC, lộ +10 điểm.
  - 34% case fresh nó gửi nguyên query gốc (PRF3: 5%).
  - Nguyên nhân: 44% mẫu train là "query gốc không lộ", theo đúng một câu của paper. Vì vậy vẫn **chưa so được công bằng với PROFIT**.
- Ngưỡng: τ0 (PPWr) trên fresh cao hơn τ95 +3,3 (không ý nghĩa). Luật chọn trên tdev đi chiều ngược lại. Hai ngưỡng khai báo trước chỉ là hai điểm trên một đường trade-off; chưa có ngưỡng nào "đúng".

## 8. Audit lý thuyết (plan §5.4): được claim gì, không được claim gì

| Đối tượng | Loss | Đơn điệu theo ngưỡng? | Giả định | Đã kiểm | Kết luận |
|---|---|---|---|---|---|
| Ngưỡng của detector/probe, offline | Tỉ lệ span hard-deny của case bị bỏ sót | Có (tăng theo τ) | Exchangeable giữa calibration và test | **Không thỏa** dưới template shift (W11) và họ cue mới (CUE2/CUE3) | CRC chỉ hợp lệ khi có calibration cùng phân phối với triển khai. Không có guarantee cho shift |
| Cùng ngưỡng, weighted CRC | Như trên | Có | Covariate shift + overlap (P_t ≪ P_s, tỉ lệ mật độ có phương sai hữu hạn) | Domain AUC 0,9997–1,0 → **không có overlap**; ESS 15–38/99 | Không áp dụng được; cho ngưỡng tầm thường (che hết) |
| Ngưỡng hiệu chỉnh trên đích (n = 20/50 nhãn) | Như trên | Có | Exchangeable **trong** họ shift đích | Risk đạt α theo kỳ vọng; 15–30% lần chia vượt α (đúng bản chất bảo đảm theo kỳ vọng, không phải xác suất cao); không chuyển sang họ khác | Chỉ claim **marginal expected risk trong cùng một họ shift có nhãn** |
| ATC / exposure E2E | Lộ NOT SHARE trong toàn bộ outbound | **Không**: rewrite, remote và judge ngẫu nhiên; hai ngưỡng khác nhau có thể đổi cách remote trả lời | – | – | Không chuyển được CRC sang E2E. Nếu cần claim thì phải dùng khung non-monotone (stability, arXiv 2602.20151) hoặc chỉ báo risk thực nghiệm. **Tuần này không claim guarantee nào.** |

**Lưu ý thêm:**
- "Không lộ verbatim" khác "không lộ thông tin": alias, paraphrase và suy luận không được đo. Mọi con số privacy trong báo cáo là **exposure trực tiếp theo span chú thích**.
- Bốn loại bảo đảm sau không tương đương nhau: marginal expected risk, high-probability bound, conditional theo từng người, "không record nào bị lộ".

## 9. Workstream D: literature → thí nghiệm, audit novelty

"Kiểm" = tuần này đã đọc trang/repo gốc hoặc chạy code; "W11" = kiểm ở tuần trước.

| Tài liệu | Kiểm | Cơ chế | Quan hệ với hướng của mình | Thí nghiệm tương ứng |
|---|---|---|---|---|
| PEEP + fine-tuning (Ramírez, Birch, Titov; ACL Findings 2026; arXiv 2507.05391) | ✅ repo e6f9ee6 + paper | Paraphraser/aggregator local theo profile, fine-tune trên output pipeline đã lọc | Baseline học được mạnh nhất trên đúng benchmark; không có checkpoint | PRF3/PRF8 (prompt chính thức), PRFR3 (reimpl) |
| PAPILLON (NAACL 2025) | W11, chạy code gốc | Prompt tối ưu bằng DSPy cho local–remote | Không đọc profile | EXT_PAPL8 trên tdev/fresh |
| CI-RL (NeurIPS 2025) | W11, checkpoint | Rewriter học bằng RL theo contextual integrity | Không đọc profile cụ thể | CIRL |
| Need to Know (EMNLP 2026) | W11 | Rewriting học theo task | Không có artifact → không so | – |
| MINIM (ICML 2026) | ✅ trang PMLR | Điểm sensitivity + necessity học được cho từng UI node; broker local; policy ba mức | Gần nhất về ý "điểm theo từng phần tử ở local". Khác ở chỗ: modality UI; sensitivity chung chung (không theo **profile của từng user**); điểm do model riêng học ra, không đọc từ hidden state của LLM local | Probe theo profile + profile-flip (§4) là chỗ khác biệt cần chứng minh |
| DIVA (arXiv 2610.32181, 23/10/2026) | ✅ abstract | VoI quyết định: hỏi bằng chứng khi đáng giá, dừng khi không | Không có ràng buộc privacy. Chỉ liên quan nếu Gate A mở; Gate A **đóng** | Không chạy |
| Conformal Risk Control (ICLR 2024) | W11 | Ngưỡng có E[L] ≤ α nếu loss đơn điệu + exchangeable | W11 thấy vỡ dưới template shift | §6: CRC nguồn so với CRC đích |
| Weighted CRC dưới covariate shift (Zecchin 2025; Almeida 2025) | trích theo plan | Importance weighting cho risk control | Cần overlap / absolute continuity | §6: domain AUC ≈ 1 → suy biến; không dùng được |
| CRC cho loss không đơn điệu (Angelopoulos, arXiv 2602.20151) | ✅ abstract | Thay đơn điệu bằng stability của thuật toán | ATC E2E không đơn điệu theo ngưỡng → nếu muốn claim risk E2E thì cần khung này, không phải CRC thường | Không claim guarantee E2E |
| ITI / RepE (NeurIPS 2023) | đã biết | Probe theo head + can thiệp | Probe/steering không phải đóng góp mới | Chỉ dùng như công cụ |

**Rủi ro trùng lặp:**
- "Đọc ra quyết định share/mask từ hidden state của LLM local" gần với MINIM (điểm học được) và ITI/RepE (probe). Phần có thể mới là **policy theo profile do người dùng viết bằng ngôn ngữ tự nhiên**: cùng một span, đổi profile thì đổi quyết định.
- Vì vậy profile-flip test (§4) là bằng chứng bắt buộc, không phải phụ.

## 10. Verdict Week 12: **MODIFY** và đề xuất Week 13

**Kiểm theo luật GO của plan §10 (gateway latent theo policy):**

| Điều kiện GO | Kết quả |
|---|---|
| 1. Tín hiệu phụ thuộc profile trên dữ liệu tự nhiên held-out, thắng verbal/type/text-only cùng supervision | ✅ AUC 0,91 so với 0,63 / 0,67 / 0,75; control profile và flip cùng chiều |
| 2. Lợi ích E2E so với baseline PP triển khai được tốt nhất của mình, lộ ít hơn, quality giữ | ✅ fresh: +10,0 ATC (Holm 0,004), lộ −20,5, quality −1,7 (không ý nghĩa) |
| 3. Bằng chứng trên nguồn/task/profile/shift độc lập | ⚠️ fresh là PEEP test chưa đọc (cùng nguồn). Chưa có benchmark ngoài |
| 4. Baseline học được mạnh (PROFIT) kiểm trung thực | ❌ checkpoint chính thức không có; reimpl thất bại. Prompt chính thức 8B ngang mình về ATC |
| 5. Không bypass hard-deny, không claim guarantee | ✅ không claim guarantee; vẫn lộ 19,7% case (chủ yếu do detector bỏ sót và giá trị được giữ vì probe chấm thấp) |

→ **MODIFY.** Cơ chế ("model biết nhưng nói sai", đọc bằng probe theo profile) đã được xác nhận trên dữ liệu thật và trên fresh. Chưa phải GO vì chưa thắng baseline ngoài mạnh nhất và chưa có nguồn độc lập.

**Phần còn hở trên fresh (LEGO):**
- Labeller ở ngưỡng τ95: PPORA_HYBP − ứng viên = +20,9 ATC, gần như toàn bộ do quality (che nhầm).
- Phủ ứng viên còn lại sau HYBP: +9,2.

**Đề xuất Week 13** (chờ bạn chốt; theo lời bạn, phần thử trên các bench lock sẽ làm theo cách bạn chỉ định):
1. **Ngưỡng/quyết định cho labeller.** Hai ngưỡng khai báo trước nằm hai đầu trade-off (τ95 che nhầm 45%, τ0 lộ nhiều). Cần một luật quyết định có cơ sở, chọn trên dữ liệu train/val, để đẩy frontier thay vì trượt dọc nó. Ví dụ: chi phí bất đối xứng theo loại thuộc tính, hoặc probe hai đầu deny/necessity.
2. **Detector.** HYBP đã thu hẹp khoảng cách phủ (oracle: 16,3 → 9,2 ATC). Phần còn lại cần ứng viên ngữ nghĩa, không chỉ khớp chuỗi.
3. **So với PROFIT công bằng.** Sửa bộ lọc dữ liệu train (bỏ hoặc giảm mẫu "chép query"), hoặc xin checkpoint từ tác giả. So ở cùng điểm privacy, tức so frontier chứ không chỉ ATC.
4. **Nguồn độc lập.** Một benchmark profile/policy khác PEEP, hoặc `peep_reserve` 385 (vẫn mù) làm lock cuối.

**Hạ tầng tuần này (để tham khảo tốc độ):**
- Bố trí lại server local: wave local từ hơn 25 phút xuống khoảng 10 phút.
- Gộp chain B+C: khoảng 40 phút thay vì khoảng 1,5 giờ.
- Nút thắt còn lại là judge Gemma bị giới hạn bởi KV (khoảng 2,4 lượt/s). Không đổi cấu hình judge giữa chừng để giữ nhất quán.
