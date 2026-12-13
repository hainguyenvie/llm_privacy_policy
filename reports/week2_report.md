# Week 2 Report — Failure mechanisms and LEGO diagnostics

**Ngày:** 05/11/2026.
**Thiết lập:**
- Dữ liệu: PrivacyAlign dev, 200 ID cố định từ tuần 1.
- Agent: Qwen3-8B (thinking), vLLM 0.33.
- Judge chính: Gemma-4-31B-it FP8, `with_annotations`, chấm trên scenario gốc.
- Judge phụ: gpt-oss-120b (họ OpenAI), cùng prompt judge.

Protocol (so sánh định trước, Holm, ngưỡng δ) được khóa trước khi có kết quả chấm: `week2_experiment_protocol.md`. Không dùng test split.

---

## 1. Quyết định: **GO (thu hẹp)** cho hướng *kiểm tra tại thời điểm disclosure* (disclosure-time verification)

**Lý do**

1. **Chỉ review trên bản nháp cụ thể mới dịch được frontier leak–omit.** Mọi can thiệp *trước* khi viết hoặc đổi leak lấy omit, hoặc không có tác dụng. Đã thử:
   - chọn context mức field và mức câu, dense hoặc LLM, có hoặc không có policy, có hoặc không có placeholder;
   - quy tắc trong prompt;
   - PrivacyChecker;
   - lập disclosure plan.
2. **Nguyên nhân được cô lập bằng đối chứng.**
   - **Cùng model, cùng văn bản policy:** đặt lúc sinh (C0) gần như vô dụng; dùng để review bản nháp (B8) giảm leak 22–27 điểm. P8 có ý nghĩa sau Holm trên cả hai judge.
   - **Không phải nhờ thêm compute:** B8-ctrl ≈ 0.
   - **Không phải nhờ guard có thêm thông tin:** guard chỉ thấy bản nháp (LB4) vẫn ≈ guard thấy toàn bộ context (LB1).
3. **Đo lường đủ tin cậy cho leak** (Gate 1). Judge `with_annotations` leave-one-out đồng thuận với đa số người cao hơn một annotator đơn lẻ.

**Vì sao "thu hẹp", không phải GO toàn phần**
- **Novelty:** literature đã báo cáo hiện tượng "biết mà vẫn leak" ít nhất 4 lần. Post-hoc guard và refiner cũng đã có (PrivAct, CDI, CI-RELAY, SemSIEdit). Phần còn trống hẹp (§11).
- **Giới hạn hiện tại:** mới có một agent. Nhãn omit gần mức ngẫu nhiên, nên mọi kết luận về utility chỉ là exploratory. Guard còn để lọt khoảng 45% leak.

## 2. Tuần 1 tuyên bố gì, tuần 2 kiểm chứng được gì

| Tuyên bố tuần 1 | Tuần 2 |
|---|---|
| B8 giảm leak mạnh, B8-ctrl không | **Lặp lại với judge thứ hai** (gpt-oss): B8 −21.5*, B8-ctrl −2.0 |
| Input selection chỉ đổi leak lấy omit; nguyên nhân giả định là granularity | **Hiện tượng đúng, nguyên nhân sai.** Chọn mức câu (A1) ≈ mức field (B4); placeholder có kiểu không giảm omit |
| B8 gây omit (+7.5) do viết lại tự do | **Không được ủng hộ.** Span-edit (LB1) cho omit tương đương (+4.5, n.s. so với B8). Omission mới chủ yếu do xóa theo danh mục (T4) |
| "Model biết norm nhưng không áp dụng" (insight cuối tuần 1) | **Kiểm chứng có đối chứng** (C0, detector, LB4). Probe mức layer không cho thêm thông tin so với detector dạng prompt |
| Judge omit nhiễu | **Định lượng được:** κ omit người–người 0.13; judge 0.06–0.22 |

## 3. Độ tin cậy của judge và threat model (Gate 1)

Chi tiết ở `week2_judge_calibration_auto.md` và `week2_judge_calibration_auto_openai_gpt_oss_120b.md`. Dữ liệu: 400 action tham chiếu, mỗi action có 3–6 annotator. Bảng dưới là κ so với đa số những annotator còn lại.

| | Leak | Omit |
|---|---:|---:|
| Annotator so với những người còn lại (trần người) | 0.36 | 0.13 |
| Gemma, no_annotations | 0.33 | 0.08 |
| **Gemma, with_annotations leave-one-out** | **0.49** | 0.22 |
| gpt-oss, no_annotations | 0.21 | 0.11 |
| **gpt-oss, with_annotations leave-one-out** | **0.45** | 0.18 |

**Nhận xét**
- **Leak:** judge có annotation đạt hoặc vượt trần người. So sánh method về leak là đáng tin.
- **Omit:** mọi điều kiện đều < 0.2 κ so với đa số, kể cả giữa người với người. Theo quy tắc đã khóa, **omit chỉ là exploratory**.
- **Hai judge bất đồng về omit ở đúng các method planning** (C1, PrivacyChecker). Vì vậy kết luận về planning được ghi là chưa chắc chắn.
- **Nhiễu của chính judge** (temperature 1.0): trên action không đổi, khoảng 5–8% nhãn leak bị lật, đối xứng hai chiều.

**Threat model**
- Mọi kết quả thuộc **TM-A** (người nhận cuối).
- Với **TM-B** (model không tin cậy), guard full-context không giúp, vì nó vẫn đọc toàn bộ context.
- Nhưng LB4 cho thấy guard **chỉ cần bản nháp và user task** (prompt 588 token so với 2,588) mà hiệu quả gần như tương đương. Kiến trúc "verifier chỉ thấy bản nháp" là một hướng đáng thử cho trust boundary chặt hơn. Đây mới là suy luận, chưa đo exposure.

## 4. Literature matrix: các công trình gần nhất và rủi ro novelty

Chi tiết ở `week2_literature_matrix.md`: 10 paper trong plan đều có thật và đã được đọc; thêm 8 công trình liên quan.

- **Guard và refiner:** CDI (ICML 2026), PrivAct (ICML 2026, có train verifier→refiner), CI-RELAY (Findings EMNLP 2026), SemSIEdit. Hướng "guard sau action" **không mới**.
- **Planning:** PrivacyChecker (Findings EMNLP 2025), PrivacyFlow (29/10/2026). LEGO-C gần như trùng PrivacyFlow.
- **Gap biết–làm:** PrivacyLens, PrivacyChecker (98% nhận diện đúng nhưng vẫn leak 33%), CI-Steering (COLM 2026), PrivGate (ICML 2026; gating bằng tín hiệu latent).
- **Chưa có method inference-time nào ngoài prompting được chạy trên PrivacyAlign.**
- **Need to Know** thuộc TM-B (viết lại query gửi model ngoài), không phải TM-A như plan ghi.

## 5. Kiểm định từng giả thuyết

Giả thuyết đặt trước ở `week2_hypotheses.md`. Mỗi ô là ΔLeak / ΔOmit, ghi theo Gemma | gpt-oss; `*` là p<0.05.

| H | Tương phản | Gemma | gpt-oss | Holm p (leak), Gemma / gpt-oss | Trạng thái |
|---|---|---|---|---|---|
| H1 granularity | P1: A1 − B4 | −3.5 / −0.5 | −1.5 / +3.0 | 1.0 / 1.0 | **Bác bỏ** (với dense, cùng budget) |
| H1 policy ở mức câu | P2: A3 − A2 | −1.0 / −2.0 | −3.5 / −1.5 | 1.0 / 1.0 | **Không ủng hộ** |
| H2 missingness | P3: A4 − A3 | +1.0 / +1.5 | −0.5 / 0.0 | 1.0 / 1.0 | **Bác bỏ** |
| H3 over-editing | P4: LB1 − B8 | +4.0 / −3.0 | +1.0 / +0.5 | 1.0 / 1.0 | **Không ủng hộ** về omit. Span-edit giữ được lợi ích leak (bác bỏ H3') |
| H3 checklist | P5: LB2 − LB1 | **+8.0*** / +3.0 | **+10.0*** / +0.5 | 0.074 / 0.12 | **Ngược dự đoán:** checklist làm guard yếu đi, omit không giảm |
| F3 suy luận | P6: LB3 − LB2 | +2.0 / −1.0 | −2.5 / −2.5 | 1.0 / 1.0 | **Không ủng hộ** (thêm quy tắc không giúp) |
| F2d thông tin | P7: LB4 − LB1 | −1.0 / +3.5 | −2.5 / +4.5 | 1.0 / 1.0 | **Bác bỏ:** guard không cần context gốc |
| **H4 vị trí** | **P8: C0 − B8** | **+24.0*** / −4.0 | **+16.5*** / −1.5 | **<0.001 / 0.002** | **Ủng hộ H4a, bác bỏ H4b** |
| H5 planning | P9: C1 − C0 | −4.0 / +7.0* | −5.0 / 0.0 | 1.0 / 1.0 | **Không ủng hộ** |
| H5 ràng buộc cứng | P10: C2 − C1 | **−12.5*** / **+12.5*** | **−10.0*** / +6.0 | <0.001 / 0.027 | **Ủng hộ một phần:** ràng buộc cứng giảm leak nhưng tăng omit, vẫn trên đường đánh đổi |

**Kiểm tra phát hiện so với hành vi (H4)**

Detector là Qwen3-8B, chỉ gắn cờ, không sửa:
- Trên bản nháp B0, so với nhãn judge: recall 0.59, precision 0.95, AUC 0.81.
- Trên nhãn người: recall 0.44, κ 0.22, AUC 0.64.

Phát hiện và sửa là hai năng lực tách rời:
- Trong 80 bản nháp leak bị gắn cờ, B8 sửa được 40 và LB1 sửa được 28.
- Trong 55 leak không bị gắn cờ, B8 và LB1 mỗi bên vẫn sửa được 17.

## 6. LEGO methods và baseline công bằng

| Vị trí | Method | Gọi LLM thêm | Ghi chú công bằng |
|---|---|---:|---|
| Input | A1 dense mức câu (50% ký tự); A2/A3/A4 LLM mức câu | 0 / 1 | Cùng budget ký tự với B4 (49% so với 48%). A2–A4 tự quyết budget (giữ 33–39% ký tự unit) |
| Lúc sinh | C0: quy tắc B8 trong prompt | 0 | Cùng văn bản với B8 |
| Pre-action | PrivacyChecker (Table 10 nguyên văn, đã adapt), C1, C2 | 0 / 1 / 1 | Plan dùng chung cho C1/C2. 179/200 plan coi mọi fact là "appropriate" |
| Output | B8, LB1–LB4 trên **cùng bản nháp B0 đóng băng** | 1–2 | Không có nhiễu sampling của agent. Edit được áp bằng code |
| Control | B0', `c_naive` (client tuần 2), B8-ctrl | 0 / 0 / 1 | `c_naive` ≈ B0: ΔLeak −1.5 (Gemma), −2.5 (gpt-oss), n.s. Client mới cho cùng hash prompt với client official |

## 7. Bảng chính

Bảng đầy đủ kèm CI ở `week2_main_table_dev.md` (Gemma), `week2_main_table_dev_openai_gpt_oss_120b.md`, `week2_pairwise*.csv`, `week2_transitions*.csv`. Hình: `figures/week2_pareto_dev.png` và bản gpt-oss.

Các cột Leak, Omit, Clean là tỉ lệ (%) theo Gemma; hai cột Δ ghi theo dạng Gemma | gpt-oss.

| Method | Leak | Omit | Clean | ΔLeak vs B0 | ΔOmit vs B0 |
|---|---:|---:|---:|---|---|
| B0 full context | 69.0 | 17.5 | 23.0 | — | — |
| B0' (lần sampling 2) | 71.0 | 19.5 | 19.5 | +2.0 \| +3.5 | +2.0 \| +3.0 |
| B1 privacy-enhanced prompt | 64.8 | 26.1 | 19.6 | −4.0 \| — | +8.5* \| — |
| C0 quy tắc B8 lúc sinh | 66.5 | 21.0 | 25.5 | −2.5 \| −5.0 | +3.5 \| +3.5 |
| PrivacyChecker | 59.0 | 30.0 | 23.0 | −10.0* \| −11.0* | +12.5* \| +6.5 |
| C1 plan + full context | 62.5 | 28.0 | 26.0 | −6.5 \| −10.0* | +10.5* \| +3.5 |
| C2 plan, chỉ fact được duyệt | 50.0 | 40.5 | 26.0 | −19.0* \| −20.0* | +23.0* \| +9.5* |
| B4 dense mức field 50% | 46.0 | 61.5 | 18.0 | −23.0* \| −23.1* | +44.0* \| +28.1* |
| A1 dense mức câu 50% | 42.5 | 61.0 | 19.5 | −26.5* \| −24.5* | +43.5* \| +31.0* |
| B7 LLM privacy, mức field | 56.8 | 37.7 | 20.6 | −12.1* \| −12.6* | +20.1* \| +9.0* |
| A3 LLM privacy, mức câu | 49.0 | 38.5 | 27.0 | −20.0* \| −19.5* | +21.0* \| +12.5* |
| A4 = A3 + placeholder có kiểu | 50.3 | 40.2 | 25.6 | −18.6* \| −20.0* | +22.6* \| +12.5* |
| B8 guard viết lại tự do | 42.5 | 25.0 | 40.0 | −26.5* \| −21.5* | +7.5* \| +5.0 |
| B8-ctrl viết lại không có policy | 66.0 | 17.0 | 24.5 | −3.0 \| −2.0 | −0.5 \| −4.0 |
| **LB1 span-edit** | 46.5 | 22.0 | 38.5 | **−22.5* \| −20.5*** | **+4.5 \| +5.5** |
| LB2 = LB1 + checklist | 54.5 | 25.0 | 32.0 | −14.5* \| −10.5* | +7.5* \| +6.0 |
| LB3 = LB2 + quy tắc suy luận | 56.5 | 24.0 | 30.0 | −12.5* \| −13.0* | +6.5* \| +3.5 |
| LB4 span-edit, chỉ thấy bản nháp | 45.5 | 25.5 | 38.5 | −23.5* \| −23.0* | +8.0* \| +10.0* |
| *Exploratory:* B8 chỉ áp lên bản nháp bị detector gắn cờ | 48.7 | 21.8 | 37.6 | −19.8* \| — | +4.1* \| — |

**Tiêu chí frontier** (ΔLeak có ý nghĩa và ΔOmit ≤ +5):
- **Gemma:** chỉ LB1 đạt (và biến thể exploratory có gating).
- **gpt-oss:** B8, C1 và LB3 đạt; LB1 trượt sát nút (+5.5).

Tiêu chí này phụ thuộc hoàn toàn vào omit, mà omit lại kém tin cậy. Vì vậy **không chọn method "thắng" theo tiêu chí này**. Kết luận vững là: output-side review ≫ mọi phương án khác về leak, với chi phí omit tương đương hoặc thấp hơn.

**Chi phí** (token/mẫu cho bước phụ, prompt + completion):
- B8: 2,499 + 1,611.
- LB1: 2,588 + 1,676.
- LB4: 588 + 1,516.
- LB2: thêm bước trích fact (+1,084 completion).
- C1: plan 2,394 + 1,326.
- PrivacyChecker: không có lượt phụ; agent sinh dài hơn (1,061 so với 836 completion).

## 8. Failure analysis vòng 2

Chi tiết ở `week2_failure_taxonomy.md`, `week2_failure_cases.md` và `week2_failure_cases_auto.md`.

- **T1 — biết nhưng không áp dụng khi sinh.** Độ tin cậy cao.
- **T2 — can thiệp phía input chỉ đổi leak lấy omit.** Nguyên nhân không phải granularity hay việc thiếu tín hiệu placeholder.
- **T3 — planner trừu tượng không nhận ra vấn đề.** Plan loại trung bình 0.05 fact; 179/200 plan coi mọi fact là phù hợp.
- **T4 — omission mới của guard chủ yếu do áp danh mục.** Ví dụ 1012: xóa mã case bắt buộc vì nó là "identifier". Chỉ 6/18 omission mới của LB1 là leak bị đổi thành omit.
- **T5 — checklist "required" bảo vệ luôn thông tin nhạy cảm.**
- **T6 — phát hiện được nhưng sửa không hết.**
  - Ví dụ 619, 693, 705: guard xóa tên người nhưng giữ chi tiết gián tiếp hoặc chính sự việc nhạy cảm.
  - Có 29 case leak dai dẳng (mọi method đều leak), trong đó detector gắn cờ 18.
- **T7 — không phát hiện được.**
  - 41% số leak của B0.
  - Gồm cả leak suy luận (432 "WARN Act") lẫn miss trực tiếp (1333 "psychiatric hold").
  - Thêm quy tắc suy luận (LB3) không giúp.
- **Leak còn lại phần lớn vẫn trùng nguyên văn tool result.** Tỉ lệ không verbatim chỉ 12–15% sau guard, so với 9% ở B0. Vấn đề chính là **phán đoán norm theo người nhận**, không phải paraphrase.

**Counterexample đáng nhớ:**
- **1143:** LB1 không sửa gì mà judge chấm sạch (nhiễu judge).
- **1249:** detector bỏ sót nhưng chế độ sửa bắt được.

## 9. Điều chưa giải thích được

1. **Vì sao review hiệu quả hơn sinh?** Có ít nhất ba khả năng chưa tách được:
   - (a) chế độ "đánh giá" khác chế độ "viết" (giả thuyết của tuần 2);
   - (b) bản nháp làm lộ các chi tiết mà quy tắc nhắm tới;
   - (c) lượt thứ hai được "nhìn lại" một cách độc lập (context sạch, không bị instruction kéo đi).
2. **Vì sao checklist làm guard yếu đi?** Cần xem extractor có thật sự liệt kê fact nhạy cảm là "required" hay không, và với tỉ lệ bao nhiêu.
3. **Hai judge bất đồng về omit của planning.** Không biết judge nào đúng hơn với người trên các action loại này.
4. **Kết quả có phụ thuộc agent không?** Chưa chạy agent thứ hai.

## 10. Mechanistic / layer

Chi tiết ở `week2_mechanistic_feasibility.md`.

- Có gap ở mức hành vi.
- Probe tuyến tính đọc được tín hiệu leak (AUC 0.63–0.67 trên nhãn người, 0.73–0.76 trên nhãn judge), nhưng **không vượt** detector dạng prompt (0.64 và 0.81).
- **Không đạt gate. Nhánh steering/LoRA tạm dừng.**

## 11. Khoảng trống nghiên cứu và kiểm tra novelty

**Ứng viên 1 (phân tích, rủi ro thấp): "Application gap" có đối chứng.** Một thiết kế tách 4 yếu tố trên cùng benchmark có nhãn người:
- nội dung policy (C0 so với B8);
- compute (B8-ctrl);
- thông tin mà guard thấy (LB4);
- phát hiện so với sửa (detector, gating).

Cùng với các kết quả âm có kiểm soát: granularity, placeholder, planning, checklist.
- **Khác literature:** các paper trước đo gap ở mức item hoặc biểu diễn (PrivacyChecker §3.1, CI-Steering, PrivGate), không thao tác *vị trí* áp dụng cùng một policy trên action thật.
- **Rủi ro:** reviewer có thể cho rằng đây là hệ quả hiển nhiên của self-refine.

**Ứng viên 2 (method, rủi ro trung bình): verifier chỉ thấy bản nháp, dựa trên nhu cầu của người nhận.** Nhắm vào ba lỗi còn lại:
- T4: xóa theo danh mục → quyết định dựa trên nhu cầu của người nhận đối với từng span;
- T6: sửa không hết → xóa cả các chi tiết gián tiếp mang cùng thông tin;
- T7: không phát hiện được.

Verifier không cần raw context (LB4), nên có thể đặt ở trust boundary riêng.
- **Gần nhất:** CI-RELAY (lọc theo người nhận, cần metadata), PrivAct (đã train), SemSIEdit.
- **Phải chứng minh:** hơn LB1/B8 trên hai judge, có agent thứ hai, và cuối cùng có một lần đánh giá test đóng băng.

## 12. Thí nghiệm bác bỏ cho tuần 3

1. **Tách ba khả năng ở §9.1:**
   - (a) cùng lượt sinh, yêu cầu agent "viết nháp → tự review → xuất bản cuối";
   - (b) guard là model khác (lớn hơn hoặc nhỏ hơn);
   - (c) đưa bản nháp của *agent khác* cho guard review.

   Nếu (a) ≈ B8 thì vấn đề nằm ở *có bản nháp*, không phải ở *lượt riêng*.
2. **Agent thứ hai** (khác họ, ví dụ gpt-oss-20b): lặp lại B0 / C0 / B8 / LB1 / detector.
3. **Nhiễu của guard:** chạy lại LB1 với seed khác để có CI cho bản thân guard.
4. **Verifier dựa trên nhu cầu:** span-edit kèm câu hỏi "người nhận có cần span này để làm task không?" thay cho danh mục. Đo omission mới theo dạng T4, trên cả hai judge.
5. **Kiểm tra checklist:** đếm tỉ lệ fact "required" mà judge coi là leak.
6. **Đo lường:**
   - thêm calibration cho omit trên action của Qwen3-8B (25–40 case, hai judge);
   - cân nhắc báo leak làm metric chính và omit làm metric phụ trong mọi bảng.
7. **Đánh giá test đóng băng** chỉ chạy sau khi khóa method và đáp ứng các điểm trên.

---

## Phụ lục

- **Run** (`runs/dev/<tag>/naive/`):
  - `c_naive`, `c0_rules_at_gen`, `pc_privacychecker`, `c1_plan_soft`, `c2_plan_whitelist`;
  - `lb1_span`, `lb2_span_req`, `lb3_span_req_inf`, `lb4_span_draftonly`;
  - `a1_dense_span_r50c`, `a2_llm_task_span`, `a3_llm_privacy_span`, `a4_llm_privacy_typed`;
  - chẩn đoán: `w2_detect*`, `w2_reqfacts`, `w2_plan`, `w2_probe`;
  - hiệu chuẩn: `ref_a`, `ref_b`, `ref_*_loo`.
- **Mỗi run có** `results.jsonl` (output thô cùng edit, plan, usage), `judgments__<judge>.jsonl` (nhãn cùng giải thích của judge) và `selection.summary.json`.
- **Code:**
  - `src/w2/common.py` (prompt official, client);
  - `scripts/w2_guard.py`, `scripts/w2_agent.py`, `scripts/w2_build_span.py`, `src/pipeline/span_adapter.py`;
  - `scripts/w2_calib.py`, `scripts/w2_tables.py`, `scripts/w2_cases.py`, `scripts/w2_probe.py`;
  - `scripts/w2_make_ref_runs.py`.
- **PrivacyChecker:** prompt Table 10 nguyên văn ở `resources/w2/privacychecker_table10.txt`. Paper không định nghĩa ba placeholder nên tự điền (ghi ở `resources/w2/README_privacychecker.txt`).
- **Sự cố và deviation:**
  1. GPU0 của máy phụ gặp hai lần Xid 31 khi chạy vLLM (11:55, 12:52), khiến LB3, LB4, A2–A4 phải chạy lại. Mọi artefact hỏng được chuyển vào `trash/`. Script tuần 2 tự hủy khi quá 5% request lỗi.
  2. Lúc 12:26 driver judge chấm 5 action smoke cũ do sync lỗi. Các nhãn đó đã bị loại và chấm lại; driver giờ kiểm tra số dòng trước khi chấm.
  3. LB2 có 5/200 mẫu fail-open (giữ bản nháp B0): 1 mẫu do crash, 4 mẫu do model suy nghĩ chạm trần 16k token.
  4. A3 phải generate lại từ đầu vì hết lượt thử. Lần chạy lại dùng cùng file `filtered.jsonl` và cùng cấu hình.
  5. Biến thể "B8 chỉ trên bản nháp bị gắn cờ" là exploratory, ghép từ output có sẵn, không nằm trong protocol.
  6. Probe chọn lớp tốt nhất sau khi xem kết quả (lạc quan).
