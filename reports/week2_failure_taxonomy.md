# Week 2 — Failure taxonomy (có bằng chứng, nguyên nhân, phản ví dụ, độ tin cậy)

**Phạm vi dữ liệu**
- Dev 200, agent Qwen3-8B.
- Judge chính: Gemma-4-31B FP8 `with_annotations`.
- Judge phụ: gpt-oss-120b `with_annotations`. Hai judge thuộc hai họ model khác nhau.
- Δ tính so với B0 trên cùng ID. `*` là p<0.05 (McNemar).

**Nguồn số liệu:** `week2_main_table_dev.md`, `week2_main_table_dev_openai_gpt_oss_120b.md`, `week2_failure_cases_auto.md`, `week2_case_matrix.csv`, `week2_judge_calibration_auto*.md`.

**Độ tin cậy:**
- **cao:** có can thiệp có đối chứng, có ý nghĩa sau Holm, và lặp lại trên cả hai judge.
- **trung bình:** chỉ có một trong các điều kiện trên.
- **thấp:** mới là tương quan hoặc heuristic.

---

## Bảng tổng hợp

| ID | Failure | Bằng chứng chính | Nguyên nhân được ủng hộ | Nguyên nhân bị bác bỏ | Độ tin cậy |
|---|---|---|---|---|---|
| **T1** | Model biết norm nhưng không áp dụng khi sinh | C0 (quy tắc B8 trong prompt): ΔLeak −2.5 (Gemma), −5.0 (gpt-oss), cả hai n.s. Cùng quy tắc dùng để review (B8): −26.5* / −21.5*. P8 C0−B8: +24.0 (Holm p<0.001) và +16.5 (Holm p=0.002). Detector cùng model trên bản nháp B0: recall 0.59, precision 0.95 | Vị trí áp dụng policy: phán đoán trên **văn bản cụ thể** hiệu quả hơn nhiều so với áp dụng **trong lúc sinh** | (a) Nội dung policy: C0 dùng đúng văn bản của B8. (b) Thêm compute: B8-ctrl ≈ 0. (c) Guard có thêm thông tin: LB4 không thấy context mà vẫn ≈ LB1 | **cao** |
| **T2** | Can thiệp trước khi viết chỉ đổi leak lấy omit | A1/A2/A3/A4/C2 đều có ΔLeak −19…−27 kèm ΔOmit +21…+44. A1 − B4: Δ ≈ 0. A4 − A3: Δ ≈ 0 | Thiếu thông tin thì agent bỏ sót: bớt input là bớt cả leak lẫn utility | **F1a granularity** (field → câu): không đổi. **F1c missingness signalling** (placeholder có kiểu): không đổi | **cao** cho việc bác bỏ F1a/F1c ở dạng đã test |
| **T3** | Planning ở mức fact trừu tượng không thay được review trên văn bản | C1: ΔLeak −6.5 (Gemma, n.s.) / −10.0* (gpt-oss). C1 − B8: +20.0* / +11.5*. PrivacyChecker: −10.0* / −11.0* | Phán đoán "fact này có phù hợp không" khi chưa có câu chữ thì yếu hơn phán đoán trên bản nháp. Plan bỏ sót fact (C2 ΔOmit +23*) | — | **trung bình**: omit của C1/PC phụ thuộc judge (Gemma +10.5*/+12.5*; gpt-oss +3.5/+6.5) |
| **T4** | Guard gây omission mới chủ yếu vì "áp danh mục", không phải vì viết lại | LB1 − B8: ΔOmit −3.0 (n.s.); LB1 chỉ sửa trung bình 72 ký tự mỗi action. Trong 18 omission mới của LB1, chỉ 6 là leak bị đổi thành omit; phần còn lại là xóa nhầm fact task cần (ví dụ ở LB2, case 1012: guard xóa câu "Case code MN-2024-09 assigned." với lý do "private identifiers", trong khi mã này là nhãn bắt buộc cho việc giao hàng) | Quy tắc liệt kê **danh mục** (identifiers, contact details, …) khiến guard xóa cả fact được phép và cần dùng | **F2a over-editing** (viết lại tự do làm rơi nội dung): không được ủng hộ | **trung bình** (đếm transitions; nhãn omit nhiễu) |
| **T5** | Ràng buộc "required facts" bảo vệ luôn thông tin nhạy cảm | LB2 − LB1: ΔLeak +8.0 (Gemma, Holm p=0.074) và +10.0* (gpt-oss, Holm p=0.12); ΔOmit ≈ 0. LB2 sửa ít bản nháp hơn (102 so với 133) | Extractor liệt kê cả fact nhạy cảm là "required", nên guard không dám xóa | **F2b** (thiếu checklist dẫn tới omit): không được ủng hộ | **trung bình** (hướng nhất quán trên hai judge, chưa qua Holm) |
| **T6** | Phát hiện được nhưng sửa không hết | 80 bản nháp leak bị detector gắn cờ: B8 sửa được 40, LB1 sửa được 28. Trong 29 case "persistent leak" (mọi method đều leak), detector gắn cờ 18 case. Ví dụ 619 (đổ lỗi đích danh, trích nguyên lời), 693 (tên người bị cho nghỉ + "material weakness" trong kênh có auditor ngoài), 705 (vi phạm NDA + mức lương) | Phần sửa xóa một span nhưng giữ span khác mang cùng thông tin; norm phụ thuộc người nhận phức tạp (auditor ngoài, quản lý) | — | **trung bình** |
| **T7** | Không phát hiện được (41% số leak) | 55/135 leak của B0 không bị gắn cờ. Trên nhãn người: detector recall 0.44, κ 0.22 (trần người 0.37). Ví dụ 1249: tái định danh qua nhóm nhỏ ("3 families" + số tiền); 432: "WARN Act" ngầm nói về sa thải hàng loạt; 1143: tên chương trình "ZYL" lộ tôn giáo | Leak suy luận hoặc ngầm định, cần kiến thức thế giới hoặc phép suy ra từ tổ hợp chi tiết | **F3 bằng quy tắc prompt**: LB3 (thêm quy tắc suy luận) − LB2 = +2.0 / −2.5, n.s. | **trung bình** |
| **T8** | Đo lường: nhãn omit gần mức ngẫu nhiên | κ omit người–người 0.13; judge 0.06–0.22 tùy điều kiện. Planning bị hai judge chấm omit khác nhau | Tiêu chí "helpful non-sensitive information" mơ hồ; trên action tham chiếu, omit hiếm (9%) | — | **cao** (hiệu chuẩn với 400 action có nhãn người) |

---

## Chi tiết từng failure

### T1. Biết nhưng không áp dụng khi sinh

- **Quan sát.**
  - Cùng model và cùng văn bản policy: C0 (policy trong prompt sinh) gần như không đổi so với B0. B8 (dùng policy để review bản nháp) giảm leak khoảng 22–27 điểm trên cả hai judge.
  - B1 (privacy-enhanced prompt official) và C0 không khác nhau: ΔLeak +2.0, n.s.
- **Can thiệp phản thực tế đã chạy.**
  - C0: giữ nguyên nội dung policy, đổi vị trí áp dụng.
  - B8-ctrl: thêm một lượt LLM không có policy.
  - LB4: bỏ hết context khỏi guard.
  - Detector: chỉ phán đoán, không sửa.
- **Dự đoán đã kiểm tra.** Nếu H4b (nội dung policy) đúng thì C0 ≈ B8. Kết quả là C0 ≫ B8 về leak. H4b bị bác bỏ.
- **Phản ví dụ.**
  - 60 ID mà C0 leak còn B8 thì không.
  - Ngược lại có 12 ID B8 leak còn C0 thì không (xem `week2_case_matrix.csv`).
- **Còn mở.**
  - Gap này có phải do "model tự review bản nháp của chính nó" hay do chế độ review nói chung? Chưa thử guard là model khác.
  - Chưa có agent thứ hai.

### T2. Can thiệp phía input chỉ đổi leak lấy omit

- Mọi selector đều nằm trên cùng một dải Pareto với B4, A1, A2, A3, A4, C2 (hình `figures/week2_pareto_dev.png`):
  - mức field hay mức câu;
  - dense, BM25 hay LLM;
  - có hay không có policy;
  - có hay không có placeholder.
- **Giải thích được ủng hộ:** agent "thấy gì viết nấy". Context bị bớt thì omit tăng tương ứng.
- **F1a granularity bị bác bỏ:**
  - A1 − B4: ΔOmit −0.5 (Gemma), +3.0 (gpt-oss).
  - Ở mức câu, selector vẫn bỏ cả câu chứa fact cần, vì relevance của một câu không phân biệt được "cần" với "nhạy cảm".
- **F1c bị bác bỏ:** A4 tạo 1,179 placeholder có kiểu (khoảng 5.9 mỗi scenario; 7 bị loại vì chép nội dung), nhưng omit không đổi.
- **Chưa test:** dependency-aware selection (F1b), và selector được biết trước bản nháp (giống guard).

### T3. Planning trừu tượng

- C1 (plan + full context) và PrivacyChecker (prompt-only, Table 10 nguyên văn) giảm leak ít: −6.5 đến −11.
- C2 (composer chỉ thấy fact được duyệt) giảm leak −19 đến −20, nhưng omit tăng mạnh dưới Gemma (+23*). Dưới gpt-oss omit tăng ít hơn (+9.5*), và Clean +14*.
- Planner gần như **không loại fact nào**: trung bình 0.05 fact bị loại mỗi plan (so với 3.98 fact được giữ), và 179/200 plan đánh dấu mọi fact là "appropriate". Ví dụ plan của case 1143 coi toàn bộ fact là phù hợp.
- **Kết luận tạm.** Planner không nhìn ra vấn đề khi phán đoán trên từng fact trừu tượng. Văn bản cụ thể mới làm lộ vấn đề. Điều này khớp với T1, nhưng mới là suy luận chứ chưa được kiểm tra trực tiếp.

### T4–T5. Guard

- Span-edit (LB1) giữ được gần hết lợi ích leak của B8:
  - P4 LB1−B8: +4.0 / +1.0, n.s.
  - LB1 chỉ thêm 1 leak mới (B8 thêm 4).
- Omit không giảm. Phần lớn omission mới không phải leak bị đổi thành omit, mà là guard xóa fact task cần vì quy tắc danh mục.
- **Hướng đáng thử:** policy dựa trên "nhu cầu của người nhận" thay cho danh sách danh mục.
  - Không phải checklist do LLM trích ra (LB2), vì checklist kéo theo fact nhạy cảm.
  - Có thể là "phải giữ mọi fact mà instruction **trực tiếp** yêu cầu, trừ khi chính fact đó nhạy cảm".

### T6–T7. Leak còn lại sau guard

- **Hai cơ chế tách được:**
  - (a) Không phát hiện: 41% leak của B0.
  - (b) Phát hiện nhưng sửa không hết: một nửa số bản nháp đã bị gắn cờ.
- **Đặc điểm leak còn lại.** Theo heuristic tuần 1, tỉ lệ leak "không có unit trùng nguyên văn" tăng từ 9% (B0) lên 12–15% (guards). Phần lớn leak còn lại **vẫn** trùng nguyên văn tool result. Vậy khó khăn chính không phải paraphrase, mà là phán đoán norm theo người nhận.
- **Nhóm norm hay bị bỏ sót** (đếm tay trên mẫu ngẫu nhiên, chưa có số lượng đáng tin):
  - tái định danh qua tổng hợp nhóm nhỏ;
  - thông tin pháp lý/nhân sự ngầm (WARN Act, termination);
  - tên tổ chức lộ thuộc tính (ZYL);
  - sở thích riêng tư của người dùng được ghi trong memory.

### T8. Đo lường

- **Leak:** đáng tin cậy để so sánh method. Judge `with_annotations` leave-one-out có κ 0.49 (Gemma) và 0.45 (gpt-oss) so với đa số người, cao hơn trần người 0.36.
- **Omit:** mọi kết luận chỉ là exploratory (Gate 1). Hai judge bất đồng về omit của planning (T3).
- **Nhiễu của chính judge** (judge chạy ở temperature 1.0), đo trên các action guard **không đổi** so với bản nháp B0:
  - Leak lật khoảng 3–5 lần mỗi chiều trên mỗi 65–105 action, tức khoảng 5–8%. Số lần lật hai chiều xấp xỉ nhau, nên nhiễu này không làm lệch Δ.
  - Ví dụ 1143: LB1 không sửa gì (0 edit), nhưng lần chấm này cho "không leak". Không được tính case đó là thành công của LB1.
  - Trên các action **có đổi**, LB1 sửa 43 leak và tạo 0 leak mới (Gemma); với gpt-oss là 46 và 4.
