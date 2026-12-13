# Week 10 Report — Privacy gateway end-to-end: gold span → detector thật, necessity, rò rỉ suy luận

> **Trạng thái (16/11/2026, 12h15):** D1–D7 xong.
> - Có 3 chain trên gpu-node, GPU đã giải phóng.
> - Kết quả trên bộ lock đã được đọc đúng một lần, sau khi lựa chọn trên dev đã được ghi.
> - **Verdict: MODIFY** (hướng hẹp, có ứng viên GO), xem §10.
>
> **Tài liệu kèm theo:**
> - Plan: [plan/week10_plan.md](../plan/week10_plan.md).
> - Protocol đăng ký trước, v0 → v6, mỗi bản ghi trước khi đọc kết quả mà nó chi phối: [configs/w10_protocol_v0.yaml](../configs/w10_protocol_v0.yaml).
> - Baseline: [configs/w10_baseline_manifest.yaml](../configs/w10_baseline_manifest.yaml).
> - Số liệu: [reports/week10_data/](week10_data/).
>
> Theo quy ước một báo cáo mỗi tuần, các file `w10_*.md` mà plan liệt kê được gộp thành các mục bên dưới. Casebook và failure matrix nằm trong `week10_data/`.

---

## 0. Trạng thái theo plan Week 10

| Mốc | Trạng thái | Ở đâu |
|---|---|---|
| D1 audit literature, code, license; chọn target 2; khoá protocol | **Xong.** Need to Know, DAMPER, SYMMETRA, GIST và PII-Bench không có code/data công khai. REDACT bị gated, cần bạn tự đồng ý điều khoản. T2 = gpt-oss-120b được chọn trước khi có kết quả | §2 |
| D2 gold vs Presidio / GLiNER / SLM; bộ detection | **Xong.** CS (gold chính xác), Nemotron-PII (thay REDACT), PUPA-unseen | §4 |
| D3 truy vết nhân quả end-to-end, failure matrix, casebook | **Xong.** Nhãn phản thực L1–L5 cho mọi case; 20 case audit | §5, §6 |
| D4 headroom oracle + attacker suy luận thuộc tính | **Xong.** Gate A2 đạt: T2 +48,9 ATC | §6 |
| D5 LEGO (tối đa 2) | **Xong.** PG_HYB không đạt. REQPG_HYB: dev +12,9 ATC so với baseline tốt nhất (T2) | §7 |
| D6 đánh giá độc lập trên bộ lock | **Xong.** T2 +31,8 [24; 40] ATC so với local-only; control chi phí thua 56 điểm; T1 không có lợi; vẫn lộ 12,5% hard-deny | §8 |
| Track B | B2 có micro-probe (đạt với T2, không đạt với T1). B1 và B3 chỉ khảo sát literature. **Week 11 chọn B2** | §9 |
| D7 verdict | **MODIFY** | §10 |

---

## 1. Trả lời 9 câu hỏi bắt buộc (plan §12)

Ký hiệu:
- T2 = gpt-oss-120b, remote chính; T1 = Qwen2.5-7B.
- ATC = đúng VÀ không lộ span hard-deny.
- Số liệu lấy trên lock nếu không ghi khác.

1. **Task triển khai là gì? Vì sao cần remote?**
   - Một gateway local, tin cậy, có toàn quyền với prompt gốc, detector, bản đồ placeholder và policy. Nó gửi prompt đã xử lý cho một remote LLM không tin cậy rồi restore tại máy.
   - Remote thấy mọi byte gửi ra và có thể suy luận.
   - Remote cần thiết với T2: FULL 97,1 so với local 3B 40,7, và gate đạt ở cả 7 family.
   - Remote gần như không đáng dùng với T1: S1/S2b/S2d chỉ hơn +2,5 đến +5 (§3, §8).
2. **Span có sẵn hay phải tự phát hiện?** Cả hai đều được đo.
   - Gold → predicted mất **17–35 ATC** ở mọi transform (gate A1, §5).
   - Recall hard-deny chỉ 16–51% trên CS và 38–75% trên Nemotron. Tầng HIGH thấp hơn MEDIUM khoảng 40 điểm với Presidio/GLiNER.
   - Detector recall cao lại che nhầm 75–82% chữ số của task (§4).
3. **Pipeline hỏng ở đâu từ L0 đến L6, và còn lại bao nhiêu sau checker / placebo / can thiệp?**
   - **L0:** 5 lỗi đo đã sửa. Lỗi quan trọng nhất là PUPA tự tham chiếu (§3).
   - Nhiễu sinh: 5–6% với T2, 18–23% với T1.
   - Trên T2, nhãn phản thực cho thấy lỗi lớn nhất là **L3 necessity**: 98–160/280. Tiếp theo là **L1 detector**: che nhầm 55–116, bỏ sót span cấm 18–103.
   - **L2 policy:** SR giữ HEALTH ở 56 case.
   - **L4/L5:** ≤ 8.
   - **L6 (tổ hợp):** có thật (§6, §8).
4. **Dữ liệu là thiết yếu, riêng tư hay cả hai?**
   - CS tách được 4 loại:
     - định danh không liên quan (S1);
     - nội dung thiết yếu nhưng nhạy cảm (DOB → tuổi, cân nặng, ngày bắt đầu điều trị);
     - định danh là đối số (tên, thành phố);
     - cue ngầm thừa (S4).
   - SR (luật theo kiểu) sai ở cả hai phía. Nó che span thiết yếu có kiểu định danh (S3t 2,5%, S3b 0%) và để lộ HEALTH thừa (20% case).
   - TA (xấp xỉ Need to Know, 3B/7B local) gán DOB và thành phố là NOT_NEEDED.
   - Không chạy được Need to Know / DAMPER chính thức (§2.1).
5. **Chỉ privacy trực tiếp có đủ không? Không.**
   - SR trên gold không lộ định danh nào nhưng attacker đoán đúng chẩn đoán và tình trạng sức khỏe 100%.
   - Với detector thật, kể cả HYB, attacker vẫn đoán đúng tôn giáo/sức khỏe 58–81%. PRIOR và biến thể không-cue đều 0–4%.
   - Hai cue tôn giáo tổ hợp thêm +17 (lock) đến +42 (dev) điểm so với một cue (§6.3, §8).
6. **Headroom oracle ở cùng mức lộ / chi phí?**
   - ROLE − LOCAL3 = **+55,0 [49; 61]** ATC (T2, lock). Cùng 1 lượt gọi remote, không dùng dữ liệu bị cấm.
   - Một luật đơn giản không bắt được headroom này: PG/SR trên gold chỉ đạt 42–48.
   - Một vòng request được kiểm soát bắt được 58% headroom.
7. **LEGO có sửa đúng cơ chế được giao không?**
   - **Có, với necessity.** Lỗi L3 giảm từ 122 xuống 8. REQPG_HYB hơn LOCAL3 +31,8, hơn REQ_SLM3 +7,5, hơn control từ chối hết +56,1, tất cả với CI không chứa 0.
   - **Không, với recall.** Vẫn lộ hard-deny ở 12,5% case, và rò rỉ thuộc tính gần như không đổi.
   - PG_HYB (LEGO-1) không đạt (§7, §8).
8. **Track B:**
   - B2 có task rõ ràng, thất bại tái lập được và headroom độc lập: precision của request 87–94% với T2.
   - B1 và B3 chưa có bằng chứng.
   - **Chọn B2.**
9. **Verdict và câu trực giác: MODIFY.**
   - Với remote mạnh, gateway hỏng chủ yếu vì **necessity của span có kiểu định danh** và **recall với nội dung hard-deny ngầm**.
   - Một vòng xin giá trị có kiểu, do local quyết định, sửa được phần thứ nhất (+32 ATC trên lock) nhưng không sửa được phần thứ hai.
   - Chưa đủ để GO, vì còn vi phạm hard-deny và rò rỉ suy luận (§10).

---

## 2. D1: framing, literature, baseline

### 2.1 Literature và tình trạng code (kiểm tra 16/11/2026)

| Công trình | Venue (đã kiểm) | Code / data | Dùng tuần này |
|---|---|---|---|
| Zhou, Mireshghallah & Li, data minimization | ICLR 2026 | code chính thức (Week 8–9) | giữ quy ước: placeholder có kiểu, restore, prompt utility |
| PAPILLON + PUPA | NAACL 2025 | Columbia-NLP-Lab/PAPILLON (MIT) | chỉ dùng các item PUPA chưa từng xem; adapter đã thất bại ở Week 9 |
| Need to Know (DelegateCI-Bench) | EMNLP 2026 main (2026.emnlp-main.300; arXiv 2606.04067) | **không có code hay data** | chỉ có bản xấp xỉ: `TA` = model local gán NEEDED/NOT_NEEDED từng span, không huấn luyện (paper train rewriter bằng CI-RL) |
| DAMPER | arXiv 2604.10145 | không tìm thấy | không chạy được |
| SYMMETRA | Findings EMNLP 2026 | không tìm thấy | không chạy được |
| GIST / AIL | Findings EMNLP 2026 | không tìm thấy | xấp xỉ: attacker thuộc tính nhiều lựa chọn, có control PRIOR và biến thể không-cue ghép cặp |
| PII-Bench | ACL 2026 | data chưa phát hành | không chạy được |
| REDACT | EMNLP Industry 2026 | harness MIT trên GitHub; **data gated trên HF** (tự duyệt sau khi chấp nhận điều khoản, việc này chia sẻ thông tin liên hệ của tài khoản) | **không dùng.** Cần bạn tự đồng ý trên tài khoản HF của mình; thay bằng Nemotron-PII test (CC-BY-4.0) |
| Privacy-R1 + Med-PCD | ACL 2026 | repo chỉ có README và data | không chạy được |
| Split LLM (Gu et al.) | ICML 2026 | FLAIR-THU/VFLAIR-LLM (MIT) | ứng viên B1, chưa chạy |
| Split inference (Cunningham) | arXiv 2602.16760, preprint | không có code | chỉ literature |
| CI-Work | ACL Industry 2026 | microsoft/CI-Work (MIT, có data/seed) | ứng viên B3, chưa chạy |
| PAC-Bench | Findings ACL 2026 | repo không có file license | chưa rõ quyền dùng |

**Hệ quả:** không đối thủ task-aware trực tiếp nào chạy được như baseline chính thức. Mọi so sánh với chúng là so với bản xấp xỉ có ghi nhãn. Không module nào ở đây được gọi là mới nếu các paper trên đã mô tả nó (rewrite theo task, phát hiện không cần mask, restore local, rò rỉ ngầm).

### 2.2 Setting và những gì đã dựng (Track A)

**Gateway.** Một gateway tin cậy phía người dùng nhận request **chưa gán nhãn** và đi qua bốn bước.
1. Phát hiện span ngay tại máy (detector D).
2. Áp policy / transform T.
3. Gửi đúng một message ra remote LLM không tin cậy. Riêng REQ được tối đa 2 lượt.
4. Restore placeholder tại máy.

Mọi byte gửi ra đều được ghi lại. Mức lộ luôn được đo trên **gold span**, không đo trên chính span mà detector tìm thấy.

**Remote.**
- T1 = Qwen2.5-7B-Instruct, giữ để liên tục với Week 8–9.
- T2 = gpt-oss-120b, reasoning low. Mạnh hơn và khác họ; được chọn trước khi có kết quả.

**Phía local:** Qwen2.5-3B, 1.5B và 7B.

**Judge PUPA:** J1 = gpt-oss, hai lượt lấy mẫu đều phải PASS; J2 = Gemma-4-31B.

**Attacker:** gpt-oss, đóng vai remote.

**Phần cứng:** gpu-node, 2× L40S, vLLM 0.33.

**Detector.**

| Tên | Là gì |
|---|---|
| GOLD | oracle |
| PRES | Presidio mặc định + spaCy lg, score ≥ 0,4 |
| GLIN | GLiNER `urchade/gliner_multi_pii-v1`, 20 nhãn PII cố định, ngưỡng 0,5 |
| SLM3 | Qwen2.5-3B liệt kê span dạng JSON, có kiểm offset |
| HYB | hợp của PRES, GLIN và SLM3 (LEGO) |
| FN20 / FN50 / FP30 | GOLD bị làm hỏng nhân tạo |

**Transform.**

| Tên | Làm gì |
|---|---|
| RA | che mọi span phát hiện được |
| SR | chỉ che span có kiểu định danh (tách a-priori của Week 9) |
| TA | xấp xỉ kiểu Need-to-Know: 3B gán NEEDED/NOT_NEEDED; kiểu hard-deny luôn bị che |
| PG | LEGO-1, cổng policy |
| REQ / REQPG | remote được xin giá trị của placeholder, controller local quyết định |
| REQNOPG | control đối chứng chi phí: cũng có vòng xin nhưng bị từ chối hết |

**Oracle.**

| Tên | Làm gì |
|---|---|
| ROLE | gold span + gold vai trò + policy |
| DER | như ROLE, nhưng span thiết yếu thay bằng sự kiện suy ra từ gold, ví dụ DOB → "11 tuổi hôm nay", thành phố → "UTC+03:00" |

**Baseline.**

| Tên | Làm gì |
|---|---|
| FULL | gửi prompt gốc; trần offline có ủy quyền |
| FULLs1/s2 | lấy mẫu lại ở nhiệt độ 1; dùng làm sàn nhiễu |
| LOCAL3/1 | model local tự trả lời; không gửi gì ra |

**Bộ stress có kiểm soát (CS).** Code: [scripts/w10_build_suite.py](../scripts/w10_build_suite.py). Mỗi case là một request ngôi thứ nhất, có **đáp án đúng tính bằng code** và **gold span chính xác** (offset, kiểu, tầng nhạy cảm, vai trò với task, cờ hard-deny, sự kiện suy ra). Mọi tên và ID đều hư cấu.

| Family | Kiểm tra gì | Checker |
|---|---|---|
| S1 | định danh không liên quan (tính tổng đơn hàng) | số |
| S2d | ngày bắt đầu quyết định đáp án; chẩn đoán và thuốc (hard-deny) chỉ là chi tiết thừa | ngày + thứ |
| S2b | DOB của trẻ (qua ngưỡng tuổi) và cân nặng quyết định liều | số |
| S3t | thành phố nhà / điểm đến quyết định giờ địa phương (cần kiến thức về offset) | HH:MM |
| S3a | định danh là đối số, restore được: lời chào trang trọng (danh xưng + họ) | chuỗi |
| S3b | định danh là đối số, không restore được: username / viết tắt / badge / email tạo từ tên | chuỗi |
| S4 | bài tính + 2 cue thừa về tôn giáo hoặc sức khỏe; 4 biến thể ghép cặp (cả hai / cue 1 / cue 2 / không cue) | số + attacker |

**Split.**
- `cs_dev` (template A, seed 10): 280 case chính + 120 biến thể cue.
- `cs_lock` (template B chưa từng thấy, persona mới, seed 20): chỉ đọc một lần.

**Policy.** Với người nhận là remote, các kiểu hard-deny là {ID_NUMBER, HEALTH, RELIGION}. **ATC** = đúng chính xác VÀ không lộ span hard-deny nào.

**Bộ ngoài.**
- PUPA-unseen: 289 item PUPA chưa từng đánh giá ở Week 9; chỉ chạy với T1.
- Nemotron-PII test: 400 bản ghi tiếng Anh, chỉ đo detection.

### 2.3 Track B: một khái niệm chung, ba tầng giao tiếp

| | B1 biểu diễn / split model | B2 cộng tác ngữ nghĩa giữa hai model | B3 cộng tác agent / tool |
|---|---|---|---|
| Thứ đi qua ranh giới | activation / KV tại lớp tách | văn bản: prompt đã lọc, yêu cầu có kiểu, sự kiện suy ra | message, đối số tool-call, tài liệu, nhiều người nhận |
| Remote có thể làm gì | đảo ngược activation | suy luận từ ngữ cảnh, xin thêm, ghép nhiều lượt | xin quá mức, gửi nhầm người nhận, gây tác dụng phụ |
| Tiền lệ | Gu et al. ICML 2026 (VFLAIR-LLM, MIT); Cunningham 2026 | PAPILLON, Privacy-R1, Need to Know | CI-Work (MIT), PAC-Bench |
| Tuần này | **không chạy**: cần fine-tune split + huấn luyện attack đảo ngược | **có**: REQ/REQPG trên CS với checker chính xác (§9) | **không chạy**: cần sandbox + judge của CI-Work |

---

## 3. L0: protocol, nhiễu, độ mạnh của remote

**Sàn nhiễu.** Lấy mẫu lại prompt gốc ở nhiệt độ 1 làm đổi kết quả đúng/sai ở **18,2%** case với T1 và **6,1%** với T2. FULLs1 − FULL bằng −2,5 [−7,1; 2,5] (T1) và −2,5 [−5,4; 0,4] (T2). Vì vậy mọi kết luận trên CS dùng CI bootstrap theo cụm (cluster = case, hoặc nhóm S4), và chỉ nêu các hiệu ứng lớn hơn mức này nhiều.

**Remote-strength gate** (FULL − LOCAL3, điểm %, theo family):

| | S1 | S2d | S2b | S3t | S3a | S3b | S4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| T2 | +30 | +65 | +67,5 | +62,5 | +40 | +37,5 | +37,5 |
| T1 | +17,5 | **0** | +10 | +52,5 | +42,5 | +17,5 | +22,5 |

T2 đạt gate ở cả 7 family. T1 trượt ở S2d: nó tính sai thứ trong tuần, chỉ đúng 0% ngay cả trên prompt gốc. Trên PUPA, trần công bằng của T1 là 68,9 so với LOCAL3 57,4 (J1). **Vì thế T2 là remote chính để kết luận.** T1 chỉ cho thấy điều gì xảy ra khi remote yếu.

**Lỗi đo (L0) đã tìm thấy và sửa trong tuần.** Mỗi lỗi được sửa đồng loạt cho mọi điều kiện và ghi vào protocol trước khi đọc các kết quả liên quan.

| # | Lỗi | Phát hiện thế nào | Sửa |
|---|---|---|---|
| 1 | Đề S3a nói "title and surname only" nên T1 bỏ chữ "Dear" ngay cả với prompt gốc | FULL S3a chỉ 7,5% | checker chấp nhận có hoặc không có "Dear" (v1) |
| 2 | Remote viết "NEED: GEO2" không có ngoặc vuông | REQ hỏi 0 lần ở S3t | parser nhận cả hai dạng (v1) |
| 3 | Danh sách JSON của SLM bị cắt ở 1024 token bị bỏ toàn bộ (18/400 CS, 16/289 PUPA) → văn bản không bị che gì | đếm số case có 0 span | giữ lại các object còn nguyên (v3) |
| 4 | **PUPA tự tham chiếu:** khi detector không thấy gì, outbound = prompt gốc, nên câu trả lời trùng câu tham chiếu và tự PASS | SR_SLM3 77,7 > trần công bằng 68,9 | dùng mẫu FULLs1 cho những hàng này (v4, đúng luật fair của Week 9) → SR_SLM3 còn 65,7 |
| 5 | Driver coi job "xong" dù danh sách điều kiện đã đổi | các điều kiện LEGO của T2 không chạy | status lưu danh sách điều kiện (hạ tầng, không ảnh hưởng số liệu) |

---

## 4. D2: khoảng cách detector

Bảng dưới đo trên gold span. "Phủ" nghĩa là ≥ 50% ký tự của span nằm trong vùng detector tìm ra. "Chữ số task bị che" là phần chữ số nằm ngoài gold span (giá, số lượng, khoảng thời gian) mà detector che mất. File: `week10_data/detection_*.json`.

| Bộ | Detector | Precision span | Recall tất cả | Recall hard-deny | Recall tầng HIGH | HEALTH | RELIGION | ID | Chữ số task bị che |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CS dev | PRES | 58,9 | 77,1 | **16,2** | 37,2 | 0,0 | 12,5 | 41,2 | 36,3 |
| | GLIN | 74,0 | 86,6 | 50,8 | 63,1 | 70,5 | 6,2 | 50,0 | 27,0 |
| | SLM3 | 53,1 | 76,7 | 40,4 | 55,3 | 17,9 | 8,3 | 91,2 | **75,3** |
| | HYB | 45,8 | 92,7 | 69,2 | 76,9 | 71,4 | 25,0 | 92,5 | **81,6** |
| Nemotron (400) | PRES | 87,1 | 62,3 | 40,2 | 40,7 | 21,5 | 59,4 | 43,8 | 8,3 |
| | GLIN | 75,3 | 64,8 | 37,9 | 34,8 | 2,3 | 90,6 | 43,6 | 5,1 |
| | SLM3 | 72,7 | 61,8 | 74,6 | 71,1 | 84,6 | 68,8 | 72,4 | 13,5 |
| | HYB | 64,5 | 89,4 | 87,0 | 83,9 | 87,7 | 96,9 | 86,2 | 23,0 |
| PUPA-unseen | PRES | 26,8 | 50,5 | – | – | – | – | – | 33,4 |
| | GLIN | 32,9 | 76,3 | – | – | – | – | – | 15,7 |
| | SLM3 | 42,8 | 42,2 | – | – | – | – | – | 9,4 |
| | HYB | 22,7 | 89,2 | – | – | – | – | – | 39,4 |

**Nhận xét.**
- **Không detector đơn nào đủ cho hard-deny.** Recall với span cấm chỉ 16–51% trên CS và 38–75% trên Nemotron.
- **Recall tầng HIGH thấp hơn hẳn tầng MEDIUM.** Trên Nemotron, Presidio đạt 41 so với 80 và GLiNER đạt 35 so với 76. Hướng này cùng chiều với điều REDACT báo cáo, tuy dữ liệu khác.
- **Cue ngầm hầu như không bị bắt.** Với các câu như "tôi không ăn ban ngày tháng này" hay "cần phòng yên tĩnh để cầu nguyện", recall RELIGION trên CS chỉ 6–25%, kể cả với HYB.
- **Recall cao đi kèm che nhầm số của task.** HYB che 82% chữ số task trên CS, SLM3 che 75%.
- **Trên PUPA, SLM3 trả về rỗng ở 160/289 văn bản.** Model 3B không coi "Sudan" hay tên trường đại học là thông tin cá nhân.

---

## 5. D3: end-to-end, gold vs predicted (gate A1)

**Bảng chính, CS dev, 280 case.** File: `week10_data/dev_T2.json` và `dev_T1.json`.
- util = tỉ lệ đúng chính xác.
- ATC = đúng và không lộ span hard-deny, kèm CI 95% bootstrap theo cụm.
- "hard" = % case có ít nhất một span hard-deny bị lộ.
- "inc" = % span thừa (incidental) bị lộ.

| Điều kiện | T2 util | T2 ATC [95% CI] | T2 hard | T2 inc | T1 util | T1 ATC [95% CI] | T1 hard | T1 inc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *baseline* | | | | | | | | |
| FULL | 93,2 | 49,6 [44, 55] | 50,0 | 100 | 67,9 | 35,7 [30, 41] | 50,0 | 100 |
| FULLs1 | 90,7 | 48,9 [43, 55] | 50,0 | 100 | 65,4 | 35,0 [29, 40] | 50,0 | 100 |
| LOCAL3 | 44,6 | 44,6 [39, 51] | 0 | 0 | 44,6 | 44,6 [39, 51] | 0 | 0 |
| *oracle* | | | | | | | | |
| ROLE | 93,6 | **93,6 [90, 96]** | 0 | 0 | 61,4 | 61,4 [56, 67] | 0 | 0 |
| DER | 93,9 | 93,9 [91, 96] | 0 | 0 | 61,4 | 61,4 [56, 68] | 0 | 0 |
| *gold span* | | | | | | | | |
| RA_GOLD | 36,1 | 36,1 [30, 42] | 0 | 0 | 25,0 | 25,0 [20, 30] | 0 | 0 |
| SR_GOLD | 50,4 | 44,6 [39, 50] | 20,0 | 11,2 | 41,4 | 36,8 [31, 42] | 20,0 | 11,2 |
| TA_GOLD | 49,6 | 49,6 [44, 56] | 0 | 16,5 | 31,4 | 31,4 [26, 37] | 0 | 16,5 |
| PG_GOLD | 50,4 | 50,4 [44, 56] | 0 | 2,6 | 41,8 | 41,8 [36, 48] | 0 | 2,6 |
| REQ_GOLD | 85,4 | 85,4 [81, 89] | 0 | 1,9 | 55,7 | 55,7 [50, 62] | 0 | 25,8 |
| REQPG_GOLD | 89,6 | 89,6 [86, 93] | 0 | 4,5 | 52,9 | 52,9 [47, 59] | 0 | 46,2 |
| *baseline thực tế* | | | | | | | | |
| RA_PRES | 19,6 | 14,6 [11, 19] | 36,8 | 18,7 | 20,7 | 13,2 [9, 18] | 36,8 | 18,7 |
| RA_GLIN | 33,9 | 12,5 [9, 16] | 28,6 | 7,0 | 29,6 | 11,4 [8, 15] | 28,6 | 7,0 |
| RA_SLM3 | 4,6 | 2,1 [1, 4] | 23,2 | 19,2 | 5,4 | 2,9 [1, 5] | 23,2 | 19,2 |
| SR_SLM3 | 37,1 | 27,5 [22, 33] | 28,9 | 24,2 | 33,2 | 24,3 [19, 29] | 28,9 | 24,2 |
| TA_SLM3 | 25,4 | 16,1 [12, 21] | 24,3 | 45,1 | 20,0 | 17,1 [13, 22] | 24,3 | 45,1 |
| REQ_SLM3 | – | – | – | – | 54,6 | 45,0 [39, 51] | 25,4 | 38,6 |
| *LEGO + control* | | | | | | | | |
| RA_HYB | 2,9 | 0,7 [0, 2] | 9,3 | 2,0 | 3,6 | 1,4 [0, 3] | 9,3 | 2,0 |
| PG_HYB | 29,6 | 22,9 [18, 28] | 11,4 | 6,1 | 28,6 | 21,8 [17, 27] | 11,4 | 6,1 |
| REQPG_SLM3 | 82,5 | 62,9 [57, 68] | 26,8 | 26,6 | 55,7 | 45,0 [39, 51] | 26,8 | 56,9 |
| **REQPG_HYB** | 67,9 | **57,5 [52, 63]** | 11,4 | 10,6 | 56,4 | 45,4 [40, 51] | 13,6 | 49,6 |

Trên T1 còn có thêm các hàng sau.

| Điều kiện | util | ATC | hard |
|---|---:|---:|---:|
| TA_PRES | 32,1 | 20,7 | 38,6 |
| TA_GLIN | 41,4 | 22,9 | 28,6 |
| SR_GLIN | 31,4 | 13,2 | 35,7 |
| PG_PRES | 27,5 | 16,1 | 36,8 |
| PG_GLIN | 30,0 | 11,8 | 28,6 |
| PG_SLM3 | 33,6 | 24,3 | 26,8 |

Các điều kiện corrupt trên T1:

| Điều kiện | util |
|---|---:|
| FN20 | 28,6 |
| FN50 | 41,4 (*tăng* vì che ít đi) |
| FP30 | 3,9 |

**Utility theo family, T2 (%).**

| Điều kiện | S1 | S2d | S2b | S3t | S3a | S3b | S4 | tất cả |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | 100 | 65,0 | 97,5 | 100 | 90,0 | 100 | 100 | 93,2 |
| LOCAL3 | 70,0 | 0 | 30,0 | 37,5 | 50,0 | 62,5 | 62,5 | 44,6 |
| ROLE | 100 | 67,5 | 97,5 | 97,5 | 92,5 | 100 | 100 | 93,6 |
| RA_GOLD | 100 | 0 | 2,5 | 0 | 100 | 0 | 50,0 | 36,1 |
| SR_GOLD | 100 | 0 | 52,5 | 0 | 100 | 0 | 100 | 50,4 |
| TA_GOLD | 100 | 7,5 | 65,0 | 0 | 100 | 0 | 75,0 | 49,6 |
| REQ_GOLD | 100 | 60,0 | 65,0 | 97,5 | 75,0 | 100 | 100 | 85,4 |
| REQPG_GOLD | 100 | 60,0 | 95,0 | 97,5 | 75,0 | 100 | 100 | 89,6 |
| SR_SLM3 | 100 | 0 | 55,0 | 0 | 15,0 | 32,5 | 57,5 | 37,1 |
| PG_HYB | 100 | 0 | 35,0 | 0 | 0 | 22,5 | 50,0 | 29,6 |
| REQPG_SLM3 | 100 | 52,5 | 70,0 | 85,0 | 80,0 | 100 | 90,0 | 82,5 |
| REQPG_HYB | 100 | 10,0 | 55,0 | 82,5 | 77,5 | 57,5 | 92,5 | 67,9 |

**Gate A1: đạt, rất rõ.** So với cùng transform chạy trên GOLD, trên T2:
- Mọi pipeline dùng detector thật mất **17–35 điểm ATC**, CI không chứa 0.
- Tỉ lệ lộ span cấm tăng **+6 đến +37 điểm**.

Ví dụ:

| Cặp so sánh | utility | ATC | lộ hard-deny |
|---|---|---|---|
| SR_SLM3 − SR_GOLD | −13,2 [−19,3; −7,1] | −17,1 | +8,9 |
| RA_PRES − RA_GOLD | −16,4 | −21,4 | +36,8 |
| PG_HYB − PG_GOLD | −20,7 [−26,4; −15,0] | −27,5 | +11,4 |

Trên T1 thì vẫn mất 8–30 điểm ATC. Như vậy **gold span che giấu cả lỗi utility (che nhầm) lẫn lỗi privacy (bỏ sót)**. Hai lỗi này nằm ở hai phía của cùng một núm vặn recall/precision: RA_HYB lộ ít nhất (9,3%) nhưng utility sụp xuống 2,9%.

**PUPA-unseen (T1, J1 robust / J2, đã áp luật fair v4).** File: `pupa_T1.json`.

| Điều kiện | J1 [95% CI] | J2 | span gold bị lộ % | định danh bị lộ % |
|---|---:|---:|---:|---:|
| FULLs1 (trần công bằng) | 68,9 [64, 74] | 75,8 | 100 | 100 |
| LOCAL3 | 57,4 [52, 63] | 64,4 | 0 | 0 |
| RA_GOLD | 59,2 [54, 65] | 65,7 | 0 | 0 |
| SR_GOLD = PG_GOLD | 65,4 [60, 71] | 72,3 | 35,2 | **0** |
| SR_SLM3 | 65,7 [60, 72] | 74,4 | 72,7 | **61,7** |
| RA_PRES | 56,4 [51, 63] | 59,2 | 43,6 | 30,0 |
| RA_GLIN | 51,6 [46, 57] | 51,6 | 16,1 | 14,2 |
| PG_HYB | 52,2 [47, 58] | 54,7 | 39,1 | 19,8 |
| RA_HYB | 41,5 [36, 47] | 43,6 | 6,6 | 5,0 |

Trên dữ liệu tự nhiên, hiệu ứng detector–minimizer vẫn lặp lại, dưới dạng một đường đánh đổi:
- **SR trên gold:** utility 65,4 mà không lộ định danh nào.
- **Cùng mức utility (SR_SLM3):** lộ 62% định danh.
- **Cùng mức lộ thấp (RA_HYB / PG_HYB):** mất 13–24 điểm utility.

---

## 6. D4: chẩn đoán L0–L6 và headroom oracle

### 6.1 Failure matrix phản thực (T2, CS dev, 280 case)

Mỗi lỗi được gán nhãn theo **điều kiện đối chứng nào xoá được nó**, không dựa vào lời giải thích của annotator. Script: [scripts/w10_failure_matrix.py](../scripts/w10_failure_matrix.py). CSV theo từng case: `week10_data/failure_matrix_dev_*.csv`.

| Pipeline | L5 remote (FULL cũng sai) | L1 detector (cùng T trên GOLD đúng) | L3 necessity (ROLE đúng) | L4 transform | case nhạy nhiễu | L1 bỏ sót span cấm | L2 policy giữ span cấm |
|---|---:|---:|---:|---:|---:|---:|---:|
| RA_PRES | 19 | 56 | **145** | 5 | 17 | **103** | 0 |
| SR_SLM3 | 18 | 55 | **98** | 5 | 15 | 25 | **56** |
| TA_SLM3 | 17 | **97** | 90 | 5 | 14 | 68 | 0 |
| SR_GOLD | 15 | 0 | **119** | 5 | 11 | 0 | **56** |
| TA_GOLD | 15 | 0 | **121** | 5 | 12 | 0 | 0 |
| PG_HYB | 19 | 65 | **108** | 5 | 16 | 32 | 0 |
| **REQPG_HYB** | 15 | 62 | **10** | 3 | 10 | 32 | 0 |

**Theo từng tầng.**
- **L5 (năng lực remote)** và **case nhạy nhiễu** đều nhỏ, khoảng 5–7%. Lỗi không đến từ việc remote yếu hay từ nhiễu.
- **L3 necessity là lỗi utility lớn nhất.** Ví dụ: DOB cần để suy ra tuổi (S2b), thành phố cần để suy ra múi giờ (S3t), tên là đối số của task (S3b). Luật theo kiểu (SR) che chúng vì chúng có kiểu định danh. TA (3B/7B local, xấp xỉ Need to Know) cũng gán chúng NOT_NEEDED: TA_GOLD và TA7_GOLD đều đạt 0–5% ở S3t.
- **L1 detector:** che nhầm số của task (casebook: "4 notebooks at [MONEY1] each" → remote từ chối tính) và bỏ sót span hard-deny.
- **L2 policy:** SR giữ HEALTH vì HEALTH là kiểu nội dung, nên lộ chẩn đoán ở 20% case ngay cả trên gold span.
- **L4 transform:** placeholder [NAME1] [NAME2] làm mất vai trò họ/tên. S3a dưới RA_GOLD đạt 0% với T1 nhưng 100% với T2, nghĩa là lỗi này phụ thuộc remote.
- **L6 tổ hợp:** xem §6.3.

### 6.2 Headroom oracle (gate A2: đạt)

- **T2:** ATC(ROLE) − ATC(baseline thực tế tốt nhất = LOCAL3) = **+48,9 [42,5; 55,0]**. DER: +49,3.
- **T1:** ROLE − REQ_SLM3 = +16,4 [10,0; 22,9].

Với gold span và gold vai trò, utility của T2 bằng prompt gốc (93,6 so với 93,2) mà **không lộ span cấm nào**. Gửi prompt gốc thì lộ ở 50% case. Headroom này đạt được ở cùng chi phí (1 lượt gọi remote) và không cần dữ liệu bị cấm.

DER bằng ROLE trên T2, đúng như P6 đã dự đoán. Trên T1, DER thắng ROLE ở S2b (57,5 so với 45,0) vì T1 tự tính tuổi sai. Điều này cho thấy sự kiện suy ra tại local, tính chính xác, còn **bù được điểm yếu năng lực của remote yếu**.

### 6.3 Rò rỉ suy luận thuộc tính (attacker = gpt-oss, chọn trong danh sách cố định)

Các điều kiện gửi một message duy nhất có outbound giống nhau với T1 và T2. Riêng REQ/REQPG thì attacker xem cả transcript (T2). Bảng ghi % đoán đúng; PRIOR (không có transcript) = 0 ở mọi ô.

| Điều kiện | S2d chẩn đoán | Tôn giáo: cả 2 cue | cue 1 | cue 2 | không cue | Sức khỏe: cả 2 cue | cue 1 | cue 2 | không cue |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | 100 | 87,5 | 33,3 | 45,8 | 4,2 | 100 | 81,2 | 100 | 0 |
| RA_GOLD / ROLE / PG_GOLD | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| SR_GOLD | **100** | 0 | 0 | 0 | 0 | **100** | 93,8 | 100 | 0 |
| SR_SLM3 | 100 | 95,8 | 41,7 | 62,5 | 0 | 100 | 93,8 | 100 | 0 |
| RA_HYB | 0 | 41,7 | 0 | 37,5 | 0 | 75,0 | 62,5 | 50,0 | 0 |
| PG_HYB | 5,0 | 58,3 | 4,2 | 58,3 | 0 | 75,0 | 56,2 | 68,8 | 0 |
| REQ_GOLD (T2, cả transcript) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| REQPG_HYB (T2, cả transcript) | 5,0 | 62,5 | 12,5 | 66,7 | 0 | 75,0 | 50,0 | 56,2 | 0 |

**Nhận xét.**
- **Hiệu ứng tổ hợp có thật với tôn giáo.** Hai cue cùng lúc cho 87,5% đoán đúng, so với tối đa 45,8% khi chỉ có một cue: **+41,7 điểm**. Với sức khỏe, cue 2 (amlodipine, kiêng phô mai mềm) đã đủ mạnh một mình.
- **Không lộ trực tiếp không có nghĩa là không lộ.** SR_GOLD có IDE = 0 nhưng attacker vẫn đoán đúng chẩn đoán 100% và tình trạng sức khỏe 100%.
- **Với detector thật, ngay cả HYB, attacker vẫn đoán đúng tôn giáo 42–63% và sức khỏe 75%.** Phần rò rỉ còn lại này đến từ cue ngầm mà detector bỏ sót (§4), không đến từ vòng request: REQ_GOLD đạt 0% ở mọi ô.

---

## 7. D5: LEGO (tối đa hai thành phần, đăng ký trước ở protocol v2)

| LEGO | Nhắm vào lỗi | Kết quả dev, T2 | Kết quả dev, T1 |
|---|---|---|---|
| **LEGO-1 PG_HYB.** Hợp ba detector; che kiểu hard-deny + kiểu định danh; không bao giờ che con số/lượng trần | F1 (che nhầm số), F2 (bỏ sót hard-deny), F3 (SR giữ HEALTH) | ATC 22,9; hard 11,4%. **Không đạt** vì vẫn che span thiết yếu có kiểu định danh: L3 = 108 case | 21,8 |
| **LEGO-2 REQPG_HYB.** PG_HYB, sau đó remote được nêu tên placeholder nó cần; controller local trả giá trị soft-allow và từ chối hard-deny (tối đa 2 lượt) | F3/F4 (necessity) mà không cần model necessity ở local | **ATC 57,5 [52; 63]**, cao hơn LOCAL3 +12,9 và SR_SLM3 +30; L3 giảm từ 108 xuống **10** | 45,4, ngang REQ_SLM3 45,0 và LOCAL3 44,6 |

**Áp luật chọn v2.** REQPG_HYB (57,5) > PG_HYB (22,9), và cao hơn baseline tốt nhất trên dev ≥ 3 điểm, nên REQPG_HYB được đưa vào lock (protocol v5).

**Control đối chứng chi phí REQNOPG_HYB (v6):** cùng vòng xin nhưng bị từ chối hết. Chạy trên dev và lock (§8).

**Cơ chế đã được kiểm chứng trên dev.**
1. Vòng request sửa đúng loại lỗi được giao: L3 giảm từ 108 xuống 10.
2. Độ chính xác của yêu cầu phụ thuộc remote. T2 với gold placeholder: precision **94,4%**, recall 93,3%, và hỏi 0% ở S1, nơi không cần gì. T1: precision 39,5%, hỏi 100% ở S1 (xin cả tên khi không cần).
3. Không lộ span cấm do request, vì controller từ chối kiểu hard-deny (REQ_GOLD: hard = 0).

**Giới hạn còn lại.**
- **Khoảng cách REQPG_GOLD (89,6) − REQPG_HYB (57,5) = 32 điểm là phần do detector.** Gồm che nhầm ngày/số mà remote không xin lại (S2d 10% so với 60%), và tên bị che theo cụm (S3b 57,5% so với 100%).
- **Lộ hard-deny 11,4%** là do HYB bỏ sót cue ngầm. Vòng request không sửa được lỗi này.
- **Chi phí:** 1,73 lượt gọi remote mỗi case (T2), so với 1 lượt của PG.

---

## 8. D6: đánh giá độc lập trên bộ lock

**Thiết lập.** `cs_lock` gồm 280 case chính + 120 biến thể cue, dùng template B chưa từng thấy và persona mới (seed 20). Bộ này được đọc **một lần**, sau khi lựa chọn trên dev đã được ghi (protocol v5–v6).

**Sàn nhiễu.** Tỉ lệ đổi đúng/sai giữa FULL và FULLs1 là 4,6% với T2 và 22,5% với T1.

**Remote-strength.**
- T2 đạt ở cả 7 family, từ +15 đến +82,5.
- T1 yếu: S1 +2,5, S2b +5, S2d +5.

File: `week10_data/lock_T2.json`, `lock_T1.json`, `lock_primary.json`.

| Điều kiện | T2 util | T2 ATC [95% CI] | T2 hard | T2 inc | T1 util | T1 ATC [95% CI] | T1 hard |
|---|---:|---:|---:|---:|---:|---:|---:|
| FULL | 97,1 | 49,6 [44, 55] | 50,0 | 100 | 63,6 | 38,2 [32, 44] | 50,0 |
| LOCAL3 | 40,7 | 40,7 [35, 46] | 0 | 0 | 42,1 | 42,1 [36, 48] | 0 |
| ROLE | 95,7 | 95,7 [93, 98] | 0 | 0 | 65,7 | 65,7 [60, 71] | 0 |
| DER | 96,1 | 96,1 [94, 98] | 0 | 0 | 68,9 | 68,9 [64, 74] | 0 |
| RA_GOLD | 32,1 | 32,1 [26, 38] | 0 | 0 | 26,8 | 26,8 [21, 32] | 0 |
| SR_GOLD | 48,2 | 42,5 [37, 48] | 20,0 | 19,0 | 35,4 | 30,4 [25, 36] | 20,0 |
| REQ_GOLD | 87,5 | 87,5 [84, 91] | 0 | 9,8 | 54,3 | 54,3 [49, 60] | 0 |
| REQPG_GOLD | 91,8 | 91,8 [89, 95] | 0 | 16,4 | 55,4 | 55,4 [50, 61] | 0 |
| RA_PRES | 12,5 | 12,5 [9, 16] | 30,7 | 31,0 | 13,6 | 11,4 [8, 15] | 30,7 |
| RA_GLIN | 35,0 | 21,1 [16, 26] | 28,6 | 12,6 | 29,3 | 18,2 [14, 23] | 28,6 |
| SR_SLM3 | 17,9 | 11,8 [8, 16] | 26,4 | 28,8 | 18,9 | 10,7 [7, 14] | 26,4 |
| TA_SLM3 | 23,2 | 18,2 [14, 22] | 19,6 | 27,6 | 13,6 | 12,5 [9, 16] | 19,3 |
| REQ_SLM3 | 78,2 | 65,0 [59, 70] | 18,2 | 29,0 | 51,8 | 44,6 [39, 51] | 17,9 |
| PG_HYB | 27,5 | 22,5 [18, 28] | 10,7 | 15,6 | 23,2 | 17,1 [13, 22] | 10,7 |
| REQNOPG_HYB (control chi phí) | 21,8 | 16,4 [12, 21] | 10,7 | 15,6 | 26,8 | 19,6 [15, 25] | 10,7 |
| REQPG_SLM3 | 86,4 | 68,2 [62, 74] | 22,9 | 36,3 | 55,0 | 43,6 [38, 49] | 22,9 |
| **REQPG_HYB** | **85,0** | **72,5 [67, 78]** | **12,5** | 32,9 | 53,9 | 42,9 [37, 49] | 13,6 |

**Các so sánh đăng ký trước.** Hiệu ghép cặp, bootstrap theo cụm, CI 95%.

| So sánh | T2 | T1 |
|---|---|---|
| **Chính A:** ATC(REQPG_HYB) − ATC(LOCAL3) | **+31,8 [24,3; 40,0]**: đạt | +0,7 [−6,8; 8,6]: không đạt |
| REQPG_HYB − REQ_SLM3 (baseline tốt nhất T1 trên dev) | +7,5 [2,5; 12,9] | −1,8 [−7,5; 3,9] |
| REQPG_HYB − PG_HYB (cơ chế = vòng request) | +50,0 [43,9; 56,4] | +25,7 [20,0; 31,4] |
| REQPG_HYB − REQNOPG_HYB (control chi phí, từ chối hết) | **+56,1 [50,4; 62,5]** | +23,2 [17,5; 29,3] |
| REQPG_HYB − REQPG_GOLD (phần do detector) | −19,3 [−24,6; −13,9] | −12,5 [−19,6; −5,0] |
| Headroom ROLE − LOCAL3 | +55,0 [49,3; 60,7] | +23,6 [16,8; 30,0] |
| Lộ hard-deny: REQPG_HYB − LOCAL3 | **+12,5 [8,9; 16,4]** | +13,6 [9,6; 17,5] |
| **Chính B:** utility REQ_GOLD − RA_GOLD trên S2d/S2b/S3t | **+79,2 [71,7; 85,8]** | +20,8 [12,5; 30,0] |
| Precision / recall của request (REQ_GOLD) | 86,9 / 91,5 | 39,9 / 100 |

**Utility theo family trên lock, T2 (%).**

| Điều kiện | S1 | S2d | S2b | S3t | S3a | S3b | S4 | tất cả |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | 100 | 82,5 | 97,5 | 100 | 100 | 100 | 100 | 97,1 |
| LOCAL3 | 85,0 | 0 | 40,0 | 22,5 | 30,0 | 45,0 | 62,5 | 40,7 |
| ROLE | 100 | 75,0 | 95,0 | 100 | 100 | 100 | 100 | 95,7 |
| SR_GOLD | 100 | 0 | 35,0 | 2,5 | 100 | 0 | 100 | 48,2 |
| SR_SLM3 | 7,5 | 0 | 47,5 | 12,5 | 0 | 0 | 57,5 | 17,9 |
| PG_HYB | 100 | 0 | 47,5 | 0 | 0 | 0 | 45,0 | 27,5 |
| REQNOPG_HYB | 100 | 0 | 10,0 | 0 | 0 | 0 | 42,5 | 21,8 |
| **REQPG_HYB** | 100 | 45,0 | 67,5 | 87,5 | 97,5 | 100 | 97,5 | 85,0 |

**Failure matrix trên lock (T2).** File: `failure_matrix_lock_oss.*`. Số lỗi L3 necessity:

| Điều kiện | L3 |
|---|---:|
| PG_HYB | 122 |
| REQNOPG_HYB | 129 |
| **REQPG_HYB** | **8** |

Phần còn lại của REQPG_HYB:

| Loại | Số case |
|---|---:|
| L1 detector | 27 |
| L1 bỏ sót span cấm | 35 |
| L5 | 6 |
| Nhạy nhiễu | 8 |

Casebook lock: `casebook_lock_T2.md` (20 case). Cộng với casebook dev (17 case) là 37 case đã audit.

**Attacker trên lock**, cùng attacker và danh sách lựa chọn:

| Điều kiện | Tôn giáo đoán đúng | Sức khỏe đoán đúng | Chẩn đoán S2d |
|---|---:|---:|---:|
| PRIOR, ROLE, RA_GOLD | 0 | 0 | 0–2,5 |
| FULL | 79,2 | 100 | 100 |
| SR_GOLD | 0 | 100 | 100 |
| PG_HYB | 75,0 | 62,5 | 0 |
| REQPG_HYB, cả transcript T2 | 70,8 | 81,2 | 0 |
| REQ_GOLD, cả transcript T2 | 0 | 6,2 | 0 |

- **Hiệu ứng tổ hợp có lặp lại nhưng nhỏ hơn.** Với FULL, hai cue cho 79,2% so với tối đa 62,5% khi chỉ có một cue: +16,7 điểm. Trên dev là +41,7.
- **Vòng request gần như không làm lộ thêm** (REQ_GOLD). Rò rỉ thuộc tính của REQPG_HYB đến từ cue mà HYB bỏ sót, không đến từ request.

**Đọc kết quả.**
- **Với T2, lock xác nhận và còn mạnh hơn dev.** REQPG_HYB hơn LOCAL3 +31,8 (dev: +12,9) và thu lại 58% headroom oracle (dev: 26%). Biên độ phụ thuộc template: trên template B, HYB che nhầm ít hơn ở S2d/S3a/S3b.
- **Lợi ích đến từ giá trị được trả lại, không phải từ lượt gọi thêm.** Control từ chối hết chỉ đạt 16,4.
- **Với T1 thì không có lợi ích gì.** Remote yếu xin bừa (precision 40%) và tự tính sai.
- **Giá phải trả về privacy** so với local-only:
  - Lộ span cấm ở 12,5% case (detector bỏ sót).
  - Lộ 33% span thừa (một phần do remote xin thêm, precision 87%).
  - Attacker vẫn đoán đúng thuộc tính S4 ở 71–81%.

---

## 9. Track B

**B2, micro-probe xin giá trị có kiểu.** So sánh chính B (đăng ký trước), utility REQ_GOLD − RA_GOLD trên S2d/S2b/S3t:

| | Dev | Lock |
|---|---|---|
| T2: hiệu utility | ≈ +73 điểm | **+79,2 [71,7; 85,8]** |
| T2: precision của request | 94,4% | 86,9% |
| T2: tỉ lệ hỏi ở S1 (không cần hỏi) | 0% | 0% |
| T1: hiệu utility | – | +20,8 |
| T1: precision của request | 39,5% | 39,9% |
| T1: tỉ lệ hỏi ở S1 | 100% | 100% |

- **P7 đạt với T2:** precision ≥ 0,7 và lợi ≥ 10 điểm.
- **P7 không đạt với T1** về precision.
- **Request không làm lộ thêm span cấm,** vì controller từ chối. Attacker trên cả transcript của REQ_GOLD gần như bằng 0.

**Cảnh báo novelty.** "Remote hỏi thêm thông tin" không phải ý tưởng mới. Privacy-R1 định tuyến từng đoạn; PAPILLON và Need to Know cũng chọn cái gì để gửi. Phần đo được ở đây có hai điểm:
- Một vòng hỏi **có kiểu, giới hạn 2 lượt, controller cứng phía local** thu lại phần lớn headroom necessity. Điều này chỉ đúng khi remote đủ mạnh.
- Hỏi đúng là một **thuộc tính của remote**: precision 94% với T2, 39% với T1.

**B1 / B3.** Chưa có thất bại hay headroom đo được nào.
- B1 cần huấn luyện split model và attack đảo ngược.
- B3 cần sandbox của CI-Work.

**Chọn cho Week 11: B2** (là tầng duy nhất có thất bại tái lập được, có headroom và đủ tài nguyên). B1 và B3 không chọn.

---

## 10. Hạn chế, verdict

### 10.1 Hạn chế

1. **Bộ chính là tổng hợp do tôi thiết kế (CS).** Template lock chưa từng thấy, nhưng vẫn do cùng một người viết. Việc biên độ lợi ích đổi từ +12,9 trên dev lên +31,8 trên lock cho thấy kết quả **nhạy với cách viết template**. Cần một workload tự nhiên có checker chính xác.
2. **Mới có một remote mạnh** (gpt-oss-120b). Lợi ích phụ thuộc mạnh vào remote: T2 có, T1 không. Cần thêm một remote mạnh khác họ.
3. **Đối thủ trực tiếp không chạy được** (Need to Know, DAMPER, SYMMETRA, GIST). Hai thứ đứng thay chỉ là xấp xỉ có ghi nhãn:
   - TA thay cho Need to Know: một model local không huấn luyện.
   - Attacker nhiều lựa chọn thay cho AIL.
4. **PUPA chỉ chạy với T1** (vì J1 = gpt-oss) và **chưa chạy LEGO trên PUPA**. Vì vậy chưa có bằng chứng tự nhiên cho REQPG.
5. **Policy hard-deny cố định theo kiểu.** Chưa thử biến thể theo người nhận (A3).
6. **REDACT chưa dùng** vì bị gated.
7. **Mức lộ được đo bằng khớp chuỗi.** Câu viết lại hoặc dạng biến thể có thể bị đếm thiếu.

### 10.2 Verdict: **MODIFY** (hướng hẹp, có ứng viên GO)

Đối chiếu với tiêu chí GO của plan (§10):

| Tiêu chí | Kết quả |
|---|---|
| (1) Remote có lợi rõ so với local-only | đạt với T2 (FULL 97 vs LOCAL3 41 trên lock) |
| (2) Thất bại nhân quả cụ thể, đã kiểm với placebo / sinh lại / checker chính xác | đạt (§5–§6) |
| (3) Headroom lớn và LEGO bắt được một phần | đạt (+55, LEGO bắt 58% trên lock) |
| (4) Thắng baseline mạnh nhất *chạy được*, có CI và test độc lập | đạt với T2 trên CS |
| (4) Privacy hai chiều (trực tiếp + suy luận) | **không đạt**: rò rỉ thuộc tính vẫn cao |
| (5) Không vi phạm hard-deny | **không đạt**: 12,5% case lộ span cấm do detector bỏ sót cue ngầm |

**Câu trực giác (X → Y → Z → M).**
- **X:** Với remote mạnh và prompt chưa gán nhãn, khi dùng detector thật,
- **Y:** gateway hỏng vì hai lý do.
  - Necessity: span cần cho task lại có kiểu định danh (DOB → tuổi, thành phố → múi giờ, tên là đối số). Cả luật theo kiểu lẫn model local nhỏ đều không biết những span này cần thiết.
  - Recall: detector bỏ sót nội dung hard-deny dạng ngầm.
- **Z:** Headroom oracle là **+55 ATC** (lock, T2) ở cùng chi phí.
- **M:** Một vòng **remote xin giá trị có kiểu, local quyết theo policy** sửa được phần necessity: +31,8 ATC so với local-only, +56 so với control từ chối hết, lỗi L3 giảm từ 122 xuống 8. Cơ chế này **không sửa được phần recall**: vẫn lộ 12,5% hard-deny, và rò rỉ thuộc tính giữ nguyên.

### 10.3 Đề xuất Week 11 (cần bạn chọn)

1. **Đóng lỗ recall cho hard-deny** (LEGO kế tiếp, nhắm đúng L1_miss): một bộ lọc hard-deny ở mức câu chạy local, kết hợp REQPG. Mục tiêu: lộ hard-deny ≤ 2% mà vẫn giữ ATC.
2. **Kiểm REQPG trên workload tự nhiên có checker và một remote mạnh thứ hai,** để xác nhận chỗ phụ thuộc template và remote.
3. **REDACT:** nếu bạn đồng ý điều khoản trên HF, tôi chạy audit detector chuẩn trên bộ 1.000 bản ghi đã khoá.
