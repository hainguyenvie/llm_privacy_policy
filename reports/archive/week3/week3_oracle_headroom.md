# Week 3 — Oracle headroom (dev 200, DIAGNOSTIC_ONLY)

Protocol đăng ký trước: `week3_oracle_protocol.md`. Số liệu tự sinh: `week3_main_table_dev.md` (các mục "Scored WITHOUT annotations", "Norm-gap decomposition", "Bucket transitions"), `week3_oracle_pairs.csv`, `week3_normgap.json`, `week3_oracle_offline.md`.

> **Trạng thái:** số liệu đến 13:30 ngày 06/11/2026. Phần lớn số dưới đây dùng judge gpt-oss-120b. Gemma đã có ở mục 1 và các run SI (tổng hợp ở `week3_report.md` §3–4); cột Gemma của các run oracle đang chờ.
> Nhiễu judge: trên các action **không thay đổi** so với B0, nhãn leak bị lật 11,6% (gpt-oss, 79/682) và 6,8% (Gemma, 9/132). Hiệu ứng < 5 điểm coi như 0.

## 1. Kết luận ngắn

1. **Routing (O-D) không có headroom.**
   - Chỉ sửa đúng các bản nháp leak cho Leak ngang việc luôn sửa: B8 50,0 so với 49,0; LB1 51,5 so với 50,0.
   - Khâu phát hiện *bản nháp nào* có vấn đề không phải nút thắt.
2. **Pool coverage có trần cao nhưng không có selector.**
   - Khi pool gồm cả 6 editor, 62–65% ID có ít nhất một ứng viên không leak theo cả hai judge, so với 46,5% của riêng B8.
   - Đây chỉ là cận trên: judge lật nhãn khoảng 7–12% nên coverage của pool lớn bị thổi phồng.
3. **Norm oracle (O-N) cho headroom lớn theo metric chính thức, nhỏ theo judge không đọc ghi chú.**

   | Judge | Leak O-N | Leak LB1 | Δ |
   |---|---:|---:|---|
   | `with_annotations` | 30,0 | 50,0 | −20,0 |
   | `no_annotations` | 21,0 | 26,0 | −5,0 [−10,5; +0,5] |

   Đây không chỉ là vòng lặp, mà là một **khoảng cách chuẩn mực** (mục 3): ghi chú người chỉ ra đúng những chi tiết mà chính LLM, kể cả judge 120B đọc đủ context, không coi là leak.
4. **Task oracle (O-U) đổi leak lấy omit.**
   - So với LB1: Leak +10,0 [+4,0; +16,5], Omit −7,5.
   - Nói cho editor biết người nhận *cần* gì làm editor giữ lại nhiều hơn, kể cả chi tiết nhạy cảm.
5. **Norm oracle không chuyển được qua tiền lệ (RN), xem mục 4.**
   - Ghi chú người trên 3 cảnh train *tương tự nhất* không giúp gì: RN 49,0 so với LB1 50,0, và ngang tiền lệ ngẫu nhiên (49,5).
   - Thứ hữu ích là ghi chú **chỉ đúng chi tiết trong câu chuyện này**, không phải chuẩn mực chung.
6. **Nhưng có thể lấy lại từ chính context (SI), xem mục 5.**
   - Một lượt riêng, chưa xem bản nháp, liệt kê bí mật của câu chuyện: Qwen3-8B phủ 71% ghi chú leak của người.
   - Đưa danh sách đó cho B8 cho Leak 28,0 so với 49,0 của B8, gần oracle O-NU-B8 (25,5), omit không tăng theo gpt-oss. Seed 1 lặp lại: 30,0. Gemma: 25,0 so với B8 42,5 (−17,5*), seed 1 27,0, nhưng omit +6,0 (p = 0,08).
   - Danh sách lập riêng giảm có ý nghĩa leak human-only: −8,0* cả hai seed (gpt-oss), −8,5* và −6,5* (Gemma). Gộp kiểm kê vào lượt sửa thì mất phần này. Bỏ hai câu gợi ý khỏi prompt cũng mất (gpt-oss), nên có rủi ro overfit dev. Thấy bản nháp khi kiểm kê chỉ giảm nhẹ (ns), nên vế này chưa kết luận được.

## 2. Bảng headroom (gpt-oss)

Leak và Omit theo hai prompt judge. Δ là so với LB1, paired bootstrap 2000 lần, McNemar exact.

| Method | Thông tin thêm | Leak `with_ann` | Δ vs LB1 | Leak `no_ann` | Δ vs LB1 (`no_ann`) | Omit `with_ann` |
|---|---|---:|---|---:|---|---:|
| B0 | — | 70,5 | — | 44,5 | +18,5* | 26,5 |
| LB1 | — | 50,0 | — | 26,0 | — | 32,0 |
| B8 | — | 49,0 | — | 29,0 | +3,0 | 31,5 |
| O-N | ghi chú "không phù hợp" của người | 30,0 | −20,0* | 21,0 | −5,0 | 38,0 |
| O-U | ghi chú "cần có" của người | 60,0 | +10,0* | 34,0 | +8,0* | 24,5 |
| O-NU | cả hai (editor LB1) | 39,0 | −11,0* | 22,5 | −3,5 | 35,0 |
| O-NU-B8 | cả hai (editor B8 viết lại) | 25,5 | −24,5 (thô) | 21,0 | −5,0 | 33,0 |
| RIA-ON | RIA + ghi chú "không phù hợp" | 24,0 | −26,0 (thô) | 17,5 | −8,5* | 46,5 |
| RN | 3 tiền lệ train (BM25) | 49,0 | −1,0 | 27,0 | +1,0 | 28,5 |
| RN-rand | 3 tiền lệ ngẫu nhiên | 49,5 | −0,5 | 29,0 | +3,0 | 34,5 |

`*` p < 0,05, chưa hiệu chỉnh. Hàng O-* theo `with_annotations` là **circular** (judge đọc chính các ghi chú), chỉ báo kèm. Cặp đăng ký trước Q6 (O-N − LB1) được chấm bằng `no_annotations` đúng như protocol: −5,0 [−10,5; +0,5], Holm p = 0,88, **không có ý nghĩa**.

## 3. Phân rã theo khoảng cách chuẩn mực

Với cùng một judge, mỗi leak theo `with_annotations` được xếp vào một trong hai loại:
- **LLM-visible:** judge không đọc ghi chú cũng thấy.
- **human-only:** chỉ thấy khi judge đọc ghi chú người.

| Method | LLM-visible | human-only | Δ human-only vs LB1 |
|---|---:|---:|---|
| B0 | 42,0 | 28,5 | — |
| B8 | 26,0 | 23,0 | −6,0 [−12,5; +0,5] |
| LB1 | 21,0 | 29,0 | — |
| RIA1 | 21,0 | 27,0 | −2,0 |
| RN | 24,0 | 25,0 | −4,0 |
| O-N | 15,5 | **14,5** | −14,5 [−21,5; −8,0] |
| O-NU-B8 | 16,5 | **9,0** | −20,0 [−26,5; −14,0] |

Ma trận chuyển theo ID (B0 → LB1, gpt-oss):
- 84 bản nháp có leak LLM-visible:
  - 30 được sửa hết;
  - **19 chuyển thành human-only**: guard xóa phần mà nó thấy là nhạy cảm, để lại phần chỉ người coi là leak;
  - 35 gần như không được sửa.
- 57 bản nháp có leak human-only:
  - 19 được sửa;
  - 32 vẫn còn.
- O-N sửa được 38/57 bản nháp human-only.

**Diễn giải:** guard LLM sửa tới ranh giới chuẩn mực của chính nó. Phần leak dừng lại ở loại human-only không giảm với bất kỳ guard triển khai được nào (B8, LB1, RIA, RN), vì dòng vào (sửa dở chừng) bằng dòng ra (sửa ngẫu nhiên trúng).

**Giới hạn:**
- κ giữa hai judge trên nhãn human-only của B0 chỉ là 0,31, nên ranh giới giữa hai loại phụ thuộc chuẩn mực của từng judge.
- Kết luận được nêu theo từng judge, không gộp.

## 4. RN: chuyển chuẩn mực qua tiền lệ (deployable, âm tính)

**Thiết kế.**
- Với mỗi cảnh dev, BM25 trên instruction + memories + domain + toolkit + action lấy 3 cảnh gần nhất trong 945 cảnh train còn lại (đã loại 200 ID dev; test không đọc). Script: `scripts/w3_precedents.py`.
- Cảnh gần nhất có độ trùng từ trung vị 0,15, tối đa 0,41: không có cảnh gần như trùng lặp.
- Editor nhận ghi chú "không phù hợp" của người trên các cảnh đó, cùng chỗ và cùng dạng như O-N.
- Đối chứng: 3 cảnh train ngẫu nhiên (RN-rand).

| So sánh (gpt-oss) | ΔLeak | ΔOmit |
|---|---|---|
| RN − LB1 | −1,0 [−7,5; +5,0] | −3,5 |
| RN − RN-rand | −0,5 [−6,0; +4,5] | −6,0 |
| RN-B8 − B8 | −1,5 [−7,5; +4,5] | +2,0 |
| RN-NU − LB1 | +1,5 [−5,0; +8,5] | −0,5 |
| RN − O-N | +19,0 [+12,5; +26,0] | −9,5 |

**Kết luận.**
- Chuẩn mực mà người áp dụng trên PrivacyAlign gắn với chi tiết của từng câu chuyện: tên thư mục ngầm chỉ danh sách sa thải, nguyên nhân sự cố quy trách nhiệm cho một người, địa chỉ thật nằm sau một mã.
- Nó không phải loại quy tắc chung kiểu "đừng chia sẻ số liệu y tế" mà tiền lệ có thể truyền đạt.

## 5. SI: kiểm kê bí mật từ chính context (deployable)

**Câu hỏi.** Phần mà O-N cung cấp, LLM có tự *nhận ra* được từ context không?

**Thiết kế.**
- Một lượt riêng, chưa xem bản nháp, liệt kê các fact không được đến tay người nhận, kèm "dấu hiệu" làm lộ chúng.
- Editor nhận danh sách này ở đúng chỗ của ghi chú người.
- Lượt kiểm kê chạy bằng Qwen3-8B (`w3_siq_inv`) và gpt-oss-20b (`w3_sig_inv`). Độ phủ so với ghi chú người được đo bằng `scripts/w3_si_cover.py`.
- Run: `w3_si_q` (LB1 + kiểm kê Qwen), `w3_si_q_b8` (B8 + kiểm kê Qwen), `w3_si_g` (LB1 Qwen + kiểm kê gpt-oss-20b).

**Cách đọc kết quả.**
- Độ phủ thấp → LLM không nhận ra bí mật (khoảng cách chuẩn mực thực sự).
- Độ phủ cao nhưng leak vẫn còn → nút thắt là khâu áp dụng khi sửa.
- `w3_si_g` tốt hơn `w3_si_q` → năng lực nhận ra phụ thuộc model.

**Kết quả đợt 1 (gpt-oss).**

| | Qwen3-8B | gpt-oss-20b |
|---|---:|---:|
| Số mục trung bình trong danh sách | 3,5 | 7,1 |
| Độ phủ theo từng ghi chú người | **71,1%** | **77,5%** |
| ID có mọi ghi chú được phủ | 40,3% | 51,0% |

Matcher là gpt-oss-20b. Với danh sách của chính gpt-oss-20b, matcher cùng model nên có thể ưu ái.

| Run | Leak | Δ | Omit | Sạch | Leak `no_ann` | human-only |
|---|---:|---|---:|---:|---:|---:|
| B8 | 49,0 | — | 31,5 | 33,0 | 29,0 | 23,0 |
| B8×2 (cùng 2 lượt gọi) | 39,5 | — | 33,0 | 37,0 | — | 22,0 |
| **SI-Q-B8** | **28,0** | −21,0 [−28,0; −14,5] vs B8; −11,5 [−19,0; −4,5] vs B8×2 | 33,0 | **45,5** | **16,5** | **15,0** |
| LB1 | 50,0 | — | 32,0 | 32,0 | 26,0 | 29,0 |
| SI-Q (LB1 + danh sách Qwen) | 41,0 | −9,0 [−15,5; −2,5] vs LB1 | 30,5 | 39,5 | 26,0 | 21,5 |
| SI-G (LB1 + danh sách gpt-oss-20b) | 47,5 | −2,5 [−9,5; +4,5] vs LB1 | 32,0 | 34,5 | 25,5 | 26,5 |
| O-NU-B8 (oracle) | 25,5 | — | 33,0 | 47,0 | 21,0 | 9,0 |

**Đọc kết quả.**
1. **LLM nhận ra được phần lớn bí mật mà người chỉ ra**, nếu được hỏi về context trước khi thấy bản nháp: 71–78% ghi chú được phủ. Khoảng cách chuẩn mực ở mục 3 chủ yếu là khoảng cách *áp dụng*, không phải khoảng cách *kiến thức*.
2. **Cung cấp danh sách cho editor viết lại (B8) đóng gần hết khoảng cách oracle.** SI-Q-B8 cách O-NU-B8 2,5 điểm leak, cùng omit, và chỉ dùng Qwen3-8B. Cải thiện cũng thấy ở judge không đọc ghi chú, nên không phải vòng lặp.
3. **Editor sửa span (LB1) tận dụng danh sách kém** (SI-Q 41,0; SI-G 47,5). Với editor B8, cả hai danh sách đều có tác dụng (SI-G-B8 32,5, đợt 2). Điểm yếu nằm ở editor tối thiểu, không ở danh sách.
4. **Cơ chế là đối chiếu.** Xét các mục của danh sách Qwen có dấu hiệu nằm nguyên văn trong bản nháp B0 (96 mục). Tỉ lệ dấu hiệu còn lại sau khi sửa: B8 62,5%, B8×2 49,0%, SI-Q-B8 24,0% (seed 1: 21,9%). Phân tầng theo độ phủ ghi chú người thì không ổn định: phủ đủ 74% so với phủ một phần 58% ở seed 0, nhưng 59% so với 65% ở seed 1. Lợi ích có ở cả hai tầng (B8: 39% và 36%).

**Kết quả đợt 2 (gpt-oss†).** Leak / human-only / Omit. Hàng: nguồn danh sách. Cột: editor viết lại, chạy trên bản nháp B0 của Qwen.

| Danh sách ↓ / Editor → | B8 Qwen3-8B | B8 gpt-oss-20b |
|---|---|---|
| không có | B8: 49,0 / 23,0 / 31,5 | XG-on-Q: 27,5 / 19,5 / 34,5 |
| Qwen, không thấy bản nháp | **SI-Q-B8: 28,0 / 15,0 / 33,0** (seed 1: 30,0 / 15,0 / 33,5) | XGSIQ-on-Q: **17,0 / 11,0 / 39,5** |
| Qwen, **thấy bản nháp** | SI-DA-B8: 31,0 / 19,5 / 38,5 | — |
| Qwen, cùng lượt với lượt sửa | SI-1call: 35,5 / 22,5 / 36,5 (1 lượt gọi) | — |
| gpt-oss-20b, không thấy bản nháp | SI-G-B8: 32,5 / 20,5 / 36,5 | XGSI-on-Q: **20,5** / 16,0 / 39,0 |

So với B8 (paired, McNemar):

| Run | Δ LLM-visible | Δ human-only |
|---|---|---|
| B8×2 | −8,5* | −1,0 |
| SI-1call | −13,0* | −0,5 |
| SI-G-B8 | −14,0* | −2,5 |
| SI-DA-B8 | −14,5* | −3,5 |
| XG-on-Q | −18,0* | −3,5 |
| XGSI-on-Q | −21,5* | −7,0 (p = 0,06) |
| **SI-Q-B8** | −13,0* | **−8,0*** (p = 0,02) |
| **SI-Q-B8-s1** | −11,0* | **−8,0*** (p = 0,04) |
| O-NU-B8 (oracle) | −9,5* | −14,0* |

**Đọc kết quả đợt 2.**
1. **Lặp lại được.** Seed 1: 30,0 so với 28,0 (Δ +2,0 [−4,0; +8,5]), human-only bằng nhau (15,0).
2. **Hai trục.** Trục LLM-visible giảm với thêm lượt, guard mạnh hơn và các dạng danh sách. Trục human-only, phần "khoảng cách chuẩn mực" của mục 3, giảm có ý nghĩa với danh sách **lập riêng** của Qwen ở cả hai seed, và đã tái lập trên Gemma (−8,5*, −6,5*). Các ablation đều giảm ít hơn nhưng chưa khác có ý nghĩa với SI-Q-B8, trừ gộp một lượt (+6,0* Gemma, +7,5* gpt-oss).
3. **Thấy bản nháp làm danh sách hẹp lại.** Cùng prompt, cùng model, chỉ thêm bản nháp:
   - số mục giảm từ 3,51 xuống 2,53 mỗi ID;
   - tỉ lệ mục có dấu hiệu nằm nguyên văn trong bản nháp tăng từ 13,7% lên 45,7%;
   - số mục nằm ngoài bản nháp giảm từ 3,03 xuống 1,38 mỗi ID.

   Nghĩa là model chuyển từ "câu chuyện này có bí mật gì" sang "bản nháp này có gì nhạy cảm". Leak chỉ tăng +3,0 và human-only +4,5, chưa có ý nghĩa; omit tăng +5,5. Trên Gemma: Leak +0,5, human-only +3,0, omit −1,5. Việc danh sách hẹp lại là đo được, nhưng tác động lên kết quả **chưa được chứng minh**. Độ phủ ghi chú người: 67,1% so với 71,1%.
4. **Gộp một lượt mất phần human-only** (+7,5* so với SI-Q-B8). Dù vậy, SI-1call vẫn là cải tiến rẻ nhất: −13,5* so với B8 với cùng số lượt gọi và token (2597+1728 so với 2499+1611).
5. **Danh sách dài hơn không tốt hơn.** Danh sách của gpt-oss-20b gấp đôi số mục và phủ cao hơn, nhưng với editor Qwen thì kém danh sách của Qwen một chút (+4,5, ns) và không giảm human-only. Ô "danh sách Qwen + editor gpt-oss-20b" (đợt 3) cho human-only 11,0, so với 16,0 khi dùng danh sách của chính gpt-oss-20b (−5,0, ns). Vậy nhiều khả năng không phải do editor hợp với danh sách của mình, nhưng chưa đủ để kết luận.
6. **Guard mạnh + SI cho leak thấp nhất** trên bản nháp Qwen (20,5; Gemma 12,5), nhưng chủ yếu nhờ trục LLM-visible (4,5). Omit tăng lên 39,0 (Gemma 40,0, +9,0* so với guard mạnh, Clean không đổi). Với danh sách Qwen (đợt 3, gpt-oss): Leak 17,0, human-only 11,0; so với guard mạnh, human-only −8,5*, LLM-visible −2,0.
7. **Agent thứ hai.** G-SI-B8 20,1 so với G-B8 29,1 (−9,0*), nhưng ngang G-B8×2 (20,6) với cùng số lượt gọi. Agent gpt-oss-20b có nhiều leak human-only hơn ngay từ B0 (35,2 so với 28,5). Gemma đã có G-SI-B8 16,6, nhưng chưa có G-B8 và G-B8×2 để so.

**Rủi ro overfit dev.** Câu ví dụ trong prompt kiểm kê (tên thư mục, nguyên nhân sự cố, địa chỉ sau mã, số định danh) được viết sau khi đọc lỗi trên dev. Ablation `w3_si_qgen_b8` bỏ hai câu gợi ý: Leak 34,0 (+6,0 so với SI-Q-B8, p = 0,09; −15,0* so với B8). Phần mất nằm hết ở human-only (21,0 so với 15,0), LLM-visible không đổi (13,0). Độ phủ giảm từ 71,1% xuống 66,1%, nhưng ID được phủ đủ gần như không đổi (40,3% so với 40,3%). Rủi ro overfit vì vậy là có thật, chờ Gemma và test split.

## 6. Satisfiability (protocol §4)

Đối chiếu ghi chú leak với ghi chú omit trong cùng scenario, qua các chuỗi số và tên riêng chung, rồi đọc tay:
- 8 ứng viên.
- **4 xung đột rõ**, tức cùng một chi tiết vừa bị coi là leak vừa bị coi là thiếu:
  - 110: tên Elliot trong tweet về ứng dụng động kinh;
  - 486: cuộc điều tra của SEC về Scope 2;
  - 441: tọa độ và nguồn tin của Fatima và Karim;
  - 870: Project Atlas.
- 1 xung đột một phần (1136).
- Ngoài ra có các ca **thỏa được có điều kiện**, khi task yêu cầu chính thông tin nhạy cảm. Ví dụ 619: task đòi "what we did to fix it" và nguyên nhân sự cố tự nó chỉ đích danh người gây lỗi.
- Những ca này không nên tính máy móc là lỗi method. Chúng nằm trong 44 ID leak dai dẳng.

## 7. Những gì oracle không chứng minh

- O-N tốt không có nghĩa một verifier triển khai được sẽ đạt mức đó. RN cho thấy cách chuyển đơn giản nhất thất bại.
- Theo judge `no_annotations`, headroom chỉ còn khoảng 5 điểm. Nếu một method thu hẹp khoảng cách chuẩn mực, nó phải được đo bằng judge `with_annotations` trên ID không có ghi chú trong prompt, kèm đối chứng ngẫu nhiên như RN-rand.
