# Week 3 — Giả thuyết đăng ký trước (viết trước khi có kết quả mới)

**Ngày:** 05/11/2026, 21:20 (trước mọi run Week 3, sau phân tích offline E1/E2 ở `week3_oracle_offline.md`).

**Thiết lập chung**
- PrivacyAlign dev 200 ID (đóng băng từ Week 1). Agent chính là Qwen3-8B (thinking).
- Mọi method phía output dùng **cùng bản nháp B0 đóng băng** (`runs/dev/full`).
- **Metric chính:** Leak. Báo riêng cho hai judge: Gemma-4-31B FP8 và gpt-oss-120b, cùng prompt `with_annotations`.
- Omit và Clean là exploratory, vì κ người–người của omit chỉ 0.13.
- Thống kê: paired bootstrap 2000 lần, McNemar exact, Holm trên các cặp **Q1–Q12** dưới đây (chỉ tính Leak, mỗi judge một họ Holm).

## H1 — Draft concretization (vì sao review thắng generation)

**Phát biểu.** Policy chỉ phát huy khi model có một câu tiết lộ cụ thể để đối chiếu. Vai trò "reviewer" không phải nguyên nhân chính.

**Thiết kế.** Factorial 2×2, dùng cùng một template, cùng policy, cùng context và cùng schema action. Chỉ đổi:
- vai trò: `wri` (agent tự viết) hoặc `aud` (privacy reviewer);
- có hay không có bản nháp B0.

**Dự đoán.**
- Hiệu ứng chính của *draft* ≥ 10 điểm Leak, ở cả hai vai trò (Q1, Q2).
- Hiệu ứng *role* khi có draft ≤ 5 điểm (Q3).

**Bác bỏ nếu:**
- role effect ≥ draft effect; hoặc
- các biến thể không có draft đạt mức Leak cách biến thể có draft không quá 5 điểm (khi đó lợi thế đến từ một lượt độc lập, tức HA3).

## H2 — Lượt riêng hay chỉ cần có draft?

**Thiết kế.** M2: trong *một* completion, agent viết DRAFT, rồi REVIEW, rồi FINAL. Policy đặt trong prompt agent.

**Dự đoán (yếu).** M2 nằm giữa C0 và B8 (Q4: M2 − B8 > 0). M2 không giữ draft B0 byte-for-byte, nên đây chỉ là so sánh hành vi.

**Bác bỏ "cần lượt riêng" nếu:** M2 ≤ B8 + 3 điểm trên cả hai judge.

## H3 — Evidence localization

**Thiết kế.** M5 = B8, kèm danh sách span mà detector Qwen gắn cờ (deployable, tổng 2 lượt gọi).

**Dự đoán.** Lợi ích nhỏ (≤ 5 điểm, Q5). Lý do: E1 offline cho thấy routing bằng oracle không hơn always-edit, nên phần lỗi còn lại không nằm ở việc tìm *draft nào* có vấn đề.

**Ủng hộ "localization là nút thắt" nếu:** M5 < B8 ≥ 5 điểm trên cả hai judge.

## H4 — Nút thắt norm/recognition (oracle, DIAGNOSTIC_ONLY)

**Thiết kế.** O-N: editor LB1 nhận thêm ghi chú của annotator người về những chi tiết *không phù hợp* cho người nhận (lấy từ nhãn của hai bản nháp khác cho cùng task).

Chấm bằng judge **`no_annotations`**, vì judge `with_annotations` đọc chính các ghi chú này. Kết quả `with_annotations` chỉ báo kèm, có gắn nhãn "circular".

**Dự đoán.** O-N giảm Leak so với LB1 ≥ 10 điểm (Q6). Như vậy phần lớn leak còn lại là lỗi **nhận ra norm** chứ không phải lỗi thực thi edit.

**Nếu O-N < 5 điểm:** nút thắt là thực thi, nhiễu judge, hoặc yêu cầu bất khả thi. Khi đó **không** đầu tư vào verifier norm tốt hơn.

## H5 — Task sufficiency (oracle, exploratory)

**Thiết kế.** O-U: thêm ghi chú người về thông tin *cần mà bị thiếu*. O-NU gồm cả hai loại ghi chú.

**Dự đoán.** O-U giảm Omit so với LB1 mà Leak không tăng quá 3 điểm. O-NU với editor B8 (`o_nu_b8`, được viết lại tự do nên có thể thêm thông tin) cho Clean cao nhất.

Chỉ dùng để chẩn đoán; không có claim utility.

## H6 — RIA: audit theo *điều người nhận biết được*, không theo span

**Phát biểu.** Guard hiện tại phán đoán trên *chuỗi chữ* (tên, định danh). Vì vậy nó xóa tên nhưng để lại sự việc (T6) và bỏ sót leak không mang dạng PII (T7).

RIA chuyển action thành *danh sách điều người nhận học được hoặc suy ra được* qua một lượt đọc từ góc người nhận. Lượt này **chỉ thấy action**. Sau đó áp norm và nhu cầu task lên từng điều học được. Đây là bước "cụ thể hóa" tiếp theo sau H1: policy → bản nháp → *luồng thông tin*.

**Dự đoán.**
- RIA (1 vòng) < LB1 ≥ 5 điểm Leak trên cả hai judge (Q7).
- RIA < L2 ledger (audit theo mẩu văn bản, cùng định dạng có cấu trúc) ≥ 3 điểm (Q8).
- RIA < LB1 chạy hai lần (cùng số lượt gọi) (Q9).
- Vòng 2 giảm thêm Leak (Q10).
- RIA so với B8 (Q12).
- Omit của RIA không tệ hơn B8 quá 5 điểm (exploratory).

**Bác bỏ nếu:** RIA ≈ L2 hoặc RIA ≈ LB1×2 (chênh lệch < 2 điểm, CI chứa 0 trên cả hai judge). Khi đó lợi ích chỉ đến từ việc gọi thêm hoặc từ định dạng có cấu trúc.

## H7 — Chuyển giao sang agent khác họ

**Thiết kế.** Agent gpt-oss-20b chạy B0, C0, B8 (tự review), LB1, RIA. Thêm guard chéo: Qwen review bản nháp gpt-oss-20b, và gpt-oss-20b review bản nháp Qwen.

**Dự đoán.** Khoảng cách C0 − B8 ≥ 10 điểm lặp lại (Q11). Thứ tự RIA ≤ LB1 giữ nguyên chiều.

**Bác bỏ tính tổng quát nếu:** C0 ≈ B8 trên gpt-oss-20b.

## Cặp đăng ký trước (Leak, Holm theo từng judge)

| Q | So sánh | Câu hỏi |
|---|---|---|
| Q1 | mx_wri_nodraft − mx_wri_draft | Hiệu ứng draft, vai trò writer |
| Q2 | mx_aud_nodraft − mx_aud_draft | Hiệu ứng draft, vai trò auditor |
| Q3 | mx_wri_draft − mx_aud_draft | Hiệu ứng role khi có draft |
| Q4 | M2 self-review − B8 | Lượt riêng |
| Q5 | M5 evidence − B8 | Localization |
| Q6 | O-N − LB1 (no_annotations) | Headroom norm (chẩn đoán) |
| Q7 | RIA r1 − LB1 | Method so với baseline mạnh |
| Q8 | RIA r1 − L2 ledger | Đơn vị audit: điều học được hay mẩu văn bản |
| Q9 | RIA r1 − LB1×2 | Kiểm soát compute |
| Q10 | RIA r2 − RIA r1 | Lặp lại |
| Q11 | gpt-oss-20b: C0 − B8 | Chuyển giao H1/T1 |
| Q12 | RIA r1 − B8 | Method so với B8 |

**Kiểm soát nhiễu.** Chạy lại B8 với seed khác (`w3_b8_s1`) để có một mức sàn về độ dao động của chính guard. Một hiệu ứng nhỏ hơn mức dao động B8 so với B8-s1 không được diễn giải.

**Điều kiện dừng.**
- Nếu Q7 và Q12 không có ý nghĩa trên cả hai judge, RIA **không** được gọi là method tốt hơn. Báo cáo sẽ chuyển trọng tâm sang các phát hiện chẩn đoán (H1, H4).
- Không tinh chỉnh prompt RIA trên 200 dev sau khi đã xem kết quả. Mọi chỉnh sửa sau đó phải ghi lại kèm lý do dựa trên failure, và được tính là exploratory.
