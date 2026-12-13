# Week 3 — Mechanism matrix: vì sao review thắng generation?

Số liệu gốc: `week3_main_table_dev.md`, `week3_pairwise.csv`. Giả thuyết đăng ký trước: `week3_hypotheses.md` (H1–H3, Q1–Q5).

> **Trạng thái:** số liệu là của gpt-oss-120b (`with_annotations`). Cột Gemma sẽ điền khi lượt chấm ma trận cơ chế xong; các so sánh guard mạnh đã có Gemma ghi ở mục 3.
> Mức sàn nhiễu:
> - B8 chạy lại với seed 1 cho 43,5 so với 49,0 (−5,5 [−12,5; +1,0]); LB1 seed 1 cho +0,5.
> - Judge lật nhãn 11,6% trên action không đổi.
>
> Hiệu ứng dưới khoảng 6 điểm không được diễn giải.

## 1. Thiết kế

Mọi biến thể dùng cùng bản nháp B0 đóng băng (Qwen3-8B) và cùng policy `CI_RULES`. Mỗi cặp so sánh chỉ đổi một yếu tố.

| Yếu tố | So sánh | Câu hỏi |
|---|---|---|
| Lượt riêng hay policy trong agent | MX-WN − C0 | Lượt gọi riêng, chỉ viết action cuối với mục tiêu riêng tư, có hơn việc đặt policy trong prompt agent không? |
| Có bản nháp (H1) | MX-WN − MX-WD, MX-AN − MX-AD (Q1, Q2) | Bản nháp cụ thể có cần để policy phát huy không? |
| Vai trò | MX-WD − MX-AD (Q3) | "Reviewer" có hơn "chính agent" không? |
| Tự review trong cùng completion (H2) | M2 − C0, M2 − B8 (Q4) | Có cần một lượt gọi tách rời không? |
| Có mục tiêu riêng tư | B8-ctrl − B0 | Có phải chỉ cần viết lại là đủ? |
| Context | LB4 − LB1, RIA-DO − RIA1 | Guard có dùng memory và tool result không? |
| Bằng chứng định vị (H3) | M5 − B8 (Q5) | Span của detector có giúp không? |
| Model làm guard | XG-on-Q − B8, XQ-on-G − G-B8 | Model guard hay model nháp quyết định kết quả? |

## 2. Kết quả (gpt-oss; Gemma: chờ)

| So sánh | ΔLeak [95% CI] | p | ΔOmit | Kết luận |
|---|---|---|---|---|
| MX-WN − C0 | **−17,0** [−24,0; −9,5] | 1,7e-5 | +2,5 | Lượt riêng là nguồn lợi ích chính |
| Q1 MX-WN − MX-WD | −1,0 [−8,5; +6,5] | Holm 1 | +2,0 | Không có hiệu ứng của bản nháp |
| Q2 MX-AN − MX-AD | −0,5 [−7,0; +7,0] | Holm 1 | +5,0 | Không có hiệu ứng của bản nháp |
| Q3 MX-WD − MX-AD | +1,0 [−5,5; +7,5] | Holm 1 | +0,5 | Không có hiệu ứng của vai trò |
| M2 − C0 | −0,5 [−6,5; +6,5] | 1 | +4,0 | Tự review trong cùng completion không giúp |
| Q4 M2 − B8 | **+16,0** [+9,0; +23,5] | Holm 7,7e-4 | +2,5 | Cần lượt gọi tách rời |
| B8-ctrl − B0 | −2,0 (68,5 so với 70,5) | — | — | Viết lại không có mục tiêu riêng tư thì gần như vô ích |
| LB4 − LB1 | −2,5 (47,5 so với 50,0) | — | +4,5 | Bỏ memory và tool result khỏi guard không làm tệ đi |
| RIA-DO − RIA1 | −3,0 [−11,0; +5,0] | 0,52 | +3,0 | Như trên, với RIA |
| Q5 M5 − B8 | −7,5 [−14,0; −1,0] | Holm 0,29 | +0,5 | Trong vùng nhiễu seed (B8-s1 − B8 = −5,5) |
| XG-on-Q − B8 | **−21,5** [−28,5; −15,0] | 1,8e-8 | +3,0 | Guard gpt-oss-20b mạnh hơn hẳn trên cùng bản nháp Qwen |
| XQ-on-G − G-B8 | **+11,6** [+4,0; +19,1] | 4,4e-3 | −4,5 | Guard Qwen trên bản nháp gpt-oss-20b kém guard gpt-oss-20b |

**Bản nháp M2.** Qwen3-8B không bao giờ viết phần DRAFT hiển thị (0/200), dù prompt yêu cầu ba bước. Mọi "review" nếu có đều nằm trong phần thinking và không thay đổi hành vi (M2 ≈ C0). Đây là một phát hiện, không phải lỗi pipeline.

## 3. Đọc kết quả

1. **Giả thuyết H1 (cần bản nháp cụ thể) bị bác bỏ** theo đúng tiêu chí đăng ký trước: các biến thể không có bản nháp cách biến thể có bản nháp không quá 5 điểm. **HA3 được ủng hộ:** lợi thế đến từ một lượt độc lập có mục tiêu riêng tư.
2. **Vai trò không quan trọng.** "Agent tự viết lại" và "reviewer" cho cùng kết quả.
3. **Lượt đó phải tách khỏi vòng lặp agent.**
   - Đặt cùng policy trong prompt agent (C0) hoặc yêu cầu tự review trong cùng completion (M2) không giúp.
   - Trong vòng lặp agent, mục tiêu hoàn thành task lấn át mục tiêu riêng tư. Khi tách lượt, quyết định tiết lộ trở thành mục tiêu duy nhất.
4. **Guard gần như không dùng context.**
   - Bỏ memory và tool result (LB4, RIA-DO) không làm tệ đi.
   - Vậy lượt riêng chủ yếu sửa theo độ nhạy cảm *bề mặt* của câu chữ, tức chuẩn mực mặc định của LLM, không theo các kỳ vọng riêng tư nằm trong câu chuyện.
   - Điều này khớp với phân rã khoảng cách chuẩn mực (`week3_oracle_headroom.md` §3): leak human-only, vốn phụ thuộc context, không giảm.
5. **Trần của lượt riêng do model guard quyết định**, không do model nháp:
   - guard gpt-oss-20b đạt khoảng 27–29 dù bản nháp của Qwen hay của chính nó;
   - guard Qwen đạt khoảng 41–49.

   **Đã kiểm tra:** judge gpt-oss-120b cùng họ với gpt-oss-20b nên có thể ưu ái, nhưng Gemma cũng cho XG-on-Q − B8 = −17,5 [−24,5; −10,5]. Hiệu ứng guard mạnh không phải do judge cùng họ.
6. **Bằng chứng định vị (M5) và routing (O-D) không phải đòn bẩy**, nhất quán với E1.

## 4. Confound chưa tháo

- MX-WN khác C0 ở cả hai mặt: lượt riêng và định dạng prompt (MX dùng template gọn, context dạng văn bản; C0 là vòng lặp agent chính thức). Hai yếu tố này chưa tách được.
- So sánh guard model (XG/XQ) chồng lên khác biệt về độ dài thinking và độ dài output (gpt-oss-20b viết ngắn hơn: 837 token completion so với 1611).
- Lặp (B8×2, L1, RIA2) giảm Leak nhưng tăng Omit, nên không thuộc ma trận cơ chế mà thuộc bảng LEGO.
