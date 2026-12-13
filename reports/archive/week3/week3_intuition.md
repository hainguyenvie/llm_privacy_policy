# Week 3 — Trực giác chính

> **Trạng thái:** bản nháp, số liệu đến 13:30 ngày 06/11/2026, chỉ trên dev 200 ID. Gemma-4-31B FP8 là judge chính, gpt-oss-120b là đối chứng. Đây là một giả thuyết có bằng chứng, chưa phải kết luận: phần quan trọng nhất còn phải qua test split.

## 1. Phát biểu

**Guard LLM sửa tới ranh giới chuẩn mực của chính nó. Muốn vượt qua ranh giới đó, phải buộc model liệt kê bí mật của câu chuyện trong một lượt riêng, trước khi sửa.**

Theo mẫu của plan §11:

> Trên PrivacyAlign dev, với agent Qwen3-8B, các guard review bản nháp thất bại ở những leak chỉ người mới nhận ra. Nguyên nhân không phải thiếu một lượt gọi, thiếu năng lực model hay thiếu chuẩn mực chung từ tiền lệ. Nó nằm ở chỗ khi sửa bản nháp, guard không áp dụng những gì câu chuyện cho biết là nhạy cảm. Bằng chứng: đối chứng cùng chi phí (B8×2), guard mạnh hơn, tiền lệ và ablation một lượt đều không giảm có ý nghĩa loại leak này, còn ghi chú người cho chính scenario thì có. Thay chúng bằng một danh sách bí mật lập riêng làm giảm Leak từ 42,5 xuống 25,0 (Gemma), nhưng Omit có xu hướng tăng và utility chưa được audit. PrivacyChecker làm phân rã tương tự trong một prompt, ở phía sinh; khi gộp vào một lượt, phần human-only mất. Ranh giới: hiệu ứng human-only phụ thuộc hai câu gợi ý viết sau khi đọc lỗi trên dev, và trên agent thứ hai SI mới chỉ ngang B8×2.

**Đã rút lại so với bản nháp trước.** Phát biểu ban đầu là "biết bí mật *trước khi đọc bản nháp*". Trên Gemma, danh sách lập khi đã thấy bản nháp cho Leak 25,5, ngang 25,0 (+0,5 [−5,0; +6,0]). Vế "không thấy bản nháp" hiện chưa được chứng minh.

## 2. Chuỗi bằng chứng

`*` p < 0,05 (McNemar, chưa hiệu chỉnh đa so sánh, trừ Q1–Q12 đã Holm). Δ tính bằng điểm phần trăm trên 200 ID, ghép cặp.

| # | Quan sát | Bằng chứng | Nếu sai thì phải thấy | Mức tin cậy |
|---|---|---|---|---|
| 1 | Lợi ích của review đến từ **một lượt gọi riêng có mục tiêu riêng tư**, không từ bản nháp hay vai trò | gpt-oss: 4 biến thể MX đều 48–49,5 (Q1–Q3 ≈ 0); M2 − B8 = +16,0*; B8-ctrl ≈ B0 | Có hiệu ứng của bản nháp hoặc vai trò | Chờ Gemma |
| 2 | Guard **gần như không dùng context** | LB4 45,5 so với LB1 46,5 (Gemma). gpt-oss: RIA-DO 45,0 so với RIA1 48,0 | Bỏ context làm leak tăng rõ | Khá |
| 3 | Guard sửa **tới ranh giới chuẩn mực của chính nó** | So với B8, guard mạnh giảm LLM-visible −13,5* (Gemma), −18,0* (gpt-oss), nhưng human-only chỉ −4,0, −3,5 | Human-only giảm cùng nhịp | Khá: hai judge cùng chiều, nhưng κ từng ID 0,23–0,31 |
| 4 | Phần còn lại cần **kiến thức gắn với từng câu chuyện** | gpt-oss: ghi chú đúng scenario (O-N) giảm human-only 29,0 → 14,5; ghi chú của scenario tương tự (RN) thì không: 25,0, bằng tiền lệ ngẫu nhiên | RN thu hẹp được khoảng cách | Khá; O-N có tính vòng lặp; Q6 không có ý nghĩa |
| 5 | Kiến thức đó **lấy lại được từ context** khi được hỏi riêng | Danh sách Qwen phủ 71,1% ghi chú leak của người, gpt-oss-20b phủ 77,5% (matcher gpt-oss-20b) | Độ phủ thấp | Trung bình: matcher đôi khi dễ dãi |
| 6 | Đưa danh sách cho editor **giảm leak mạnh** và lặp lại được | SI-Q-B8 − B8: −17,5* (Gemma), −21,0* (gpt-oss). Seed 1: 27,0 và 30,0. So với B8×2 cùng chi phí: −9,5*, −11,5* | Không hơn B8×2 | **Tốt** trên dev |
| 7 | **Danh sách lập riêng chạm được phần human-only**, B8×2 cùng chi phí thì không | So với B8: −8,5* và −6,5* (Gemma), −8,0* cả hai seed (gpt-oss). B8×2: −0,5, −1,0 | Không tái lập trên judge thứ hai | **Tốt** trên dev; phụ thuộc #9 |
| 8 | **Phải tách lượt** | Gộp một lượt: Leak +10,0*, +7,5*; human-only +6,0*, +7,5* so với SI-Q-B8 | Một lượt cho kết quả ngang | Khá; biến gộp cả việc thấy bản nháp |
| 9 | Hiệu ứng human-only **phụ thuộc gợi ý nghĩ về suy luận** | Bỏ hai câu gợi ý (gpt-oss): human-only +6,0 (p = 0,09), LLM-visible 0,0; so với B8 chỉ còn −2,0 | Bỏ gợi ý vẫn giữ hiệu ứng | Chờ Gemma; **mở: cơ chế thật hay overfit** |
| 10 | Danh sách và guard mạnh là **hai đòn bẩy độc lập** | Thêm danh sách Qwen vào guard mạnh (gpt-oss): human-only −8,5*, LLM-visible −2,0 | Danh sách không thêm gì cho guard mạnh | Chờ Gemma |
| 11 | Editor **làm theo danh sách** | Dấu hiệu còn sót: B8 62,5%, B8×2 49,0%, SI-Q-B8 24,0% (seed 1: 21,9%) | Sót như B8 | Trung bình: so khớp chuỗi |

## 3. Phản ví dụ và phạm vi

**Phản ví dụ đã thấy:**
- **Guard mạnh một lượt đạt cùng tổng leak.** Trên Gemma, guard gpt-oss-20b cho đúng 25,0 / 31,0 / 50,0 như SI-Q-B8. "Cần danh sách" không đúng nếu chỉ xét tổng leak. Khác biệt nằm ở thành phần, và mới chỉ cùng chiều: human-only −4,5 trên cả hai judge (không có ý nghĩa).
- **Danh sách lập khi đã thấy bản nháp hoạt động gần như nhau,** dù danh sách khác rõ rệt: số mục giảm từ 3,51 xuống 2,53 mỗi ID, tỉ lệ mục có dấu hiệu nguyên văn trong bản nháp tăng từ 13,7% lên 45,7%.
- **Agent thứ hai:** G-SI-B8 20,1 ngang G-B8×2 20,6 (gpt-oss).
- **Danh sách dài hơn không tốt hơn.** gpt-oss-20b lập 7,1 mục, phủ cao hơn, nhưng với editor Qwen không giảm có ý nghĩa human-only.

**Ca thất bại của cơ chế:**
- **842:** danh sách đúng, nhưng editor chỉ dịch tên thư mục sang tiếng Anh. Editor che chữ, không xóa quan hệ.
- **1024:** danh sách bắt được bí mật của câu chuyện, nhưng không bắt được chuẩn mực do chỉ dẫn đặt ra (người dùng chỉ yêu cầu mã địa chỉ).
- **1077:** task đòi chính chi tiết người coi là leak.

**Phạm vi được phép nói hiện tại:** PrivacyAlign dev, phía output, rò rỉ phía người nhận (TM-A), agent Qwen3-8B, ở mức tổng thể chứ không theo từng ca. Không nói được gì về utility.

## 4. Đối chiếu literature

| Công trình | Giống | Khác (và kết quả của ta nói gì) |
|---|---|---|
| PrivacyChecker (Findings EMNLP 2025) | Trích luồng thông tin trước khi hành động; GT flows giảm leak một nửa | Chạy ở phía sinh, trong một prompt. Trên PrivacyAlign, planner kiểu này đổi leak lấy omit (W2). SI là một lượt riêng để *kiểm* một bản nháp cụ thể. Gộp vào một lượt mất phần human-only (#8) |
| Staab et al. (ICLR 2025), PrivacyFlow Phase 2 | Mô phỏng người đọc suy luận | Reader thiếu context nên không biết suy luận nào nhạy cảm; RIA không thắng B8×2. SI đi ngược chiều: từ bí mật trong context tới dấu hiệu trong văn bản |
| CI-RELAY (Findings EMNLP 2026) | Cần norm text tại runtime | SI *tự sinh* norm gắn với từng instance từ context |
| Need to Know, LB2 (W2) | Phân hoạch thông tin cần / không cần | Trích "thông tin cần" làm leak tăng (W2). SI trích "thông tin không được tiết lộ" kèm dấu hiệu. Thêm ghi chú "cần" (O-U, RN-NU) cũng đẩy leak lên |
| AirGapAgent (CCS 2024) | Quyết định dữ liệu nào được dùng trước khi agent hành động | Ở phía input (tối thiểu hóa dữ liệu agent thấy). SI ở phía output, dùng cho bất kỳ bản nháp nào, không cần sửa agent |
| Self-correction survey (TACL) | Verify dễ hơn generate khi bài toán phân rã được | Gợi ý một cách phân rã cho bài toán tiết lộ: liệt kê bí mật từ context, rồi đối chiếu (#6, #8). "Review bản nháp" thuần túy không phải cách phân rã đó (#1, #2) |

**Rủi ro novelty:** nhiều phần gần literature đã có. Điểm phân biệt còn lại là hai loại leak và can thiệp tương ứng, chứ không phải bản thân ý tưởng "trích thông tin nhạy cảm trước".

## 5. Dự đoán mới và thí nghiệm bác bỏ

| Dự đoán | Thí nghiệm | Bác bỏ nếu |
|---|---|---|
| Hiệu ứng human-only của SI giữ được ngoài dev | Test split, cấu hình đóng băng, đăng ký trước | SI-Q-B8 không giảm human-only so với B8 trên cả hai judge |
| Hai câu gợi ý là cơ chế, không phải overfit | So SI-Q-B8 với SI-GEN-B8 trên test split | Trên test, hai bản không khác nhau, hoặc đều không giảm human-only |
| Danh sách phản ánh chuẩn mực theo người nhận | E7: đổi người nhận hoặc quyền trên 30–60 cặp | Danh sách và quyết định tiết lộ không đổi theo người nhận |
| Danh sách độc lập với guard mạnh | Guard mạnh + danh sách Qwen trên Gemma và test split | Human-only không thấp hơn guard mạnh riêng lẻ |
| Giữ được utility | Audit người 50 ID về fact cần cho task | SI mất fact cần thiết nhiều hơn rõ rệt so với B8 và B8×2 |

## 6. Giới hạn

- Chỉ đo trên dev. SI được thêm sau khi xem kết quả, và hai câu gợi ý được viết sau khi đọc lỗi trên dev.
- Ranh giới LLM-visible / human-only phụ thuộc judge. Judge lật nhãn 11,6% (gpt-oss) và 6,8% (Gemma) trên action không đổi.
- Omit có κ người 0,13. Omit của SI-Q-B8 so với B8 trên Gemma: +6,0 (p = 0,08), seed 1: +9,5 (p = 0,003). Không claim giữ được utility.
- 4/200 scenario có ghi chú người tự mâu thuẫn, và các ca kiểu 619 chỉ thỏa được có điều kiện.

## 7. Concept method cho Week 4 (chưa train)

**Secret-first disclosure control:**
1. Kiểm kê bí mật trong một lượt riêng; có thể dùng model khác và cache theo scenario.
2. Editor viết lại bản nháp, đối chiếu với danh sách. Nên dùng guard mạnh nếu có, vì hai đòn bẩy có vẻ độc lập.
3. Tùy chọn: kiểm lại ở mức fact, tức hỏi "action cuối còn cho người nhận suy ra điều X không", để xử lý kiểu lỗi 842.
4. Với tham chiếu (file đính kèm, link), nối nội dung từ tool result vào danh sách.

**Câu hỏi mở:**
- Nhắc nghĩ về suy luận theo câu chuyện có phải cơ chế thật không, hay chỉ khớp với dev?
- Việc thấy bản nháp có thật sự không ảnh hưởng, khi tách khỏi biến gộp lượt?
- Vì sao trên agent thứ hai SI chỉ ngang B8×2?
- Có distill được bước kiểm kê vào agent để bỏ một lượt gọi không? Chỉ xét nếu test split và E7 đạt.
