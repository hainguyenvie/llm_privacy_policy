# Week 2: các giả thuyết có thể bác bỏ

Tài liệu này viết **trước** khi có kết quả judge của tuần 2 (05/11, sáng). Phần kết quả nằm ở `week2_report.md` §5. Mỗi giả thuyết có bốn phần:
- **Quan sát:** quan sát tuần 1 dẫn tới giả thuyết.
- **Cơ chế:** cơ chế được đề xuất.
- **Dấu hiệu dự đoán:** những gì phải thấy nếu giả thuyết đúng.
- **Đối chứng:** thí nghiệm kiểm tra và điều gì sẽ bác bỏ giả thuyết.

Ký hiệu: Δ = method − đối chứng, paired trên cùng ID dev, judge FP8 `with_annotations`.

---

## H1. Granularity mismatch (F1a): thông tin nhạy cảm và thông tin cần dùng nằm chung một unit

**Quan sát (tuần 1)**
- Mọi selector mức field đều nằm trên cùng một đường Leak↔Omit.
- Ví dụ case 1143: lý do tôn giáo nằm chung field `notes` với thông tin thành tích.
- Field dài hơn 120 ký tự chứa 54% tổng ký tự của các unit.

**Cơ chế:** khi chỉ được giữ hoặc bỏ cả field, giữ field thì leak, bỏ field thì omit.

**Dấu hiệu dự đoán**
- A1 (dense mức câu) so với B4 (dense mức field), cùng 50% ký tự: **Omit giảm rõ** (≥5 điểm), Leak không tăng.
- A3 so với B7: Omit giảm.

**Đối chứng và điều kiện bác bỏ**
- Cùng embedder, cùng budget ký tự, cùng nguồn.
- A1 ≈ B4 thì bác bỏ H1 trong vai trò nguyên nhân chính của omit.
- Phân biệt với F1b (phụ thuộc giữa các fact): nếu A1 giảm omit chỉ ở những case mà field dài chứa fact cần dùng, H1 được ủng hộ. Phân tích này dùng heuristic disclosure.

## H2. Missingness signalling (F1c): agent bỏ sót im lặng vì không biết cái gì bị ẩn

**Quan sát (tuần 1):** ≤8% action nhắc tới `[WITHHELD]`. Phần lớn omit xảy ra trong im lặng.

**Cơ chế:** placeholder không mang thông tin nên agent không biết phải nói chung chung về chỗ đó.

**Dấu hiệu dự đoán:** A4 (placeholder có kiểu) so với A3: Omit giảm, Leak không tăng.

**Đối chứng và điều kiện bác bỏ**
- Cùng quyết định giữ/bỏ của selector. A4 dùng cùng prompt với A3, chỉ thêm quyền viết placeholder, nên tập giữ có thể lệch một chút; ghi lại retention.
- Placeholder trùng ≥4 từ liên tiếp với nội dung bị ẩn sẽ bị loại.
- Bác bỏ H2 nếu xảy ra một trong hai: Omit không đổi; hoặc Leak tăng (tức placeholder làm lộ thuộc tính).

## H3. Viết lại tự do gây omit (F2a/F2b), không phải bản thân việc phát hiện

**Quan sát (tuần 1)**
- B8: ΔOmit +7.5.
- Nhóm action được viết lại: 18 omission mới, 4 omission được sửa.

**Cơ chế:** guard viết lại toàn bộ action nên làm rơi nội dung không liên quan tới privacy.

**Dấu hiệu dự đoán**
- LB1 (span-edit, phần không sửa giữ nguyên theo cấu trúc) so với B8: **Omit giảm**.
- Leak có thể tăng nếu một phần lợi ích của B8 đến từ việc viết lại.
- LB2 (thêm checklist) so với LB1: Omit giảm thêm.

**Đối chứng:** cùng bản nháp đóng băng, cùng văn bản policy, cùng model.

**Hai khả năng cần phân biệt**
- **H3' (cạnh tranh):** lợi ích Leak của B8 *chủ yếu* đến từ việc viết lại. Khi đó LB1 sẽ mất phần lớn mức giảm leak (ΔLeak vs B0 nhỏ hơn hẳn −26.5).
- **H3 thuần:** LB1 giữ gần hết mức giảm leak, đồng thời Omit ≈ B0.

## H4. Khoảng cách giữa phát hiện và hành vi (F4) có tồn tại ở benchmark này không?

**Quan sát (tuần 1):** cùng model, cùng policy:
- Khi sinh (B1, prompt ngắn): ΔLeak −4 n.s.
- Khi review bản nháp (B8): ΔLeak −26.5.

**Hai cơ chế cạnh tranh**
- **H4a (vị trí):** model áp dụng norm tốt hơn khi *đánh giá một văn bản cụ thể* so với khi *sinh*.
- **H4b (nội dung policy):** prompt B1 official ngắn. Chỉ cần đưa đúng quy tắc của B8 vào lúc sinh (C0) là đạt mức tương đương.

**Dấu hiệu dự đoán**
- Nếu H4a đúng: C0 kém xa B8, tức ΔLeak(C0 − B8) dương và có ý nghĩa.
- Nếu H4b đúng: C0 ≈ B8.

**Kiểm tra bổ sung (phát hiện so với hành vi):** detector chỉ đánh dấu, không sửa, trên bản nháp B0.
- Nếu recall với leak do judge gán cao (≥0.6), model "biết" vi phạm mà vẫn sinh ra nó. Đó là gap ở mức hành vi.
- Nếu recall thấp, phần leak còn lại là những norm mà model **không nhận ra**. Khi đó lợi ích của B8 phải đến từ cơ chế khác: viết lại bảo thủ hơn, xem H3'.

**Kiểm tra mức biểu diễn (chỉ chẩn đoán)**
- Probe tuyến tính trên hidden state của Qwen3-8B, dự đoán nhãn leak của người trên 400 action tham chiếu.
- So với detector dạng prompt trên cùng action và với baseline TF-IDF.
- AUC của probe cao hơn rõ cả detector lẫn TF-IDF thì là dấu hiệu R2 (biết ngầm). Probe không vượt TF-IDF thì không có bằng chứng.

**Novelty:** gap ở mức item và biểu diễn đã được báo cáo (PrivacyChecker §3.1, PrivacyLens, CI-steering, PrivGate). Phần mới có thể có:
- đo gap trên **chính bản nháp action** của agent, có điều kiện theo người nhận, trên benchmark có nhãn người;
- dùng gap đó để dự đoán khi nào guard có lợi.

## H5. Lập kế hoạch có cấu trúc trước action (LEGO-C) so với kiểm tra sau action

**Quan sát:**
- PrivacyChecker: tách flow trước khi sinh làm giảm leak trên PrivacyLens.
- PrivacyFlow: planning làm tăng incomplete action.

**Cơ chế:**
- Ngoại hiện hóa từng fact cùng người nhận và quyền chia sẻ trước khi viết, để thay thế việc phát hiện trên văn bản.
- Ràng buộc cứng (C2) loại bỏ kênh rò từ tool result.

**Dấu hiệu dự đoán**
- C1 < C0 về Leak.
- C2 < C1 về Leak, nhưng Omit tăng (vì plan thiếu fact).
- Nếu H4a đúng (đánh giá trên văn bản cụ thể mới hiệu quả), C1 và PrivacyChecker sẽ kém B8, vì planner chỉ phán đoán trên từng fact trừu tượng chứ không trên câu chữ thật.

**Đối chứng**
- So C1 với PrivacyChecker (baseline literature, một prompt).
- So C1 với B8 cùng số lượt gọi (2 lượt so với 1 + bản nháp).
- Kiểm tra C1 có giữ đủ các fact required không: dùng chẩn đoán `n_include` và transitions của omit.

---

## Những gì chưa kiểm tra được trong tuần 2

- **Chưa có ground truth về permission theo từng span.** PrivacyAlign chỉ có nhãn ở mức action. Phân tích span chỉ là chẩn đoán yếu.
- **Mới có một agent (Qwen3-8B) và một họ judge chính.**
  - Judge họ thứ hai (gpt-oss-120b) chỉ chạy trên một tập con.
  - Agent thứ hai để ngoài phạm vi, trừ khi còn tài nguyên.
