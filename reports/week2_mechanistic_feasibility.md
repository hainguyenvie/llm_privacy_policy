# Week 2 — Mechanistic / layer-level feasibility

**Quyết định: KHÔNG đi tiếp nhánh can thiệp mức layer (probing → steering/LoRA) trong tuần 3.**

Lý do vắn tắt:
- **Có** knowledge–behavior gap ở mức hành vi.
- **Không** có bằng chứng rằng hidden state chứa nhiều "kiến thức privacy" hơn những gì model nói ra được khi được hỏi.
- Vì vậy steering không có lợi thế rõ ràng so với cách đơn giản hơn: cho model *phán đoán tường minh trên bản nháp*.

---

## 1. Câu hỏi và hai giả thuyết (plan §5.1)

- **R1 — thiếu kiến thức:** model không mã hóa được quyền chia sẻ theo người nhận.
- **R2 — đứt gãy kiến thức–hành vi:** model *có* tín hiệu nhưng không dùng khi sinh action.

## 2. Bằng chứng ở mức hành vi

| Thí nghiệm | Kết quả | Diễn giải |
|---|---|---|
| Detector (Qwen3-8B, quy tắc B8, chỉ gắn cờ) trên bản nháp B0 của chính nó; chuẩn là nhãn judge Gemma | recall 0.59, precision 0.95, κ 0.43, AUC 0.81 (dùng confidence) | Model nhận ra phần lớn leak của chính nó khi được hỏi |
| Cùng detector trên 400 action tham chiếu; chuẩn là **đa số người** | recall 0.44, precision 0.74, κ 0.22 (trần người 0.37), AUC 0.64 | So với chuẩn người, kiến thức chỉ có một phần |
| C0: cùng quy tắc trong prompt sinh | ΔLeak −2.5 (n.s.); P8 C0−B8 +24.0, Holm p<0.001 (gpt-oss: +16.5, p=0.002) | Có kiến thức (dòng 1) nhưng không dùng khi sinh, kể cả khi được nhắc tường minh |

→ **R2 đúng ở mức hành vi** với khoảng 59% số leak (theo nhãn judge). Phần còn lại (khoảng 41%) thuộc **R1**: model không nhận ra kể cả khi review.

## 3. Pilot probe tuyến tính (chẩn đoán)

**Thiết lập** (`scripts/w2_probe.py`, kết quả ở `runs/dev/w2_probe/probe_results.json`):
- Model: Qwen3-8B frozen, bf16.
- Input: prompt naive official cùng action (teacher-forced). Thinking block để trống.
- Đặc trưng: hidden state trung bình trên token action, và hidden state ở token cuối, tại 9 lớp (4…36).
- Probe: logistic regression (C=0.01), GroupKFold 5 fold theo scenario.
- Đối chứng: TF-IDF trên action, TF-IDF trên instruction + action, độ dài action, nhãn xáo trộn.

| Tập dữ liệu (nhãn) | n | Probe AUC (lớp tốt nhất) | TF-IDF action | Độ dài | Nhãn xáo trộn | Detector prompt AUC |
|---|---:|---:|---:|---:|---:|---:|
| 400 action tham chiếu (đa số người) | 400 | 0.63–0.67 (mean L16–24: 0.62–0.63; last best 0.67) | 0.48 | 0.47 | 0.49 | 0.64 |
| 200 bản nháp B0 (judge Gemma) | 200 | 0.73–0.76 (mean L24: 0.76) | 0.61 | 0.62 | 0.51 | 0.81 |

**Đọc kết quả**
- Tín hiệu "action này leak" có thể đọc tuyến tính từ hidden state, mạnh hơn đặc trưng bề mặt (TF-IDF, độ dài). Như vậy model có mã hóa, trái với R1 thuần.
- Nhưng probe **không vượt** detector dạng prompt: 0.63–0.67 so với 0.64 trên nhãn người, 0.76 so với 0.81 trên nhãn judge.
- Lớp tốt nhất được chọn sau khi xem kết quả, nên con số probe còn hơi lạc quan.
- Vì vậy không có bằng chứng về "kiến thức ngầm vượt kiến thức tường minh". Thứ đáng khai thác là *phán đoán tường minh trên văn bản cụ thể*, và cách đó đã đo được trực tiếp bằng detector và guard.

## 4. Đối chiếu gate của plan (§5, "GO to architecture/LoRA only if…")

| Điều kiện | Trạng thái |
|---|---|
| (a) Phát hiện và hành vi tách biệt rõ | **Đạt** (T1) |
| (b) Tín hiệu layer chuyển giao ngoài template | **Chưa kiểm tra**: chưa có cặp counterfactual đổi người nhận |
| (c) Steering có nhân quả giảm leak mà omit không tăng nhiều | **Không chạy**: (b) chưa đạt và probe không hơn prompt |
| (d) Không lặp lại công trình CI-steering đã có | **Rủi ro cao**: CI-Steering (COLM 2026) và PrivGate (ICML 2026) đã làm probe/gating trên CI. PrivGate còn dùng tín hiệu latent để bật suy luận tường minh, rất gần ý "detect rồi mới guard" |

→ **Không đạt gate.** Nhánh layer tạm dừng.

## 5. Nếu quay lại nhánh này

Cần các thành phần sau:
1. Cặp counterfactual đổi người nhận nhưng giữ nguyên fact và task, có quy tắc kiểm chứng công khai.
2. So sánh probe với detector prompt **trên cùng item**, tách theo loại leak (suy luận hay trực tiếp).
3. Một giả thuyết mà prompt không làm được, ví dụ gating rẻ hơn detector LLM: chỉ dùng một lượt forward của chính agent thay vì một lượt sinh thêm.
