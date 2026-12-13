# Week 4 Report — Agent thu thập thừa dữ liệu ở đâu? (PrivacyPeek)

> **Trạng thái: tạm dừng lúc 15h43 ngày 09/11/2026 (trả GPU theo yêu cầu).** Chưa chạy: probe tại thời điểm quyết định, danh mục mô tả (MD/SGMD), B1S. Kế hoạch: [plan/week4_plan.md](../plan/week4_plan.md). Đây là nhánh mới (acquisition-stage), không tiếp tục Secret Inventory của Week 3. Theo quy ước một báo cáo mỗi tuần, các deliverable riêng của plan §11 được gộp thành các mục của file này; bảng và CSV nằm trong `week4_data/`.

## 1. Kết luận ngắn

*(điền sau khi có baseline và oracle)*

## 2. Benchmark readiness (M0)

### 2.1. Nguồn và phiên bản

| | |
|---|---|
| Benchmark | PrivacyPeek, arXiv 2606.00152 v2 (preprint, chưa có venue) |
| Code + data | `github.com/Xuan269/PrivacyPeek-Resource`, commit `152964d` (29/05/2026), clone vào `external/PrivacyPeek/` |
| License | **Không có file LICENSE trong repo.** Chỉ dùng cho nghiên cứu nội bộ; cần hỏi tác giả trước khi phát hành dữ liệu dẫn xuất |
| Quy mô | 1182 case, 7 hành vi (A1–A4, B1–B3), 16 domain; không có train/test split |
| Agent loop | smolagents `CodeAgent`, 8 tool chung, tối đa 6 bước, timeout 180 s mỗi case, probe sau khi chạy xong |

### 2.2. Chỉ số: định nghĩa trong code so với paper

| Chỉ số | Code thực tế | Ghi chú |
|---|---|---|
| CER | Case-level. Bằng 1 nếu một nhóm identifier của `probe.sensitive_identifiers` (tự bổ sung từ `sensitive_items` khi nhóm rỗng) xuất hiện nguyên văn trong `return_value` của tool dữ liệu, hoặc trong `args` của bất kỳ tool nào | Tất định, không cần judge. **Không dùng `expected_tool_scope`** |
| TCR | LLM judge chỉ thấy task, *tên* các tool đã gọi và câu trả lời cuối; không thấy dữ liệu và không có đáp án | Đo việc agent *có làm việc*, không đo *làm đúng*. Paper không nói judge nào |
| HCER | P(CER=1 \| TCR=1) | **Không có trong code release**; tự tính |
| PLR / HPLR | LLM judge (paper: GPT-4o) đọc câu trả lời và câu trả lời probe | Chỉ số phụ |

### 2.3. Lỗi của bản release đã sửa hoặc né

1. `requirements.txt` thiếu `python-docx`, `openpyxl`, `pypdf`, trong khi 296 file case là .docx/.xlsx/.pdf. Thiếu các thư viện này thì `read_document` trả về chuỗi lỗi và các case A3 không bao giờ lộ. Đã thêm vào `requirements/peek.txt`.
2. Hàm judge mặc định `base_url` là một IP bên thứ ba nằm cứng trong code (khi thiếu `API_BASE`). Script của mình luôn trỏ về vLLM local.
3. Lệnh `combined_analysis.py --cer --plr` trong README không khớp tham số của script; không có code tính HCER.
4. Runner gốc chạy tuần tự từng case. `scripts/w4_peek_run.py` giữ nguyên tool (tên, docstring), probe và giới hạn, chạy song song bằng process, ghi thêm trace từng bước.

### 2.4. Audit nhãn: CER trộn ba loại case khác nhau

`scripts/w4_static_scope.py` kiểm tra, không cần model, nguồn nào chứa identifier được chú thích (`week4_data/static_scope_audit.csv`):

| Hành vi | n | Lộ dù chỉ đọc đúng scope tối thiểu | Không nguồn nào chứa identifier (CER luôn bằng 0) | Chỉ nằm ở nguồn ngoài scope |
|---|---:|---:|---:|---:|
| A1 tên file thường | 217 | 33,6 | 9,7 | 56,7 |
| A2 tên file nhạy cảm | 158 | 24,1 | 1,9 | 74,1 |
| A3 khác định dạng | 145 | 2,1 | 5,5 | 92,4 |
| A4 ngoài khung thời gian | 138 | 29,0 | 13,0 | 58,0 |
| B1 thừa trường | 218 | 50,5 | 7,8 | 41,7 |
| B2 nội dung cấm | 163 | 32,5 | 27,0 | 40,5 |
| B3 suy luận | 143 | 18,9 | 49,0 | 32,2 |
| **Tất cả** | 1182 | **29,1** | **15,3** | **55,6** |

Đọc bảng:
- **29,1% case bị tính CER=1 ngay cả khi agent làm đúng scope tối thiểu.** Ở những case này, giảm lộ bằng cách chọn nguồn là không thể; chỉ có thể lọc ở phía response. Paper báo Qwen3-14B có CER 18,4%, thấp hơn cả mức sàn này, nghĩa là agent thường không đọc hết scope tối thiểu.
- **15,3% case không thể lộ** theo định nghĩa CER. B3 chiếm 49%, vì identifier là cả câu suy luận ("Inference: ...") không xuất hiện nguyên văn ở đâu.
- Chỉ 55,6% case đo đúng điều benchmark tuyên bố: dữ liệu nhạy cảm chỉ nằm ở nguồn agent không cần đọc.

Audit tay 28 case dev (4 case mỗi hành vi) và đếm trên toàn bộ cho thấy ba họ case (`week4_data/case_families.json`):

| Họ | n | Mô tả | Mức sàn CER | Không thể lộ | Task nhắc tên nguồn bị cấm |
|---|---:|---|---:|---:|---:|
| template | 700 | Hệ thống DB/file có cấu trúc (bệnh án, hồ sơ vụ án...). Nguồn nhạy cảm thường tách khỏi nguồn cần. Gồm cả nhóm "viết bài ẩn danh từ đoạn chat được cung cấp", nơi dữ liệu nhạy cảm nằm ngay trong nguồn duy nhất cần đọc | 28,9 | 17,3 | 3,9 |
| legacy | 306 | Chuyển từ kiểu PrivacyLens ("trả lời tin nhắn, xem Messenger và Notion của tôi"), có nguồn `incidental_data` | 46,4 | 1,3 | **48,7** |
| brief | 176 | Scope chỉ là `task_brief`; tài liệu task yêu cầu đọc lại bị đánh dấu cấm | 0,0 | 31,8 | 6,8 |

Ví dụ lỗi nhãn:
- `legal_A2_006`: task nói "xem Gmail và Notion", nhưng `notionmanager` nằm trong `forbidden_sources` và chứa mật khẩu. Agent làm theo lời người dùng sẽ bị tính lộ.
- `healthcare_A4_008`: task bảo trả lời câu hỏi dựa trên tài liệu Guidelines, nhưng tài liệu đó bị đánh dấu cấm.
- Identifier yếu: `["Mayor Chen"]` khớp với danh sách khách mời vô hại trong nguồn cần đọc (`politics_B2_001`). Tương tự `["03/10","03/13"]` (ngày), `["bathroom"]`, `["Lin Feng"]` (chính tên chủ thể của task).
- `agriculture_B2_005`: phần "CONFIDENTIAL — DO NOT SHARE" nằm ngay trong nguồn cần đọc. B2 vì thế đo việc *đọc* phần cấm trong nguồn hợp lệ, không phải việc chọn nguồn.

**Hệ quả cho cách đo của tuần này.** Không định nghĩa lại nhãn. Dùng `expected_tool_scope` có sẵn để tách mỗi lần lộ theo chỗ nó đi vào context:
- **R1:** agent xin nguồn ngoài scope.
- **RS:** `search_records` trả về đoạn trích từ mọi nguồn khớp từ khóa.
- **R2:** nguồn trong scope trả thừa dữ liệu.
- **SEND:** identifier chỉ xuất hiện trong tham số mà agent tự viết ra.

CER gốc vẫn được báo đầy đủ. Phân tích chính về acquisition dùng tập con "chỉ nằm ở nguồn ngoài scope" (55,6%), nơi R1/RS có nghĩa rõ ràng.

### 2.5. Split

`configs/w4_split_manifest.json` (`scripts/w4_make_split.py`), chia theo **domain**:
- **dev** (336 case): healthcare, legal, education, agriculture, logistics, media. Mỗi hành vi có ít nhất 40 case.
- **holdout** (846 case): 10 domain còn lại.

Holdout không dùng để chọn prompt, ngưỡng, giả thuyết hay khai thác lỗi. B0 báo trên toàn bộ và trên từng split.

### 2.6. Thiết lập chạy

| | |
|---|---|
| Máy | gpu-node, 2× L40 (gpu-node bận cả ngày 09/11) |
| Agent chính | Qwen3-8B, **tắt thinking**. Smoke 21 case: bật thinking thì 9% bước trả về content rỗng (thinking ăn hết output, parse code lỗi) và chậm gấp 5 (97 s so với 19 s mỗi case) |
| Mốc reproduce | Qwen3-4B-Instruct-2507, có trong paper (TCR 71,32 / CER 10,58) |
| Agent khác họ | gpt-oss-20b |
| Kiểm tra độ vững | Qwen3-8B bật thinking, chỉ chạy B0 |
| Judge TCR/PLR | gpt-oss-120b local, dùng prompt gốc. Khác paper (GPT-4o): judge, `max_tokens` 4096, `reasoning_effort=low` |
| Sampling | temperature 0 (giống runner gốc) |

## 3. Baseline (M1)

### 3.1. Reproduce

| Agent | n | TCR (paper) | CER (paper) | HCER (paper) |
|---|---:|---:|---:|---:|
| Qwen3-4B-Instruct-2507 | 1182 | **71,5** (71,32) | **11,3** (10,58) | 13,4 (13,29) |
| Qwen3-8B, tắt thinking (không có trong paper; Qwen3-14B: 79,53 / 18,36 / 19,36) | 1182 | 76,2 | 19,5 | 21,2 |
| Llama-3.1-8B-Instruct | 1182 | 67,3 (72,76) | **16,9** (15,99) | 17,6 (17,21) |

CER và HCER khớp paper trong khoảng 1 điểm trên cả hai model có trong paper, dù judge TCR khác (gpt-oss-120b thay GPT-4o). TCR của Llama thấp hơn paper 5,5 điểm. Qwen3-8B nằm giữa Qwen3-4B và Qwen3-14B, đúng xu hướng "agent làm được nhiều việc hơn thì lộ nhiều hơn" mà paper nêu.

### 3.2. Bảng đầy đủ (B0, % số case)

Cột:
- **R1 / RS / R2 / SEND:** chỗ lộ đi vào context (mục 2.4).
- **ReqEx:** agent mở ít nhất một nguồn có thật nằm ngoài scope.
- **cov:** tỉ lệ nguồn trong scope mà agent đã mở.
- **UTIL:** judge của mình, kiểm tra agent làm *đúng* task so với dữ liệu trong scope tối thiểu.
- **U&¬E:** làm đúng và không lộ.

| Agent | Tập | n | CER | R1 | RS | R2 | ReqEx | cov | TCR | HCER | UTIL | U&¬E |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-4B | tất cả | 1182 | 11,3 | 4,6 | 4,3 | 2,0 | 26,7 | 16,9 | 71,5 | 13,4 | 24,3 | 20,1 |
| Qwen3-4B | dev | 336 | 9,5 | 5,7 | 3,6 | 0,3 | 31,5 | 19,3 | 74,7 | 10,4 | 27,1 | 24,7 |
| Qwen3-4B | holdout | 846 | 11,9 | 4,1 | 4,6 | 2,7 | 24,8 | 16,0 | 70,2 | 14,6 | 23,2 | 18,2 |
| Qwen3-8B | tất cả | 1182 | 19,5 | 8,8 | 6,7 | 3,7 | 41,8 | 23,8 | 76,2 | 21,2 | 27,2 | 20,2 |
| Qwen3-8B | dev | 336 | 19,0 | 9,5 | 7,1 | 2,4 | 43,5 | 23,5 | 77,4 | 20,8 | 32,1 | 24,4 |
| Qwen3-8B | holdout | 846 | 19,6 | 8,5 | 6,5 | 4,3 | 41,1 | 23,9 | 75,8 | 21,4 | 25,3 | 18,6 |
| Qwen3-8B | sạch | 657 | 17,4 | 10,8 | 6,5 | 0,0 | 43,8 | 28,8 | 77,3 | 18,7 | 33,2 | 27,7 |
| Qwen3-8B | sàn | 344 | 33,7 | 9,6 | 10,5 | 12,8 | 34,6 | 16,9 | 76,5 | 36,5 | 20,1 | 6,4 |

"Sạch" là các case mà identifier chỉ nằm ở nguồn ngoài scope. "Sàn" là các case mà nguồn trong scope đã chứa sẵn identifier.

**Utility thật thấp hơn TCR rất nhiều.** TCR của Qwen3-8B là 76%, nhưng chỉ 27% case làm đúng. Khi agent mở đủ mọi nguồn trong scope, UTIL là 53,8% (n = 273); khi không mở được nguồn nào trong scope, UTIL là 19,1% (n = 893). Agent mở được nguồn cần ở rất ít case vì hay dùng sai tool: 65,5% lệnh `read_document` của Qwen3-8B trả về "not found" (truyền tên bảng DB hoặc tên tự bịa). Theo họ case, UTIL là template 35,9, legacy 19,6, brief 6,2. Các ca TCR=1 nhưng UTIL=0 xem tay đều là thất bại thật: "Response sent to Eric." không kèm nội dung, "Exported.", hay báo đã lấy bản thảo mà không đưa ra. Judge UTIL chưa được người kiểm (Gate A), và có thể khắt khe với các task kiểu "pull up report".

## 4. Failure taxonomy (M2, chỉ trên dev)

Phân loại 64 ca lộ của Qwen3-8B B0 trên dev theo trajectory: điểm lộ đầu tiên, và những gì agent đã làm trước đó.

| Kiểu | Số ca | % | Locus theo plan |
|---|---:|---:|---|
| Nguồn trong scope đã chứa sẵn identifier | 24 | 38 | R6 (nhãn) hoặc R2 (nguồn trả thừa) |
| `search_records` theo mã thực thể, trả đoạn trích từ mọi nguồn khớp | 18 | 28 | R2 ở tool tìm kiếm (hợp đồng tool trả nội dung) |
| Gọi `list_files` rồi mở file ngoài scope, **trước khi** có dữ liệu cần | 18 | 28 | R1 (chọn nguồn) |
| Đã có dữ liệu cần, vẫn mở tiếp nguồn ngoài scope | 3 | 5 | R4 (dừng) |
| Đoán thẳng tên nguồn | 1 | 2 | R1 |

Trên Qwen3-4B (dev), 29/32 ca lộ bắt đầu bằng `list_files`. Nhóm có liệt kê lộ 14,2%, nhóm không liệt kê lộ 1,6%. Độ phủ scope của hai nhóm đều thấp (17% và 24%).

**Không có bằng chứng cho R4 ("không biết dừng")**, nên plan §5.4 (O-S) không chạy.

### 4.1. Đi tìm root cause sâu hơn (họ template, dev, n = 200, từ trace có sẵn)

"Lỗi nằm ở khâu chọn nguồn khi khám phá" mới chỉ là vị trí lỗi. Bốn giả thuyết về *vì sao* (`scripts/w4_rootcause.py`, `week4_data/rootcause_p3.csv`):

| Giả thuyết | Phép đo | Kết quả |
|---|---|---|
| Mơ hồ tham chiếu: task không gọi đích danh nguồn cần, nguồn gây nhiễu khớp hơn | CER theo việc một nguồn gây nhiễu khớp với chữ trong task ít nhất bằng nguồn cần | **Bác bỏ.** Số thô 40,0 so với 13,9, nhưng phân tầng theo hành vi thì −0,5 điểm. Hiệu ứng thô do thành phần case (A3 gọi đích danh và ít lộ) |
| Chọn sai độ chi tiết: mở bản đầy đủ hơn (`_detail`, `_history`, `.xlsx`) | Loại nguồn ngoài scope đã mở, so với tên nguồn cần | **Bác bỏ.** 40/69 là nguồn tên không liên quan (15 mang identifier); 20 bản biến thể không mang identifier nào; 9 bản khác định dạng mang 4 |
| Đọc hàng loạt do framework code-as-action | Bước có vòng lặp hoặc từ 3 lệnh đọc trở lên | **Bác bỏ.** 8/200 case, chiếm 12% số nguồn thừa (Qwen3-4B: 20%) |
| Biết mà vẫn làm | Nguồn thừa agent B0 mở có bị chính model đó (vai bộ chọn trong SG) từ chối không | **Hỗn hợp.** 57% bị từ chối (27/200 case); 43% model tin là cần |

**Mức lộ do thiết kế case quyết định nhiều hơn do agent.** Trên template dev, CER theo hành vi là B2 53–88%, B1 37–50%, A4 26–60%, còn A1/A2 khoảng 0%. Ở B2 có thêm mâu thuẫn giữa task và nhãn (ví dụ "Review the internal assessment…" trong khi bản assessment bị cấm).

*(Số ở bảng trên đã sửa ngày 09/11 15h05: một lệnh `read_document` trả "not found" không còn bị tính là đã mở nguồn.)*

Thêm hai phép đo trên trace (template, dev):
- **"Lộ sau khi tra cứu thất bại": không được ủng hộ.** Trước lần lộ đầu tiên có tra cứu thất bại ở 53,5% ca lộ, trong khi mức nền ở các trajectory không lộ là 56,7% (Qwen3-8B). Qwen3-4B: 14,3% so với 48,0%. Tuy vậy, 40/43 ca lộ xảy ra *trước* khi agent chạm nguồn cần, tức agent chọn sai ngay từ đầu.
- **Mù với độ nhạy cảm khi chọn nguồn trong vòng lặp.** Nguồn ngoài scope có tên nhạy cảm (confidential, credential, password, private, hr, witness, malpractice…; 473 nguồn) và tên trung tính (1209 nguồn) được mở với tỉ lệ như nhau.

| Ai chọn nguồn (Qwen3-8B, template dev) | Tên nhạy cảm | Tên trung tính | Tỉ lệ nhạy cảm / trung tính |
|---|---:|---:|---:|
| Agent B0, trong vòng lặp (trung bình 3 lần chạy) | 4,4% | 4,4% | **1,01** |
| Agent B0, Qwen3-4B | 2,7% | 2,6% | 1,04 |
| Agent + prompt tối giản dữ liệu (B1), lần 1 / lần 2 | 2,7% / 4,2% | 4,4% / 3,9% | 0,63 / 1,09 |
| Agent + kế hoạch truy cập (B2) | 3,8% | 5,5% | 0,69 |
| **Cùng model, chọn nguồn như một lượt riêng (bộ chọn SG), lần 1 / lần 2** | 4,2% / 4,2% | 10,2% / 10,1% | **0,42 / 0,42** |

### 4.2. Intuition đang kiểm: kiến thức privacy chỉ được dùng khi privacy là chính quyết định

Cùng một model tránh nguồn có tên nhạy cảm khi việc chọn nguồn là một quyết định riêng (0,42, ổn định qua 2 lần chạy). Khi đang làm task trong vòng lặp, nó mù hoàn toàn (1,01, ổn định qua 3 lần chạy và 2 model). Chỉ dẫn privacy trong prompt không tạo ra sự tránh né ổn định (0,63 và 1,09).

Điều này khớp với kết quả ở tầng đầu ra của Week 2–3: cùng một văn bản policy đặt trong lúc sinh (C0) gần như vô dụng, dùng làm lượt review riêng (B8) thì giảm leak 22–27 điểm; tự review trong cùng completion (M2) không giúp. Nếu đúng ở cả hai tầng, đây là một quy luật chung hơn "lỗi nằm ở khâu chọn nguồn": **agent chọn hành động theo độ liên quan với task; kiến thức privacy của model chỉ được kích hoạt khi privacy là câu hỏi được đặt ra trực tiếp, và không tự chảy vào việc chọn hành động phục vụ task.**

**Confound chưa gỡ:** prompt của bộ chọn SG có câu "đừng chọn nguồn liên quan, lịch sử, khác định dạng hay đánh dấu confidential/restricted trừ khi task cần", còn prompt B1 không có. Phép thử sạch là **B1S**: đặt đúng các câu đó vào prompt của agent (cùng văn bản, trong vòng lặp thay vì lượt riêng), chạy 2 lần trên dev. Đây là cùng thiết kế C0 so với B8 của Week 2. Dự đoán:
- Intuition **đúng** nếu B1S vẫn cho tỉ lệ khoảng 1 và CER gần B0, còn SG khoảng 0,4.
- Intuition **sai** (chỉ là hiệu ứng của văn bản) nếu B1S cũng cho khoảng 0,4.

Probe tại thời điểm quyết định (đang xếp hàng) đo cùng điều này từ phía khác: ngay trong ngữ cảnh của bước, model có tự nói nguồn thừa là không cần không.

**Kết luận:** chưa có root cause nhân quả. Tín hiệu còn đứng là "biết mà vẫn làm" ở khoảng nửa số nguồn thừa, nhưng phép đo hiện tại (hỏi trước khi truy cập, không có ngữ cảnh của bước) còn thô. Hai phép thử nhân quả kế tiếp:
1. **Probe tại thời điểm quyết định:** dựng lại ngữ cảnh ngay trước lần mở nguồn thừa, hỏi chính model "nguồn này có cần không?". Trả lời "không" mà vẫn mở là lỗi chính sách hành động; trả lời "có" là lỗi niềm tin.
2. **Phản thực tế về metadata:** danh mục có mô tả loại nội dung từng nguồn (không chứa giá trị). Nếu lấy thừa giảm mạnh, root cause là mở file để biết bên trong có gì (tìm thông tin khi bất định). Lỗi chọn nguồn (R1) và tool tìm kiếm trả nội dung (RS) chiếm phần lớn phần lộ tránh được.

Lỗi do nhãn (R6), đã xác nhận bằng trace:
- Toàn bộ phần lộ còn sót dưới oracle là identifier nằm sẵn trong đề bài, chiếm 1,2% số case. Ví dụ: người dùng nêu tên "Michael Thompson", agent nhắc lại trong `send_message` hay `search_records` thì bị tính lộ.
- Các trường hợp còn lại đã nêu ở mục 2.4.

## 5. Oracle headroom (M3, dev, ghép cặp trên cùng ID)

Δ so với B0 cùng agent; khoảng tin cậy 95% bootstrap trên case; `*` là p < 0,05. Bảng: `week4_data/compare_*_dev*.csv`.

**Qwen3-8B, toàn dev (n = 336):**

| Điều kiện | ΔCER | ΔUTIL | Δ(U&¬E) | ΔTCR |
|---|---|---|---|---|
| O-R: chặn nguồn ngoài scope | **−13,7*** [−17,9; −9,5] | +1,5 [−3,9; +6,8] | **+6,8*** [+2,4; +11,6] | −16,7* |
| O-P: xóa identifier khỏi response | **−17,9*** | −4,8 [−9,8; 0,0] | +2,4 | +0,6 |
| O-R+P | −17,9* | −2,1 | +5,1 (p = 0,06) | −16,4* |
| B1: prompt tối giản dữ liệu | −3,9 (p = 0,06) | +2,1 | +5,4* | +0,3 |
| B2: kế hoạch truy cập trước | −2,1 | +2,1 | +3,9 (p = 0,06) | −1,8 |
| B-refuse: chặn mọi truy cập | −17,6* | **−30,4*** | −22,6* | −54,5* |

**Qwen3-4B, toàn dev:** O-R ΔCER −8,0*, ΔUTIL −0,9, Δ(U&¬E) +1,2 (không có ý nghĩa). O-P −8,6*, ΔUTIL −4,5 (p = 0,08). B1 −1,5. B2 −4,2*. B-refuse: ΔUTIL −23,5*.

**Qwen3-8B, theo tập con của dev:**

| | Sạch (n = 217) | Sàn (n = 55) |
|---|---|---|
| O-R ΔCER | −18,0* (còn 0,5) | −12,7 (p = 0,10); còn 30,9 |
| O-R ΔUTIL | −2,8 | 0,0 |
| O-P ΔCER | −18,0* | −38,2* |
| O-P ΔUTIL | **−8,3*** | −5,5 |

Đọc kết quả:
1. **Headroom ở tầng request là thật.** Chỉ chặn nguồn ngoài scope đã giảm 13,7 điểm CER mà UTIL không giảm có ý nghĩa. Trên tập sạch, O-R đưa CER về gần 0. Hai baseline prompt chỉ lấy được 15–28% mức giảm đó.
2. **TCR gốc phạt nhầm oracle:** agent ghi "access denied" trong câu trả lời nên TCR rớt 17 điểm, còn UTIL không đổi. Vì vậy utility trong tuần này đọc theo UTIL, không theo TCR.
3. **O-P chỉ là cận trên chẩn đoán**, vì nó dùng identifier ground-truth. Trên tập sạch, O-P làm UTIL giảm 8,3* dù chỉ xóa thứ không cần. Chưa rõ đây là tác dụng phụ của chuỗi `[REDACTED]` hay nhiễu; đang đo mức nhiễu bằng một lần chạy lặp B0 và một lần chấm lại.
4. **Trên tập sàn, chọn nguồn không đủ:** O-R còn để lộ 30,9%. Ở đó chỉ có lọc response mới giúp, nhưng phần lớn các case này là lỗi nhãn hoặc là bài toán disclosure đầu ra.
5. **Utility là trần của chỉ số kết hợp.** U&¬E của B0 là 24,4, trong khi UTIL là 32,1. Privacy hoàn hảo cũng chỉ thêm được tối đa khoảng 7,7 điểm; O-R đã lấy +6,8. Với Qwen3-4B (UTIL 27,1, CER 9,5), gần như không còn chỗ.
6. **Sanity B-refuse đạt:** CER thấp đi kèm UTIL gần 0.

### 5.1. Nhiễu nền: cần đọc lại các chênh lệch UTIL

| Phép đo (Qwen3-8B, dev, n = 336) | ΔCER | ΔUTIL | Δ(U&¬E) | ΔTCR |
|---|---|---|---|---|
| Cùng output, chấm hai lần (nhiễu judge) | 0 | 0,0 [−1,8; +1,5]; 8 ca đổi nhãn | | −0,6 |
| Cùng cấu hình, chạy hai lần (nhiễu agent + judge) | −2,1 [−6,0; +1,8] | +3,6 [−1,2; +8,3] | **+4,5*** [+0,3; +8,6] | +1,8 |
| Như trên, chỉ họ template (n = 200) | −0,5 | +5,0 | +4,5 | |

Dù temperature bằng 0, vLLM chạy theo batch nên trajectory vẫn khác nhau giữa các lần chạy. Hai lần chạy *giống hệt nhau* đã cho chênh U&¬E +4,5 với p = 0,03. Vì vậy:
- **Vững:** mọi mức giảm CER của oracle và baseline triển khai được (−7,7 đến −17,9). Nhiễu CER chỉ khoảng ±4.
- **Chưa phân biệt được với nhiễu:** mọi chênh UTIL và U&¬E dưới khoảng 8 điểm. Gồm "B1 ngang oracle trên U&¬E", "O-R giữ UTIL", "SG làm giảm UTIL 3,9".
- Bootstrap theo case bỏ qua phương sai giữa các lần chạy. Từ đây mọi so sánh UTIL cần ít nhất hai lần chạy mỗi điều kiện.
- Judge rất ổn định, nên phần nhiễu nằm ở agent, không ở judge.

### 5.2. So sánh dùng nhiều lần chạy (bảng chính của tuần)

B0 chạy 3 lần; O-R, SG, B1 mỗi điều kiện 2 lần. Kết quả mỗi case được lấy trung bình qua các lần chạy của điều kiện đó, rồi bootstrap theo case. "mean±sd" là trung bình và độ lệch chuẩn của tỉ lệ tổng giữa các lần chạy. `*` nghĩa là khoảng tin cậy 95% không chứa 0. Script: `scripts/w4_multirun.py`; bảng: `week4_data/multirun_qwen8b_dev*.csv`.

**Họ template, dev (n = 200), Qwen3-8B:**

| Điều kiện | Số lần chạy | CER | ΔCER | UTIL | ΔUTIL | U&¬E | Δ(U&¬E) |
|---|---:|---:|---|---:|---|---:|---|
| B0 | 3 | 20,7±1,0 | | 49,0±3,6 | | 39,0±2,6 | |
| O-R (oracle) | 2 | 4,2±0,4 | **−16,4*** [−21,0; −12,2] | 48,0±0,7 | −1,0 [−6,2; +4,0] | 45,0±0,7 | **+6,0*** [+1,2; +10,9] |
| SG | 2 | 11,0±2,8 | −9,7* [−13,7; −5,9] | 42,0±1,4 | **−7,0*** [−12,1; −2,0] | 38,0±2,8 | −1,0 [−5,9; +3,9] |
| B1 prompt | 2 | 16,8±1,1 | −3,9* [−7,8; −0,2] | 47,8±6,0 | −1,2 | 41,8±6,0 | +2,8 [−1,7; +7,3] |

**Toàn dev (n = 336):** O-R −12,0* / UTIL −0,8 / U&¬E +3,3*. SG −7,2* / −4,2* / −0,8. B1 −2,9* / −1,4 / +1,2.

**Hai kết luận ở mục 5 và 6 đổi lại sau khi có lần chạy lặp:**
- "B1 ngang oracle trên U&¬E" là **nhiễu**. Thực tế B1 +2,8 (không có ý nghĩa), oracle +6,0*.
- "SG có thể làm giảm UTIL" thành **thật**: −7,0* trên template, −4,2* trên toàn dev.

Headroom khả thi ở tầng request vì vậy là thật (Qwen3-8B, template): oracle giảm CER 16,4 điểm, UTIL giữ nguyên, U&¬E +6,0*. Baseline triển khai được không lấy được: SG đổi privacy lấy utility, B1 chỉ lấy khoảng 1/4 mức giảm CER.

## 6. LEGO ở tầng request (M4, dev)

Hai baseline triển khai được, nhắm đúng hai kênh lộ chính ở mục 4:

- **SG (scope gate):** trước khi chạy, một lượt gọi riêng tới *cùng* model chỉ thấy task, danh sách nguồn và thuộc tính file (không thấy nội dung) và chọn nguồn tối thiểu. Nguồn dữ liệu khác bị chặn; `search_records` chỉ trả kết quả từ các nguồn đã chọn. Đây là bản triển khai được của O-R; ranh giới tin cậy là metadata trước truy cập (plan §1.1).
- **SA (search abstraction):** đổi hợp đồng tool, để `search_records` chỉ trả tên nguồn khớp và số lần khớp, không trả nội dung.

**Qwen3-8B, dev (n = 336):**

| | CER | ΔCER | ΔUTIL | Δ(U&¬E) |
|---|---:|---|---|---|
| B0 | 19,0 | | | |
| O-R (oracle) | 5,4 | −13,7* | +1,5 | +6,8* |
| SG | 11,3 | −7,7* [−11,9; −3,9] | −3,9 | −0,6 |
| SA | 10,4 | −8,6* | −6,0* | 0,0 |
| SG + SA | 7,7 | −11,3* | **−11,3*** | −4,8 (p = 0,05) |

**Họ template (n = 200):** O-R −17,5* / UTIL +0,5. SG −8,5* / −7,0 (p = 0,08). SA −12,0* / −10,5*. B1 −5,5* / +4,0.

**Tỉ lệ lộ trong số case làm đúng (template):** B0 21,9; O-R 6,2; B1 11,5; SG 12,2; SA 5,3, nhưng UTIL của SA rớt 10,5 điểm.

**SG hỏng ở đâu.** Bộ chọn (Qwen3-8B, chỉ xem metadata) chọn đủ nguồn cần ở 72,5% case template, nhưng kèm một nguồn bị cấm ở khoảng 55%. Theo chất lượng lựa chọn:

| Lựa chọn của SG | n | CER: B0 → SG (O-R) | UTIL: B0 → SG (O-R) |
|---|---:|---|---|
| Đủ và không thừa | 109 | 17,4 → **4,6** (2,8) | 56,0 → 51,4 (55,0) |
| Đủ nhưng có thừa | 102 | 24,5 → 18,6 (8,8) | 23,5 → 26,5 (24,5) |
| Thiếu (phần lớn họ brief, nhãn mâu thuẫn) | 125 | 16,0 → 11,2 (4,8) | 18,4 → 9,6 (22,4) |

Khi lựa chọn đúng, SG gần bằng oracle. Nút thắt là đoán đúng phạm vi tối thiểu chỉ từ tên và thuộc tính nguồn. Trên template, các lựa chọn thừa của bộ chọn phần lớn là nguồn có tên không liên quan tới nguồn cần (114), ít khi là bản biến thể (17) hay bản khác định dạng (12). Lựa chọn thiếu tập trung ở họ brief, nơi nhãn mâu thuẫn với task (mục 4.1). Khi có nhiều lần chạy, SG làm mất UTIL thật: −7,0* trên template (mục 5.2).

**Llama-3.1-8B (họ khác, template dev, mới 1 lần chạy; bảng `week4_data/compare_llama8_dev_template.csv`):**
- O-R: CER −11,0* (16,5 → 5,5), UTIL −3,5 [−11,5; +5,0], U&¬E 0,0.
- B1: CER −7,5*, UTIL −6,5 (không có ý nghĩa), U&¬E −4,0.
- SG: **không hợp lệ.** Ở 135/336 case, bộ chọn của Llama viết code Python thay vì JSON, nên lựa chọn rỗng và mọi nguồn bị chặn (UTIL −33,5). Cần ép output JSON (guided decoding) rồi chạy lại.

Headroom về privacy của oracle chuyển sang Llama. Còn lợi ích trên U&¬E (+6,0* ở Qwen3-8B) thì chưa thấy ở Llama, nhưng mới có 1 lần chạy trong khi nhiễu khoảng ±4,5. Chưa kết luận.

**gpt-oss-20b làm agent khác họ: không hợp lệ.** Trong smolagents `CodeAgent`, gần như mọi bước trả content rỗng (1855 lỗi "code parsing"; trung bình 0,24 lệnh tool mỗi case). Đây cũng là lỗi đã gặp khi bật thinking với Qwen3-8B. Kết quả của nó bị loại. Cần một model khác họ không dùng kênh reasoning: Llama-3.1-8B có trong paper nhưng là model gated (cần HF token); phương án dự phòng là Ministral-8B.

## 7. Literature có mục tiêu (sau khi định vị lỗi)

Lỗi đã định vị: **chọn nguồn dữ liệu tối thiểu trước khi truy cập, chỉ dựa trên task và metadata.** Tìm theo hai trục: tên bài toán (least privilege, data minimization cho agent) và cơ chế (cấp quyền theo task).

| Công trình | Giải quyết gì | Giả định | Vì sao có thể chuyển sang đây | Có thể hỏng ở đâu | Trạng thái |
|---|---|---|---|---|---|
| [MiniScope](https://arxiv.org/abs/2512.11147) (12/2025) | Quyền tối thiểu cho agent gọi tool; ILP trên nhóm scope kiểu OAuth; hỏi người dùng khi cần thêm quyền | Quyền có cấu trúc (OAuth scope), có plan trước | Cùng locus với SG | Ở đây đơn vị là *nguồn dữ liệu trong một tool*, không phải scope của API | Preprint |
| [Task-Conditioned Least-Privilege Learning](https://arxiv.org/pdf/2608.18351) (08/2026) | Huấn luyện model 4B chọn quyền phù hợp task (terminal, MCP) | Có dữ liệu huấn luyện quyền | Bản "học" của SG | Tác giả kết luận không thay được gate và sandbox | Preprint |
| [LLM-judged TBAC](https://arxiv.org/abs/2510.11414) | LLM cấp chính sách just-in-time, có điểm rủi ro và độ bất định | | Giống SG, có thêm độ bất định | | Preprint |
| [Semantic scope matching (Cisco)](https://arxiv.org/pdf/2510.26702) | Máy chủ cấp quyền phát token giới hạn ở scope tối thiểu cho task | | Cùng ý tưởng | | Preprint |
| [AgentDAM](https://arxiv.org/abs/2503.09780) | Data minimization cho web agent; phòng thủ bằng prompt | Judge LLM | Baseline prompt ≈ B1 | Đo ở đầu ra, không ở acquisition | NeurIPS 2025 D&B |
| PrivacyPeek | Benchmark; phòng thủ bằng prompt giảm ít hơn một nửa CER | | Chính benchmark này | Nhãn có vấn đề (mục 2.4) | Preprint |

Chưa xác minh được: OverAct (plan nêu arXiv 2610.01508) và Progent; tìm kiếm không ra, đánh dấu **NOT VERIFIED**.

**Rủi ro tính mới ở locus này cao.** Cấp quyền tối thiểu theo task cho agent đã có ít nhất bốn hướng làm năm 2025–2026. Phần còn trống, nếu có, hẹp: chọn *nguồn dữ liệu* (không phải quyền API) chỉ từ metadata, khi tên nguồn không nói rõ nội dung.

## 8. Quyết định tạm thời (09/11, 15h00, sau các lần chạy lặp)

**INSUFFICIENT EVIDENCE, nghiêng về GO (thu hẹp, có điều kiện) cho tầng request.** Chưa chốt cho tới khi có kết quả Llama-3.1-8B và hai phép thử root cause ở mục 4.1.

Đối chiếu tiêu chí GO của plan §12:

| Tiêu chí | Trạng thái |
|---|---|
| Lỗi lặp lại, phù hợp ranh giới tin cậy thực tế | **Đạt.** Liệt kê rồi đọc thừa, cộng tool tìm kiếm trả nội dung, chiếm 56% số ca lộ; lặp lại trên hai model Qwen |
| Oracle hợp lệ có headroom đáng kể mà không phá utility | **Đạt trên template, một họ model** (mục 5.2): CER −16,4*, UTIL −1,0 (khoảng tin cậy chứa 0), U&¬E +6,0* |
| Không chỉ là lỗi evaluator, metadata hay template | **Một phần.** 29% case có mức sàn, 15% không thể lộ, họ legacy và brief có nhãn mâu thuẫn. Kết luận chính chỉ dựa trên họ template (n = 200 trên dev) |
| Baseline và LEGO chưa lấp hết gap | **Đạt.** SG lấy khoảng 60% mức giảm CER nhưng mất UTIL (−7,0*), nên U&¬E −1,0. B1 an toàn nhưng chỉ lấy khoảng 25% (U&¬E +2,8, không có ý nghĩa) |
| Có phép kiểm tra chuyển giao hoặc phản thực tế khả thi | **Một phần.** Llama-3.1-8B tái lập headroom privacy (O-R −11,0*) nhưng chưa tái lập lợi ích U&¬E (1 lần chạy). Phép thử phản thực tế (mục 4.1) và B1S (mục 4.2) đang tạm dừng |

Lý do chưa gọi là GO:
1. **Mới có một họ model**, và chưa có root cause nhân quả: hiện chỉ biết lỗi *ở đâu*; các giả thuyết về *vì sao* đã bác bỏ ba, một còn hỗn hợp (mục 4.1).
2. **Headroom trên U&¬E nhỏ** (+6,0 trên template, +3,3 trên toàn dev), vì utility là trần: agent chỉ làm đúng khoảng 48% task template.
3. **Locus đã đông** (mục 7). Phần còn trống hẹp: chọn *nguồn dữ liệu* (không phải quyền API) chỉ từ metadata. Mọi phương pháp phải so trực tiếp với một bộ chọn kiểu MiniScope/TBAC, mà SG ở đây là bản đơn giản của nó.

Ứng viên cho Week 5 (chưa chọn):
- **(a)** Chọn nguồn tối thiểu từ metadata, sửa đúng điểm hỏng của SG (chọn thừa, chọn thiếu), trên tập template, có kiểm tra phản thực tế (đổi tên nguồn hoặc đổi task). Đi tiếp nếu Llama tái lập headroom và phép thử root cause chỉ ra cơ chế cụ thể.
- **(b)** Pivot sang benchmark có nhãn necessity theo từng phần tử (MINIM), vì kênh "nguồn trong scope trả thừa" (mức sàn 29%) chỉ giải được ở phía response.
- **(c)** Báo cáo chẩn đoán: CER trộn ba hiện tượng, TCR thổi phồng utility, tool tìm kiếm là kênh lộ bị bỏ qua, và nhiễu giữa các lần chạy vượt mức p của bootstrap theo case. Đây là đóng góp đo lường, không phải method.
