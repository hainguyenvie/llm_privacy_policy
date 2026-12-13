# Week 7 Report — Chẩn đoán frontier privacy–utility của suy luận y tế bảo vệ privacy (PrivacyRestore / Pri-DDXPlus)

> **Trạng thái (15/11/2026, 11h30):** vòng chẩn đoán ngắn (mục 6) **xong** trên Pri-DDXPlus và Pri-NLICE; Pri-SLJA chỉ kiểm bằng CPU. Không còn job nào chạy; gpu-node rảnh. Tổng hợp và đề xuất ở **mục 6.5**, chờ bạn chốt.
> - **Leakage:** payload steering không có vùng khả thi, trên cả hai bộ.
> - **Tín hiệu khả quan:** chỉ che chữ + lộ 1 span do LEARN chọn cho utility bằng hoặc hơn PrivacyRestore.
> - **Vấn đề benchmark:** naive Bayes cục bộ không lộ gì đạt 93–100% trên cả ba bộ.

## 1. Kết luận ngắn

**Sau E0–E1 (15/11 06h40; số trong mục 4, quyết định trong mục 5):**

1. **Reproduce đạt** bằng vector của tác giả: MC1 62,69 so với 62,97 trong paper. NP và NR khớp paper đến hai chữ số thập phân.
2. **Ở ε = 75 (paper), utility *trung bình* gần bằng NP:** −2,19 [−5,16; +0,52] trên toàn bộ test. Noise chỉ tốn 1–4 điểm.
   - Nhưng 496/1.549 ca đổi quyết định (265 NP đúng / PR sai, 231 ngược lại).
   - Phần đổi này *có thể* là chỗ cho selective restoration. Headroom thực tế chỉ biết được khi so với một selector không biết nhãn (mục 6).
3. **Đường noise–utility theo ε danh nghĩa rất dốc** (xác nhận trên B). ε = 30 mất ~6–9 điểm; ε = 20 mất ~21; ε = 10 kém NR 14–17 điểm và rơi dưới mức ngẫu nhiên. Phần dưới mức ngẫu nhiên là do cách chấm MC (cộng log-prob, không chuẩn hóa độ dài) ưu tiên đáp án ngắn khi mô hình bị noise phá hỏng.
   - **Đây chưa phải đường privacy leakage–utility.** ε ở code chính thức là noise vô hướng cộng phía server, không gắn với lượng rò rỉ qua interface. Leakage theo đúng threat model được đo ở mục 6.1.
4. **Can thiệp lúc suy luận đã thử:**
   - Trả lại 1 span ngẫu nhiên dạng chữ lên trên steering không giúp có ý nghĩa (+1,9 / +2,2, CI chứa 0). Vì vậy cũng không có cơ sở mặc định rằng một loop hỏi nhiều vòng sẽ giúp.
   - Chọn đúng span (oracle dùng nhãn) giúp +12–16 điểm ở cùng ngân sách. Đây là headroom lớn nhất *trong các can thiệp đã thử*, không phải duy nhất. Adaptive steering, cải thiện representation, chọn khi nào dùng restoration và các dạng abstraction khác chưa được đánh giá.
   - Server đoán được ca nào sắp sai (AUROC ~0,74). Hỏi thêm theo độ bất định thắng hỏi ngẫu nhiên +1,8 [+0,5; +3,2] trên B, hiệu ứng nhỏ.
5. **Phần lớn lỗi của PrivacyRestore do steering, không do noise.** Bỏ noise chỉ sửa 6–20% số ca NP đúng / PR sai.

**Sau vòng chẩn đoán ngắn (15/11 11h30; chi tiết mục 6):**

6. **Giao thức client mà paper mô tả không cho utility** với vector của tác giả: bằng NR trên cả DDX và NLICE. Utility của paper đến từ đường test, nơi code gửi tên span cho server. Payload theo từng head có noise đúng số chiều chỉ hơn NR khi attacker (biết vector) đã đúng nguyên tập loại span ở 61–100% số ca. Kết luận: không có vùng utility–privacy khả thi.
7. **Một chính sách lộ có chọn lọc học được** (chỉ che chữ, lộ 1 span) **đạt utility bằng hoặc hơn PrivacyRestore**: DDX B +4,7 [+0,9; +8,5], NLICE B −1,1 [−6,9; +4,7]. Nó lộ ít hơn hẳn. Nhưng ở DDX nó dựa vào span nhạy cảm cao, và việc chọn span là một kênh rò rỉ chưa tính.
8. **Cả ba benchmark của PrivacyRestore giải được ở client bằng naive Bayes, không lộ gì:** 100% DDX, 98,3% NLICE, 93,0% SLJA. Benchmark không đo được giá trị của suy luận LLM có bảo vệ privacy.

**M0 (14/11, trước khi có số chạy; vẫn đúng, để tham khảo):**

1. **Dev chính thức nằm trọn trong test.** Cả 309 ca dev của Pri-DDXPlus và 130 ca dev của Pri-NLICE đều có nguyên văn trong test. Paper chọn K (số head) trên dev theo MC2, tức là đã chọn siêu tham số trên test. Mình tách split riêng từ train (mục 2.4).
2. **Code đánh giá chính thức không thực thi cơ chế privacy mà paper mô tả** (đọc code, chờ xác nhận bằng chạy thật ở E0):
   - noise dχ được cộng *phía server*, sau khi hook của server đã nhận danh sách span bị che ở dạng chữ;
   - số chiều của noise lấy theo chiều batch (= 1), nên noise chỉ là một số vô hướng cỡ 1/ε ≈ 0,013, không phải vector 22.400 chiều như phân tích ở paper;
   - đường train dùng meta vector chuẩn hóa toàn cục; đường test chuẩn hóa riêng từng head, tức là khác giao thức lúc train.
3. **Privacy được định nghĩa theo *loại* span, không theo ca.** 149 loại triệu chứng/tiền sử luôn bị che. Ở Pri-NLICE, 81% ca test không còn bằng chứng lâm sàng nào trong câu gửi lên server; toàn bộ thông tin chẩn đoán đi qua restoration vector.
4. **Rủi ro privacy ở interface chưa được đo:** server tự train restoration vector của từng loại span. Nếu noise gần bằng 0, server có thể giải ngược meta vector ra tập loại span bị che. Đây là phép audit đầu tiên của E2.
5. **Có restoration vectors đã train (sửa lại 15/11):** repo của tác giả `wjw136/PrivacyRestore` có commit `458f394` (10/12/2025, "add released vectors") với link Baidu Netdisk gồm `Data_privacy_ddx.tar.gz` (15,9 MB), `Data_privacy_nlice.tar.gz` (6,4 MB), `Data_privacy_slja.tar.gz` (13,7 MB). Bản `ZeroNLP` @`099ee08` mình clone lúc đầu thiếu hai commit này, nên trước đó ghi nhầm là không có. Code và dữ liệu của hai repo giống hệt. File mức nhạy cảm (`sym2level` / `symptom_antecedent`) vẫn không có; mình dựng lại từ mask đã công bố (khớp 5.901/5.901 dòng train).

## 2. M0 — Readiness: nguồn, dữ liệu, nhãn, code

### 2.1. Phiên bản và nguồn

| Thành phần | Phiên bản | Ghi chú |
|---|---|---|
| Code + dữ liệu | `ZeroNLP/PrivacyRestore` @`099ee08` (27/05/2025); repo tác giả `wjw136/PrivacyRestore` @`458f394` (10/12/2025) | Code và dữ liệu giống hệt nhau. Bản `wjw136` thêm `requirements.txt` (torch 2.4.0, transformers 4.44.2, peft 0.12.0) và link vector đã train. Không có file license. Clone ở `external/PrivacyRestore` và `external/wjw136/PrivacyRestore` |
| Paper | arXiv 2406.01394 v5 (ACL 2025) | Số liệu đối chiếu lấy từ Table 1 |
| LLM phía server | Llama-2-7b-chat-hf (paper App. L.3) | Repo `meta-llama` bị gate với token của mình. Trọng số tải từ `NousResearch/Llama-2-7b-chat-hf`; **sha256 của 2 shard, file index và `tokenizer.model` trùng với bản chính thức** (kiểm qua metadata LFS của repo chính thức). `config.json`, `generation_config.json` được dựng lại sao cho git blob hash trùng bản chính thức. `tokenizer_config.json` lấy từ TheBloke, không trùng byte (bản chính thức có `chat_template`, code không dùng) |
| Model phụ phía client | `google-bert/bert-base-uncased` @`86b5e09` | Dùng attention để tính trọng số từng span (AWA) |
| Môi trường | `requirements/pr.txt`: torch 2.1.2 (cu121), transformers 4.36.2, baukit @`9d51abd` | Chọn theo API mà code dùng (bản 12/2023), trước khi biết repo `wjw136` có `requirements.txt` (torch 2.4.0, transformers 4.44.2). Có thể lệch số học nhỏ; nếu reproduce lệch thì dựng thêm env theo file của tác giả |
| Siêu tham số | `sh/prepare.sh`, `sh/train.sh`, `Training/config/*.json` | K = 175, ε = 75, level 2, 5 epoch, eval 64 mẫu mỗi 1024 bước, tích lũy gradient 4, lr 1e-4 |

**Số đối chiếu (paper Table 1, Pri-DDXPlus, 3 run):**

| Điều kiện | MC1 | MC2 | ROUGE-L | LLM-J |
|---|---:|---:|---:|---:|
| No Protection (cận trên) | 64,88 | 61,48 | 100 | 5,58 |
| No Restoration (cận dưới) | 33,57 | 32,49 | 25,19 | 3,21 |
| dχ-privacy trên span | 44,71 | 42,36 | 29,17 | 3,31 |
| PrivacyRestore | 62,97 | 60,19 | 27,24 | 4,47 |

Pri-NLICE: No Protection 80,30 / No Restoration 27,07 / PrivacyRestore 62,23 (MC1).

### 2.2. Dữ liệu (audit tự động: [week7_data/data_audit.json](week7_data/data_audit.json), `scripts/w7_data_audit.py`)

| | Pri-DDXPlus train | dev | test | Pri-NLICE train | dev | test |
|---|---:|---:|---:|---:|---:|---:|
| Số ca | 5.901 | 309 | 1.549 | 3.282 | 130 | 650 |
| Số chẩn đoán | 49 | 12 | 16 | 47 | 24 | 33 |
| Chẩn đoán phổ biến nhất | 5,8% | 43,4% | 38,9% (Cluster headache) | 20,2% | 17,7% | 17,5% |
| Span bị che / ca (TB) | 6,0 | 5,4 | 5,8 | 4,6 | 4,2 | 4,2 |
| Bằng chứng còn lại / ca (TB) | 1,2 | 2,0 | 1,8 | 0,45 | 0,21 | 0,21 |
| Ca không còn bằng chứng nào | 27% | 21% | 25% | 61% | 81% | 81% |
| Số loại span bị che | 149 | 60 | 78 | 64 | 58 | 64 |

- **Khớp với paper Table 5** về số ca và số loại span (DDXPlus 5.901 / 309 / 1.549; 149 / 60 / 78).
- **Dev ⊂ test:** 309/309 (DDXPlus) và 130/130 (NLICE) ca dev trùng nguyên văn một ca test.
- **Trùng lặp train–test:** ở NLICE, 507/650 ca test có cùng tập triệu chứng và cùng chẩn đoán với một ca train (65/650 trùng cả tuổi và giới). Ở DDXPlus là 77/1.549. Restoration vectors train trên train nên có thể "nhớ" các tổ hợp này ở NLICE.
- **Phân phối test lệch mạnh:** 4 chẩn đoán (Cluster headache, Sarcoidosis, Acute dystonic reactions, Acute otitis media) chiếm 89% test DDXPlus, trong khi train trải đều 49 chẩn đoán. Accuracy trên test vì vậy chủ yếu phản ánh 4 lớp này; sẽ báo thêm macro-F1 / theo lớp.
- **Câu hỏi 4 lựa chọn:** đáp án đúng luôn nằm trong `options`; vị trí đáp án cân bằng (DDXPlus test 402/373/389/385). Cơ hội ngẫu nhiên là 25%.
- **Dữ liệu là mô phỏng:** DDXPlus là bộ bệnh nhân tổng hợp; câu hỏi là template ("A 31-year-old male has a history of … presents the symptoms of …"). Không phải bệnh án thật.

### 2.3. Nhãn privacy

- Theo paper App. J.1, GPT-4 chấm mức nhạy cảm của từng loại triệu chứng trên thang 5; loại có mức > 3 là span riêng tư. **Không có nhãn của người.**
- Trong dữ liệu, privacy là thuộc tính của **loại span**: 149 loại luôn bị che; chỉ "underweight" lúc che lúc không (56 ca test). Không có khái niệm "cùng triệu chứng nhưng nhạy cảm tùy ngữ cảnh".
- Hệ quả cho thiết kế: một policy theo loại span là đã khớp nhãn. Các thí nghiệm "chọn lọc theo ngữ nghĩa" (H2) phải hiểu là chọn *loại* thông tin nào được lộ ra, không phải phát hiện span.
- Có span nhạy cảm cũng là bằng chứng chẩn đoán quyết định (ví dụ "antipsychotic medication usage" cho Acute dystonic reactions). Đây chính là xung đột privacy–utility mà H1/H2 cần đo.

### 2.4. Split của Week 7 ([configs/w7_dataset_manifest.json](../configs/w7_dataset_manifest.json), `scripts/w7_prepare.py`)

Vì dev chính thức nằm trong test, mình tách từ `train_finetune.json`:
- nhóm theo chữ ký (tập bằng chứng, chẩn đoán), để hai ca gần trùng không rơi vào hai split khác nhau;
- phân tầng theo `seed_evidence` (bank được dựng theo từng loại seed);
- seed 0: **train_core 4.744 / discovery 585 / confirm 572**; không chữ ký nào của discovery/confirm có trong train_core.
- **test chính thức (1.549)** chỉ dùng một lần cho reproduce, không dùng để chọn gì.
- Hai mô hình: `pr_full` (train trên cả 5.901 ca, như paper, chỉ để reproduce trên test) và `pr_core` (train trên train_core, dùng cho mọi chẩn đoán trên discovery/confirm).
- Lưu ý: discovery/confirm trải đều 49 chẩn đoán như train, khác test (89% là 4 lớp). Kết quả trên hai bộ này không so trực tiếp với test.

### 2.4b. Cách A (quyết định 15/11): thử hypothesis bằng vector của tác giả trên hai nửa test

- Vector của tác giả được train trên cả 5.901 ca train, nên discovery/confirm (cắt từ train) không dùng được với chúng. Dữ liệu duy nhất vector này chưa thấy là test (1.549 ca; dev nằm trong test).
- Test được chia **một lần** thành nửa A (783 ca, dò và chọn) và nửa B (766 ca, chỉ để xác nhận các phép thử đã chốt). Hai nửa được nhóm theo chữ ký (tập bằng chứng, chẩn đoán), không có chữ ký nào chung, và phân tầng theo chẩn đoán: Cluster headache 301 / 301, Sarcoidosis 189 / 181, Acute dystonic reactions 120 / 120, Acute otitis media 82 / 82 (`scripts/w7_test_split.py`).
- **Quy ước so sánh:**
  - reproduce: trên toàn bộ test, so thẳng với paper Table 1;
  - hypothesis: mọi điều kiện, kể cả baseline, chấm trên cùng các ca, so theo cặp; số tuyệt đối của một nửa không đặt cạnh số của paper;
  - baseline được báo trên A, B và toàn bộ test để kiểm hai nửa có đại diện;
  - phương pháp đã chốt được chạy thêm trên toàn bộ test để so với paper (hơi lạc quan vì chứa A); kết luận chính lấy từ B.
- `pr_core` (train trên train_core) đã dừng lúc 15/11 02h25 theo quyết định này.

### 2.5. Audit code (đọc code, chưa chạy)

| # | Phát hiện | Vị trí | Ảnh hưởng |
|---|---|---|---|
| C1 | Đường test MC: hook phía server nhận `restore_evidences` (danh sách span bị che, dạng chữ), tự tổng hợp restoration vector theo từng head | `test_mc.py` → `modeling_llama.intervention_infer_mc_score` → `common_utils.lt_modulated_vector_add_new_direction` | Code đánh giá không phải giao thức client–server; muốn đo privacy ở interface phải dựng lại payload mà client thật sự gửi |
| C2 | Noise dχ: `DX_privacy.add_noise_to_embedding` lấy số chiều là `interventions.shape[0]`. Ở đường test, tensor có dạng [batch, seq, 128] nên số chiều là 1: noise là một số vô hướng ~Gamma(1, 1/75), cộng như nhau vào mọi phần tử | `dx_privacy/dx_utils.py`, `common_utils.py` | Noise gần như bằng 0. Với đúng số chiều 22.400, chuẩn kỳ vọng của noise là n/ε ≈ 299 so với tín hiệu có chuẩn 1 |
| C3 | Train dùng `client_direction` (một meta vector 22.400 chiều chuẩn hóa toàn cục, phần của mỗi head không chuẩn hóa lại); test chuẩn hóa từng head | `forward_intervention_orpo_client` và `lt_modulated_vector_add_new_direction` | Độ lớn steering lúc test khác lúc train (steering bậc hai theo vector hướng); cần đo cả hai đường |
| C4 | `base_infer_mc_score` in `input['restore_evidences']`, trong khi `input` ở đây là hàm builtin của Python, nên luôn lỗi | `modeling_llama.py` | Baseline No Protection / No Restoration không chạy được bằng code phát hành; mình chấm lại bằng đúng cách tính đó (`scripts/w7_pr_eval.py`) |
| C5 | `prepare.sh` gọi `bankTopHeads.py --mode agg`, nhưng script không có tham số `--mode` | `sh/prepare.sh` | Bỏ `--mode` khi chạy |
| C6 | `evidences2id` là `defaultdict(int)`: span không có trong danh sách sẽ âm thầm dùng vector của loại số 0 ("ptosis") | `modeling_llama.py` | Không ảnh hưởng DDXPlus (mọi span che đều có trong danh sách), nhưng là bẫy khi đổi policy |
| C7 | Lúc train, mỗi lần chấm điểm dùng noise mới cho từng lựa chọn (hook gọi noise trong mỗi forward) | `lt_modulated_vector_add_new_direction` | Không đáng kể vì noise rất nhỏ (C2) |

**Ngân sách privacy trong paper:** ε = 75 cho meta vector, tổng 150. Với metric DP, đây là ràng buộc rất lỏng (tỉ lệ xác suất tới e^150); paper không nêu lớp kề (adjacency) cho một ca bệnh. Mình không coi đây là bảo đảm hình thức, và đo rò rỉ bằng audit thực nghiệm ở interface (plan §6.2).

### 2.6. Blocker và sai khác so với bản gốc

| Hạng mục | Tình trạng | Cách xử lý |
|---|---|---|
| Restoration vectors đã train | **Có công bố** trên Baidu Netdisk (repo `wjw136`, 12/2025); tải cần đăng nhập Baidu | Đang chờ bạn tải file về. Khi có: dùng vector của tác giả để reproduce trên test (không cần train). Bản tự train `pr_full` khi đó chỉ còn là đối chứng; `pr_core` (train trên train_core) vẫn cần cho các hypothesis trên discovery/confirm |
| File mức nhạy cảm cho train | Không công bố | Dựng lại: mức 5 cho loại trong `evidences_list.pkl`, mức 1 cho loại khác; với `--level 2` mask lúc train trùng mask đã công bố ở 5.901/5.901 dòng |
| Llama-2-7b-chat | Đã được duyệt truy cập lúc 21h10 | Trọng số giữ nguyên (sha256 trùng bản gốc); toàn bộ file nhỏ (config, tokenizer) nay lấy từ `meta-llama` gốc. Tokenizer slow và fast cho cùng kết quả trên 585/585 ca discovery |
| LLM-J (GPT-4) | Không dùng API ngoài | MC1/MC2 là chỉ số chính. Nếu cần LLM-J, sẽ thay bằng gpt-oss-120b chạy local và ghi rõ là sai khác |
| Baseline dχ trên span, Paraphrase | Chưa làm | Ưu tiên sau E1 nếu cần cho Pareto |
| Train chính thức hết bộ nhớ trên L40 46 GB | Vòng lặp gốc cộng loss của 5 ví dụ (mỗi ví dụ 3 forward fp32) rồi mới backward, nên giữ khoảng 15 graph | `Training/train_llama_w7.py` (tạo bởi `scripts/w7_patch_train.py`, đổi 3 dòng): backward ngay sau mỗi ví dụ, step optimizer ở đúng các bước cũ. Gradient cộng dồn giống hệt về toán học. Bộ nhớ còn 28,5 GB, 1,15 s mỗi ví dụ |
| `bankTopHeads.py --mode agg` | Script không nhận `--mode` | Bỏ tham số này |
| Số tham số train | Code: 149 × 175 × 128 = 3,34M; paper Table 16 ghi 26M (4%) | Ghi nhận; không ảnh hưởng cách chạy |
| **`get_activations.py` làm cạn RAM của máy** (sự cố 14/11, ~19h40) | Vòng lặp gốc giữ `arr[:, -1, :]`, là *view* numpy nên vẫn giữ cả mảng (lớp × độ dài × 4096), khoảng 100 MB mỗi prompt (~1,2 TB cho 11.802 prompt). Smoke 596 prompt chỉ dùng ~63 GB nên không lộ ra. Hai run song song đã làm cạn RAM của gpu-node (251 GB, không có swap); máy treo từ ~19h40 tới 21h02 (ssh và apiserver không phản hồi). **Ảnh hưởng tới người khác:** container `kafka` của pod `cmp-dev/kafka-controller-0` bị OOM kill (đã tự khởi động lại), vài pod nền tảng restart; tất cả đã chạy lại lúc 21h04 | `get_activations_w7.py`: thêm `.copy()` cho lát cắt token cuối (giá trị giống hệt). Mọi job Week 7 chạy dưới `scripts/server/w7_memguard.sh`: tự kill nhóm process nếu RSS > 60 GB hoặc RAM trống của máy < 40 GB. Sau khi sửa, RSS của bước activation khoảng 2 GB ở prompt thứ 1.000 (trước đó ~100 GB) |

## 3. E0 — Kiểm tra khả năng reproduce

### 3.0. Kết quả reproduce chính thức (15/11, 02h48)

Vector của tác giả (`Data_privacy_ddx.tar.gz`), `test_mc.py` chính thức, toàn bộ test Pri-DDXPlus (1.549 ca), seed 50, ε = 75:

| | MC1 | MC2 |
|---|---:|---:|
| Paper Table 1 (TB 3 run) | 62,97 ± 0,00 | 60,19 ± 0,00 |
| Mình chạy lại (1 run) | **62,69** | **60,25** |
| Lệch | −0,28 | +0,06 |

**Reproduce đạt.** Khác biệt còn lại nằm trong mức lệch do môi trường (mình dùng torch 2.1.2 / transformers 4.36.2, tác giả dùng 2.4.0 / 4.44.2) và noise. Từ đây, setup này là baseline cho mọi hypothesis (mục 2.4b).

### 3.1. Smoke và kiểm tương đương (14/11, 19h)

- Chạy đủ chuỗi chính thức trên dữ liệu rất nhỏ: activation → bank (probe cho 149 loại × 1.024 head) → top-K head → train 1 epoch → `test_mc.py`. Không lỗi sau hai sửa ở mục 2.6.
- **Bộ chấm theo từng ca của mình (`scripts/w7_pr_eval.py`) trùng `test_mc.py` chính thức đến mọi chữ số** (MC1 từng ca và MC2 trung bình 0,3288885642765231 trên 6 ca smoke), với hai điều kiện:
  - chấm đáp án đúng trước rồi tới các đáp án sai, đúng thứ tự gốc. Hook chính thức rút noise mới ở *mỗi* lượt forward, nên thứ tự chấm làm đổi noise gán cho từng phương án;
  - chạy PR_off riêng một lượt, để chuỗi số ngẫu nhiên của numpy giống hệt bản gốc.
- Kết quả smoke (mô hình gần như chưa train, chỉ để kiểm code) đã cho thấy hai điều sẽ phải kiểm trên mô hình thật:
  - noise "vô hướng" của đường chính thức vẫn làm đổi kết quả ở 1/6 ca;
  - với noise đúng số chiều ở ε = 75 (giao thức client ở mục 2.5), chuẩn của meta vector gửi đi là ~300 trong khi tín hiệu có chuẩn 1, và độ chính xác về mức ngẫu nhiên.

### 3.2. Chain 1 (`scripts/server/w7_chain1.sh`): đã dừng 15/11 02h25, thay bằng cách A (mục 2.4b)

| Job | GPU | Dữ liệu train | Đánh giá sau khi train |
|---|---|---|---|
| `pr_full` | 1 | 5.901 ca (như paper) | Test chính thức, **một lần**: `test_mc.py` + bộ chấm theo ca (PR_off, NP, NR, PR_nonoise) |
| `pr_core` | 0 | train_core 4.744 ca | Discovery: PR_off; NP, NR, PR_nonoise, PRC_inf; quét noise dχ (ε = 10⁵ … 75, lưu meta vector); oracle trả lại 1–2 span dạng chữ và đối chứng ngẫu nhiên cùng ngân sách |

Bảng trên là kế hoạch ban đầu. Không job nào chạy tới bước đánh giá.

### 3.2b. Chi phí reproduce: cần bạn quyết định có đi tiếp hướng này không (14/11, 22h45)

**Train cái gì:** chỉ các restoration vector (149 loại span × 175 head × 128 chiều = 3,34M tham số); Llama-2-7B giữ nguyên. Nhưng mỗi bước vẫn phải forward + backward qua cả mô hình 7B ở fp32 (setup gốc), batch 1, 3 forward mỗi ví dụ (ORPO dương, ORPO âm, LM loss).

| Thành phần (setup gốc) | `pr_full` (5.901 ca) | `pr_core` (4.744 ca) |
|---|---:|---:|
| Train: 5 epoch × ~1,35 s/bước | ~11 h | ~9,5 h |
| Chọn checkpoint: mỗi 1.024 bước sinh 64 câu trả lời 256 token | 25 lần | 20 lần |
| — với hook gốc (~50 s/câu khi 2 job chạy song song) | ~22 h | ~18 h |
| — với hook cache (đã dùng, kết quả giống hệt, ~15 s/câu) | ~7 h | ~5,5 h |
| **Tổng hiện tại** | **~18 h** (xong ~16–17h 15/11) | **~15 h** (xong ~13–14h 15/11) |

- **Đã làm:** thay hook steering lúc chọn checkpoint bằng bản tính sẵn vector hướng một lần mỗi ca (`scripts/w7_fasthook.py`). Câu sinh ra **giống hệt bản gốc 3/3** (`scripts/w7_check_fasthook.py`), nhanh 2,6×. Không đổi gì khác.
- **Phần còn lại không giảm được nếu muốn giữ kết quả giống hệt:** fp32 forward/backward của mô hình 7B.
- **Các cách rút ngắn tiếp (đều lệch khỏi setup gốc):**

| Cách | Còn lại | Đánh đổi |
|---|---|---|
| bf16 thay fp32 | ~2× nhanh hơn | Số học lệch nhẹ; reproduce không còn "đúng y" |
| Chọn checkpoint ít hơn (1 lần/epoch, 16 câu) | bỏ ~6 h | Checkpoint được chọn có thể khác |
| 2–3 epoch thay vì 5 | −40–60% | Có thể chưa hội tụ như paper |
| Bỏ `pr_core`, thử hypothesis luôn trên `pr_full` + test | bỏ ~15 h GPU | Dùng test để chọn và thử, trái quy tắc của plan |

- **Chi phí mỗi vòng thử về sau:** mọi hypothesis cần *train lại* restoration vector (ví dụ đổi policy che span, đổi K, đổi cách gộp) sẽ tốn thêm ~10–15 h GPU mỗi lần. Các hypothesis chỉ đổi lúc suy luận (mức ε, trả lại span dạng chữ, oracle, cách chọn span) thì rẻ, ~5–30 phút mỗi điều kiện trên discovery.
- **Đề xuất của mình:** chạy hết lần này (đã chạy qua đêm), rồi giới hạn tuần 7 vào các thí nghiệm *lúc suy luận* trên một mô hình đã train. Nếu sau E1–E2 thấy headroom nằm ở phần cần train lại, đó là dấu hiệu nên cân nhắc đổi anchor rẻ hơn.

### 3.3. Audit rò rỉ: baseline từ thông tin công khai (đã có, không cần mô hình)

Câu hỏi: không cần payload nào, server đoán được bao nhiêu loại span bị che chỉ từ câu hỏi đã che (tuổi, giới, bằng chứng còn lại), và từ chính chẩn đoán mà nó trả về? Mỗi loại span có một hồi quy logistic, train trên train_core; chấm trên discovery (585 ca). R@k là tỉ lệ loại đúng trong top-k, với k = số span bị che của ca đó.

| Thông tin server có | AUROC | R@k | Đoán đúng cả tập |
|---|---:|---:|---:|
| Câu hỏi đã che | 0,928 | 0,473 | 2,9% |
| Câu hỏi đã che + chẩn đoán | 0,991 | 0,703 | 9,6% |

- **Đầu ra tự nó đã làm lộ phần lớn thông tin riêng tư:** biết chẩn đoán thì đoán được 70% loại span bị che. Lý do: DDXPlus là dữ liệu mô phỏng, triệu chứng được sinh từ hồ sơ của từng bệnh.
- Vì vậy rò rỉ *của interface* phải tính là phần vượt dòng "câu hỏi đã che + chẩn đoán" (plan §6.2, incremental leakage), không phải so với mức ngẫu nhiên.
- Trên smoke, decoder dùng restoration vector đã biết khôi phục đúng toàn bộ tập loại span ở 6/6 ca khi không có noise. Số trên mô hình thật sẽ có sau chain 1.

## 4. Cách A: kết quả theo từng ca với vector của tác giả

Mọi điều kiện đều qua đường chính thức (`scripts/w7_pr_eval.py --fasthook`): hook cache cho kết quả giống hệt bản gốc, kể cả noise (mục 3.1). Số liệu thô nằm trong `runs/w7/pr_rel_ddx/eval_*.jsonl`. Bảng được tính bằng `scripts/w7_analyze_half.py` và các đoạn tính CI ghép cặp cùng kiểu (bootstrap theo ca, 2.000 lần, seed 0).

### 4.1. Baseline theo từng ca (toàn bộ test và hai nửa)

| MC1 | Toàn bộ test (1.549) | Paper | Nửa A (783) | Nửa B (766) |
|---|---:|---:|---:|---:|
| NP: gửi nguyên văn | 64,88 | 64,88 | 61,17 | 68,67 |
| NR: chỉ gửi câu đã che | 33,57 | 33,57 | 32,31 | 34,86 |
| PR_off: PrivacyRestore, ε = 75 (như paper) | 62,69 | 62,97 | 60,03 | 65,40 |
| PR_nonoise: PrivacyRestore bỏ noise | 65,27 | — | 64,24 | 66,32 |

- **So theo cặp với NP trên toàn bộ test:**
  - NR −31,31 [−33,83; −28,92];
  - PR_off −2,19 [−5,16; +0,52];
  - PR_nonoise +0,39 [−2,52; +3,16].
- **Utility trung bình gần bằng NP:** ở mức ε của paper, PrivacyRestore không kém NP một cách có ý nghĩa. Bỏ noise thì ngang NP.
- **Nhưng từng ca đổi nhiều:** 265 ca NP đúng mà PR_off sai, và 231 ca theo chiều ngược lại. Steering không đơn thuần "khôi phục" phần bị che; nó thay đổi câu trả lời theo cách khác (xem 4.3). Đây có thể là chỗ cho selective restoration, nhưng chỉ đánh giá được bằng selector không biết nhãn (mục 6.2).
- **Hai nửa có độ khó khác nhau:** NP trên B cao hơn A 7,5 điểm, dù đã phân tầng theo chẩn đoán, vì các ca cùng chữ ký phải nằm cùng một nửa. Chỉ so theo cặp trong cùng một nửa.

### 4.2. H1: quét ε chính thức (A: dò, 13 mức; B: xác nhận, 5 mức đã chốt; cùng ca trong mỗi nửa)

Cùng đường chính thức như PR_off; chỉ đổi ε của `DX_privacy`. Mỗi ô: MC1, Δ MC1 [CI 95%] ghép cặp. Số B lưu ở [week7_data/B_eps.json](week7_data/B_eps.json).

| ε | A: MC1 | A: Δ so với ε = 75 | A: Δ so với NR | B: MC1 | B: Δ so với ε = 75 | B: Δ so với NR |
|---|---:|---:|---:|---:|---:|---:|
| ∞ (bỏ noise) | 64,24 | +4,21 [+2,6; +5,9] | | 66,32 | +0,91 [−0,4; +2,2] | |
| 300 | 64,24 | +4,21 [+2,6; +5,9] | | — | | |
| 150 | 63,86 | +3,83 [+2,0; +5,6] | | 65,54 | +0,13 [−1,3; +1,7] | |
| **75 (paper)** | **60,03** | 0 | | **65,40** | 0 | |
| 50 | 59,26 | −0,77 [−3,2; +1,8] | +26,95 [+23,6; +30,1] | 64,36 | −1,04 [−3,0; +1,0] | +29,50 [+26,4; +32,9] |
| 30 | 53,51 | −6,51 [−9,5; −3,6] | +21,20 [+17,5; +24,9] | 56,27 | −9,14 [−12,0; −6,3] | +21,41 [+17,8; +24,9] |
| 20 | 38,83 | −21,20 [−25,2; −17,1] | +6,51 [+2,2; +10,6] | 44,91 | −20,50 [−24,2; −16,6] | +10,05 [+6,1; +14,0] |
| 15 | 28,61 | −31,42 [−35,2; −27,2] | −3,70 [−7,5; +0,3] | — | | |
| 10 | 15,58 | −44,44 [−48,4; −40,2] | −16,73 [−20,3; −13,3] | 21,15 | −44,26 [−48,3; −39,8] | −13,71 [−17,4; −9,8] |
| 3 / 1 / 0,3 / 0,1 | ~16 | ~ −44 | ~ −17 | — | | |
| NP / NR (cùng ca) | 61,17 / 32,31 | | | 68,67 / 34,86 | | |

**Nhận xét (đã xác nhận trên B, trừ khi ghi khác):**
*Lưu ý phạm vi:* đây là đường **noise (ε danh nghĩa) – utility**, chưa phải đường privacy leakage–utility theo threat model. Noise chính thức là một số vô hướng cộng phía server (mục 2.5), nên ε không cho biết payload gửi đi lộ bao nhiêu. Leakage được đo riêng ở mục 6.1.

1. **Đường noise–utility rất dốc, không phải đánh đổi mượt.**
   - Từ ε = ∞ xuống 50: mất không quá ~5 điểm (A) / ~2 điểm (B).
   - ε = 30: −6,5 / −9,1. ε = 20: −21,2 / −20,5.
   - **Điểm cắt với NR nằm giữa ε = 10 và 20 ở cả hai nửa.** ε = 20 vẫn hơn NR (+6,5 / +10,1); ε = 10 kém NR (−16,7 / −13,7). Trên A, ε = 15 đã ngang NR (−3,7 [−7,5; +0,3]).
   - Dự đoán chốt ở 4.4 ghi "ε ≤ 20 tụt về NR hoặc thấp hơn" là sai ở mốc ε = 20; đúng từ ε ≤ 15 (A) và ε = 10 (cả hai).
2. **Chi phí của noise ở ε = 75 so với không noise không ổn định.** A: +4,21 [+2,6; +5,9]. B: +0,91 [−0,4; +2,2], không có ý nghĩa. Toàn bộ test: 65,27 so với 62,69 (+2,6). Kết luận an toàn: noise của paper tốn 1–4 điểm. Noise ở đây chỉ là một số vô hướng (mục 2.5, C2), nên "ε = 75" không tương ứng với bảo đảm privacy mà paper phân tích cho vector 22.400 chiều.
3. **Ở ε ≤ 10, độ chính xác (A ~16%, B 21%) thấp hơn cả đoán ngẫu nhiên (25%).** Đây là lỗi đo do cách chấm, không phải mô hình "biết mà trả lời sai":
   - mô hình bị noise phá hỏng;
   - MC chính thức cộng log-prob các token của đáp án mà không chuẩn hóa theo độ dài, nên đáp án ngắn nhất thắng. Tỉ lệ chọn phương án ngắn nhất ở ε = 10 là 66,8% (A) / 61,1% (B), ở ε = 1 là 79,3% (A); trong khi phương án đúng là ngắn nhất chỉ ở 11,2% (A);
   - với NP thì tỉ lệ chọn phương án ngắn nhất là 16,0% / 21,5%; với NR là 31,4% / 31,1%.
4. **Hệ quả:** với núm noise chính thức, không có mức ε nhỏ (≤ 10) nào cho utility hơn NR (xác nhận trên B). Điều này chưa nói gì về vùng khả thi theo leakage thật; phần đó ở mục 6.1.

### 4.3. H1/H2: trả lại span dạng chữ, oracle và ngẫu nhiên (nửa A, đủ 783 ca)

- **TXTk_rand / TXTk_orc:** trả lại k span bị che dưới dạng chữ, không steering.
  - `rand`: chọn ngẫu nhiên, seed theo id ca.
  - `orc`: chọn tham lam theo p(đáp án đúng). Đây là oracle dùng nhãn, chọn tốt nhất trong ~6 span, nên là **cận trên lạc quan**, có cả phần "chọn trúng nhiễu".
- **PRT1_sel:** trả lại 1 span như trên, phần còn lại đi qua steering (không noise). Vì vậy đối chứng đúng của PRT là PR_nonoise.
- Trung bình mỗi ca có 5,98 span bị che.
- Câu hỏi dựng lại khớp từng ký tự với câu chính thức ở hai đầu: không trả span nào = `question_mask`, trả hết = `question_init` (783/783).
- Số đầy đủ: [week7_data/A_txt_analysis.json](week7_data/A_txt_analysis.json).

| MC1 (A, 783 ca) | | Δ so với NP | Δ so với PR_nonoise |
|---|---:|---:|---:|
| NP | 61,17 | 0 | −3,07 [−6,8; +0,5] |
| NR | 32,31 | −28,86 [−32,2; −25,5] | |
| PR_off | 60,03 | −1,15 [−5,1; +2,7] | −4,21 [−5,9; −2,6] |
| PR_nonoise | 64,24 | +3,07 [−0,5; +6,8] | 0 |
| TXT1_rand | 40,10 | −21,07 [−24,1; −18,0] | |
| TXT2_rand | 46,62 | −14,56 [−17,5; −11,6] | |
| TXT1_orc | 67,18 | +6,00 [+4,0; +8,3] | +2,94 [−0,5; +6,4] |
| TXT2_orc | 69,99 | +8,81 [+6,9; +10,9] | +5,75 [+2,6; +9,1] |
| PRT1_rand | 66,16 | +4,98 [+1,3; +8,6] | +1,92 [−0,1; +4,1] |
| PRT1_orc | 77,78 | +16,60 [+13,8; +19,3] | +13,54 [+11,0; +16,1] |

**Nhận xét (A; phần xác nhận trên B ở 4.4):**
1. **Steering làm được nhiều hơn 1–2 span dạng chữ ngẫu nhiên.** PRT1_rand hơn TXT1_rand +26,1 [+23,0; +29,1]. PR_nonoise (64,2) cao hơn hẳn TXT2_rand (46,6). Như vậy restoration vector mang được phần lớn thông tin của ~6 span, không chỉ của 1–2 span.
2. **Thêm 1 span ngẫu nhiên dạng chữ lên trên steering gần như không giúp:** +1,9 [−0,1; +4,1] so với PR_nonoise. Ở 507 ca đầu là +3,2; hiệu ứng nhỏ dần khi đủ dữ liệu.
3. **Oracle vượt cả NP** (TXT1_orc +6,0; PRT1_orc +16,6). "Gửi hết" vì vậy không phải cận trên của utility trong cách chấm này. Tuy nhiên phần lớn khoảng vượt là do chọn theo nhãn: cùng ngân sách 1 span, orc hơn rand +27,1 (TXT) và +11,6 (PRT). Con số oracle chỉ là trần lý thuyết, không phải thứ triển khai được.
4. **Lỗi có thể sửa (H1):** trong 125 ca NP đúng / PR_off sai:
   - PR_nonoise chỉ đúng 20,0%, tức là phần lớn lỗi không do noise mà do chính steering;
   - PRT1_rand đúng 36,0%; PRT1_orc đúng 93,6%.

   Ngược lại, trong 116 ca NP sai / PR_off đúng, PR_nonoise vẫn đúng 96,6%. Steering sửa được một phần lỗi của NP và làm hỏng một phần khác, với cỡ gần bằng nhau.
5. **Độ bất định server tự thấy được (H4):** dùng 1 − max xác suất trong 4 phương án.
   - Đoán được ca PR_off sai với AUROC 0,732; với PR_nonoise là 0,701.
   - Policy "chỉ xin thêm 1 span ngẫu nhiên (PRT1_rand) ở q% ca bất định nhất, còn lại PR_nonoise":

     | q | 0% | 10% | 20% | 30% | 50% | 70% | 100% |
     |---|---:|---:|---:|---:|---:|---:|---:|
     | Gate theo độ bất định | 64,24 | 65,52 | 65,64 | 65,77 | 66,54 | 66,79 | 66,16 |
     | Gate ngẫu nhiên (TB 200 lần) | 64,24 | 64,43 | 64,61 | 64,83 | 65,21 | 65,58 | 66,16 |

   - Gate theo độ bất định hơn gate ngẫu nhiên khoảng 1–1,3 điểm, nhưng cả dải chỉ rộng ~2,5 điểm, vì bản thân PRT1_rand chỉ hơn PR_nonoise +1,9. Headroom cho "hỏi thêm có chọn lọc" với span ngẫu nhiên là rất nhỏ.
   - Trong các can thiệp đã thử, khoảng lớn nhất là chọn *span nào* để hỏi (rand → orc: +11,6 ở PRT1). Khoảng này dùng nhãn, nên chưa biết học được bao nhiêu (mục 6.2).

### 4.4. Phép thử đã chốt cho nửa B (chốt 15/11 05h, từ A)

Bảng dưới gồm dự đoán ghi trước khi chạy B (từ 507 ca đầu của A, để nguyên) và kết quả trên B (766 ca). Số đầy đủ: [week7_data/B_eps.json](week7_data/B_eps.json), [week7_data/B_txt_analysis.json](week7_data/B_txt_analysis.json).

| Phép thử | Dự đoán từ A (ghi 05h) | B: kết quả, Δ MC1 [CI 95%] | Kết luận |
|---|---|---|---|
| ε = 150 so với không noise | ≈ 0 | −0,78 [−2,0; +0,4] | **Xác nhận** |
| ε ≤ 20 so với NR | ≤ 0 | ε = 20: +10,05 [+6,1; +14,0]; ε = 10: −13,71 [−17,4; −9,8] | **Đúng ở ε = 10, sai ở ε = 20**: điểm cắt nằm giữa 10 và 20 |
| ε = 30 / 20 so với ε = 75 | giảm mạnh | −9,14 / −20,50 | **Xác nhận** (vách) |
| PRT1_rand so với PR_nonoise | > 0 (A: +3,2) | +2,22 [−0,4; +4,8] | **Không xác nhận** ở 95% (A đủ 783 ca cũng chỉ +1,9 [−0,1; +4,1]) |
| PRT1_rand so với TXT1_rand | > 0 lớn (A: +27) | +24,80 [+21,7; +27,9] | **Xác nhận** |
| TXT1_orc / PRT1_orc so với NP | > 0 | +6,92 [+4,4; +9,4] / +15,54 [+12,9; +18,1] | **Xác nhận** (trần oracle) |
| Gate theo độ bất định so với gate ngẫu nhiên, q = 20% | > 0 (A: +1,5) | +1,78 [+0,5; +3,2] (A đủ: +1,02 [−0,2; +2,2]) | **Xác nhận trên B**, hiệu ứng nhỏ |

Phụ thêm trên B (không chốt trước, chỉ để tham khảo):
- PR_nonoise chỉ sửa được 6,4% trong 140 ca NP đúng / PR_off sai; PRT1_orc sửa được 97,1%.
- AUROC đoán lỗi từ độ bất định: 0,737 (PR_off), 0,745 (PR_nonoise).
- Gate theo độ bất định so với gate ngẫu nhiên ở q = 50%: +2,68 [+1,4; +4,0] (A: +1,34 [+0,3; +2,4]).

B được chia theo chẵn/lẻ thành hai phần, mỗi GPU một phần (`data/w7/pri_ddxplus/chunks/`, `scripts/server/w7_chainB.sh`). Các điều kiện TXT/PRT không có noise và chọn span ngẫu nhiên theo id ca, nên việc chia không đổi kết quả nào.

## 5. Quyết định tuần 7 (bạn chốt 15/11 sáng)

**MODIFY có điều kiện.** Không pivot ngay, không train lại model, không triển khai selector mới, không commit vào interactive loop. Giữ PrivacyRestore làm benchmark anchor thêm một vòng chẩn đoán ngắn (mục 6).

**Câu hỏi chính:** có thể đạt utility cao hơn bằng một lượng thông tin riêng tư bổ sung thực sự nhỏ, theo một chính sách triển khai được (không nhờ oracle biết trước đáp án), hay không?

**Quy tắc quyết định sau vòng này:**
- Nếu leakage của interface quá lớn và không có vùng utility–privacy khả thi → chuyển sang một baseline nhẹ hơn.
- Nếu một selector không biết nhãn phục hồi được một phần đáng kể oracle gain, đồng thời privacy vẫn được bảo vệ → tín hiệu tốt để bắt đầu xây method.

**Ghi chú về các kết luận trước (sửa theo góp ý của bạn):**
- "Headroom gần 0" chỉ đúng với utility trung bình. 496 ca đổi quyết định có thể là chỗ cho selective restoration; phải so với selector không biết nhãn.
- Đường ở mục 4.2 là noise–utility theo ε danh nghĩa, không phải leakage–utility theo threat model.
- Chọn span là headroom lớn nhất trong các can thiệp đã thử, không phải duy nhất. Thêm 1 span ngẫu nhiên không giúp rõ, nên không có cơ sở mặc định rằng loop nhiều vòng sẽ giúp.

## 6. Vòng chẩn đoán ngắn (15/11, đang chạy)

Toàn bộ dùng vector của tác giả, không train lại. Mọi thứ được chọn trên nửa A và kết luận trên nửa B (mục 2.4b). Job `w7C_A` (GPU0, nửa A) và `w7C_B` (GPU1, nửa B), script `scripts/server/w7_chainC.sh`.

### 6.1. Leakage của interface (bước 1)

**Payload được tái dựng.** Code chính thức gửi tên span cho hook phía server, nên phải dựng lại thứ client sẽ gửi:
- **P-meta** (giao thức paper mô tả, `client_direction`): Z = chuẩn hóa toàn cục của nối 175 head của Σ_s w_s r_{s,h}, cộng noise dχ đúng 22.400 chiều. Độ lớn noise ~ 22.400/ε, nên ε = 75 cho noise chuẩn ~299 trên tín hiệu chuẩn 1. Utility: điều kiện `PRC_ε`.
- **P-head** (thứ tạo ra số của paper): vector hướng đơn vị của từng head, đúng như hook test chính thức dùng. Bản có privacy là client gửi P-head kèm noise dχ 22.400 chiều, server chuẩn hóa lại từng head rồi steering như bản gốc. Utility: điều kiện `PRH_ε`; kiểm `PRH_inf` trùng PR_nonoise đến ~1e-4 (smoke 2 ca).

**Attacker:** server trung thực nhưng tò mò, biết mọi restoration vector r_{s,h} (chính nó train).
- Giải mã payload bằng NNLS trên từ điển vector đã biết, và bằng matched filter theo từng head.
- So với baseline đã biết: chỉ câu đã che (PUB), câu đã che + chẩn đoán đúng (PUBDX), câu đã che + chẩn đoán server trả về.
- Attacker kết hợp (prior + giải mã) được ghép trên A và chấm trên B.
- **Rò rỉ tăng thêm của interface = attacker có payload − attacker chỉ có thông tin công khai.**

**Kết quả DDX (15/11 08h30).** Mỗi ô: B (A).
- Utility: MC1 của PRH_ε và Δ so với NR trên cùng ca, CI 95%.
- Leakage: attacker chỉ có payload; lấy decoder tốt hơn giữa NNLS và TLS.
- Script: `scripts/w7_leak_payload.py`. Dữ liệu: [week7_data/ddx_leak_payload.json](week7_data/ddx_leak_payload.json), [week7_data/ddx_payload_utility.json](week7_data/ddx_payload_utility.json).

| Payload, ε (chuẩn noise) | Utility MC1 | Δ so với NR | R@k | Đúng cả tập loại span | Đúng cả tập, + chẩn đoán đúng |
|---|---:|---:|---:|---:|---:|
| P-head, ∞ (0) = PR_nonoise | 66,32 (64,24) | +31,5 [+28,3; +34,7] | 1,000 (1,000) | 100% (100%) | 100% |
| P-head, 22.400 (1) | 66,19 (64,11) | +31,3 [+28,2; +34,6] | 1,000 | 100% (100%) | 100% |
| P-head, 4.480 (5) | 64,75 (62,58) | +29,9 [+26,8; +33,2] | 1,000 | 100% (100%) | 100% |
| P-head, 2.240 (10) | 60,97 (58,49) | +26,1 [+23,1; +29,1] | 1,000 | 99,6% (99,7%) | 100% |
| P-head, 747 (30) | 38,77 (37,55) | +3,9 [+2,6; +5,4] | 0,981 (0,977) | 88,5% (85,4%) | 95,8% (96,8%) |
| P-head, 224 (100) | 35,12 (32,82) | +0,3 [−0,9; +1,3] | 0,843 (0,835) | 50,4% (49,3%) | 82,1% (81,9%) |
| P-head, 75 (299) | — (không chạy utility) | | 0,474 (0,461) | 8,0% (6,3%) | 78,7% (67,8%) |
| **P-meta, ∞ (paper mô tả, chưa noise)** | **35,12 (32,44)** | **+0,3 [+0,0; +0,7]** | 1,000 | 100% | 100% |
| *Chỉ câu đã che (PUB)* | | | 0,453 (0,562) | 3,9% (20,8%) | |
| *Câu đã che + câu trả lời của server (PUBPRED)* | | | 0,704 (0,698) | 40,7% (44,8%) | |
| *Câu đã che + chẩn đoán đúng (PUBDX)* | | | 0,937 (0,924) | 68,1% (54,0%) | |

**Đọc kết quả:**
1. **Giao thức client mà paper mô tả không cho utility với vector của tác giả.**
   - P-meta sạch (chưa thêm noise) chỉ hơn NR +0,3 (A +0,1). Nguyên nhân: hook client dùng thẳng lát của meta vector đã chuẩn hóa toàn cục, nên steering yếu đi khoảng 1/175 lần.
   - Toàn bộ utility của paper đến từ đường test theo từng head. Ở đường này, code chính thức gửi tên span cho server, tức lộ 100% theo thiết kế.
   - Vì vậy mình bỏ phần PRC có noise (noise không thể làm nó tốt hơn) và dừng bước đó ở 08h27.
2. **Với P-head có noise đúng số chiều, không có vùng khả thi nào giữa utility và leakage trên DDX.**
   - Utility còn hơn NR rõ khi chuẩn noise ≤ 10 (ε ≥ 2.240): +26 đến +31. Ở các mức đó, attacker chỉ cần payload đã đoán đúng nguyên tập loại span ở ≥ 99,6% số ca.
   - Ở chuẩn noise 30 (ε = 747), utility chỉ còn +3,9 [+2,6; +5,4], mà attacker vẫn đúng nguyên tập ở 88,5%. Con số này so với 40,7% khi attacker chỉ có câu đã che + câu trả lời của server.
   - Khi leakage của payload tụt về gần baseline công khai (chuẩn noise 100–299), utility bằng NR.
3. **Bản thân đầu ra đã lộ rất nhiều.** Chỉ câu đã che + chẩn đoán đúng đã cho R@k 0,92–0,94 (DDXPlus là dữ liệu mô phỏng theo hồ sơ bệnh). Phần rò rỉ tăng thêm của payload nằm chủ yếu ở mức "đúng nguyên tập": 100% so với 54–68%.
4. **Giới hạn của phép đo:**
   - Threat model giả định server biết mọi r_{s,h}. Điều này đúng với thiết kế PrivacyRestore, vì server tự train vector.
   - Chỉ đo leakage ở mức loại span. Trong DDXPlus, đa số bằng chứng là có/không, nên loại span gần như bằng nội dung.
   - P-head là bản mình dựng lại: client gửi vector hướng theo từng head kèm noise đầy đủ chiều, server chuẩn hóa lại. Các thiết kế payload khác chưa được xét.
   - Attacker kết hợp dùng chẩn đoán *đúng*, nên mạnh hơn attacker thực tế.

**Theo quy tắc quyết định ở mục 5, phần leakage đã trả lời:** với payload steering của PrivacyRestore, trên DDX không có vùng nào vừa hơn NR đáng kể vừa giữ được privacy ở mức loại span. Bước 2–3 vì vậy quan trọng nhất ở baseline nhẹ hơn (chỉ che chữ, `ALL1TXT`). Kết quả ở `ALL1PRT` chủ yếu trả lời câu hỏi "chọn span học được không". NLICE sẽ cho biết kết luận này có lặp lại ngoài DDX không.

### 6.2. Oracle headroom có học được không (bước 2)

- **Dữ liệu:** `ALL1PRT` chấm *mọi* cách lộ đúng 1 span (span đó dạng chữ, phần còn lại steering, không noise) cho mọi ca test. `ALL1TXT` làm như vậy nhưng không steering, tức baseline nhẹ hơn chỉ che chữ.
- Mọi selector và oracle được tính offline trên cùng bảng này. Random được tính bằng kỳ vọng chính xác trên các span, không lấy mẫu.
- **Selector không dùng nhãn:**
  - clinical relevance từ thống kê train;
  - mức dịch chuyển phân phối chẩn đoán khi lộ span (theo P(span | chẩn đoán) từ train và phân phối server trả về);
  - giảm độ bất định của chính mô hình (cần hỏi server với từng span, nên chỉ dùng làm mốc tham chiếu, không triển khai được);
  - một bộ dự đoán lợi ích học trên A.
- **Đối chứng:** random, các baseline task-aware ở trên, oracle.
- **Vì vector của tác giả đã train trên toàn bộ train:** không dùng ca train để đánh giá selector. Selector chỉ được chỉnh trên A, kết luận trên B.

**Kết quả DDX, setting PRT (lộ 1 span + steering phần còn lại; base = PR_nonoise; 15/11 09h30).**
- Script `scripts/w7_selector.py` (Δ so với RAND, CI 95% bootstrap theo ca). Dữ liệu: [week7_data/ddx_selector.json](week7_data/ddx_selector.json).
- "bits": surprisal −log₂ P(span) của span được lộ với attacker có câu đã che (PUB) / thêm câu trả lời của server (PRED).
- HIGH: tỉ lệ span lộ thuộc mức nhạy cảm cao, theo rubric của mình (mục 6.3).

| Selector | B: MC1 | B: Δ so với RAND | B: % gain oracle | A: MC1 | bits PUB / PRED (B) | HIGH (B) |
|---|---:|---:|---:|---:|---:|---:|
| BASE (không lộ) | 66,32 | −2,09 [−3,9; −0,2] | −10% | 64,24 | 0 | — |
| RAND (kỳ vọng chính xác) | 68,41 | 0 | 0% | 65,01 | 3,02 / 2,95 | — |
| MI (clinical relevance tĩnh) | 61,88 | −6,53 [−8,5; −4,4] | −32% | 65,26 | 1,28 / 0,48 | 0% |
| SHIFT (dịch chuyển phân phối chẩn đoán) | 68,02 | −0,39 [−2,2; +1,4] | −2% | 58,11 | 2,45 / 2,77 | 8,5% |
| DISC (phân biệt 2 chẩn đoán đầu) | 68,15 | −0,26 [−2,2; +1,6] | −1% | 59,39 | 2,15 / 1,90 | 6,7% |
| CONF (độ tự tin của server, mốc tham chiếu không triển khai được) | 69,58 | +1,17 [−0,6; +2,9] | +6% | 64,37 | 3,40 / 3,35 | 35,4% |
| NBSPEC (span đặc trưng nhất cho chẩn đoán client tự suy ra) | 66,06 | −2,35 [−4,2; −0,6] | −11% | 56,19 | | 10,7% |
| **LEARN (dự đoán lợi ích, fit trên A)** | **86,29** | **+17,88 [+15,9; +19,9]** | **86%** | 79,69 (trong mẫu) | 3,61 / 3,34 | 20,9% |
| LEARN_noHIGH (cấm lộ span HIGH) | 86,03 | +17,62 [+15,7; +19,7] | 85% | 79,82 | 2,92 / 2,71 | 0% |
| LEARN_perm (đối chứng: nhãn A bị xáo) | 62,66 | −5,75 [−7,7; −3,8] | −28% | 65,26 | 2,11 / 1,62 | 18,4% |
| ORACLE (dùng nhãn) | 89,16 | +20,75 [+18,8; +22,8] | 100% | 81,99 | 3,63 / 3,45 | 25,3% |

- **Các heuristic task-aware đơn giản không hơn random** (MI, SHIFT, DISC, NBSPEC đều ≤ 0 trên B). Độ tự tin của server cũng không hơn có ý nghĩa.
- **Bộ dự đoán lợi ích học được (gradient boosting, 10 feature không dùng nhãn) lấy lại 86% gain của oracle trên B.**
  - Đối chứng xáo nhãn rơi xuống dưới random, nên tín hiệu là thật.
  - Cấm lộ span HIGH gần như không tốn utility (86,0 so với 86,3) và lộ ít bit hơn random.
  - Feature quan trọng nhất: MI 0,25, DISC 0,18, bits_pred 0,12. Các feature này đều dựa trên thống kê P(span | chẩn đoán) từ train.

**Phép kiểm baseline mạnh: một bộ phân loại tầm thường ở client giải được benchmark mà không cần lộ gì** (`scripts/w7_local_nb.py`). Mô hình là Bernoulli naive Bayes, Laplace, thống kê từ train, cùng 4 phương án như MC chính thức:

| Naive Bayes dùng | DDX: 4 phương án (A / B / toàn bộ) | DDX: 49 chẩn đoán | NLICE: 4 phương án (A / B / toàn bộ) | NLICE: 49 chẩn đoán |
|---|---:|---:|---:|---:|
| Toàn bộ bằng chứng của bệnh nhân (client, không gửi gì) | **100 / 100 / 100** | 100 | **97,6 / 99,3 / 98,3** | 88,3 |
| Chỉ bằng chứng còn lại trong câu đã che (thứ server thấy) | 87,1 / 86,6 / **86,8** | 28,4 | 36,9 / 45,3 / 40,5 | 13,8 |
| Chỉ các span bị che | 100 | | 98,0 | |
| *Llama-2 + PrivacyRestore (paper, toàn bộ test)* | *62,97* | | *62,23* | |
| *Llama-2, gửi nguyên văn (NP, paper)* | *64,88* | | *80,30* | |

**Hệ quả:**
1. **Pri-DDXPlus không đo được utility của suy luận LLM có bảo vệ privacy.**
   - Client tự trả lời đúng 100% mà không lộ gì, bằng một mô hình rẻ hơn cả BERT phụ trợ mà PrivacyRestore đã đặt ở client.
   - Ngay cả server chỉ với câu đã che (NR, không restoration) cũng đạt 86,8% nếu dùng naive Bayes thay cho Llama-2, cao hơn PrivacyRestore 24 điểm.
   - Nút thắt utility là khả năng trả lời MC của Llama-2-7b-chat, không phải lượng thông tin riêng tư.
   - 100% ở bài 49 chẩn đoán khớp với kết quả đã công bố về DDXPlus: dữ liệu mô phỏng, phân loại đơn giản đạt ~99%.
2. **Pri-SLJA (bộ pháp lý thứ ba của PrivacyRestore, chỉ kiểm bằng CPU, `scripts/w7_local_nb_slja.py`)** cũng vậy.
   - Naive Bayes chỉ dùng có/không của từng atom bằng chứng, chạy ở client, đạt 93,0% (654 ca test); chỉ phần server thấy được 73,9%.
   - Tham khảo: PPFT báo PrivacyRestore trên SLJA đạt 0,783 với Llama-3.1-8B.
   - Đáp án nằm nguyên văn trong câu đã che ở 8,3% số ca.
3. **Pri-NLICE gần như vậy:** client 98,3%. NLICE còn có trùng lặp train–test lớn (507/650 ca, mục 2.2), nên con số này lạc quan. Tuy nhiên, trên NLICE phần chữ server thấy chỉ cho 40,5%, tức là restoration có thêm giá trị so với NR ở đây.
4. **Thành công của LEARN cần được đọc trong bối cảnh này.** Feature của nó dựa trên P(span | chẩn đoán) từ train, chính là thống kê đủ để client tự chẩn đoán. "Chọn span học được" ở đây một phần là client truyền kiến thức chẩn đoán của mình cho server qua việc chọn span nào để lộ. Đây là một kênh rò rỉ riêng (selection side channel), chưa được tính vào bits.
5. **Ở setting PRT, chi phí privacy của việc lộ thêm span là thứ yếu,** vì payload steering đã lộ gần hết tập loại span (mục 6.1). Setting có nghĩa cho bước 3 là TXT (chỉ che chữ); kết quả đang chạy.

### 6.3. Privacy–utility thật (bước 3)

- Không đếm số span mà đo giá trị thông tin bị lộ:
  - surprisal của span được lộ với attacker, −log₂ P(span | thông tin attacker đã có);
  - mức tăng thành công khi attacker đoán các span còn lại sau khi biết span được lộ;
  - utility gain trên cùng các ca.
- Mức nhạy cảm gốc của paper không được công bố; file mức mình dựng lại chỉ có 2 mức (bị che / không). Phân tầng mức nhạy cảm theo loại span sẽ được ghi rõ là do mình định nghĩa.

**Rubric mức nhạy cảm (do mình định nghĩa, `tier()` trong `scripts/w7_selector.py`).** Dựa trên nhóm dữ liệu sức khỏe đặc biệt:
- **HIGH:** sức khỏe tình dục / sinh sản, HIV / STI, chất gây nghiện, tâm thần, ung thư. DDX có 24 loại, ví dụ hiv, pregnancy, intravenous drug use, depression, active cancer.
- **MED:** tiền sử khác (62 loại).
- **LOW:** triệu chứng hiện tại (64 loại).

**Kết quả DDX, setting TXT (chỉ che chữ, không payload; lộ 1 span; base = NR; 15/11 10h).**
- Đây là baseline nhẹ hơn mà mục 5 nhắc tới, và là setting duy nhất ở đây mà số bit lộ có nghĩa: không có payload nào đã lộ sẵn tập loại span.
- B (766 ca); A trong ngoặc.

| Chính sách | MC1 | Δ so với NR | bits PUB / PRED trung bình mỗi ca | Span HIGH bị lộ |
|---|---:|---:|---:|---:|
| NR (không lộ thêm) | 34,86 (32,31) | 0 | 0 | 0% |
| RAND, lộ ở mọi ca | 45,88 (40,69) | +11,0 | 3,02 / 4,40 | (~ tỉ lệ nền) |
| Heuristic tốt nhất (CONF, không triển khai được) | 43,47 (39,72) | +8,6 | 3,00 / 4,06 | 32% |
| **LEARN, lộ ở mọi ca** | **70,10 (64,62)** | **+35,2** | 4,80 / 6,24 | 58% |
| LEARN, chỉ lộ ở 30% ca bất định nhất | 48,7 (46,7) | +13,8 | **1,36** / — | |
| LEARN, chỉ lộ ở 50% ca bất định nhất | 55,0 (51,3) | +20,1 | 2,31 / — | |
| LEARN_noHIGH, lộ ở mọi ca | 56,14 (47,51) | +21,3 | 2,80 / 4,77 | 0% |
| ORACLE | 75,59 (67,18) | +40,7 | 4,08 / 5,54 | 43% |
| ORACLE_noHIGH | 62,14 (51,60) | +27,3 | 2,68 / 4,62 | 0% |
| *Client tự trả lời bằng naive Bayes* | *100* | | *0* | *0%* |
| *Server dùng naive Bayes trên câu đã che* | *86,6* | | *0* | *0%* |

**Đọc kết quả (privacy–utility thật, không đếm span):**
1. **Có một chính sách triển khai được (LEARN + gate theo độ bất định của server) cho utility cao hơn bằng lượng thông tin lộ thêm nhỏ hơn random.** Ví dụ, gate ở 30% ca: +13,8 so với NR với 1,36 bit/ca. Random lộ ở mọi ca: +11,0 với 3,02 bit/ca. Xác nhận trên B; LEARN chỉ được fit trên A.
2. **Nhưng gain lớn đi kèm span nhạy cảm và nhiều bit hơn.** LEARN lộ span HIGH ở 58% số ca (random ~ tỉ lệ nền), với 4,8 bit/ca. Cấm HIGH thì chỉ còn 34,5% gain của oracle (+10,3 so với RAND). Như vậy, ở DDX, phần lớn giá trị utility của "chọn span" nằm đúng ở các span nhạy cảm nhất.
3. **Mọi con số trên đều thấp hơn hẳn hai baseline không lộ gì:** client tự trả lời đúng 100%, và server dùng naive Bayes trên chính câu đã che đạt 86,6%. Trên Pri-DDXPlus, khoảng utility mà selector cố lấp là điểm yếu của Llama-2 khi trả lời MC, không phải thiếu thông tin.
4. **Kênh rò rỉ chưa tính:** việc *chọn* span nào để lộ (và có lộ hay không) phụ thuộc vào toàn bộ dữ liệu riêng của client, nên tự nó là một kênh truyền thông tin. Số bit ở trên chỉ tính nội dung của span được lộ.

### 6.4. Kiểm chứng ngoài Pri-DDXPlus (bước 4)

- Pri-NLICE: 650 ca test, vector của tác giả (64 loại span, 175 head).
- Dữ liệu và chia hai nửa:
  - đổi sang schema tuần 7 bằng `scripts/w7_prepare_nlice.py`; template câu hỏi khớp từng ký tự 650/650;
  - hai nửa: A 374 ca, B 276 ca, không có chữ ký chung (manifest `nlice_testA_discovery`, `nlice_testB_confirm`). Hai nửa lệch nhau vì NLICE có những nhóm ca trùng hệt nhau rất lớn.
- **E0 Pri-NLICE (15/11 10h16), `test_mc.py` chính thức, seed 50, ε = 75: MC1 61,08 / MC2 57,55, so với paper 62,23 (MC1).**
  - Lệch −1,15, cùng cỡ với DDX (−0,28), tức là reproduce đạt.
  - Bank khởi tạo là vector ngẫu nhiên. Bank chỉ dùng để khởi tạo lớp Linear, sau đó bị .pth của tác giả ghi đè.
- Các bước:
  - E0 bằng `test_mc.py` chính thức (paper: NP 80,30 / NR 27,07 / PR 62,23);
  - baseline theo từng ca;
  - payload và leakage;
  - `ALL1PRT`.

**Kết quả NLICE (15/11 11h20).** Dữ liệu: [week7_data/nlice_payload_utility.json](week7_data/nlice_payload_utility.json), [week7_data/nlice_leak_payload.json](week7_data/nlice_leak_payload.json), [week7_data/nlice_selector.json](week7_data/nlice_selector.json).

- **Baseline theo từng ca khớp paper và khớp `test_mc.py`.**
  - Toàn bộ test: NP 80,31 (paper 80,30), NR 27,08 (paper 27,07).
  - PR_off 61,08 / 57,55: bộ chấm nhanh trùng `test_mc.py` chính thức đến mọi chữ số.
  - PR_nonoise 63,23.
- **Khác DDX: NLICE có khoảng utility thật.** PR_off kém NP −19,23 [−22,8; −15,5].
- **Leakage–utility (B, 276 ca):**

| Payload, ε (chuẩn noise) | Utility MC1 | Δ so với NR | R@k (chỉ payload) | Đúng cả tập (chỉ payload) |
|---|---:|---:|---:|---:|
| P-head, ∞ = PR_nonoise | 67,75 | +37,7 | 1,000 | 100% |
| P-head, 22.400 (1) | 68,12 | +38,0 | 0,998 | 98,6% |
| P-head, 4.480 (5) | 63,41 | +33,3 | 0,982 | 90,9% |
| P-head, 2.240 (10) | 56,88 | +26,8 | 0,955 | 83,7% |
| P-head, 747 (30) | 37,32 | +7,3 [+3,6; +11,2] | 0,860 | 60,9% |
| P-head, 224 (100) | 29,35 | −0,7 | 0,558 | 9,8% |
| **P-meta, ∞ (paper mô tả)** | **30,07** | **0,00** | 1,000 | 100% |
| *PUB / PUBPRED / PUBDX* | | | 0,488 / 0,616 / 0,801 | 9,1% / 22,5% / 33,7% |

  - **Lặp lại cả hai kết quả của DDX.**
    - Giao thức paper mô tả cho utility *đúng bằng* NR.
    - P-head hơn NR rõ chỉ khi noise ≤ 30. Ở mức đó, attacker chỉ có payload đã đúng nguyên tập loại span ở 61–100% số ca, trong khi chỉ có câu đã che + câu trả lời của server là 22,5%.
    - Khi payload tụt về dưới baseline công khai (chuẩn noise 100), utility bằng NR.
- **Selector (B):**
  - **PRT:** LEARN +8,02 [+5,4; +10,8] so với RAND (47% gain của oracle; A 80%). MI +5,9; các heuristic khác ≈ 0. LEARN lộ 2,05 bit/ca, ít hơn RAND (2,67).
  - **TXT:** LEARN +9,08 [+5,9; +12,2] (43% oracle; A 78%). SHIFT và NBSPEC +4,0. Ở NLICE, heuristic task-aware có hơn random, khác DDX.
  - **Khả năng tổng quát từ A sang B yếu hơn DDX** (từ khoảng 80% còn khoảng 45% gain của oracle). B nhỏ (276 ca) và hai nửa lệch nhau.
  - Rubric HIGH gần như không chạm NLICE (≤ 6% span được lộ).
- **Client tự trả lời bằng naive Bayes: 97,6% (A) / 99,3% (B).**

### 6.5. Tổng hợp vòng chẩn đoán (15/11 11h20)

**So sánh then chốt: chỉ che chữ + lộ đúng 1 span do LEARN chọn, so với PrivacyRestore chính thức (PR_off).** Cùng ca, CI 95% ghép cặp:

| | DDX A | DDX B | NLICE A | NLICE B |
|---|---:|---:|---:|---:|
| TXT + LEARN (1 span chữ) | 64,62 | 70,10 | 72,46 | 65,22 |
| PrivacyRestore (PR_off) | 60,03 | 65,40 | 57,22 | 66,30 |
| Δ | +4,60 [+1,1; +8,2] | **+4,70 [+0,9; +8,5]** | +15,24 [+10,2; +20,3] | **−1,09 [−6,9; +4,7]** |
| TXT + LEARN_noHIGH so với PR_off | −12,52 | −9,27 [−13,7; −4,7] | +14,97 | −1,09 |
| TXT + RAND (1 span) so với PR_off | −19,33 | −19,52 | −3,92 | −10,17 |

**Đọc kết quả:**
1. **Tín hiệu khả quan rõ nhất của vòng này.** Một chính sách lộ có chọn lọc, triển khai được (không dùng nhãn lúc suy luận, chỉ fit trên A), lộ đúng 1 span dạng chữ, đạt utility bằng PrivacyRestore (NLICE B) hoặc hơn (DDX B +4,7).
   - Trong khi đó, payload của PrivacyRestore lộ gần như toàn bộ tập loại span bị che: code chính thức gửi tên span; bản dựng lại có utility tương đương lộ nguyên tập ở 98,6–100% số ca.
   - Theo đúng threat model, đây là một điểm privacy–utility *trội hơn* PrivacyRestore.
   - Random cùng ngân sách thua PrivacyRestore 10–20 điểm, nên phần giá trị nằm ở *chọn span*.
2. **Điều kiện kèm theo:**
   - Ở DDX, phần thắng phụ thuộc vào span nhạy cảm cao: cấm HIGH thì thua PR 9,3 điểm. Ở NLICE thì không, vì gần như không có span HIGH.
   - Tổng quát từ A sang B ở NLICE yếu (43–47% gain của oracle).
   - Việc chọn span là một kênh rò rỉ chưa được tính vào số bit.
3. **Benchmark không đủ hợp lệ để kết luận về method.** Client tự trả lời bằng naive Bayes đạt 100% (DDX), 98,3% (NLICE), 93,0% (SLJA) mà không lộ gì. Mọi chính sách lộ ở trên đều thua baseline cục bộ này. Gain của LEARN cũng một phần đến từ chính thống kê P(span | chẩn đoán) mà client dùng để tự chẩn đoán.

**Theo quy tắc quyết định ở mục 5:**
- *Leakage của interface quá lớn, không có vùng khả thi:* **đúng trên cả DDX và NLICE**. Nên bỏ PrivacyRestore làm *phương pháp* anchor; dùng baseline nhẹ hơn (chỉ che chữ) làm đối chứng chính.
- *Selector không biết nhãn phục hồi được phần đáng kể oracle gain, privacy vẫn được bảo vệ:*
  - **đúng một phần**: 81–86% (DDX), 43–47% (NLICE B);
  - utility bằng hoặc hơn PrivacyRestore với chỉ 1 span bị lộ;
  - nhưng ở DDX gain dựa vào span nhạy cảm cao, và bị baseline cục bộ không lộ gì chi phối.

**Đề xuất của mình cho bạn chốt:**
- Tín hiệu "lộ có chọn lọc, học được" đủ để thử tiếp, nhưng **không trên các benchmark này**. Bước tiếp theo nên là chọn hoặc dựng một benchmark mà client không tự giải được bằng một mô hình cục bộ rẻ, ví dụ: câu hỏi cần kiến thức của LLM, trả lời mở, hoặc văn bản lâm sàng thật có span riêng tư.
- Kiểm nhanh trước khi dùng một benchmark: chạy baseline cục bộ (`w7_local_nb.py` hoặc tương đương) cùng NP / NR, và chỉ giữ benchmark nếu baseline cục bộ thua xa NP.
- Nếu vẫn giữ Pri-NLICE làm bộ phụ, nên đưa naive Bayes cục bộ vào bảng baseline và tính kênh rò rỉ do việc chọn span.

## 7. Kiểm tra tính mới (plan §12; cập nhật 14/11 tối)

| Công trình | Trạng thái kiểm | Liên quan tới mình |
|---|---|---|
| PrivacyRestore (ACL 2025) | Đã đọc paper v5 + code | Anchor reproduce. Tấn công trong paper: GPT-2 đảo ngược meta vector, MLP suy thuộc tính, tấn công "giả lập steering" bằng GPT-2 + lớp tuyến tính (App. O–P). Không có tấn công nào dùng chính restoration vector của server |
| PPFT (ACL 2026, arXiv 2604.06831) | Đã đọc bản arXiv v1; **không thấy code công bố** | So với PrivacyRestore trên Pri-DDX/NLICE/SLJA (accuracy, Llama-3.1-8B: PR 0,578 / 0,542 / 0,783). Attacker GPT-2-medium điều kiện trên câu đã che + meta vector, ε = 75: recall triệu chứng 0,355, tiền sử 0,332 (Table 3). **Không** phân tích việc server biết restoration vector, không phân tích noise của bản cài đặt, không nhắc dev ⊂ test, không tách phần thông tin vốn lộ qua chẩn đoán |
| STAMP (EACL 2026, arXiv 2603.12237) | Đã kiểm tồn tại | Chia ngân sách privacy theo từng token dựa trên mức quan trọng cho task × mức nhạy cảm; thí nghiệm trên SQuAD, Yelp, AG News (không có dữ liệu y tế). "Phân bổ theo task" không phải điểm mới |
| PrivMeSA (arXiv 2609.38458, Wang và cộng sự, 2026) | Đã xác nhận tồn tại (lần tìm đầu bị sót) | Agent cục bộ quyết định tiết lộ gì khi chuyên gia từ xa xin thêm thông tin; agent train bằng RL; bộ nhớ chưng cất lời khuyên từ xa. Benchmark từ MIMIC-IV-ED, tăng tới 15,8 điểm so với delegation. Nêu rõ rủi ro quasi-identifier tích lũy qua nhiều lượt. **Vòng hỏi thêm từ xa không phải điểm mới** (đúng như plan §12 dự đoán) |
| MINIM (ICML 2026) | Đã dùng một phần ở Week 6 | Keep / Abstract / Remove cục bộ; ranh giới observation |

**Hệ quả:** "tấn công đảo ngược meta vector" tự nó đã có (paper gốc, PPFT). Phần chưa ai báo là:
- (i) server biết restoration vector nên giải mã được bằng đại số, không cần train attacker;
- (ii) bản cài đặt chính thức gần như không có noise, và noise đúng như paper mô tả thì phá utility;
- (iii) phần lớn thông tin riêng tư vốn đã lộ qua chẩn đoán trên dữ liệu mô phỏng này.

Cả ba là phát hiện đo lường/giao thức; theo plan §5.2 phải xếp là *benchmark/protocol failure*, không phải lỗ hổng mới, cho tới khi kiểm trên mô hình thật.

Nguồn: [PrivacyRestore arXiv](https://arxiv.org/abs/2406.01394), [PrivMeSA arXiv](https://arxiv.org/abs/2609.38458), [PPFT arXiv](https://arxiv.org/abs/2604.06831), [PPFT ACL](https://aclanthology.org/2026.acl-long.1191/), [STAMP arXiv](https://arxiv.org/abs/2603.12237), [STAMP ACL](https://aclanthology.org/2026.eacl-long.61).
