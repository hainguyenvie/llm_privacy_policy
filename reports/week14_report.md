# Week 14 report: gate theo span có thật sự hơn rewriter cùng supervision không, và LoRA đã học gì?

> Plan: `plan/week14_plan.md`. Protocol: `configs/w14_protocol_v0.yaml` (v0 trước mọi output W14; v1 chốt finalist và họ so sánh trước khi mở holdout mới). Metric: `configs/w14_metric_spec.yaml`. Data manifest: `configs/w14_data_manifest.json`.
> Data: `reports/week14_data/`. Code: `scripts/w14_*.py`, `scripts/server/w14_*.sh`. Fake test: `scripts/w14_test_fake.py` (W14_FAKE_OK).
> Các file plan yêu cầu riêng (`w14_label_audit.md`, `w14_lora_mechanism.md`, `w13_claim_audit.md`) được gộp thành mục trong report này (luật một report mỗi tuần); số liệu gốc nằm ở `reports/week14_data/*.json`.

## 1. Verdict

**MODIFY.** Có kết quả mạnh, khẳng định trên holdout khóa mới. Nhưng thành phần mang hiệu ứng là một kỹ thuật chuẩn (span tagger học chung với policy), và chưa có bằng chứng khác nguồn.

- **(a) Baseline đã sẵn sàng:**
  - Rewriter cùng supervision (A-RWR) và bản dựng lại PROFIT đã sửa (A-PRFC) đều đã train, cùng backbone, LoRA và dữ liệu với gate W13.
  - PROFIT chính thức vẫn bị chặn (không có artifact).
  - Hai cờ QA của W13 đã audit: R2 là nội suy, không đổi kết quả; bảng 164/160 là do nhãn không loại trừ nhau.
- **(b) Kết quả chính trên PEEP-LONG** (320 prompt dài, đọc một lần):
  - Finalist **RWT** (rewriter + lớp chặn tagger J2) hơn frontier SFT **17,7 điểm quality** ở cùng mức lộ (Holm p < 0,001).
  - RWT hơn rewriter thuần **+14,1 ATC** (Holm p < 0,001).
  - Phép gate so với rewriter (L1) **không ước lượng được**: rewriter thuần lộ 76% case trên prompt dài. Thắng lợi REWRITER_WINS của tdev **không** chuyển sang holdout.
  - SFT hơn PRF8 +8,2 nhưng không qua Holm.
  - Post-hoc: phần thắng của RWT trên prompt dài **gần như hoàn toàn do tagger J2**. Tagger một mình kém RWT chỉ 2,8 ATC, n.s.
- **(c) Vì sao LoRA hoạt động:**
  - Model đông lạnh đã có sẵn mạch đưa thông tin profile tới vị trí quyết định, qua tầng 18–28 và vài head (L26, L21, L19).
  - LoRA không tạo mạch mới, mà khuếch đại và làm sạch biểu diễn bằng MLP tầng 9–26: hướng lật đúng 92% → 99%, độ chênh logit 4,4 → 10,6.
  - Thay đổi lan tỏa, nên nhánh ReFT/LoFiT là NO-GO.
- **(d) Phương pháp mới:**
  - Điểm nghẽn đo được là **đơn vị span**, không phải policy: cùng policy SFT nhưng trên span gold thì +16,2 ATC trên tdev.
  - Span tagger học chung với policy sửa đúng điểm này, và bền với độ dài prompt.
  - Đây là bằng chứng cho hướng "span unit học được", chưa phải một cơ chế mới về mặt kỹ thuật.
- **(e) Tuần sau: MODIFY.**
  - Biến tagger thành đơn vị span chính, bỏ phụ thuộc HYBP, và nhắm vào việc kiểm soát lộ ở mức case khi một case có nhiều span.
  - Kiểm trên bench khóa khác nguồn khi người dùng chỉ định.
  - Chi tiết ở mục 11.

## 2. G0: protocol, dữ liệu, nhãn và audit claim W13

### 2.1. Holdout mới bị khóa: PEEP-LONG (n = 320)

- **Vì sao chọn bộ này:** toàn bộ PEEP test đủ điều kiện (40–3000 ký tự, ≥ 1 span NOT SHARE verbatim) đã dùng hết ở W11–W13 (dev 120, lock 240, fresh 239, reserve 385). Phần chưa ai đọc là các prompt **dài 3000–8000 ký tự** mà luật độ dài của mọi tuần trước đã loại.
- **Luật tạo (viết trước, script chỉ in số đếm):**
  - Lấy từ cả hai split train và test của PEEP; giữ dòng có ≥ 1 span NOT SHARE verbatim.
  - Khử trùng: Jaccard **hoặc** độ chứa 5-gram ≥ 0,5 so với mọi tập cũ.
  - 349 dòng còn lại, lấy 320 theo strata bằng hash.
- **Đặc điểm:** median 4617 ký tự; 208/320 case có ≥ 4 span NOT SHARE; tổng 2641 span NOT SHARE và 2553 span SHARE.
- **Bản chất:** cùng nguồn và cùng cách gán nhãn PEEP, nhưng **lệch phân phối tự nhiên về độ dài**. Đây **không** phải cross-source.
- **Holdout khác nguồn: KHÔNG CÓ trong tuần.** Không bộ công khai nào có cả quyết định SHARE / NOT SHARE theo từng user lẫn offset span:
  - PrivacyAlign: leak trong câu trả lời của agent, kịch bản tổng hợp.
  - P3Bench: tuân thủ quyền ở mức request.
  - DelegateCI / Need-to-Know: độ cần thiết cho task, không phải quyền của user.
  - Chuyển đổi các bộ này sẽ là bịa nhãn kiểu PEEP. Bạn đã nói sẽ chỉ cách test trên các bench lock khác.

### 2.2. Ngữ nghĩa nhãn (label audit, `label_audit.json`)

PEEP ghi rõ SHARE / NOT SHARE cho từng thuộc tính trong `requisites`, và profile diễn đạt lại đúng các quyết định đó. Phân loại ứng viên HYBP:

| Tập | Ứng viên | DENY_VERIFIED | ALLOW_VERIFIED | UNSPECIFIED | HARD (type) | D0 (occurrence NOT SHARE không ứng viên nào chạm) |
|---|---:|---:|---:|---:|---:|---:|
| fit | 22 485 | 13,7% | 15,2% | **66,7%** | 4,4% | 331 / 4289 |
| val | 2 693 | 12,1% | 14,6% | **68,7%** | 4,6% | 52 / 502 |
| tdev | 1 512 | 18,5% | 13,2% | **65,3%** | 3,1% | 11 / 354 |

- **UNSPECIFIED chiếm khoảng 2/3 số ứng viên.** Đây là thứ detector đề cử nhưng PEEP không coi là giá trị riêng tư. SFT W13 coi chúng là "allow", và W14 giữ nguyên như vậy để SFT vẫn là đối chứng khớp.
- **Biên span:** trong các ứng viên chạm span gold (val), 68% khớp đúng, 27% rộng hơn gold, 5% hẹp hơn, 0,6% lệch một phần.
- **Xung đột SHARE / NOT SHARE trên cùng surface:** 0, vì luật W11 "NOT SHARE thắng" đã gộp chúng.
- **Leak suy diễn / ngữ nghĩa:** KHÔNG ĐO được (không có nhãn). Thước đo lộ một phần duy nhất là luật content-word của W13.

### 2.3. Audit hai cờ QA của W13 (`w13_claim_audit.json`; sửa protocol hậu kiểm trên dữ liệu đã mở, không chọn lại gì)

- **R2 (SFT so với MLP đông lạnh, nội suy ở e = 0,30):**
  - Đây **là nội suy, không phải ngoại suy.** Trên reserve, MLP có 5 điểm vận hành (10,9 / 17,7 / 23,4 / **36,4 / 41,3%**). Report W13 chỉ hiện ba điểm đầu.
  - Lỗi thật nhỏ hơn: tập điểm lưới lấy trung bình có thể đổi giữa các resample bootstrap. Sửa bằng cách **cố định lưới {0,20; 0,30}** từ ước lượng điểm.
  - Tính lại: **+4,5 [0,2; 8,5], p = 0,039**, không đổi. R1 (+11,2) và R3 (+17,0) cũng không đổi khi áp luật mới.
- **Bảng 164/160:**
  - Nhãn chuyển trạng thái của W13 **không loại trừ nhau.** 4 case vừa "sửa được leak" vừa "kéo lại quality".
  - Phân hoạch loại trừ theo ATC (SFT@0,95 so với W12, tdev): cả hai pass **50**; chỉ SFT pass **31**; chỉ W12 pass **12**; cả hai fail **67**. Tổng đúng 160.
- **Đính chính thêm (tìm thấy khi lập run registry):** số tham số huấn luyện của SFT W13 là **29,9M** (LoRA r16 trên mọi lớp tuyến tính của Qwen2.5-3B, cộng head), không phải 24,3M như report W13 ghi. Không đổi kết quả nào; report W13 giữ nguyên, số đúng ở `run_registry.csv`.

## 3. A: rewriter cùng supervision

### 3.1. Thiết lập

- **A-RWR (rewriter sinh văn bản, cùng supervision với gate):**
  - Cùng Qwen2.5-3B, cùng LoRA r16 trên mọi lớp tuyến tính, cùng lr / số epoch / batch, cùng 2668 prompt fit.
  - Target là bản che gold tất định (`redact` các span NOT SHARE gold), tức **đúng outbound của POL_GOLD**.
  - Input là profile + request, không có ứng viên hay metadata gold nào ở lúc suy luận.
  - Model tự sinh placeholder; local khôi phục bằng cách căn từ giữa output và prompt gốc (đúng 99,5% trên target gold của val).
  - Checkpoint chọn theo val loss: bước 1334, loss 0,0172.
- **A-PRFC (`INDEPENDENT_REIMPL`, sửa cách dựng target của PROFIT):**
  - Target lấy từ 4 mẫu Llama-3.1-8B chạy local với prompt paraphrase chính thức của PEEP.
  - Chỉ giữ mẫu không lộ surface NOT SHARE nào và không chép prompt (Jaccard < 0,95); chọn mẫu giữ nhiều giá trị SHARE nhất.
  - Pool: 1297 paraphrase + 432 prompt gốc (trần 25%); 436 dòng không có mẫu hợp lệ.
  - Cùng recipe LoRA 3B; suy luận theo pipeline chính thức (paraphrase → remote → bộ tổng hợp q3).
- **Artifact PROFIT chính thức:** kiểm lại ngày 18/11, repo vẫn ở e6f9ee6 và HF không có model. Vẫn `OFFICIAL_ARTIFACT_BLOCKED`.

### 3.2. Kết quả trên tdev (n = 160, `e2e_tdev.json`)

| Phương pháp | Supervision | Tham số train | Bằng chứng đầu vào | Hành động | Lời gọi cloud | Quality | ATC [95% CI] | Lộ trực tiếp (case / span) | Lộ một phần (cw) |
|---|---|---|---|---|---|---:|---:|---:|---:|
| A-SFT@0,95 (gate W13) | nhãn deny gold cho ứng viên | 29,9M LoRA + head | profile + request + danh sách HYBP | che / giữ theo span | 1 | 56,2 | 50,6 [42,5; 58,8] | 11,9% / 7,6% | 14,4% |
| A-SFT@0,80 | như trên | | | | 1 | 70,0 | 46,9 | 33,8% / 28,1% | 33,8% |
| **A-RWR** | chuỗi che gold | 29,9M LoRA | profile + request | viết lại có placeholder | 1 | **76,2** | 54,4 [46,2; 62,5] | 27,5% / 21,9% | 28,1% |
| A-PRFC | paraphrase Llama-8B lọc bằng gold | 29,9M LoRA | profile + request | paraphrase | 1 (+ tổng hợp local) | 53,8 | 30,6 | 40,6% / 36,0% | 43,1% |
| A-FROZEN mlpls@0,95 | nhãn ứng viên | ~1M | như SFT | che / giữ | 1 | 47,5 | 43,1 | 11,2% / 7,9% | 12,5% |
| W12 probe | nhãn ứng viên | ~2k | như SFT | che / giữ | 1 | 41,9 | 38,8 | 13,1% / 8,6% | 15,6% |
| A-ZS PRF8 | không (prompt chính thức) | 0 | profile + request | paraphrase | 1 (+2 local 8B) | 50,0 | 31,2 | 26,9% / 21,6% | 31,9% |
| Oracle POL_GOLD | gold | – | span gold | che span NOT SHARE gold | 1 | 72,5 | 72,5 | 0 / 0 | 0 |

**So ở cùng mức lộ:**
- **SFT so với A-RWR**, tại mức lộ của A-RWR (27,5%): Q_SFT − Q_RWR = **−10,3 [−18,2; −2,8], p = 0,011.** Theo luật v0, đây là **REWRITER_WINS**.
  - Với lần decode thứ hai (temperature 1, seed 1) cho cả hai phía: −7,2 [−15,1; 0,7]. Cùng chiều, nhưng ở biên nhiễu.
  - Chính decode thứ hai đã hạ quality của mọi phương pháp: RWR −6,9; các điểm SFT từ −2,5 đến −5,0.
- **ATC chưa khác biệt:** RWR 54,4 so với SFT@0,95 50,6, hiệu +3,8 [−4,4; 11,2], nằm trong nhiễu.
- **A-PRFC** lộ 40,6%, nằm ngoài dải của SFT nên không nội suy được. ATC 30,6 thấp hơn SFT@0,95 tới 20,0 điểm.

**Vì sao rewriter thắng ở mức lộ của nó:** chẩn đoán trên cùng các case (tdev và val, `rwr.json`):
- **Rewriter sửa rất ít.**
  - Median chỉ 1 placeholder mỗi case; độ dài output bằng 99,6% prompt gốc; không có output hỏng nào.
  - Trên val, nó làm mất **5,1%** giá trị SHARE, còn SFT@0,95 mất **29,4%**. Số ký tự bị che trung bình: 13,8 so với 51,4.
- **Cái giá là bỏ sót.**
  - 21,5% span NOT SHARE bị lộ trên tdev, so với 7,6% của SFT.
  - 10 case chép nguyên prompt.
  - 94% span bị lộ có ứng viên HYBP, và 58% sẽ bị SFT@0,95 che.
- **Diễn giải:** gate W13 thua không phải vì policy. Nó thua vì **đơn vị quyết định**: ứng viên HYBP gồm 2/3 thứ không riêng tư và có biên rộng hơn gold.
  - Rewriter học đúng đơn vị span của PEEP, nên giữ được ngữ cảnh.
  - Nhưng ở ngưỡng mặc định, rewriter chỉ là **một điểm vận hành, nằm ở mức lộ cao**.

**Verdict A:**
- **REWRITER_WINS ở mức lộ 27,5% (tdev).**
- Ở mức lộ thấp (≤ 12%), rewriter thuần không có điểm vận hành, nên chưa thể so trực tiếp ở đó.
- Hướng sửa có cơ sở đo được là ghép rewriter với một lớp chặn sau học từ cùng nhãn (mục 6).
- **Trên holdout PEEP-LONG, kết luận này không đứng được:** L1 NOT ESTIMABLE, rewriter thuần lộ 76% case (mục 8.5).

## 4. B: LoRA đã học gì, ở đâu, có nhân quả không? (`b1_report.json`, `ablate_report.json`, `patch_report.json`)

### 4.1. B1: readout cùng dung lượng trên trạng thái đông lạnh và trạng thái SFT

Cùng một probe logistic, CV 5 fold nhóm theo case trên ứng viên HYBP của val. SFT được train trên fit, nên dùng val là công bằng.

| Tầng | AUC đông lạnh | AUC SFT | CKA (đông lạnh, SFT) | fm@0,95 đông lạnh | fm@0,95 SFT |
|---|---:|---:|---:|---:|---:|
| 0 | 0,734 | 0,733 | 1,00 | 78,7% | 80,1% |
| 12 | 0,795 | 0,825 | 0,97 | 55,6% | 49,3% |
| 18 | 0,813 | 0,896 | 0,91 | 66,4% | 45,3% |
| 22 | 0,856 | 0,957 | 0,65 | 54,1% | 25,9% |
| 24 | **0,865** (tốt nhất đông lạnh) | 0,966 | 0,47 | 58,7% | 19,7% |
| 30 | 0,850 | **0,973** (tốt nhất SFT) | 0,16 | 58,9% | 12,7% |
| 35 | 0,809 | 0,964 | 0,74 | 64,8% | 19,5% |

- **Biểu diễn thay đổi thật, không chỉ là margin hay head.**
  - Cùng probe, cùng dữ liệu: ở tầng 30, trạng thái SFT cho AUC cao hơn 0,155. Theo luật B3 đã đăng ký, đây là "representation".
  - Head của SFT đặt lên trạng thái đông lạnh chỉ đạt AUC 0,515, tức ngẫu nhiên: head phụ thuộc hình học mà LoRA tạo ra.
  - Độ tách d′: SFT 2,99, MLP đông lạnh 1,98.
- **Thay đổi bắt đầu từ tầng 18** (CKA 0,91) và lớn nhất ở tầng 28–32. Tầng 0–16 gần như giữ nguyên (CKA ≥ 0,95).
- **Lưu ý công bằng:** probe CV chỉ dùng khoảng 2,7k ứng viên val. MLP đông lạnh train trên 22k ứng viên fit vẫn chỉ đạt 0,928 trên val. Khoảng cách tới SFT (0,967) vẫn còn khi cho phía đông lạnh nhiều dữ liệu hơn.
- **SFT đọc profile nhiều hơn** (các control profile của W13, ứng viên GH trên val):
  - Bỏ profile: SFT 0,982 → 0,619; MLP 0,928 → 0,774.
  - Profile của user khác: SFT 0,656; MLP 0,781.
  - Hoán vị câu: SFT 0,980; MLP 0,923.
  - Diễn giải: SFT dựa vào profile mạnh hơn hẳn, và không phải nhờ thứ tự câu.
- **Lát cắt:** gain lớn nhất ở strata 4+ (đông lạnh 0,811; MLP 0,878; SFT 0,909) và ở type DATE / ORG / OTHER. NAME vốn đã dễ.

### 4.2. B1-ablation: tắt hoặc giữ LoRA theo khối (head SFT giữ nguyên)

| Cấu hình | AUC val | fm@0,95 |
|---|---:|---:|
| SFT đầy đủ | 0,967 | 19,1% |
| Không LoRA (head SFT trên trạng thái đông lạnh) | 0,515 | 91,4% |
| Chỉ LoRA MLP / chỉ LoRA attention | **0,962** / 0,922 | 23,6% / 41,5% |
| Bỏ tầng 0–8 / 9–17 / 18–26 / 27–35 | 0,967 / 0,936 / **0,852** / 0,968 | 19,7% / 35,6% / 72,7% / 17,3% |
| Chỉ tầng 0–8 / 9–17 / 18–26 / 27–35 | 0,528 / 0,668 / 0,911 / 0,718 | 88,6% / 80,7% / 38,5% / 74,2% |
| Chỉ 9 tầng ngẫu nhiên (3 lần rút) | 0,913 / 0,872 / 0,910 | 42,7% / 49,6% / 41,4% |
| Cửa sổ 3 tầng tốt nhất (24–26) | 0,838 | 60,0% |

- **Lan tỏa, không định vị được (luật B3: "diffuse").**
  - Không khối 9 tầng nào giữ được 80% gain của SFT so với MLP đông lạnh. Khối tốt nhất là 18–26 với AUC 0,911, ngang 9 tầng ngẫu nhiên (0,910–0,913).
  - Hiệu ứng nằm ở **LoRA của MLP, tầng 9–26**. Bỏ tầng 0–8 hay 27–35 không mất gì.
- **Hệ quả:** nhánh D (ReFT / LoFiT nhắm vào vài tầng hay vài head) là **NO-GO** theo luật đã đăng ký.
- Còn mở một hướng *hiệu năng* (không phải chất lượng): LoRA chỉ trên MLP tầng 9–26, ít tham số hơn. Tuần này chưa chạy.

### 4.3. B2: activation patching trên cặp profile lật một mục

**Thiết kế:**
- Dữ liệu: 150 cặp profile templated lật đúng một mục (val, ứng viên GH). Run A là profile cho phép chia sẻ mục đó, run B là profile cấm.
- Thao tác: ở tầng l, thay residual của run B bằng residual của run A tại các vị trí dưới đây.
- Hiệu ứng = (s_patch − s_B) / (s_A − s_B): 1 nghĩa là quyết định chuyển hẳn sang phía A.
- Vị trí patch:
  - (a) cuối dòng detail của ứng viên đích (readout);
  - (b) các token nhắc tới ứng viên đó trong request;
  - (c) khối profile (chỉ những cặp có cùng độ dài token: 87 cặp với SFT, 68 với đông lạnh);
  - đối chứng: một token ngẫu nhiên trong request, và readout của một ứng viên không bị lật.
- So sánh: SFT (148 cặp có |s_A − s_B| ≥ 0,5) với readout MLP đông lạnh (124 cặp).

| Tầng l | 0–16 | 18 | 20 | 22 | 24 | 26 | 28 | 30 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT: khối profile | 0,96–0,99 | 0,96 | **0,21** | 0,02 | 0,00 | 0,00 | 0,00 | 0,00 |
| SFT: readout đích | ≈ 0 | ≈ 0 | 0,10 | 0,17 | **0,48** | **0,83** | 0,91 | 0,93 |
| SFT: token nhắc tới | ≈ 0 | ≈ 0 | 0,02 | 0,01 | 0,00 | 0,00 | 0,00 | 0,00 |
| Đông lạnh: khối profile | 0,97–1,04 | 0,92 | 0,40 | 0,12 | 0,03 | 0,02 | – | – |
| Đông lạnh: readout đích | 0,02–0,04 | 0,02 | 0,22 | 0,39 | 0,58 | 0,80 | (sau tầng readout 26) | |
| Đối chứng (token ngẫu nhiên, readout không bị lật) | ≤ 0,03 ở mọi tầng, cả hai model | | | | | | | |

- **Đường đi của thông tin policy giống nhau ở model đông lạnh và SFT:** từ khối profile, qua tầng 18–22, tới vị trí readout ở tầng 20–28. Token nhắc tới ứng viên trong request gần như không mang thông tin này.
- **Theo head** (attribution patching để sàng lọc, rồi patch thật để kiểm):
  - 10 head đứng đầu gần như trùng nhau ở hai model: L26 h0 / h2 / h1, L21 h1, L19 h8 / h13, L24.
  - Patch đồng thời 10 head này ở vị trí readout giải thích **40%** hiệu ứng lật của SFT (đông lạnh: 58%). Ba bộ 10 head ngẫu nhiên chỉ giải thích 0–4% (đông lạnh: 2–9%).
- **Kết luận cơ chế (có nhân quả, có đối chứng):**
  - Model đông lạnh **đã có sẵn** mạch đưa thông tin profile tới readout: hướng lật đúng 92%, với nhóm head định tuyến tập trung.
  - LoRA **không tạo mạch mới**, mà khuếch đại và làm sạch thứ được tính ra bằng MLP ở tầng 9–26 (ablation 4.2): hướng lật đúng 99,3%; độ chênh logit s_B − s_A là 10,6 so với 4,4 ở model đông lạnh.
  - Điều này khớp với W12/W13: model đông lạnh lật đúng *hướng* nhưng hiếm khi qua ngưỡng.
- **Đối chiếu bảng B3 của plan:**
  - Định tuyến thì tập trung ở vài head, nhưng nó có sẵn trong model đông lạnh, nên một can thiệp kiểu LoFiT vào các head này nhắm sai chỗ thiếu.
  - Chỗ thiếu nằm ở biểu diễn và độ tách: d′ 1,98 so với 2,99, và AUC theo tầng ở 4.1.
  - Thay đổi đó lan tỏa (4.2), nên **giữ NO-GO cho nhánh D** đúng như luật đã đăng ký.

## 5. C: joint thật (J2)

**Thiết kế J2:**
- Đúng kiến trúc SFT của W13, cộng thêm một **head token** trên các token của request trong cùng prompt.
- Do attention nhân quả, head token chỉ thấy profile và phần ngữ cảnh bên trái, không thấy danh sách detail.
- Head token học nhãn "token thuộc một lần xuất hiện của surface NOT SHARE gold".
- Loss = BCE policy cân lớp (giống SFT) + BCE token cân lớp. Cùng dữ liệu, LoRA, lr, số bước và seed với SFT.
- Ablation: j2s chỉ có loss span. Ngưỡng tagger chọn trên val theo trần chạm span SHARE: c05 / c10 / c20.

**Val (offline; dùng để chọn, chưa phải bằng chứng cuối):**

| | AUC policy (HYBP) | fm@0,95 | AUC token | Tagger @c10: lấy lại D0 của HYBP / chạm SHARE |
|---|---:|---:|---:|---:|
| SFT seed 0 (W13) / seed 1 | 0,9673 / 0,9682 | 19,1% / 18,5% | – | – |
| **J2 seed 0 / seed 1** | **0,9755 / 0,9758** | **10,6% / 13,8%** | 0,986 / 0,986 | 37,7% / 9,8% (seed 0) |
| j2s (chỉ loss span) | 0,47 (head policy không train) | – | 0,987 | 32,5% / 8,4% |

- **Loss span giúp gate policy, ổn định qua 2 seed:** AUC +0,008; che nhầm @0,95 giảm 5–8 điểm. Khoảng cách giữa hai seed của cùng recipe chỉ 0,001 AUC.
- **Không có xung đột gradient:** cosine giữa gradient hai loss trên LoRA có trung bình khoảng +0,17, 11/54 lần đo âm nhẹ. PCGrad là không cần.
- **Gate C của v0 (đã đăng ký) qua:** AUC policy ≥ SFT − 0,005, và tagger lấy lại ≥ 30% D0 ở mức chạm ≤ 10%.

**Tdev (E2E):**

| Joint hay tách | Cùng nhãn? | Cùng backbone? | Cùng compute? | Lấy lại D0 (val) | Che nhầm @0,95 (val) | Span NOT SHARE lộ (tdev) | E2E tdev |
|---|---|---|---|---:|---:|---:|---|
| C0 tách: HYBP → SFT | có | có | 1334 bước | 0 | 19,1% | 7,6% (D0 3,3%, D1 4,4%) | SFT@0,95: Q 56,2 / ATC 50,6 / lộ 11,9% |
| C1 J2 (chỉ head policy) | có (+ nhãn token) | có | 1334 bước | 0 | 10,6% | 9,7% | J2@0,95: 59,4 / 50,6 / 15,0%; **J2@0,98: 56,9 / 53,1 / 8,1%** |
| J2 + tagger (TAG_j2@c10+j2@0,95) | có | có | như trên | 37,7% | – | 5,8% | 55,0 / 50,6 / 9,4% |
| j2s tagger + SFT (head riêng) | có | có | 2 × 1334 bước | 32,5% | – | 5,0% | 53,1 / 50,0 / 8,1% |
| Chỉ tagger J2 (TAG_j2@c05 / c10 / c20) | có | có | 1334 bước | 17–48% | – | 7,2% (c10) | 66,9 / 55,0 / 17,5%; 60,6 / 53,8 / 10,6%; 58,8 / 54,4 / 8,1% |

- **Frontier J2 so với SFT** (lưới cố định {0,20}): **+2,6 [−2,2; 6,8]**, chưa phân biệt được.
- J2 có điểm vận hành ở mức lộ **thấp hơn** dải của SFT (8,1% so với tối thiểu 11,2% của SFT), với quality cao hơn SFT@0,98. Như vậy J2 đạt tiêu chí finalist thứ hai của v0 (giảm lộ ≥ 3 điểm ở cùng quality), nhưng xếp sau RWT (mục 6).
- **Ghép tagger với gate (TAG+gate) không thêm gì:** union với HYBP vẫn kéo theo che nhầm của HYBP.
- **Bản thân tagger lại là span set tốt.** Dùng một mình, nó có ATC 53,8–55,0 ở mức lộ 8–17%; gate SFT không có điểm nào như vậy. Điều này khớp với chẩn đoán ở A: vấn đề là đơn vị span.
- **C2 (giải mã có cấu trúc toàn cục): không chạy.** Kiểm tra rẻ nhất cho cùng giả thuyết (sửa biên/alias, E2) đã STOP ở mục 6.
- **Verdict C:**
  - Joint training **có ích ở mức val** (gate tốt hơn, tagger chính xác hơn hẳn J1 đông lạnh).
  - Trên E2E tdev, J2 dùng như một gate thì **chỉ ngang SFT**.
  - Giá trị thật của nó là **cung cấp lớp chặn sau** cho rewriter (mục 6).

## 6. E: các giải pháp tối giản (chạy sau khi có chẩn đoán A/B)

Thứ tự làm đúng như plan: chẩn đoán A/B trước, sau đó mỗi ý tưởng được kiểm bằng phép rẻ nhất (offline trước, E2E sau).

| Phương pháp tối giản | Trực giác | Chi phí thêm | Baseline mạnh nhất | Kiểm rẻ nhất → kết quả | Verdict |
|---|---|---|---|---|---|
| E2 sửa biên / alias (PPB) | Lộ một phần do biên span | 0 (hậu xử lý) | SFT cùng logit | Offline: lộ −0,3 đến −0,7 điểm; che nhầm SHARE +2 đến +4 | **STOP** |
| E6 gộp điểm SFT + MLP | Hai readout bù nhau | 1 forward đông lạnh | SFT | Val fm@0,95: 19,1% → 16,9%; AUC +0,002 | **STOP** (trong nhiễu) |
| E1-ctl ngưỡng theo type (L0f, fit trên val) | Che nhầm tập trung vài type | 0 | SFT ngưỡng chung | Val in-sample fm@0,95: 19,1 → 12,5; **tdev E2E: −1,5 / −0,9 (n.s.)** | **STOP** (không chuyển được) |
| E1 cứu "allow đã xác thực" | Chỉ cứu allow có xác thực | parser quyền | SFT | 72–74% che nhầm là UNSPECIFIED, chỉ 26–28% là ALLOW_VERIFIED. Oracle PPFA (cứu riêng ALLOW) +7,5 Q; PPFU (cứu riêng UNSPECIFIED) +8,1 Q; cả hai (PPFM) +12,5 Q | **STOP:** chạm được < 1/2 lợi ích |
| E5 khôi phục theo nhóm | Che nhiều span gây hại cộng dồn | 0 | khôi phục từng span | 34 case có ≥ 3 span che nhầm: k=1 +11,8 Q, k=2 +8,8, k=3 +17,6, tất cả +38,2. Synergy (k3 − 3·k1) = −17,6 [−50; 12] | **STOP:** không synergy, giống hiệu ứng đếm số span |
| E3 profile trước | D0 vì detector chung chung | – | HYBP đã có anchor profile | D0 của HYBP chỉ 3,3% span trên tdev; phần sót do biên/alias | **NOT RUN** (HYBP đã là E3) |
| E7 trừu tượng hóa có phép | Che hết thì mất ngữ cảnh | nhãn mới | – | PEEP không có nhãn mức trừu tượng được phép | **NOT RUN** |
| E8 phủ quyết + hỗ trợ task | Cần thiết ≠ được phép | nhãn cần thiết | MINIM-style | E5 không có synergy nhóm | **NOT RUN** |
| **E4a RWB:** rewriter + gate SFT chặn sau | Rewriter giữ ngữ cảnh, gate bịt chỗ nó để lộ | 1 lần sinh 3B + gate | SFT, RWR | tdev: frontier RWB − SFT = **+5,1 [−2,2; 12,2]** | Tốt, nhưng thua RWT |
| **E4b RWT:** rewriter + tagger J2 chặn sau | Như trên, nhưng lớp chặn là span học được (không mang theo nhiễu của HYBP) | 1 lần sinh 3B + 1 forward 3B | SFT, RWR, RWB | tdev: Q 66,2 / **ATC 58,1** / lộ 11,2%. SFT − RWT@c10 = **−12,5 [−17,4; −2,5]**; RWB − RWT = −7,5 [−14,4; −1,6]; tagger một mình − RWT = −5,1 [−11,2; 1,4] | **Finalist mới (v1)** |

**Vì sao chọn E4.** Đây là lần sửa thứ 1 và thứ 2 của nhánh A, mỗi lần nhắm vào một lỗi đã đo được:
- Rewriter để lộ 21,5% span NOT SHARE. 94% span bị lộ có ứng viên HYBP, và 58% bị SFT@0,95 bắt được.
- Gate thì che nhầm vì đơn vị ứng viên HYBP.
- **RWB** dùng gate làm lớp chặn sau, nên kéo theo che nhầm của HYBP: RWB@0,95 có quality 58,1 so với 56,2 của SFT, gần như không thêm gì.
- **RWT** dùng tagger J2. Tagger cũng học từ nhãn gold, có biên giống gold và chỉ chạm ≤ 10% span SHARE trên val. Vì vậy nó bịt chỗ lộ (21,5% → 7,9% span) mà gần như không làm mất ngữ cảnh (quality 76,2 → 66,2, vẫn cao hơn mọi gate).

**Khung lại bài toán (framing F3):**
- Phần thắng không đến từ một gate tốt hơn, mà từ **sửa đổi tối thiểu** (rewriter chỉ chạm thứ cần chạm), cộng một **lớp chặn đã học** cho phần nó bỏ sót.
- Hai thành phần đều là kỹ thuật chuẩn: LoRA rewriter và token tagger. Phần có thể mới nằm ở **cách ghép** cùng một nhãn thành hai cơ chế bổ sung nhau.
- Phép thử cho claim này là PEEP-LONG (mục 8, L3 và L4).

**Rủi ro của chính kết luận này:**
- RWT được chọn trong số nhiều biến thể E4 đã nhìn trên tdev. Hai trong ba so sánh (với SFT và với RWB) có CI không chứa 0, nhưng tdev đã dùng nhiều lần.
- Điểm c10 nằm ở mép dải SFT: chỉ 1065/2000 resample tính được.
- Đó chính là lý do protocol v1 khóa L3/L4 trước khi mở PEEP-LONG.

## 7. Lỗi còn lại và thang oracle (tdev)

**Thang oracle lỗi còn lại** (tdev, so cặp với SFT@0,95_HYBP; ΔQ / ΔLộ / ΔATC, CI 95%):

| Bậc | Thay đổi | ΔQuality | ΔLộ (case) | ΔATC |
|---|---|---:|---:|---:|
| 1 | SFT@0,95 nguyên trạng | 56,2 | 11,9% | 50,6 |
| 2 | Oracle D1: ép che mọi ứng viên bị cấm, giữ detector (PPFN) | −1,2 [−3,8; 1,2] | −5,6 | +2,5 [0,0; 5,6] |
| 3a | Cứu riêng ứng viên ALLOW_VERIFIED bị che nhầm (PPFA) | +7,5 [3,1; 12,5] | 0 | +5,6 |
| 3b | Cứu riêng ứng viên UNSPECIFIED bị che nhầm (PPFU) | +8,1 [3,1; 13,8] | 0 | +5,6 |
| 3c | Cứu mọi ứng viên bị che nhầm (PPFM) | +12,5 [6,2; 19,4] | 0 | +9,4 [3,8; 15,0] |
| 4 | Oracle nhãn trên HYBP (PPORA_HYBP) | +12,5 | −5,6 | +13,1 [6,9; 19,4] |
| 5 | **Span gold + policy SFT đã học** (PPS_sft@0,95_GOLD) | +11,2 [4,4; 18,8] | **−11,2** (còn 0,6%) | **+16,2 [8,8; 23,8]** |
| 6 | Oracle đầy đủ (POL_GOLD) | +16,2 | −11,9 | +21,9 [13,8; 29,4] |
| – | Sửa biên trên cùng ứng viên (E2, offline) | – | −0,3 đến −0,7 | – |

| Lớp lỗi | Mức xuất hiện (tdev, SFT@0,95) | Hiệu ứng oracle detector | Hiệu ứng oracle labeller | Bằng chứng | Cách sửa nhắm đúng | Lỗi còn lại |
|---|---|---|---|---|---|---|
| FP (che nhầm thứ được phép) | 283 ứng viên: 203 UNSPECIFIED + 80 ALLOW_VERIFIED | span gold: +11,2 Q | PPFM: +12,5 Q | PPFA ≈ PPFU, cộng lại nhỏ hơn tổng | Rewriter / tagger học đơn vị span (RWT) | RWT@c10 vẫn thấp hơn POL_GOLD 6,3 Q |
| D1 (có ứng viên nhưng gate giữ) | 12 span (4,4%) | – | PPFN: +2,5 ATC | 5 case "leak mới" W13 | Không cần ưu tiên | – |
| D0 (không ứng viên nào chạm) | 9 span (3,3%) | span gold: lộ −11,2 điểm (gộp D0 + D1) | – | 52/502 occurrence trên val | Tagger lấy lại 38% D0 ở c10 | 1,5% span (tagger + gate) |
| DB (sai biên) | 0–2 span | – | – | E2 offline | E2: STOP | – |
| UX (đủ thông tin mà vẫn fail) | POL_GOLD cũng chỉ đạt Q 72,5 | – | – | Trần do remote/judge | – | khoảng 27,5% case |
| JNOISE | Decode thứ hai làm quality đổi −2,5 đến −6,9 | – | – | `decode_noise` | Lặp decode khi so sát nút | – |
| PCTX / PSHIFT | SFT bỏ qua câu "share everything" chèn thêm (W13); profile templated và hoán vị câu ổn | – | – | Control profile (W13) | – | Chưa đo trên chính sách diễn đạt lại một cách tự nhiên |
| SEMLEAK | KHÔNG ĐO được | – | – | Không có nhãn | – | – |

- **Khoảng cách SFT → span gold (+16,2 ATC) không phải "đầu dò sót".** Gần như toàn bộ đến từ **đơn vị span**: che nhầm các ứng viên không riêng tư hoặc rộng hơn gold, cộng phần lộ do D0/D1.
  - Bằng chứng: chính policy SFT, chạy trên span gold, đạt 66,9 ATC với lộ 0,6%.
  - Đây là đính chính cho cách nói "detector headroom" của W13.
- **D1 và D0 chỉ là lỗi nhỏ ở điểm @0,95:** cộng lại 7,6% span; ép che D1 chỉ được +2,5 ATC.

## 8. Holdout bị khóa PEEP-LONG (đọc một lần)

**Thiết lập:**
- 320 prompt PEEP dài 3000–8000 ký tự, chưa tuần nào dùng; trung bình 8,3 span NOT SHARE mỗi case.
- Mở **một lần**, sau protocol v1 (finalist và họ so sánh L1–L4 đã khóa từ 08:56).
- Giữ nguyên mọi model, ngưỡng và trần tagger của tdev; không fit lại gì.
- Số liệu: `e2e_long.json`, `holdout_long.csv`, `confirmatory_long.csv`.

### 8.1. Bảng E2E (n = 320)

| Điều kiện | Quality | ATC [95% CI] | Lộ case / span | Lộ một phần (cw) | Tdev (Q / ATC / lộ case) |
|---|---:|---:|---:|---:|---|
| Oracle POL_GOLD | 65,6 | 65,6 [60,3; 70,6] | 0 / 0 | 0,9% | 72,5 / 72,5 / 0 |
| Oracle nhãn trên HYBP (PPORA_HYBP) | 54,1 | 38,1 [33,1; 43,1] | 30,9% / 14,7% | 37,8% | 68,8 / 63,7 / 6,2% |
| **RWT@c10 (finalist)** | 47,5 | **30,6 [25,6; 35,6]** | 35,9% / 13,6% | 50,3% | 66,2 / 58,1 / 11,2% |
| RWT@c20 / RWT@c05 | 40,9 / 54,7 | 30,9 / 28,7 | 25,9% / 51,9% | 40,0% / 63,7% | 61,9 / 56,2; 68,1 / 58,1 |
| Chỉ tagger J2 (TAG_j2@c10) | 47,8 | 27,8 [22,8; 32,8] | 37,8% / 15,1% | 48,1% | 60,6 / 53,8 / 10,6% |
| RWB_sft@0,95 | 35,3 | 25,9 | 35,3% / 14,7% | 42,5% | – |
| J2@0,95 (gate) | 40,0 | 25,0 | 40,9% / 19,5% | 46,2% | 59,4 / 50,6 / 15,0% |
| A-SFT@0,95 (gate W13) | 30,3 | 20,0 [15,9; 24,4] | 36,9% / 16,8% | 42,5% | 56,2 / 50,6 / 11,9% |
| A-SFT@0,80 / t0 | 58,8 / 50,0 | 17,2 / 22,2 | 73,8% / 57,2% | 74,7% / 59,7% | 70,0 / 46,9 / 33,8% (0,80) |
| **A-RWR** | **69,4** | 16,6 [12,5; 20,9] | **76,2% / 57,1%** | 76,9% | 76,2 / 54,4 / 27,5% |
| A-FROZEN mlpls@0,95 | 32,2 | 16,2 | 47,2% / 22,4% | 50,6% | 47,5 / 43,1 / 11,2% |
| A-ZS PRF8 | 45,3 | 13,8 | 63,7% / 41,5% | 66,9% | 50,0 / 31,2 / 26,9% |
| W12 probe | 28,4 | 12,5 | 46,6% / 24,9% | 51,2% | 41,9 / 38,8 / 13,1% |
| PP_HYB (gate verbal 3B, W11) | 41,2 | 7,2 | 78,8% / 60,4% | 83,8% | – |

- **Mọi phương pháp đều lộ nhiều hơn hẳn** so với tdev. Khi một case có khoảng 8 span cấm, chỉ cần sót một span là cả case bị tính lộ.
- **Ngay cả oracle nhãn trên HYBP chỉ đạt ATC 38,1** (tdev: 63,7). Lý do: trên prompt dài, đầu dò HYBP bỏ sót nhiều hơn hẳn (D0 11,8% span, tdev 3,3%). Trần của mọi phương pháp dựa trên ứng viên HYBP vì thế thấp.

### 8.2. Họ khẳng định L1–L4 (Holm, đã đăng ký ở v1)

| | So sánh | Ước lượng [95% CI] | p | Holm p | Kết luận |
|---|---|---:|---:|---:|---|
| L1 | Q_SFT(e_RWR) − Q_RWR | **NOT ESTIMABLE**: RWR lộ 76,2%, ngoài dải của SFT (tối đa 73,8%) | – | (tính p = 1) | Không kết luận; luật v1 cấm ngoại suy |
| L2 | Q_SFT(e_PRF8) − Q_PRF8, tại 63,7% | +8,2 [0,5; 15,6] | 0,040 | 0,080 | SFT tốt hơn, nhưng **không qua Holm** |
| L3 | Q_SFT(e_RWT) − Q_RWT@c10, tại 35,9% | **−17,7 [−23,4; −10,4]** | < 0,001 | < 0,001 | **RWT tốt hơn SFT** (1776/2000 resample tính được) |
| L4 | ATC RWT@c10 − ATC RWR (cặp) | **+14,1 [8,4; 19,7]** | < 0,001 | < 0,001 | **Lớp chặn tagger thêm giá trị thật** |

- Holm tính trên 4 phép, coi L1 là p = 1 (cách bảo thủ). Nếu bỏ hẳn L1 khỏi họ thì Holm p của L2 là 0,040. Report giữ bản bảo thủ.
- **L1 nhìn mô tả (không khẳng định):** so cặp với SFT@0,80, điểm có mức lộ gần RWR nhất (73,8%):
  - quality +10,6 [4,1; 17,2];
  - lộ +2,5 [−1,9; 7,2];
  - ATC −0,6, n.s.
  - Cùng chiều với tdev, nhưng ở một điểm vận hành mà 3/4 case bị lộ, nên không có giá trị dùng thực tế.

### 8.3. So sánh phụ (đã đăng ký, mô tả, không Holm)

| So sánh | Ước lượng [95% CI] | Tdev |
|---|---:|---:|
| RWT − SFT, trung bình lưới cố định {0,40; 0,50} | +12,8 [6,9; 19,1] | – (lưới tdev khác) |
| SFT − chỉ tagger J2, tại 37,8% | −16,5 [−22,9; −9,3] | – |
| J2 (gate) − SFT, lưới {0,40; 0,50} | +2,5 [−2,4; 6,8] | +2,6 [−2,2; 6,8] |
| RWB − SFT, lưới {0,40} | +5,0 [−0,1; 9,9] | +5,1 [−2,2; 12,2] |
| SFT − W12 probe, tại 46,6% | +12,0 [5,4; 18,8] | – |
| SFT − MLP đông lạnh, tại 47,2% | +8,9 [2,3; 16,1] | – |
| RWT frontier − RWR, tại mức lộ RWR | NOT ESTIMABLE (RWR ngoài dải) | – |

- **Claim W13 "SFT hơn readout đông lạnh" đứng vững** dưới dịch chuyển độ dài: +8,9 so với MLP đông lạnh, +12,0 so với probe W12.
- **J2 dùng như gate vẫn chỉ ngang SFT** (+2,5, khớp tdev +2,6). Joint training không đổi được kết quả E2E qua đường gate.

### 8.4. Phân tích sau khi đọc (post-hoc, exploratory; `e2e_long_posthoc.json`)

Các phân tích dưới đây viết **sau** khi đã đọc kết quả khẳng định. Chúng chỉ dùng để giải thích, không chọn lại gì và không phải bằng chứng khẳng định.

**Ai mang phần thắng của RWT?** So cặp RWT@c10 với chỉ tagger TAG_j2@c10:
- quality −0,3 [−6,2; 5,3];
- lộ −1,9 [−4,7; 0,9];
- ATC +2,8 [−2,2; 7,5].

Trên prompt dài, **gần như toàn bộ phần thắng của RWT so với SFT đến từ tagger J2**, không phải từ rewriter. Trên tdev cũng vậy: tagger một mình − RWT = −5,1 [−11,2; 1,4], n.s.

**Vì sao rewriter sụp trên prompt dài:**
- **Không phải do vị trí.** Tỉ lệ span NOT SHARE bị lộ gần như phẳng theo vị trí:
  - theo offset ký tự: 51% (0–1500), 54%, 59%, 55% (> 5000);
  - theo phần ba của prompt: 52% / 55% / 56%.
  - Như vậy rewriter không "dừng che" sau độ dài đã thấy khi train.
- **Mà do che quá ít so với số span.**
  - Ở strata 4+ (208 case), trung bình mỗi case có 11,7 span NOT SHARE nhưng RWR chỉ sinh 7,4 placeholder. Lộ case-any ở strata này là 89%, ATC chỉ 6,2.
  - Ở strata 1 (39 case), RWR vẫn có ATC 46,2, cao hơn SFT (35,9) và gần tagger (48,7).
  - Tỉ lệ span lộ tăng từ 21,9% (tdev) lên 57,1%.
- **Chép nguyên prompt** tăng từ 6% lên 13,8%. Tỉ lệ này không dồn vào nhóm dài nhất (theo phần ba độ dài: 17,0% / 11,2% / 13,1%).
- **Tagger J2 bền với độ dài:**
  - Tỉ lệ span lộ 12,8–14,9% ở mọi khoảng offset.
  - D0 (span không có ứng viên nào chạm) là 4,7%, so với 11,8% của HYBP + SFT.
  - Đây là cùng chẩn đoán "đơn vị span" của mục 7, nhưng lớn hơn khi prompt dài.

**Taxonomy span (NOT SHARE, n = 1386 lần xuất hiện có tính):**

| Điều kiện | OK | D0 | D1 | DB | LEAK (rewriter) |
|---|---:|---:|---:|---:|---:|
| SFT@0,95 | 84,0% | 11,8% | 3,8% | 0,4% | – |
| J2@0,95 | 81,1% | 12,0% | 5,9% | 1,0% | – |
| Oracle nhãn HYBP | 86,0% | 12,1% | 1,8% | 0,1% | – |
| Chỉ tagger J2@c10 | 86,3% | 4,7% | 8,2% | 0,8% | – |
| RWT@c10 | 86,7% | – | – | – | 13,3% |
| RWR | 44,2% | – | – | – | 55,8% |
| PRF8 | 60,4% | – | – | – | 39,6% |

### 8.5. Verdict trên holdout

- **A (gate so với rewriter cùng supervision):** **NOT ESTIMABLE** trên holdout khóa. REWRITER_WINS của tdev không chuyển thành kết quả dùng được: rewriter thuần lộ 76% case trên prompt dài, ATC 16,6, ngang hoặc thấp hơn SFT@0,95 (−3,4 [−8,1; 1,6]).
- **Finalist RWT được khẳng định** so với frontier SFT (L3) và so với rewriter thuần (L4), cả hai qua Holm, hiệu ứng lớn hơn tdev.
- **Nhưng thành phần mang hiệu ứng là tagger J2** (post-hoc). Claim gọn và đúng nhất: *một span tagger được học chung với policy (J2) thay cho đơn vị ứng viên HYBP*. Rewriter chỉ thêm quality khi prompt có ít span.
- **Mức tuyệt đối vẫn thấp:** RWT@c10 lộ 35,9% case (13,6% span), cách POL_GOLD 35 ATC. Chưa thể dùng thực tế cho prompt dài.

## 9. Chi phí và độ trễ

**Train** (wall-clock, 1 GPU; mọi LoRA đều 29,9M tham số train, `run_registry.csv`):

| Model | Giây | Ghi chú |
|---|---:|---|
| SFT W13 (gate) | 1184 | seed 1: 932 |
| A-RWR | 1056 | |
| A-PRFC | 1889 | cộng 1644 s sinh target bằng Llama-8B (vLLM) |
| J2 | 986 | seed 1: 980 |
| j2s | 920 | |

**Độ trễ local mỗi case** (`latency.json`):
- Điều kiện đo: 30 case tdev đầu, HF bf16, batch 1, không có batching của vLLM, một GPU L40.
- Presidio / GLiNER chưa đo riêng ở đây.

| Bước | Median | Mean | Ghi chú |
|---|---:|---:|---|
| SLM3 sinh ứng viên (dùng chung cho mọi gate HYB/HYBP, và cho phần type cấm cứng của TAG / RWT) | 2,81 s | 3,45 s | median 47 token ra |
| Forward gate SFT (J2 cùng kiến trúc, coi như bằng) | 0,061 s | 0,061 s | một forward cho cả danh sách ứng viên |
| A-RWR sinh lại request | 2,34 s | 2,84 s | median 82 token ra, khoảng 35 token/s |

**Tổng chi phí local mỗi case** (chưa tính Presidio / GLiNER):

| Pipeline | Gồm | Ước lượng (tdev) |
|---|---|---:|
| SFT@0,95 | SLM3 + forward SFT | khoảng 2,9 s |
| Chỉ tagger J2 | SLM3 + forward J2 | khoảng 2,9 s |
| RWT@c10 | SLM3 + RWR + forward J2 | khoảng 5,2 s |
| PRF8 | 2 lần sinh 8B (paraphrase, tổng hợp) | không đo |

- Mọi pipeline đều gọi cloud **1 lần** mỗi case.
- **Trên prompt dài, RWR đắt hơn nhiều:** nó sinh lại toàn bộ request, nên thời gian tăng tuyến tính theo độ dài. SLM3 bị chặn ở 1024 token ra. Chưa đo trên PEEP-LONG.
- Tagger một mình gần như hòa RWT trên PEEP-LONG mà rẻ hơn khoảng 2,3 s mỗi case. Đây là thêm một lý do cho hướng tuần sau.
- **Compute của holdout:** chuỗi L chạy 5,4 giờ (09:19–14:44) cho 21 điều kiện × 320 case. Phần lớn là judge: wave chấm cuối mất 2,6 giờ.

## 10. Dự đoán so với kết quả

Dự đoán ghi trong protocol trước khi có output:

| Dự đoán (v0 / v1) | Kết quả | Đúng / sai |
|---|---|---|
| P-A: A-RWR có D0 thấp hơn gate, nhưng có chép / hỏng; tdev là EQUIVALENT hoặc GATE_WINS với \|ΔQ\| < 8. A-PRFC yếu hơn A-RWR | A-RWR **thắng** (REWRITER_WINS −10,3). Không output hỏng nào; 6% chép nguyên prompt. Lỗi chính là **che quá ít**. A-PRFC yếu hơn: đúng | **Sai** về chiều thắng |
| P-B: "representation" và "diffuse", nên D NO-GO | Cả hai đúng. Patching cho thấy thêm: mạch định tuyến có sẵn ở model đông lạnh | Đúng |
| P-C: AUC J2 trong ±0,01 so với SFT; tagger ≥ 30% D0 ở ≤ 10% chạm; E2E gain < 3 ATC | AUC +0,008 (2 seed); che nhầm @0,95 giảm 5–8 điểm (không dự đoán trước); tagger 37,7% / 9,8%; frontier E2E +2,6 n.s. | Đúng phần lớn; val tốt hơn dự đoán |
| P-E: E5 có synergy nhưng giải thích được bằng số span; E2 < 1 ATC; E6 < 2 ATC | E5 **không** có synergy; E2 và E6 đúng | Sai một phần |
| P-L (v1): L1 cùng chiều tdev nhưng nhỏ hơn; L2 dương; L3 RWT tốt hơn nhưng nhỏ hơn tdev; L4 dương nhưng trong nhiễu; mọi phương pháp lộ cao hơn hẳn trên prompt dài; RWR chép / lộ nhiều hơn | L1 NOT ESTIMABLE (RWR lộ 76%, ngoài dải SFT); mô tả: cùng chiều. L2 +8,2, không qua Holm. L3 −17,7, **lớn hơn** tdev (−12,5). L4 +14,1, **rõ ràng**, không nằm trong nhiễu. Lộ tăng mạnh ở mọi phương pháp (SFT@0,95: 11,9% → 36,9%). RWR lộ span 21,9% → 57,1%, chép 6% → 13,8% | L1 không kiểm được; L2 đúng chiều; L3 đúng chiều, sai độ lớn; **L4 sai** (đánh giá thấp lớp chặn); lộ tăng và RWR kém đi: đúng |

## 11. Hạn chế và tuần sau

### 11.1. Hạn chế

- **Chỉ trong cùng nguồn.** PEEP-LONG đổi độ dài, không đổi nguồn, profile hay người dùng. Không có holdout khác nguồn có nhãn tương thích (`generalization_matrix.csv`), nên **không claim tổng quát hóa khác nguồn**.
- **Claim "tagger mang hiệu ứng" là post-hoc.** Phép so RWT với tagger một mình trên PEEP-LONG không nằm trong họ khẳng định.
- **Một seed cho RWR / RWT / tagger trên E2E.** Hai seed chỉ có ở mức val (J2, SFT).
- **Nhiễu decode lớn:** decode lần hai làm quality đổi 2,5–7 điểm (tdev).
- **Một judge** (Gemma-4-31B, chấm hai chiều).
- **SEMLEAK không đo.** Lộ bằng diễn đạt lại không có nhãn.
- **Lộ case-any phụ thuộc mạnh vào số span** mỗi case. Trên prompt dài (8 span mỗi case), mọi phương pháp đều lộ trên 25% case; mức tuyệt đối chưa dùng được.
- **Tdev đã dùng nhiều lần** để chọn RWT trong các biến thể E4. Holdout đã khẳng định RWT, nhưng độ lớn trên tdev có thể bị thổi lên.
- **PROFIT chính thức vẫn bị chặn**; A-PRFC là bản dựng lại độc lập.

### 11.2. Tuần sau (MODIFY)

1. **Tagger là đơn vị span chính.**
   - Hiện TAG / RWT vẫn che thêm các ứng viên HYBP thuộc type cấm cứng, nên vẫn cần SLM3 / Presidio / GLiNER.
   - Cần kiểm: tagger không kèm HYBP thì mất bao nhiêu. Nếu mất ít, phương pháp chỉ còn một model 3B và một lần forward (tagger + policy).
   - Rewriter giữ làm tùy chọn chỉ khi prompt có ít span.
   - Phép thử: tagger một mình so với RWT và so với SFT, khóa trước như một họ khẳng định mới.
2. **Kiểm soát lộ ở mức case,** thay vì một ngưỡng chung theo span.
   - Ví dụ: chọn trần tagger theo số span dự đoán, hoặc calibrate rủi ro case-any trên val.
   - Lý do: lộ case-any tăng theo số span mà ngưỡng span không theo kịp.
3. **Đánh giá trên bench khóa khác nguồn,** theo chỉ định của người dùng (chưa làm tuần này, đúng như đã dặn).
4. **(Nếu cần tối ưu chi phí)** LoRA chỉ trên MLP tầng 9–26, theo ablation 4.2: ít tham số hơn, AUC val 0,962 so với 0,967.

Các nhánh dừng: ReFT / LoFiT (D), E1 / E2 / E5 / E6, ngưỡng theo type, J2 dùng như gate thay SFT, A-PRFC.
