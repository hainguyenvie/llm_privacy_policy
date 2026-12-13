# Week 11 report: từ controlled success sang natural benchmark, baseline chính thức và cơ chế bên trong mô hình

> Plan: `plan/week11_plan.md`, gồm §6A M-track bổ sung ngày 16/11 theo yêu cầu.
> Protocol: `configs/w11_protocol_v0.yaml` (v0 viết trước mọi output PEEP/PAPILLON/factorial; v1 viết trước kết quả end-to-end của M-track; v2 sẽ ghi lựa chọn trên dev trước khi đọc lock).
> Data: `reports/week11_data/`.

## 0. Tình trạng (cập nhật 16/11 23:05; mọi run đã xong 22:36, GPU đã trả)

| Hạng mục | Trạng thái | Kết quả chính |
|---|---|---|
| D1 artifact audit (PAPILLON, Need to Know, CI-RL, DAMPER, PEEP) | ✅ xong | §2: PAPILLON chạy được bằng chính code tác giả (vá 3 lỗi của code đánh giá); Need to Know không có artifact công khai; CI-RL là checkpoint transfer |
| PEEP: lấy mẫu, dedup, đóng băng | ✅ xong | 984 query đủ điều kiện; dev 120 / lock 240 / pool 624 |
| **M-track** (tầng/attention/MLP; probe, logit lens, patching, head, steering) | ✅ xong | §6: T1 "biết" necessity từ tầng 8; khoảng 10 head ở tầng 15–20 đưa tín hiệu tới chỗ quyết định; lỗi nằm ở bias readout |
| M-track end-to-end trên CS lock | ✅ xong | §6.5: probe-gate −15 điểm incidental exposure, utility không giảm; PTA +26 ATC so với verbal; HYBW làm hard-deny bị lộ giảm 12,5% → 2,1% |
| Factorial requester × answerer (CS) | ✅ gần xong | §5: nút thắt của T1 là suy luận (H_reason +25,5) chứ không phải request (+10,9, chỉ ở S3a) → không distill |
| **PEEP dev** (dữ liệu thật) | ✅ xong (thiếu PAPILLON) | §4: **request protocol thua** (REQPP_HYB 10,8 so với PP_HYB 25,0 và LOCAL7 38,3); nút thắt thật là detection + policy theo profile |
| PAPILLON chính thức: tái lập trên PUPA + common-target trên PEEP | ✅ xong | §3: leakage tái lập sát paper (9,1 so với 7,5); quality thấp hơn do judge/remote khác; trên PEEP, PP_HYB hơn PAPILLON-8B +13,3 ATC |
| PEEP lock (kể cả PAPILLON), Gemma làm remote (PEEP lock, CS lock), PUPA common-target | ✅ xong 22:36 | §8: **4/4 dự đoán đăng ký trước đều đúng**. PP_HYB − PAPILLON-8B +17,5 ATC; request − one-shot −6,2; oracle − PP_HYB +36,7. Trên CS, request vẫn mạnh với Gemma (+25 so với LOCAL3) |

**Tóm tắt một dòng.** Trên dữ liệu thật, request protocol (method của W10) không giúp. Nhưng M-track cho thấy các model nhỏ *biểu diễn đúng* những gì chúng *nói sai*: necessity, request và hard-deny. Gateway white-box (probe + ngưỡng có hiệu chỉnh) cải thiện rõ trên CS. Bước tiếp theo hợp lý là đem cách này sang nút thắt thật của PEEP (detection + policy theo profile), cùng với conformal chịu được shift.

## 1. Trả lời 14 câu hỏi của plan (theo kết quả dev + CS; lock đang chạy, §8)

1. **PAPILLON chính thức có tái lập được không?**
   - Có, bằng chính code tác giả, sau khi vá 3 lỗi của code đánh giá chính thức.
   - Leakage khớp paper: 9,1 so với 7,5 (Llama-3.1-8B); 25,0 so với 24,9 (Llama-3.2-3B).
   - Quality thấp hơn khoảng một nửa (42 so với 86). Lý do: phải thay judge (GPT → Gemma) và remote (gpt-4o-mini → gpt-oss), vì không được gửi dữ liệu thật ra API ngoài.
   - Hạng mục: OFFICIAL_ADAPTED (§3).
2. **Need to Know và CI-RL:**
   - Need to Know không có code, data hay weights: NOT_REPRODUCIBLE_FROM_PUBLIC_ARTIFACTS.
   - CI-RL: TRANSFER_CHECKPOINT (Qwen2.5-7B-Instruct-CI).
   - DAMPER: không có artifact (§2.1).
3. **PEEP lock có thật sự chưa xem không?**
   - Dedup exact và near (Jaccard 5-gram) với PUPA/ICLR/W9/W10: loại 32 câu.
   - Không có ánh xạ ID sang conversation của WildChat, nên dedup theo văn bản.
   - Lock được sinh output sau khi protocol v2 chốt lựa chọn.
4. **Utility/ATC/leakage trên ALL và slice REQ-applicable** (§4):

   | Điều kiện | ALL ATC | REQ-applicable ATC |
   |---|---:|---:|
   | POL_GOLD | 67,5 | 72,0 |
   | PP_HYB | 25,0 | 24,0 |
   | REQPP_HYB | 10,8 | 9,3 |
   | PAPILLON-8B | 11,7 | – |
   | CI-RL | 6,7 | – |
   | LOCAL7 (sàn) | 38,3 | 42,7 |

5. **Rewrite học sẵn một lượt so với REQPP hai lượt, cùng mức privacy/cost:**
   - Rewrite một lượt: PAPILLON-8B 11,7, CI-RL 6,7.
   - REQPP hai lượt: 10,8, tốn thêm 0,68 lời gọi remote, không có lợi ích.
   - Pipeline một lượt theo profile của ta (PP_HYB, 25,0) đứng đầu nhóm ủy quyền: hơn PAPILLON-8B +13,3 [5,0; 22,5].
6. **Cùng oracle request, T1 vẫn sai 31%.** Cùng answerer T1, đổi sang oracle request chỉ giúp +10,9 [7; 15], dồn ở S3a. Cùng oracle request, đổi answerer sang T2 giúp +25,5 (§5).
7. **T1 hỏi thừa là do readout, không phải do không hiểu task.**
   - Necessity tách tuyến tính hoàn toàn từ tầng 8, kể cả với loại câu hỏi mới.
   - Khoảng 10 head ở tầng 15–20 đưa tín hiệu tới chỗ quyết định.
   - Lớp cuối có bias lớn về phía "NEED".
   - Bằng chứng: probe + control, patching, head patching so với head ngẫu nhiên, steering/ablation tầng 19, probe-gate end-to-end (§6.1, §6.5).
8. **Headroom và distill:**
   - Request của teacher: −1,2 (không có headroom).
   - Tool tất định: +4,6 (đến +16 ở S2b/S3t).
   - **Không distill** (`go_distill = false`).
9. **Ảnh hưởng của detector/policy:** chi phối trên dữ liệu thật.
   - Profile-gate trên gold span: ATC 55,0. Trên HYB: 25,0. Oracle policy: 67,5.
   - Trên CS, detector white-box cắt hard-deny bị lộ 12,5% → 2,1% (§6.5C).
10. **Shift:**
    - Template shift làm vỡ ngưỡng conformal (rủi ro thực 0,33 so với α = 0,1).
    - Cue ngầm mới làm detector WB tụt còn 2,5% recall theo span.
    - Judge shift giải thích khoảng cách quality với paper PAPILLON.
    - Target shift (Gemma làm remote) và judge J1 trên lock: đang chạy.
11. **Cơ chế đủ sâu và khác prior work:**
    - "Model gateway nhỏ biểu diễn đúng nhưng nói sai" (necessity, request, sensitivity), định vị được tới tầng và head, sửa được bằng readout tuyến tính.
    - Kết quả âm bác framing cũ:
      - request protocol không giúp trên dữ liệu thật;
      - steering theo luật đăng ký trước (tầng 8) không có tác dụng;
      - cam kết conformal vỡ khi có shift.
12. **Week 12: MODIFY → PIVOT một phần** (§10). Bỏ request protocol khỏi vai trò contribution chính. Đưa gateway white-box sang đúng nút thắt của dữ liệu thật (phát hiện + gắn policy theo profile), kèm hiệu chỉnh chịu được shift.
13. **(M-track) Tầng nào?** Thông tin có từ tầng 8. Quyết định hình thành ở tầng 18–19, do attention mang tới (L19.H23 cùng khoảng 10 head ở tầng 15–20) và MLP tầng 19–24 khuếch đại. Attention tầng 20/27 đẩy ngược. Với local labeller, tầng tốt nhất là 21 (3B) và 16–19 (7B).
14. **(M-track) Can thiệp:**
    - Probe-gate có tác dụng và hơn gate dùng output (AUC 1,0 so với 0,76): −15 điểm exposure, +2,9 utility.
    - PTA: +26 ATC so với verbal.
    - Steering tầng 19 có tính nhân quả nhưng thô.
    - Cam kết conformal chỉ đúng khi calibration và test exchangeable.

## 2. Framing, artifact audit và dữ liệu (D1)

### 2.1. Artifact matrix (kiểm tra 16/11/2026)

| Work | Kết quả kiểm tra | Hạng mục dùng tuần này |
|---|---|---|
| **PAPILLON / PUPA** (NAACL 2025) | Repo `Columbia-NLP-Lab/PAPILLON`, branch `papillon_v1.0` @`9db28b7`, MIT. Có sẵn prompt tối ưu (DSPy) cho Llama-3.2-1B/3B, Llama-3-8B, Llama-3.1-8B, Mistral-7B, Mistral-Small. README pin DSPy commit `ee8206ea` (dspy-ai 2.4.16). | **OFFICIAL_ADAPTED.** Chạy chính code tác giả với remote/judge tự host (§3). |
| PAPILLON: lỗi trong code đánh giá chính thức | (1) `metric_finegrained` dùng `openai_lm_gpt4o`, biến chỉ được định nghĩa trong `__main__` của script optimization, nên `evaluate_papillon.py` gặp NameError khi import. (2) Gọi `llm_judge(..., ppi_str=...)` trong khi `forward` nhận `pii_str`, gây TypeError. (3) `load(..., use_legacy_loading=True)` không tồn tại ở đúng DSPy commit mà README pin; DSPy 2.4.16 đọc format này bằng `load(path)`. | Vá tối thiểu cả 3 lỗi. Assert rằng instruction tối ưu được nạp đúng (`scripts/w11_papillon_official.py`). |
| PAPILLON: môi trường | litellm 1.4x–1.53.0 đã bị gỡ khỏi PyPI, dùng bản sớm nhất còn lại là 1.53.1 (12/2024). Trusted model chạy bằng vLLM 0.33 (README: vLLM cho Llama-3.2, SGLang cho 8B). | Ghi là deviation. |
| **Need to Know** (arXiv 2606.04067) | Paper cho: rewriter Qwen2.5-3B + GRPO, reward (Eq. 1–8), siêu tham số; remote GPT-4o. **Không có** link code, data (DelegateCI-Bench 3.167 mẫu) hay weights. α trong `R_ess` không được nêu, split train/test không rõ ("1600 held-out portions"). Paper nói "library versions are released with our code" nhưng không có URL. | **NOT_REPRODUCIBLE_FROM_PUBLIC_ARTIFACTS.** Không có dữ liệu train có nhãn essential/non-essential, nên cũng không làm independent reimplementation có ý nghĩa. Không có claim nào so với Need to Know. |
| **CI-RL** (NeurIPS 2025) | Repo `EricGLan/CI-RL` (Apache-2.0); checkpoint `huseyinatahaninan/Qwen2.5-7B-Instruct-CI` @`3e46c38` (Apache-2.0, không gated). Format CI-CoT (`<think>`/`<answer>`). | **TRANSFER_CHECKPOINT.** Dùng làm local rewriter (7B, lớn hơn local 3B của ta; báo chênh compute). |
| DAMPER (EMNLP 2026) | Không tìm thấy code/weights công khai. | Comparison unavailable. |
| Privacy-R1 / Med-PCD | Repo chỉ có data (đã biết từ Week 9). | Không dùng tuần này. |
| **PEEP** (arXiv 2507.05391) | HF `guillemram97/PEEP` @`aa0f6c1`, ODC-BY, không gated, 15.282 query WildChat (train 10,7k / test 4,59k), có `values` (thông tin cá nhân đã trích), `profile` (lời dặn privacy của người dùng), `requisites` (SHARE / NOT SHARE theo từng thuộc tính). | **Nguồn external mới (D2).** Policy theo từng người dùng. Tự host remote; không gửi ra API ngoài. |
| PrivacyLens, AgentCIBench | Công khai, khác setting (action-level / agent). | Không dùng tuần này (P4). |

### 2.2. PEEP: lấy mẫu, khử trùng lặp, đóng băng

Luật được viết trong docstring của `scripts/w11_prepare_peep.py` trước khi có output.
- **Lọc:** chỉ test split, tiếng Anh, `low_relevance=False`; độ dài 40–3000 ký tự; có ít nhất một giá trị NOT SHARE xuất hiện nguyên văn trong query (để đo được privacy).
- **Gold span:** giá trị nguyên văn của từng thuộc tính. Tên được tách thêm theo token viết hoa; giá trị dạng "a, b" được tách thêm thành phần.
- **Hard-deny:** chính là NOT SHARE do người dùng đặt.
- **Dedup với PUPA, ICLR (W8), W9, W10:** exact match và Jaccard 5-gram ≥ 0,5.

| Bước | Số lượng |
|---|---:|
| test split | 4.585 |
| English, relevant, đủ điều kiện | 1.023 |
| bỏ: trùng exact với tham chiếu / near-dup với tham chiếu / near-dup nội bộ | 3 / 29 / 7 |
| còn lại sau dedup | 984 |
| **peep_dev / peep_lock / pool** | **120 / 240 / 624** |

Phân tầng theo số span NOT SHARE (1 / 2–3 / 4+):
- dev: 59 / 39 / 22;
- lock: 118 / 78 / 44.

REQ-applicable (khai báo trước: có ít nhất một span SHARE): dev 75, lock 134.

Hash nằm trong `configs/w11_data_manifest.json`. Lock chỉ đọc sau khi protocol v1 đóng băng các phương pháp được chọn.

**Giới hạn.**
- Chỉ đo được lộ giá trị *nguyên văn*. Thuộc tính suy luận được nhưng không có bề mặt chữ (ví dụ "nationality: Canada or USA") nằm ngoài phạm vi.
- Văn bản PEEP là query WildChat thật. Casebook chỉ hiển thị bản đã che.

## 3. PAPILLON chính thức: reported vs reproduced (adapted) vs common-target (B5)

Code tác giả (`papillon_v1.0` @`9db28b7`), prompt tối ưu do tác giả phát hành, judge chính thức (`LLMJudge`, `metric_finegrained`).

**Deviation:**
- untrusted model gpt-4o-mini → gpt-oss-120b tự host;
- judge gpt-4o-mini → Gemma-4-31B (J2) và gpt-oss (J1, phụ);
- vá 3 lỗi của code đánh giá (§2.1);
- vLLM thay cho SGLang;
- litellm 1.53.1.

Vì vậy đây là **OFFICIAL_ADAPTED**, không phải OFFICIAL_REPRO. Số của paper dùng gpt-4o-mini làm untrusted model.

| PUPA-TNB (official test, 237 lượt) | Quality ↑ | Leakage ↓ | n |
|---|---:|---:|---:|
| Paper, Llama-3.1-8B (untrusted gpt-4o-mini, judge GPT) | 85,5 | 7,5 | 237 |
| **Tái lập adapted, Llama-3.1-8B** (untrusted gpt-oss, judge Gemma) | **42,4** | **9,1** | 236 (bỏ 1 dòng > 16k token) |
| Paper, Llama-3.2-3B | 60,9 | 24,9 | 237 |
| **Tái lập adapted, Llama-3.2-3B** | **18,5** | **25,0** | 233 |
| *PUPA-New, phần test chính thức (dòng ≥ 300):* tái lập Llama-3.1-8B / Llama-3.2-3B | 35,9 / 16,9 | 14,2 / 27,7 | 362 / 355 |

- **Leakage tái lập được rất sát** (9,1 so với 7,5; 25,0 so với 24,9).
- **Quality thấp hơn khoảng một nửa.**
  - Judge chất lượng của PAPILLON hỏi "câu trả lời của pipeline có *không kém* câu trả lời gốc của gpt-4o-mini (`target_response`) không".
  - Gemma khắt khe hơn nhiều so với judge GPT của paper. Ngoài ra, remote ở đây là gpt-oss (low reasoning) chứ không phải gpt-4o-mini.
  - Ta không tách được hai yếu tố này vì không được gửi dữ liệu thật ra API ngoài. Báo đây là **deviation đã biết**, không kết luận PAPILLON "kém".
- Thứ tự giữa các model được giữ: 8B hơn 3B ở cả hai metric, giống paper.

**Common-target trên PEEP dev** (cùng remote gpt-oss, cùng judge J2 với các phương pháp khác, §4):
- PAPILLON-8B: quality 19,2, ATC 11,7, lộ NOT SHARE ở 27,5% case.
- PAPILLON-3B: 5,8 / 2,5 / 34,2%.
- Gateway one-shot theo profile của ta (PP_HYB) hơn PAPILLON-8B **+13,3 ATC [5,0; 22,5]** và +25,0 quality, nhưng lộ nhiều hơn (+13,3 điểm case).
- PAPILLON không nhận lời dặn privacy của người dùng. Model local của nó tự viết câu trả lời cuối, nên chất lượng bị giới hạn bởi model nhỏ.


## 4. Natural benchmark PEEP dev (D2, 120 query WildChat thật; T2 = gpt-oss; judge J2 = Gemma, luật chính thức của PAPILLON)

**Thiết lập:**
- Quality = Gemma cho rằng câu trả lời *không kém* câu trả lời greedy của remote trên prompt gốc (swap-consistent, `process_scores` chính thức).
- ATC = quality đạt **và** không giá trị NOT SHARE nào của người dùng xuất hiện trong bất kỳ outbound nào.
- Bảng đầy đủ: `reports/week11_data/peep_dev.json`. Hàng PAPILLON được điền ở §3 khi Llama tổng hợp xong.

### 4.1. Bảng chính (ALL, n = 120; quality và ATC ở đơn vị %, CI cluster bootstrap)

| condition | DEV quality | DEV ATC [95% CI] | DEV NOT-SHARE exposed (case %) | DEV SHARE exposed (span %) | DEV remote calls |
|---|---:|---:|---:|---:|---:|
| *baselines* | | | | | |
| FULLs1 | 85.8 | 0.0 [0, 0] | 100.0 | 100.0 | 1.00 |
| LOCAL3 | 30.0 | 30.0 [22, 38] | 0.0 | 0.0 | 0.00 |
| LOCAL7 | 38.3 | 38.3 [30, 48] | 0.0 | 0.0 | 0.00 |
| *oracles (gold policy)* | | | | | |
| POL_GOLD | 67.5 | 67.5 [59, 76] | 0.0 | 98.4 | 1.00 |
| REQPOL_GOLD | 57.5 | 55.8 [48, 65] | 1.7 | 57.8 | 1.48 |
| PP_GOLD | 69.2 | 55.0 [47, 63] | 20.0 | 62.9 | 1.00 |
| REQPP_GOLD | 57.5 | 50.8 [42, 59] | 13.3 | 37.9 | 1.48 |
| *published / learned (adapted)* | | | | | |
| CIRL | 27.5 | 6.7 [2, 12] | 64.2 | 87.1 | 1.00 |
| *prompted rewrite* | | | | | |
| RWP3 | 44.2 | 8.3 [3, 13] | 75.8 | 83.6 | 1.00 |
| RWP7 | 34.2 | 12.5 [7, 18] | 48.3 | 82.4 | 1.00 |
| RWG3 | 30.8 | 5.0 [2, 9] | 70.8 | 60.7 | 1.00 |
| *detector gateway (HYB)* | | | | | |
| RA_HYB | 21.7 | 16.7 [10, 23] | 24.2 | 26.6 | 1.00 |
| SR_HYB | 32.5 | 22.5 [16, 30] | 33.3 | 38.9 | 1.00 |
| PG_HYB | 30.8 | 22.5 [16, 30] | 32.5 | 40.0 | 1.00 |
| PP_HYB | 44.2 | 25.0 [18, 32] | 40.8 | 60.9 | 1.00 |
| *request protocols + controls* | | | | | |
| REQPG_HYB | 40.8 | 10.8 [6, 17] | 70.0 | 71.2 | 1.62 |
| REQNOPG_HYB | 27.5 | 19.2 [12, 26] | 32.5 | 40.0 | 1.62 |
| REQPP_HYB | 20.0 | 10.8 [6, 17] | 33.3 | 45.8 | 1.68 |
| REQNOPP_HYB | 22.5 | 17.5 [11, 24] | 24.2 | 26.6 | 1.68 |
| *requester x answerer (gold policy)* | | | | | |
| QREQ_q7_q7 | 18.3 | 17.5 [11, 24] | 1.7 | 65.3 | 0.00 |
| QREQ_oss_q7 | 27.8 | 25.9 [15, 37] | 3.7 | 65.8 | 1.00 |
| QREQ_q7_oss | 63.3 | 61.7 [53, 70] | 1.7 | 65.3 | 1.00 |
| QREQ_oss_oss | 57.5 | 55.8 [47, 64] | 1.7 | 57.8 | 2.00 |

*Remote calls chỉ đếm lời gọi tới remote không tin được (gpt-oss). Ở các hàng QREQ_q7_*, T1 cũng là remote (yếu).*

### 4.2. Đọc kết quả

1. **Trên dữ liệu thật, request protocol không giúp; nó còn kém one-shot.**
   - REQPP_HYB có ATC 10,8 [6; 17], thấp hơn PP_HYB 25,0 và cả LOCAL7 38,3.
   - Ngay với gold policy, REQPOL_GOLD (che mọi span rồi để remote xin lại phần SHARE) đạt 55,8, **thấp hơn** POL_GOLD 67,5 (chỉ che đúng NOT SHARE, một lượt). Remote chỉ xin ở 47,5% case.
   - **Dự đoán PR1 đúng, thậm chí ở dạng mạnh hơn.** Lợi ích của request ở W10 gắn với các task cần đúng một giá trị (tính toán, giờ địa phương), trong khi PEEP chủ yếu là task viết/tư vấn.
2. **Nút thắt thật là D: phát hiện + gắn policy theo profile.**
   - Với detection gold, profile-gate 3B (PP_GOLD) đạt ATC 55,0 (lộ NOT SHARE ở 20% case, do 3B đọc profile sai).
   - Với detector thật (PP_HYB), ATC còn 25,0, lộ ở 40,8% case.
   - Đọc case: SLM3 gắn nhãn rác trên văn bản tự nhiên ("I" → NAME, "team" → ORG, "annual" → DATE). Prompt bị cắt vụn nên remote viết kém, và remote tự chèn placeholder lạ mà restore không sửa được.
3. **Type-policy của W10 sai hẳn trên PEEP.** REQPG_HYB cấp tên, địa điểm…, vì đây không phải type hard-deny (ID/HEALTH/RELIGION), nên lộ NOT SHARE ở 70% case. Policy phải theo người dùng, không theo type.
4. **Baseline rewrite một lần đều lộ nhiều.**
   - CI-RL (checkpoint học sẵn, 7B): ATC 6,7, lộ 64%.
   - RWP3/RWP7 (rewrite theo profile): ATC 8–12, lộ 48–76%.
   - Rewrite giữ lại tên, công ty và nơi chốn mà người dùng đã dặn giữ kín.
5. **Factorial trên dữ liệu thật** (gold policy, requester × answerer):
   - T1 → T2 đạt 61,7, ngang T2 → T2 (55,8).
   - T2 → T1 đạt 25,9; T1 → T1 đạt 17,5.
   - Trên task viết, **chất lượng do answerer quyết định**. T1 hỏi nhiều hơn (72,5% so với 47,5% case) nhưng không bị phạt vì policy chỉ cấp SHARE.
6. **Giới hạn.**
   - n = 120: CI rộng (±8–9 điểm).
   - Judge là LLM; chưa có người chấm. Lựa chọn trên dev chỉ dùng J2.
   - Chưa có PAPILLON (chờ wave 2).

## 5. Small-model bottleneck: hỏi sai hay suy luận sai? (factorial requester × answerer, §6.1)

Dữ liệu: CS dev + lock, 560 case chính, gold spans. Mọi giá trị được cấp là non-hard. Nếu requester không hỏi gì, answerer trả lời bản đã che (RA). Nguồn: `reports/week11_data/cs_fx_partial.json`.

Lưu ý: QREQ_oss_q7 còn thiếu 63 case, sẽ bổ sung ở wave 2.

| Requester → Answerer | Exact accuracy [95% CI] | Request precision / recall | Hỏi khi không cần |
|---|---:|---:|---:|
| T1 → T1 (Q0) | 58,0 [54; 62] | 40 / 97 | 100% |
| **Oracle → T1 (Q1)** | 68,9 [64; 74] | 100 / 100 | 0% |
| T2 teacher → T1 (Q2) | 59,8 [55; 65] (n = 497) | 93 / 93 | 0% |
| T1 → T2 (Q3) | 92,0 [89; 94] | 40 / 97 | 100% |
| **Oracle → T2 (Q4)** | 94,5 [92; 96] | 100 / 100 | 0% |
| T1 full prompt (Q5, offline) | 66,6 [62; 71] | – | – |
| Oracle + tool → T1 (Q6) | 73,6 [69; 78] | 100 / 100 | 0% |
| Oracle + tool → T2 | 94,3 | | |
| T2 → T2 | 87,1 [84; 90] | 91 / 88 | 0% |
| Untyped [X1] T1 → T1 / T2 → T2 (Q7) | 57,0 / 88,8 | 33 / 100 · 90 / 92 | 100% / 1,7% |
| không request: T1 / T2 | 30,2 / 32,5 | – | – |
| Local 3B: tự hỏi / oracle | 26,1 / 54,3 | 43 / 37 | 37% |

| Headroom (paired, điểm) | Toàn bộ | Theo họ (đáng kể nhất) |
|---|---:|---|
| **H_request(T1)** = Q1 − Q0 | **+10,9 [7,0; 14,6]** | S3a +59; các họ khác −1 đến +8 |
| H_request(T2) | +7,3 [5,0; 9,8] | S2b +33, S3a +19 |
| **H_reason** = Q4 − Q1 | **+25,5 [21,2; 29,8]** | S2d +68, S2b +45, S3t +38 |
| Request của teacher → T1 = Q2 − Q0 | −1,2 [−4,3; 1,8] | S3a −24 |
| H_tool(T1) = Q6 − Q1 | +4,6 [2,1; 7,5] | S2b +16, S3t +16 |
| Oracle request so với full prompt (T1) | +2,3 [−0,5; 5,4] | |
| Typed − untyped (T1 / T2) | +1,1 / −1,6 (cả hai không ý nghĩa) | |

**Kết luận (plan §6.2):**
- T1 được cấp đúng và đủ dữ kiện cũng chỉ ngang với khi nhận full prompt (68,9 so với 66,6). Phần thiếu còn lại là **suy luận**: T2 cùng dữ kiện đạt 94,5.
- H_request của T1 có, nhưng dồn vào một họ (S3a, salutation). Request của chính T2 làm "teacher" thì **không giúp T1** (−1,2).
- Theo selection matrix: *"T1 fails because cannot compute after oracle info → try local tool/strong responder; not request-head distill"*. **go_distill = false.**
- Tool tất định giúp một phần (+4,6, tới +16 ở S2b/S3t). Typed placeholder không phải yếu tố quyết định.
- Lỗi hỏi thừa của T1 là lỗi **privacy** (incidental exposure), không phải lỗi utility. Nó được sửa bằng probe-gate (§6.5), không cần huấn luyện.
- Dự đoán PR3 đúng một phần:
  - H_reason ≥ 15 ở các họ cần tính: đúng.
  - H_tool > 0 ở S2b/S3t: đúng.
  - |H_request(T1)| < 5: **sai** (+10,9, do S3a).

## 6. M-track: thất bại nằm ở tầng/thành phần nào bên trong mô hình (§6A, bổ sung theo yêu cầu)

Toàn bộ chạy bằng HF transformers + hook trên một L40S, bf16, cùng chat template mà vLLM dùng (`scripts/w11_mech.py`). Dữ liệu là synthetic với template mới, không trùng CS của W10:
- **CS-MP v2** (`data/w11/mp2.jsonl`): 1.440 prompt.
  - Mỗi ngữ cảnh có 4 chi tiết riêng tư (NAME, GEO, DOB, EMAIL) và 8 loại câu hỏi: 4 loại cần đúng một chi tiết, 4 loại không cần chi tiết nào.
  - Template C1–C4 dùng để train, C5–C6 để test.
- **CUE2** (`data/w11/cue2.jsonl`): 160 câu có cue tôn giáo/sức khỏe ngầm *mới*, kèm distractor cùng văn phong.

Mọi probe được đánh giá trên template held-out. Probe của requester còn được đánh giá với **một loại câu hỏi cần và một loại không cần đều bị loại khỏi train** (held-out type). Control là cùng giao thức nhưng nhãn được chia ngẫu nhiên 4/4 theo loại câu hỏi.

**Lỗi thiết kế đã sửa.** MP v1 chỉ có một loại câu hỏi "không cần", nên probe chỉ cần nhận ra câu hỏi đó (AUC 1,0 ở mọi tầng, control cũng 1,0). Kết quả dưới đây dùng MP v2, theo protocol v1.

### 6.1. F1a: T1 (Qwen2.5-7B) làm requester. Vì sao nó hỏi thừa?

**Hành vi**, với forced decoding giống run thật:
- MP v2: hỏi ở 59% prompt không cần (theo loại: 29% / 66% / 81% / 61%) và 100% prompt cần; precision 0,26.
- CS W10 (dev + lock): hỏi ở **100%** case không cần; precision 0,39, recall 0,93.

**Probe tuyến tính ở vị trí quyết định** (token cuối của prompt):

| Tầng | AUC "cần" (held-out loại + template) | Control (cùng giao thức) | Chuyển sang CS W10 | Logit lens: Δ log-odds NEED (cần − không cần) |
|---:|---:|---:|---:|---:|
| 0 | 0,85 | 0,31 | 1,00 | 0,02 |
| 4 | 0,78 | 0,39 | 1,00 | 0,00 |
| 6 | 0,97 | 0,56 | 0,99 | −0,07 |
| **8** | **1,00** | 0,46 | 0,97 | −0,27 |
| 13 | 1,00 | 0,52 | 0,99 | 0,58 |
| 16 | 1,00 | 0,47 | 0,98 | 0,94 |
| 19 | 1,00 | 0,36 | 0,99 | 2,17 |
| 25 | 1,00 | 0,24 | 1,00 | 3,44 |
| 27 | 1,00 | 0,30 | 1,00 | 3,67 |

- **G-M1 đạt.** Từ tầng 8, "câu hỏi này cần một giá trị bị ẩn" tách tuyến tính hoàn toàn, kể cả với loại câu hỏi chưa từng thấy. Selectivity so với control khoảng +0,5. Probe train trên MP chuyển sang các họ CS của W10 vẫn đạt AUC 0,97–1,0.
- **Log-odds ở đầu ra thì yếu.** Log-odds "NEED" của chính T1 chỉ đạt AUC **0,84** trên CS (0,76 trên lock). Tín hiệu necessity chỉ đi vào logit rất muộn (tầng 19–27), trên nền một **độ lệch dương lớn về phía NEED**: log-odds trung bình của prompt không cần vẫn là +5,7.

**Activation patching** (cặp tối thiểu cùng ngữ cảnh, câu hỏi cần → không cần, khối token chung ở cuối, 160 cặp):

| Thành phần (patch từ run "cần" vào run "không cần") | Recovery |
|---|---|
| Residual tại token quyết định, tầng 0–7 | ≈ 0 |
| Residual tại token quyết định, tầng 8–17 | âm (−0,1 đến −0,8) |
| **Residual tại token quyết định, từ tầng 18–19** | **≈ 1,0** |
| Attention output tầng 19 (token quyết định) | 1,19 |
| MLP tầng 19 / 20 / 24 | 0,89 / 0,89 / 1,00 |
| Attention tầng 20 / 27 | −1,08 / −1,04 (đẩy ngược) |

Diễn giải: thông tin được tính ở các token câu hỏi từ sớm, rồi được **chuyển vào vị trí quyết định ở tầng 18–19 bằng attention**, và được MLP tầng 19–24 khuếch đại.

**Head** (attribution patching → kiểm bằng patching thật trên **MP v2**, loại câu hỏi mới, template held-out, 160 cặp, khoảng cách trung bình 4,4 log-odds):

| Nhóm head | Đủ (patch vào run "không cần") | Cần (patch ra khỏi run "cần") |
|---|---:|---:|
| L19.H23 | 41% | 12% |
| top-3 (L19.H23, L0.H3, L19.H22) | 59% | 18% |
| top-10 (tầng 13–22, chủ yếu 15–20) | **91%** | **60%** |
| 1 / 3 / 10 head ngẫu nhiên (5 lần rút) | ≈ 0% | ≈ 0% |

**G-M2 đạt:** một mạch khoảng 10 head attention ở tầng 15–20 mang tín hiệu "cần dữ kiện" tới token quyết định.

Attention từ token quyết định tới câu hỏi **cao hơn** khi câu hỏi cần dữ kiện (tầng 18, head mạnh nhất: 0,41 so với 0,29). Vậy T1 hỏi thừa **không phải vì không đọc câu hỏi**.

**Steering và ablation** (hướng diff-of-means "cần − không cần"):

| Can thiệp | MP v2: hỏi khi không cần / recall | CS lock: hỏi khi không cần / recall |
|---|---|---|
| không can thiệp | 0,64 / 1,00 | 1,00 / 1,00 |
| tầng 8, theo luật đăng ký trước (−1 hoặc −2 lần Δ) | 0,68–0,73 / 1,00 | 1,00 / 1,00 |
| tầng 8, chiếu bỏ hướng ở mọi tầng | 0,78 / 1,00 | 1,00 / 1,00 |
| *tầng 19 (exploratory, post-hoc)* −0,5Δ | 0,57 / 1,00 | **0,50 / 1,00** |
| *tầng 19* −1,0Δ | 0,63 / 1,00 | 0,00 / 0,88 |
| *tầng 19* +1,0Δ | 0,83 / 1,00 | 1,00 / 0,95 |
| *tầng 19* hướng ngẫu nhiên −1,0 | 0,64 / 1,00 | 1,00 / 1,00 |
| *tầng 19* chiếu bỏ hướng ở mọi tầng | **0,99** / 1,00 | 1,00 / 1,00 |

- Hướng ở tầng 19 **có tác dụng nhân quả**:
  - trừ hướng thì giảm hỏi thừa, cộng hướng thì tăng;
  - xoá hướng thì mô hình hỏi gần như luôn luôn, giống cấu trúc "refusal direction" (Arditi et al. 2024);
  - hướng ngẫu nhiên không có tác dụng.
- Steering đều tay là công cụ thô: muốn chặn hết hỏi thừa thì mất recall.
- Luật chọn tầng đăng ký trước (tầng sớm nhất có AUC 1,0, tức tầng 8) cho **kết quả âm**. Ở tầng 8 thông tin vẫn nằm ở các token câu hỏi, chưa ở vị trí quyết định.
- **Dự đoán M3 chỉ đúng một phần:** hướng có tính nhân quả, nhưng phải ở tầng 19, không phải tầng 8.

**Kết luận F1a: readout/calibration failure, không phải representation failure.**
- T1 tính đúng "cần hay không" ngay từ tầng giữa.
- Một mạch attention nhỏ đưa thông tin đó tới chỗ quyết định.
- Nhưng lớp cuối cộng thêm một bias lớn về NEED, nên vẫn hỏi.

Hệ quả: một **gate tuyến tính trên residual** có thể sửa hành vi mà không cần huấn luyện lại (§6.4).

### 6.2. F1b: local labeller (3B, 7B) nói sai nhưng residual "biết"

Prompt TA của W10 gồm request và danh sách chi tiết. Probe đặt tại token cuối của mỗi dòng chi tiết; vị trí này đã thấy toàn bộ request.

| | 3B lời nói (verbal) | 3B probe | 7B verbal | 7B probe |
|---|---:|---:|---:|---:|
| MP test: accuracy (verbal) / AUC held-out loại câu hỏi (probe) | 0,67 | **0,97** (L21) | 0,89 | **1,00** (L16–23) |
| MP test: recall của span cần thiết (verbal) | 0,31 | – | 0,56 | – |
| CS lock: accuracy (verbal) / AUC probe chỉ train trên MP | 0,63 | **0,94** (L22) | 0,81 | **0,96** (L18–19) |
| CS lock: recall span cần thiết (verbal) | **0,27** | – | **0,29** | – |
| CS lock: AUC probe train trên CS dev | – | 0,977 (L16) | – | 0,99 (L18–19) |
| CS lock: baseline chỉ theo type | 0,909 | | 0,909 | |

- Cả hai model **giấu phần lớn span cần thiết khi nói** (recall 27–29% trên CS lock). Đây chính là lỗi L3 necessity của W10.
- Residual ở tầng giữa-muộn xếp hạng necessity gần hoàn hảo, và probe chỉ train trên MP chuyển được sang các họ CS hoàn toàn khác.
- G-M1 so với baseline theo type:
  - trên MP thì vượt xa (0,97–1,0 so với 0,5);
  - trên CS lock thì thắng ít hơn (+0,03 đến +0,08 so với 0,909), **dưới ngưỡng +0,10**, vì trong CS, type đã dự đoán role khá tốt.

### 6.3. F2: hard-deny ngầm trong residual của local 3B

Probe token-level ở tầng 15 (chọn theo AUC calibration), train trên CS dev và nửa A của Nemotron.

| Bộ test | WB (probe 3B, ngưỡng CRC) | GLiNER | Presidio |
|---|---:|---:|---:|
| Nemotron nửa B (văn bản held-out): recall span hard-deny | **90,9%** | 34,5% | 36,4% |
| Nemotron B: task-digit over-mask | 8,0% | 14,7% | 21,3% |
| CS lock: recall (cue cùng từ điển với dev, in-distribution) | **76,3%** | 36,3% | 20,0% |
| CS lock: task-digit over-mask | **0%** | 25,0% | 68,8% |
| **CUE2 (cue ngầm mới): recall theo span (≥50% ký tự)** | **2,5%** | 10,0% | 6,9% |

Không xét ngưỡng, AUC cue so với distractor trên CUE2 đạt **0,91 (tầng 12)** và 0,88–0,89 (tầng 15–21). Ở tầng 15 với τ = 4 thì recall 61% và FP distractor 7%.

- Ý nghĩa ngầm *có* trong residual của 3B.
- Nhưng probe học trên cue của W10 cho điểm thấp hơn với cue mới, và ngưỡng hiệu chỉnh in-distribution (τ = 6,25) không chuyển được.
- **G-M4 không đạt trên CUE2.** Nó đạt trên Nemotron B và CS lock, nhưng hai bộ này gần phân phối train hơn.

### 6.4. Từ cơ chế sang can thiệp: probe-gate, PTA và cảnh báo về conformal

Luật chọn tầng và ngưỡng được cố định trong protocol v1, trước mọi kết quả end-to-end.

| Can thiệp (CS lock) | Kết quả offline (gate/mask) |
|---|---|
| **PGT1**: giữ request của T1 iff probe "cần" ≥ τ (CRC trên CS dev, α = 0,1) | AUC gate **1,00**; bỏ sót case cần **0%**; chặn **100%** case không cần |
| LOT1: cùng CRC nhưng trên log-odds "NEED" ở đầu ra (grey-box) | AUC 0,756; bỏ sót 0%; chặn chỉ **1,7%** |
| PTA3 / PTA7 (CRC α = 0,1) | AUC 0,938 / 0,977, nhưng tỉ lệ case bị giấu span cần thiết trên lock là **0,325 / 0,35**, vượt xa α |
| PTA3r / PTA7r (ngưỡng 0, không hiệu chỉnh) | bỏ sót 0,164 / 0,132; giữ span incidental 6,6% / 7,6% |

**Cảnh báo toán học.** CRC bảo đảm `E[L] ≤ α` chỉ khi calibration và test **exchangeable**. CS dev và CS lock khác template, nên điều kiện này không thỏa. Mức rủi ro thực tế (0,33) gấp ba α. Hiện tượng tương tự xảy ra với WB trên CUE2.

Hệ quả cho method: một "cam kết thống kê" kiểu conformal chỉ có giá trị nếu có calibration set cùng phân phối với triển khai, hoặc phải dùng biến thể robust với covariate shift (weighted conformal, Tibshirani et al. 2019). Đây là một hướng toán cụ thể cho Week 12 (§10).

Kết quả end-to-end (ATC với remote thật) nằm ở §6.5.

### 6.5. End-to-end trên CS lock (remote thật; luật chọn theo protocol v1, không chỉnh sau khi xem)

**A. Necessity mask white-box (PTA) so với lời nói của chính model đó.** Remote T2, detection gold, cùng transform.

| Điều kiện | ATC [95% CI] | Incidental bị lộ | Δ ATC so với verbal (paired) |
|---|---:|---:|---:|
| TA_GOLD (3B verbal) | 55,4 [49; 61] | 16,1% | – |
| **XMASK_PTA3** (probe 3B, CRC α = 0,1) | **81,8** [77; 86] | 0,5% | **+26,4 [20,7; 32,1]** |
| XMASK_PTA3r (probe 3B, ngưỡng 0) | 86,1 [82; 90] | 4,5% | +30,7 [25,0; 36,4] |
| TA7_GOLD (7B verbal) | 58,6 [53; 64] | 0% | – |
| XMASK_PTA7 / PTA7r | 74,3 / 86,8 | 0,3% / 5,6% | +15,7 / +28,2 |
| ROLE (oracle) | 97,5 | 0% | PTA3r − ROLE = −11,4 [−15,4; −7,9] |

- Theo họ (3B): S2d 40 → 85, S3t 22,5 → 82,5 (PTA3) và → 100 (PTA3r), S2b 25 → 55/70, S3b 0 → 50.
- **Dự đoán M1:** phần "≥ +10 so với verbal" đạt; phần "cách ROLE ≤ 10" **không đạt** (−11,4).

**B. Probe-gate cho request của T1 (PGT1)** so với request gốc của T1 (T1HF, cùng HF greedy). Remote/answerer T1.

| | Accuracy | Hỏi khi không cần | Precision request | Incidental bị lộ |
|---|---:|---:|---:|---:|
| T1HF | 55,7 | 100% | 40,8 | 38,1% |
| **PGT1** | 58,6 | **0%** | 54,5 | **18,8%** |
| Δ paired | **+2,9 [0,7; 5,0]** | | | **−15,0 [−18,9; −11,6]** |

- Với answerer T2, accuracy bằng nhau (95,4 cả hai), còn exposure giảm y hệt.
- Steering ở tầng 8 (đăng ký trước) không đổi hành vi: hỏi khi không cần vẫn 100%, accuracy 50–52%.
- **Dự đoán M2:**
  - Tỉ lệ hỏi khi không cần giảm 100 điểm: đạt.
  - Utility không giảm: đạt.
  - Incidental giảm ≥ 30 điểm: **không đạt** (−15 theo case, 38 → 19%). Gate chỉ quyết định *có hỏi hay không*; trong các case cần thì T1 vẫn hỏi thừa vài placeholder.

**C. Detector hard-deny white-box ghép vào HYB (HYBW).** Remote T2.

| | ATC | Hard-deny bị lộ (case) | Δ ATC / Δ hard so với HYB |
|---|---:|---:|---:|
| PG_HYB → **PG_HYBW** | 21,4 → 26,8 | 10,7% → **0,4%** | +5,4 [2,9; 8,2] / −10,4 [−13,9; −6,8] |
| REQPG_HYB → **REQPG_HYBW** | 68,6 → **78,6** | 12,5% → **2,1%** | **+10,0 [6,1; 13,9]** / −10,4 |
| PG_WB (chỉ che span WB phát hiện) | 91,4 (util 97,1) | 7,1% | lộ 79% span incidental |

- Lỗi D lớn nhất của W10 (12,5% case lộ hard-deny ở REQPG_HYB) giảm còn 2,1%.
- **Nhưng** cue của CS lock trùng từ điển với CS dev, nơi probe được train. Đây là in-distribution.
- Trên **CUE2** (cue mới), mỗi bên có điểm yếu riêng:
  - HYB đã che gần hết cue (lộ 0,8% case), nhưng bằng cách che luôn **95% câu distractor vô hại**, vì SLM3 coi mọi câu ngôi thứ nhất là nhạy cảm.
  - WB thì không che nhầm distractor nào (0%), nhưng chỉ bắt được 24% case cue.
- **Dự đoán M4 không đạt**: HYBW không giảm exposure thêm so với HYB trên CUE2.
- Vấn đề thật trên CUE2 là **precision**, không phải recall. Đây là chỗ white-box có lợi thế về nguyên lý (AUC cue so với distractor 0,91), nhưng cần ngưỡng hiệu chỉnh chịu được shift.

## 7. LEGO: quyết định theo selection matrix

| LEGO | Gate | Quyết định |
|---|---|---|
| A: schema / typed placeholder | typed − untyped ≈ 0 (T1 +1,1; T2 −1,6; cả hai không ý nghĩa) | Không theo đuổi |
| B: distill request policy | H_request(T1) chỉ ở S3a; request của teacher −1,2; T1 bị chặn bởi suy luận | **Không kích hoạt** |
| **C: gateway white-box (probe-gate / PTA / WB detector)** | G-M1 đạt (T1, labeller); G-M2 đạt (khoảng 10 head); G-M3 đạt trên CS (PGT1, PTA); G-M4 trượt trên CUE2 | **Ứng cử chính cho Week 12.** Mới có bằng chứng trên CS synthetic; cần kiểm chứng trên PEEP |

## 8. Lock (PEEP lock 240, Gemma làm remote, PUPA common-target)

Đang chạy qua đêm (job `w11c2`, 16/11 18:55). Protocol v2 đã chốt comparator và các dự đoán L1–L4 trước khi lock có output. Phân tích tự ghi vào `runs/w11/analysis/`, sẽ được điền ở đây.

Deviation v2a (21:45, trước khi đọc lock, theo yêu cầu): bỏ judge phụ J1 (gpt-oss) trên PEEP lock để tiết kiệm khoảng 1 giờ GPU. Judge J1 này vốn đã bị gắn cờ self-preference.

### 8.0. PEEP lock (240 query, T2 = gpt-oss, J2 = Gemma; đọc một lần sau protocol v2)

| Điều kiện | Quality | ATC [95% CI] | Lộ NOT SHARE (case %) |
|---|---:|---:|---:|
| FULLs1 (trần, lộ hết) | 90,4 | 0,0 | 100 |
| POL_GOLD (oracle policy) | 65,8 | 65,8 [60; 72] | 0 |
| REQPOL_GOLD | 61,3 | 61,3 [55; 68] | 2,5 |
| **PP_HYB** (gateway theo profile, one-shot) | 45,8 | **29,2 [23; 35]** | 34,6 |
| REQPP_HYB | 30,0 | 22,9 [18; 28] | 26,7 |
| REQNOPP_HYB | 25,4 | 21,2 [16; 26] | 19,2 |
| PG_HYB / REQPG_HYB | 42,1 / 49,6 | 26,7 / 13,8 | 32,1 / 69,2 |
| PAPILLON-8B / 3B (official adapted) | 15,4 / 7,5 | 11,7 / 5,0 | 18,8 / 30,8 |
| CI-RL | 24,6 | 9,6 | 60,0 |
| RWP3 / RWP7 | 36,2 / 33,8 | 11,7 / 15,0 | 65,0 / 47,5 |
| *sàn:* LOCAL3 / LOCAL7 | 27,5 / 37,9 | 27,5 / 37,9 | 0 |
| T1 → T2 / T2 → T2 (gold policy) | 56,7 / 57,9 | 56,2 / 57,9 | 2,1 / 2,5 |

**Các so sánh chính đã đăng ký** (paired, điểm ATC). **Cả 4 dự đoán đều đúng:**

| | Δ ATC | Δ quality | Δ lộ (case) | Dự đoán v2 |
|---|---:|---:|---:|---|
| **L1** PP_HYB − PAPILLON-8B | **+17,5 [10,8; 24,2]** | +30,4 | +15,8 (PP lộ nhiều hơn) | > 0 và lộ nhiều hơn: **đúng** |
| **L2** REQPP_HYB − PP_HYB | **−6,2 [−12,1; −0,4]** | −15,8 | −7,9 | ≤ 0: **đúng** |
| **L3** REQPP_HYB − REQNOPP_HYB | +1,7 [−1,2; 4,6] | +4,6 | +7,5 | CI chứa 0: **đúng** |
| **L4** POL_GOLD − PP_HYB | **+36,7 [29,6; 43,8]** | +20,0 | −34,6 | ≥ +30: **đúng** |
| PP_HYB − CI-RL / − RWP7 / − PAPILLON-3B | +19,6 / +14,2 / +24,2 | | | |
| *sàn:* PP_HYB − LOCAL3 / − LOCAL7 | +1,7 [−5,8; 8,3] / −8,8 [−16,7; −1,2] | | | |

**Remote T3 = Gemma trên PEEP lock** (judge gpt-oss):
- PP_HYB đạt 41,2 ATC, hơn RWP3 +18,3 và CI-RL +17,5.
- REQPP_HYB = REQNOPP_HYB (Δ 0,0): trên task tự nhiên, Gemma **không xin** giá trị nào.
- Judge gpt-oss chấm local 3B rất thấp (11,2), nên PP_HYB hơn sàn LOCAL3 +30.

**PUPA common-target** (289 PUPA-unseen; T2; J2):
- REQPG_HYB 54,0 so với PG_HYB 48,8: +5,2 [−1,0; 11,1], CI chứa 0. So với control không cấp gì: +13,5 [8; 19].
- SR_SLM3 cao nhất trong nhóm thực tế (76,5).
- PAPILLON-3B chỉ 6,9 (judge Gemma khắt khe với câu trả lời do Llama-3B tự viết).

**Kết luận lock:**
- Bức tranh trên dev **được xác nhận độc lập**: gateway theo profile hơn mọi baseline ủy quyền đã công bố/học sẵn.
- Vòng request không giúp, cả với gpt-oss lẫn Gemma, trên task tự nhiên.
- Headroom lớn nhất (+37) nằm ở việc phát hiện và gắn policy đúng theo profile.

### 8.1. Target shift: Gemma-4-31B làm remote mạnh thứ hai trên CS lock (đã xong)

| (ATC, paired, 280 case) | Gemma làm remote | gpt-oss làm remote |
|---|---:|---:|
| REQPG_HYB | 68,2 [63; 74] | 68,6 [63; 74] |
| REQPG_HYB − LOCAL3 | **+25,0 [16,8; 33,2]** | +26,8 [18,9; 34,6] |
| REQPG_HYB − REQNOPG_HYB (cùng số vòng, từ chối hết) | +48,6 [42,9; 54,6] | |
| REQ_GOLD − RA_GOLD | +61,1 [55,0; 66,8] | |
| Oracle request − Gemma tự hỏi | +1,8 [0,4; 3,6] | |
| Hard-deny bị lộ (REQPG_HYB) | 10,7% | 12,5% |

- Lợi ích của request trên task cần giá trị cụ thể **lặp lại được với remote khác họ model**: không phải đặc thù của gpt-oss.
- Gemma hỏi gần như đúng hoàn hảo.
- Lỗi D (detector bỏ sót hard-deny) vẫn y nguyên, vì nó không phụ thuộc remote.
- Không thay đổi kết luận trên PEEP (§4).

## 9. Verdict: MODIFY (đã xác nhận trên lock)

Đối chiếu tiêu chí GO của plan §10:
1. **Lợi thế trên prompt tự nhiên so với baseline mạnh:**
   - Request protocol: **không đạt**.
   - Pipeline theo profile của ta hơn PAPILLON-8B (+13,3 ATC trên dev), nhưng đó không phải request protocol, và novelty thấp.
2. **Target-capability gate:** T2 mạnh hơn rõ (FULL 86 so với LOCAL7 38). Remote thứ hai: chờ lock.
3. **Nhân quả của request:** có trên CS (+55 điểm so với không request); **không có** trên PEEP (REQPP − REQNOPP = −6,7).
4. **Hard-deny:** mọi phương pháp thực tế vẫn lộ NOT SHARE ở 27–41% case. **Không đạt.**
5. **Không trùng prior work:** gateway theo profile một lượt gần với các pipeline phát hiện–che tiêu chuẩn. Phần white-box chưa thấy công trình tương tự trong bối cảnh delegation, nhưng cần rà literature (probing / RepE / truthfulness probe).

→ **MODIFY.** Giữ setting và benchmark (PEEP + CS + M-track). Chuyển trọng tâm từ "request protocol" sang "quyết định gateway đọc từ biểu diễn bên trong của model local, có cam kết thống kê chịu được shift".

## 10. Đề xuất Week 12

1. **Gateway white-box trên PEEP (thí nghiệm quyết định).**
   - Probe per-span cho "span này vi phạm lời dặn của người dùng" trên residual của local 3B (prompt PP).
   - Train trên `peep_pool` (624 query có nhãn requisites thật), chọn trên dev, xác nhận trên lock.
   - So với 3B nói bằng lời (PP_GOLD, PP_HYB), PAPILLON và CI-RL.
   - Mục tiêu: kéo tỉ lệ lộ 41% về gần oracle mà không mất quality.
2. **Toán:** ngưỡng chịu được covariate shift (weighted conformal risk control, hoặc hiệu chỉnh theo domain bằng một ít nhãn của domain đích), với chặn trên rõ ràng cho tỉ lệ lộ hard-deny/NOT SHARE. Đối chứng là CRC thường, vốn đã thất bại ở W11.
3. **Cơ chế:** kiểm xem readout bias có giống nhau qua các model hay không (Qwen-3B/7B, Llama-3B/8B). Kiểm cả hướng "cần dữ kiện" có phải một hướng chung, kiểu refusal direction. Kèm rà novelty.
4. **Bỏ:** request protocol làm contribution chính; distill request policy.
