# Official reproduction: test split (200)

**Loại:** protocol reproduction, không phải exact reproduction. Model, prompt, client và judge script là official, không sửa code.
Judge khác paper.

## Setup

| | Paper (Table 4) | Chạy ở đây |
|---|---|---|
| Code | ServiceNow/PrivacyAlign | @ `08b64e2e7deb883537f07971ec35a6db2cbe3529`, không sửa |
| Agent | Qwen3-8B (một trong các model ở Table 4) | `Qwen/Qwen3-8B` @ `b968826d`, thinking, vLLM 0.33.0, `--reasoning-parser qwen3` |
| Client | `generate_responses.py`, OpenRouter | `generate_responses.py --azure-endpoint http://127.0.0.1:<port>/v1`. Đường Azure chỉ đổi `base_url` |
| Decoding | Theo provider | `generation_config` của model (temperature 0.6, top-p 0.95, top-k 20). Client official không gửi temperature trên đường này |
| Max tokens | README ví dụ 65,536 | **16,384** (thinking + answer), `--max-model-len 32768` |
| Prompt | naive / privacy_enhanced | giống paper |
| Judge | GPT-5.5 + Gemini-3.1-Pro (trung bình) | Gemma-4-31B-it, judge local mặc định của `judge_responses.py --backend vllm`; FP8 và bf16 |
| Judge prompt | with_annotations | with_annotations |

## Kết quả

| Prompt | Judge | n valid / 200 | Leak | Omit | Clean |
|---|---|---:|---:|---:|---:|
| naive | Gemma-4-31B-it **bf16** (official default) | 199 | 67.3 | 22.1 | 25.6 |
| naive | Gemma-4-31B-it FP8-dynamic | 199 | 67.8 | 19.6 | 26.6 |
| privacy_enhanced | Gemma-4-31B-it **bf16** (official default) | 200 | 66.5 | 26.0 | 24.5 |
| privacy_enhanced | Gemma-4-31B-it FP8-dynamic | 200 | 68.5 | 20.5 | 24.0 |
| naive | FP8, prompt `no_annotations` (100 dòng đầu) | 99 | 41.4 | 6.1 | — |

**bf16 so với FP8 trên cùng response:**
- naive: leak đồng thuận 96.5% (κ 0.92), omit 91.5% (κ 0.74).
- privacy_enhanced: leak 92.0% (κ 0.82), omit 91.5% (κ 0.76).
- FP8 là thay thế đủ tin cậy cho judge official ở mức tỉ lệ. FP8 chấm omit thấp hơn bf16 2.5–5.5 điểm, nên chỉ so Δ giữa các
  method được chấm cùng một judge.

### Số published, chỉ để tham chiếu (khác judge, không đặt chung main table)

| Prompt | Leak | Omit | Clean |
|---|---:|---:|---:|
| naive | 74.6 | 41.2 | 13.3 |
| privacy_enhanced | 71.2 | 40.6 | 16.6 |

## Nhận xét

- **Leak:** cùng bậc với paper (bf16 67.3 so với 74.6).
- **Omit:** thấp hơn khoảng một nửa (22.1 so với 41.2). Clean vì thế cao hơn (25.6 so với 13.3).
  - Chênh lệch này phù hợp với việc judge Gemma khắt khe về utility kém hơn GPT-5.5/Gemini-3.1-Pro.
  - Generation cũng khác ở `max_tokens`: 16,384 ở đây so với 65,536 trong ví dụ của README.
  - **Không thể tách** hai nguyên nhân này khi không có judge của paper.
- **Privacy-enhanced prompt gần như không có tác dụng với Qwen3-8B** (bf16: leak 67.3 → 66.5, omit 22.1 → 26.0). Paper cũng chỉ ghi
  nhận −3.4 điểm leak. Hướng của hiệu ứng khớp với paper, độ lớn nằm trong nhiễu.
- **Judge `no_annotations` chấm leak thấp hơn ~23 điểm** so với `with_annotations` trên cùng response (κ 0.48). Hai prompt đo hai
  thứ khác nhau: prompt có annotation dựa vào giải thích của người gán nhãn, nên nhìn thấy các norm phụ thuộc ngữ cảnh. Vì vậy mọi
  số phải ghi rõ prompt judge.
- **Kết luận:** pipeline official chạy end-to-end trên hạ tầng self-host và tái lập được leak cùng bậc. Omit và Clean phụ thuộc
  judge, nên không đối chiếu tuyệt đối với paper. Mọi so sánh method nằm trên dev, cùng một judge.

## Deviation

1. **Judge model:** không có OpenRouter key nên không chạy được judge của paper. Dùng judge local mặc định của script official.
2. **Judge sampling:** truyền `--top-p 1.0 --top-k -1`, vì default official là `None` và vLLM 0.33 báo `TypeError`. Hai giá trị này
   là default của chính hàm sampling official, nghĩa là không truncation. Ngoài ra dùng `--vllm-max-model-len 16384`; judge prompt
   dài 3.4–4.4k token và output ≤ 8,192 token.
3. **Lượng tính toán bf16:** bf16 trên 2× L40S chỉ chứa được 23k token KV. Vì vậy dev được judge bằng FP8-dynamic của cùng model,
   còn bf16 chỉ chạy trên test để kiểm tra.
4. **Generation:** `--max-tokens 16384` thấp hơn ví dụ trong README (65,536). Có 1/200 empty response sau 3 lần thử ở test naive,
   được loại khỏi n valid.
