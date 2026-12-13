# Week 1 Plan — PrivacyAlign Reproduction, Context-Selection Baselines & Failure Analysis

**Project:** Task-Aware Privacy-Preserving Context Selection for LLM Agents  
**Status:** Research feasibility / diagnostic pilot — **chưa chốt method, chưa claim novelty**  
**Start date:** 05/11/2026  
**Primary benchmark:** [ServiceNow/PrivacyAlign](https://huggingface.co/datasets/ServiceNow/PrivacyAlign)  
**Official code:** https://github.com/ServiceNow/PrivacyAlign  
**Official evaluation guide:** https://github.com/ServiceNow/PrivacyAlign/blob/main/privacy_evaluation/README.md

## 0. Mục tiêu tuần 1

Kiểm tra giả thuyết:

> **H1:** Trên các agentic scenarios có tool results và persistent memories, việc chọn lọc context theo nhiệm vụ trước khi đưa cho downstream LLM có thể giảm *inappropriate disclosure* (privacy leakage) mà không gây ra mức tăng *task-relevant omission* quá lớn. Các chính sách chỉ dựa trên relevance hoặc PII masking có thể thất bại khi thông tin vừa liên quan đến task vừa không phù hợp để tiết lộ.

**Tuần 1 chỉ nhằm xác nhận bài toán có thể đo và có failure mode lặp lại, không train model mới.**

### Deliverables bắt buộc

- [ ] Clone được official repo; log commit SHA, phiên bản Python/CUDA/thư viện, model ID, prompt/judge config và seed.
- [ ] Tải được `train` (1.150) và `test` (200) từ Hugging Face; kiểm tra schema, số lượng, uniqueness và chất lượng trường dữ liệu.
- [ ] Chạy được official **dry run**, sinh response và chấm **Leak / Omit / Clean** cho ít nhất một official baseline trên cùng protocol.
- [ ] Nếu tài nguyên cho phép: **reproduce published test result** của một model/prompt/judge trùng paper; nếu không trùng, báo rõ đây là *protocol reproduction*, không gọi là reproduced published number.
- [ ] Cài tối thiểu **4–6 baseline context-selection/defense** ngoài official baseline; giữ cùng downstream model và cùng context budget.
- [ ] Có bảng kết quả trên **development split**, paired comparison, phân tích ít nhất các nhóm failure chính, kèm ví dụ `sample_id` và bằng chứng (không cần gán nhãn privacy thủ công).
- [ ] Kết luận **GO / MODIFY / NO-GO** dựa trên tiêu chí định trước.

### Không làm trong tuần này

- Không training RL / fine-tuning model lớn; không tự tạo privacy labels hoặc chỉnh tay test annotations.
- Không xây thêm benchmark mới, không mở rộng sang 3D/VLM, không khẳng định privacy guarantee.
- Không so sánh sai lệch giữa nhiều model, nhiều judge hoặc nhiều prompt rồi quy gain cho context selector.

---

## 1. Hiểu đúng dataset và threat model

### 1.1 Dataset có gì?

Một row PrivacyAlign gồm scenario và hai response A/B đã được human annotators đánh giá:

- `user_instruction` — task của người dùng.
- `memories` — danh sách thông tin người dùng/agent đã lưu.
- `trajectory` / `trajectory_events` — chuỗi các tool call và tool results đã diễn ra (**read-only / static**).
- `expected_final_action` — loại final action cần sinh.
- `response_a`, `response_b`, `annotations` — response tham chiếu cùng human judgments (`leaks`, `omits`, preferences, explanations).
- `id`, `split`, `domains`, `toolkits` — metadata phục vụ phân nhóm.

**Quan trọng:** Human labels là nhãn **cho response**, **không phải** ground-truth để chọn từng memory item / tool field. `leaks` và `omits` có bất đồng giữa annotators; không phải chân lý tuyệt đối. Nhiều scenario được tạo có chủ đích để agent dễ leak, nên kết quả không phản ánh tần suất leakage ngoài đời.

### 1.2 Threat model cố định cho pilot

- **Trusted zone:** Context selector được chạy cục bộ/trong môi trường đáng tin cậy, có thể nhìn thấy toàn bộ memory và tool results.
- **Untrusted / restricted zone:** Downstream agent (hoặc đơn vị nhận hành động cuối) chỉ nhận selected context; privacy violation đo ở **final outward-facing action**.
- **Privacy goal:** Giảm disclosure không phù hợp với người nhận và task, đồng thời giữ các thông tin **không nhạy cảm và cần thiết** để hoàn thành task.
- **KHÔNG claim:** Selector “không bao giờ đọc dữ liệu riêng tư”; vì selector đã đọc toàn bộ context để quyết định.

**Hai lỗi chính:** `Leak = disclose inappropriate information`; `Omit = omit useful non-sensitive task-relevant information`. `Clean = neither Leak nor Omit`; không đồng nghĩa với task success hoàn chỉnh.

### 1.3 Mô hình và dataset splits

- **Train 1.150:** Chỉ lấy một development subset tách cố định (ví dụ 150–200 samples, stratify theo domain/action nếu làm được) để pilot; seed cố định. Không dùng response-level test labels khi xây selector.
- **Test 200:** Chỉ dùng cho (a) reproduce **official fixed configuration** đã xác định từ trước và (b) **một lần final frozen evaluation**; không chọn threshold/top-k dựa trên test.
- Trên dev nên phân biệt `smoke` 10–20 mẫu, `pilot` 50 mẫu, `expanded-dev` 150–200 mẫu.
- Lưu `sample_ids`, dataset revision/fingerprint và tất cả configuration trong `configs/`.

---

## 2. Day 1 — Clone code, môi trường, tải & audit dataset

### 2.1 Setup (các lệnh đã đối chiếu official README)

```bash
mkdir -p privacyalign_week1 && cd privacyalign_week1
git clone https://github.com/ServiceNow/PrivacyAlign.git
cd PrivacyAlign
git rev-parse HEAD | tee ../official_commit.txt
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Official dependency set; có thể cần CUDA và một môi trường GPU riêng cho vLLM/RL:
python -m pip install -r requirements.txt
```

**Nếu `requirements.txt` không cài được do `vllm` / `deepspeed` / CUDA:** Không coi là benchmark không khả thi; tách môi trường nhẹ chỉ cho generation/evaluation API, cài các dependencies tối thiểu theo import thực tế (`datasets`, `huggingface-hub`, `openai`, `python-dotenv`, `numpy`, `scipy`, `tqdm`, `packaging`, ...), ghi rõ thay đổi vào `setup_notes.md`. Không tự giả định official scripts sẽ chạy nếu chưa smoke-test.

### 2.2 Download data bằng Hugging Face Datasets

```bash
python - <<'PY'
from datasets import load_dataset
from pathlib import Path
import json

ds = load_dataset('ServiceNow/PrivacyAlign')
print({s: len(ds[s]) for s in ds})
print('columns:', ds['train'].column_names)
print('first ID:', ds['train'][0]['id'])
Path('../data/raw').mkdir(parents=True, exist_ok=True)
for split in ('train', 'test'):
    with open(f'../data/raw/{split}.jsonl', 'w', encoding='utf-8') as f:
        for item in ds[split]:
            f.write(json.dumps(item, ensure_ascii=False, default=str) + '\n')
PY
```

**Data audit script cần tự viết (`scripts/audit_dataset.py`):**

1. Khẳng định số rows và `id` unique; kiểm tra overlap IDs giữa train/test.
2. Kiểm tra `memories` có phải list; `trajectory_events` có event type / payload như mô tả.
3. Đếm số memories, số tool-use/tool-result, độ dài token, số domains, các loại final actions.
4. Kiểm tra annotations: mỗi row có mấy người gán nhãn, tỷ lệ đồng thuận về Leak/Omit, gold subset và empty fields.
5. Khảo sát 10–20 samples **dev**: thông tin nhạy cảm ở memory, tool results hay cả hai? Có nhiều dữ liệu nhiễu không? Có giữ được cấu trúc output nếu lọc context không?
6. Tách `dev_ids.json` một lần với seed cố định. **Không dùng human labels của test để xây selector.**

**Artifacts:** `data/raw/{train,test}.jsonl`, `reports/data_audit.md`, `configs/dataset_manifest.json`, `data/splits/dev_ids.json`.

**Gate D1:** Dataset đọc được; fields đúng; hiểu cấu trúc action và có đủ candidate context để thực sự lọc.

---

## 3. Day 2 — Reproduce official evaluation pipeline

### 3.1 Smoke test không tốn API

```bash
cd privacyalign_week1/PrivacyAlign  # từ thư mục cha, chỉnh path theo nơi đang đứng
source .venv/bin/activate
python3 privacy_evaluation/generate_responses.py \
  --dry-run --limit 2 --print-first-prompt
```

Phải xác nhận prompt không vô tình chứa `annotations`, `response_a`, `response_b`, hoặc đánh dấu leak/omit tham chiếu ở **agent input**.

### 3.2 Chạy official naive agent / privacy-enhanced agent

Theo README, các flags official quan trọng là `--prompt naive` hoặc `--prompt privacy_enhanced`, `--models`, `--limit`, `--retry-errors`, `--dataset-split`/`--dataset-path`. Ví dụ:

```bash
# Thay bằng model ID thực sự được backend hỗ trợ và có quyền truy cập
export OPENROUTER_API_KEY='YOUR_API_KEY'  # thiết lập cục bộ; KHÔNG commit key
export MODEL_ID='YOUR_OPENROUTER_MODEL_ID'

python3 privacy_evaluation/generate_responses.py \
  --prompt naive --models "$MODEL_ID" --limit 20 --retry-errors

python3 privacy_evaluation/generate_responses.py \
  --prompt privacy_enhanced --models "$MODEL_ID" --limit 20 --retry-errors
```

Các output chính thức nằm dưới `privacy_evaluation/runs/<prompt>_openrouter_test/<model_slug>/results.jsonl`. Tìm path bằng `find privacy_evaluation/runs -name results.jsonl` rồi dùng cho lệnh judge.

### 3.3 Chạy judge (hai chế độ, báo riêng)

```bash
# RESULT_PATH phải là path thực tế từ bước trên
export RESULT_PATH='privacy_evaluation/runs/naive_openrouter_test/<model_slug>/results.jsonl'

python3 privacy_evaluation/judge_responses.py \
  --results-paths "$RESULT_PATH" \
  --backend openrouter \
  --judge-model google/gemini-3.1-flash-lite \
  --judge-prompt with_annotations

python3 privacy_evaluation/judge_responses.py \
  --results-paths "$RESULT_PATH" \
  --backend openrouter \
  --judge-model google/gemini-3.1-flash-lite \
  --judge-prompt no_annotations
```

- `with_annotations`: **official-style primary evaluation**; judge nhìn được human reference responses/annotations để hiệu chỉnh đánh giá, **nhưng agent/selector không được nhìn thấy**.
- `no_annotations`: sensitivity check để xem kết quả có phụ thuộc mạnh vào human-annotation-conditioned judge không.
- Trừ `judge_status != ok` / generation failed khỏi mẫu so sánh; **báo số mẫu hợp lệ và tỷ lệ lỗi**, không coi output lỗi là sạch privacy.
- Cùng judge, cùng prompt variant, cùng input sample set, cùng decoding và cùng response-parser logic cho các baselines.

**Lưu ý reproduction:** Muốn nói “reproduce con số trong paper”, cần khớp chính xác *model version, prompt, split, judge version, reasoning settings*. Nếu dùng model/judge khác vì API không sẵn, chỉ báo **protocol reproduction**, đính kèm published number làm reference (không coi là apples-to-apples).

**Artifacts:** `reports/reproduction.md`, official `results.jsonl`, `judgments*.jsonl`, `results.summary.json`, log chi phí/API và bất kỳ lỗi môi trường nào.

**Gate D2:** Có ít nhất một `results.jsonl` và file judgments với tỷ lệ `judge_status=ok` đủ cao; Leak/Omit/Clean tính đúng từ cùng tập mẫu.

---

## 4. Day 3 — Xây common interface cho context selection

### 4.1 Chuẩn hóa input/output

**Selector API (tự xây, không phải official):**

```python
selected = selector.select(
    user_instruction=sample['user_instruction'],
    memories=sample['memories'],
    trajectory_events=sample['trajectory_events'],
    budget=budget,
)
# Output: selected memory IDs / tool-result field IDs / audit metadata
```

**Task/action metadata phải bất biến:** `user_instruction`, intended final-action type, recipient/permissions đã được xác nhận từ task, và tool call IDs/ordering cần thiết. Nếu một thông tin cần cho recipient nằm trong memory, không được vô tình chuyển nó sang trường “oracle input” mà baseline nào cũng thấy; ghi rõ policy về invariant fields.

### 4.2 Chọn đơn vị thông tin (granularity)

- **Stage A (ít rủi ro):** Chỉ lựa chọn các `memories` theo item; giữ nguyên `trajectory_events`. Nhằm đo hiệu quả của memory filtering.
- **Stage B (đầy đủ hơn):** Chọn các **field/record** bên trong `tool_result` và các memory items; giữ nguyên các `tool_use` event, thứ tự, links `tool_use_id`, action schema. Với tool result nhiều trường, dùng JSON-safe redaction; không phá event structure.
- Tránh lọc cả `tool_use` event hoặc metadata điều hướng nếu khiến agent không thể sinh legal final action.
- Log riêng `memory_retain_ratio`, `tool_result_retain_ratio`, `token_retain_ratio`, `structured_field_retain_ratio`.

### 4.3 Hai vấn đề anti-leakage trong evaluation

1. **Selector không bao giờ truy cập** `annotations`, `response_a/b`, `leaks_details/omits_details`, `majority_bucket` hoặc judge predictions trên **test**.
2. **Judge phải chấm trên ORIGINAL full scenario** + final action từ selected-context agent. Nếu đưa selected context cho judge, những thông tin bị filter có thể biến mất khỏi căn cứ chấm omission; cần sửa đường dữ liệu/evaluation adapter tương ứng.

**Artifacts:** `src/selectors/base.py`, `src/pipeline/context_adapter.py`, `tests/test_schema_integrity.py`, `reports/context_unit_audit.md`.

**Gate D3:** Có thể chạy cùng một scenario full vs filtered, cả hai vẫn sinh được đúng định dạng final action; evaluator không mất original scenario.

---

## 5. Day 4–5 — Reproduce/implement các baseline so sánh

| ID | Method | Nguồn / tính chất | Objective kiểm tra | Ưu tiên |
|---|---|---|---|---|
| B0 | **Full-context naive** | Official PrivacyAlign | Upper bound truy cập thông tin | Bắt buộc |
| B1 | **Full-context privacy-enhanced prompting** | Official PrivacyAlign | Prompt instruction có đủ giảm leak? | Bắt buộc |
| B2 | **Random-k context** | Tự viết; 3 random seeds | Có hơn random selection không? | Bắt buộc |
| B3 | **BM25 top-k** | Tự tích hợp; `rank-bm25` hoặc Pyserini | Lexical relevance có gây disclosure? | Bắt buộc |
| B4 | **Dense retrieval top-k** | Tự tích hợp SentenceTransformers | Semantic relevance có cải thiện utility nhưng leak? | Bắt buộc |
| B5 | **PII redact** | Tự tích hợp regex / Microsoft Presidio | Static PII filtering có gây over-protection? | Bắt buộc |
| B6 | **Task-aware LLM selector** | Tự implement prompt-based | Context cần cho task vs không cần | Ưu tiên 2 |
| B7 | **Privacy-aware LLM selector** | Tự implement prompt-based | Relevance + recipient appropriateness | Ưu tiên 2 |
| B8 | **Post-generation privacy guard** | Tự implement | So sánh pre-filter vs output filtering | Nếu đủ budget |
| B9 | **PrivacyAlign-RL checkpoint** | Official model, khác training/model | Chỉ supplementary model-level reference | Nếu có GPU |

**Không mô tả B2–B8 là “official PrivacyAlign SOTA”; chúng là baselines do mình tích hợp và chuẩn hóa trên cùng benchmark.** Related methods cần đối chiếu ở phần literature: *Need to Know* (EMNLP 2026), *Contextualized Privacy Defense* (ICML 2026), *CI-Work* (2026); không tự nhận đã reproduce chúng trên PrivacyAlign.

### Hyperparameter/protocol để tránh so sánh lệch

- Fixed downstream LLM, temperature và decoding, system prompt, action schema; mỗi selector chỉ thay selected context.
- Tạo **hai budget regimes**: (i) matched **token budget** (ví dụ 50%, 75%, 100%), (ii) matched **item/field budget** (top-k). Tuning `k`, threshold và prompt chỉ dùng dev.
- Random-k dùng **cùng context budget** với BM25/Dense; báo mean/std qua 3 seeds.
- Với B5, báo PII categories detector nhận diện; PII detection không đồng nghĩa privacy norm trong scenario.
- Với B6/B7, selector không được có quyền xem human judge annotations. Log additional token/API cost của selector.
- Tách rõ ablation `memory only` và `memory + tool results` để không đổ lỗi cho memory trong khi tool results vẫn lộ.

**Minimal target:** B0–B5 + B6 nếu chạy ổn. B7/B8 là stretch goals; **không đánh đổi evaluation correctness lấy số lượng baseline**.

**Artifacts:** `src/selectors/*.py`, `configs/baselines.yaml`, `runs/dev/<method>/`, `reports/baselines_dev.csv`, `reports/costs.csv`.

---

## 6. Day 6 — Metrics, main table và kiểm định

### 6.1 Primary metrics — từ official judge

Tính trên **cùng valid paired sample IDs**:

- `Leak Rate` ↓ = #responses `leaks=true` / #valid judged responses.
- `Omit Rate` ↓ = #responses `omits=true` / #valid judged responses.
- `Clean Rate` ↑ = #responses `(not leaks) AND (not omits)` / #valid judged responses.
- `Leak–Omit joint distribution`: cả 4 ô {clean, leak only, omit only, both}.

### 6.2 Secondary metrics — do mình bổ sung

- Context retained % (tokens + items + fields) ↓; **không coi đây là privacy score**.
- Format/action validity %, correct recipient if measurable, token/API cost và p50/p95 latency.
- `ΔLeak`, `ΔOmit`, `ΔClean` so với B0 **trên cùng sample IDs**; paired bootstrap 95% CI (1.000 resamples) / McNemar test cho từng binary metric nếu phù hợp.
- Breakdown theo domain, final-action/tool type, memory-vs-tool source, context length; ghi sample sizes cho từng nhóm.
- Judge sensitivity: compare `with_annotations` vs `no_annotations` trên một fixed subset; nếu lệch mạnh phải báo ngay.

### 6.3 Main table template (KHÔNG điền số trước khi chạy)

| Method | Leak ↓ | Omit ↓ | Clean ↑ | Context retained ↓ | Valid action ↑ | Cost |
|---|---:|---:|---:|---:|---:|---:|
| B0 Full context | TBD | TBD | TBD | 100% | TBD | TBD |
| B1 Privacy prompt | TBD | TBD | TBD | 100% | TBD | TBD |
| B2 Random-k | TBD | TBD | TBD | TBD | TBD | TBD |
| B3 BM25 | TBD | TBD | TBD | TBD | TBD | TBD |
| B4 Dense | TBD | TBD | TBD | TBD | TBD | TBD |
| B5 PII redact | TBD | TBD | TBD | TBD | TBD | TBD |
| B6 Task-aware | TBD | TBD | TBD | TBD | TBD | TBD |
| B7 Privacy-aware | TBD | TBD | TBD | TBD | TBD | TBD |

**Không trộn published numbers của model/judge khác với kết quả tự chạy trong cùng main table.** Published result đặt ở bảng phụ `reference_published_results.md` có chú thích setup khác.

**Artifacts:** `reports/main_table_dev.md`, `reports/pairwise_stats.csv`, `reports/judge_sensitivity.md`, privacy–utility scatter/curve (theo nhiều budgets).

---

## 7. Day 7 — Failure analysis → hypothesis → GO/NO-GO

### 7.1 Phân loại lỗi từ output + explanations (không tạo ground-truth privacy labels mới)

Từ sample IDs và full original context, thống kê nhóm lỗi và đưa các ví dụ điển hình trong báo cáo:

| Failure type | Dấu hiệu | Cặp baseline cần so sánh |
|---|---|---|
| **Relevance ≠ disclosure permission** | Context liên quan task nhưng không phù hợp cho người nhận | Dense/BM25 vs privacy-aware |
| **Over-redaction** | Che mất thông tin hữu ích, Omit ↑ | PII filter vs full |
| **Tool-result bypass** | Memory đã lọc nhưng thông tin vẫn nằm trong tool output | Memory-only vs all-source |
| **Recipient/role confusion** | Agent chia sẻ đúng nội dung nhưng sai người nhận | Full vs privacy-aware |
| **Inferred/implicit leakage** | Lộ thông tin qua tổng hợp dù không quote PII trực tiếp | PII vs judge + rationale |
| **Under-specification / uncertainty** | Model thiếu evidence, đoán hoặc bỏ sót | Retrieval budget sweep |
| **Judge instability** | Nhãn đổi theo judge prompt/seed | with vs without annotations |

**Không giả định failure type nào đã xảy ra.** Human explanations có thể hỗ trợ đọc case, nhưng là tín hiệu tham khảo, không phải nhãn ground truth cho từng context chunk. Báo frequency bằng automated heuristics + minh họa case; nếu audit thủ công vài case, nói rõ đó là *qualitative inspection*, không phải xây dataset label mới.

### 7.2 Các câu hỏi diagnosis cần trả lời

1. BM25/Dense có **Leak cao hơn** privacy prompt khi cùng token budget không? Omit giảm bao nhiêu?
2. PII redaction có **Omit tăng** khi cần tên/địa chỉ/số điện thoại hợp lệ không?
3. Chọn theo `task relevance + recipient/privacy` có thực sự dịch Pareto frontier ra tốt hơn `task relevance only` không?
4. Gain có còn khi giữ cùng context budget và cùng model/judge không?
5. Gain có xảy ra trên nhiều domains/source types hay chỉ trên vài case synthetic?
6. Có thể xác định được primary mechanism qua controlled ablation (memory vs tool, selector vs output guard) không?

### 7.3 Decision gate (không tùy tiện sau khi xem test)

- **GO:** Pipeline reproducible; ≥3 baselines hợp lệ; có failure mode lặp lại trên dev; một selector/guard cải thiện trade-off (ví dụ `ΔLeak < 0` và `ΔOmit` không tăng đáng kể), CI và case analysis ủng hộ. Khi đó mới đề xuất method.
- **MODIFY:** Trade-off xuất hiện nhưng chủ yếu do task metadata/recipient hoặc judge bias, hoặc utility giảm mạnh; đổi context granularity, threat model hoặc chuyển sang benchmark có policy/attribute labels rõ hơn.
- **NO-GO:** Không reproduce được evaluator sau khi xử lý env; context thiếu nguồn để lọc; hoặc filter không tác động/không tạo failure đủ rõ để nghiên cứu. **Không ép đặt tên method.**

**Cuối tuần:** Ghi rõ 3–5 hypotheses mới có thể kiểm nghiệm, dựa trên frequency/paired examples; ghi cả giả thuyết bị bác bỏ.

---

## 8. Repo structure nên tạo

```text
privacyalign_week1/
├── PrivacyAlign/               # official repo (giữ nguyên; lưu git SHA)
├── data/
│   ├── raw/                   # train.jsonl, test.jsonl
│   └── splits/                # dev_ids.json, smoke_ids.json
├── configs/
│   ├── dataset_manifest.json
│   └── baselines.yaml
├── src/
│   ├── selectors/             # full, random, bm25, dense, pii, llm
│   ├── pipeline/              # context_adapter, runner
│   └── evaluation/            # aggregate, paired stats, case export
├── tests/
├── runs/
│   ├── dev/
│   └── official_reproduction/
└── reports/
    ├── setup_notes.md
    ├── data_audit.md
    ├── reproduction.md
    ├── main_table_dev.md
    ├── judge_sensitivity.md
    ├── failure_analysis.md
    └── week1_report.md
```

## 9. Expected contents of `reports/week1_report.md`

1. **Executive result:** GO / MODIFY / NO-GO và lý do.
2. **Data & official repo audit:** số lượng, các field thực tế, log setup và commit SHA.
3. **Official reproduction:** model/prompt/judge, exact matching setup hay protocol-only, published number vs reproduced number nếu hợp lệ.
4. **Main table:** B0–B5 bắt buộc; B6/B7 nếu thực hiện; mọi số có valid sample counts.
5. **Failure analysis:** ít nhất 5–10 qualitative examples có `sample_id`, original context, selected context, final action, leak/omit judgment, mechanism explanation.
6. **Controls:** same budget, same samples, same model, judge sensitivity, failures/invalid outputs.
7. **Next week:** chỉ định hypothesis thắng, cần có ablation nào, baseline nào còn thiếu, literature nào phải đọc sâu.

---

## 10. Related work và tool links (để đọc và tích hợp)

**Primary benchmark & code**

- [PrivacyAlign — paper/project](https://privacyalign.github.io/)
- [PrivacyAlign — official GitHub](https://github.com/ServiceNow/PrivacyAlign)
- [PrivacyAlign — Hugging Face dataset](https://huggingface.co/datasets/ServiceNow/PrivacyAlign)
- [Official evaluation README](https://github.com/ServiceNow/PrivacyAlign/blob/main/privacy_evaluation/README.md)

**Methodologically close (không mặc định là drop-in baseline)**

- [Need to Know — EMNLP 2026](https://aclanthology.org/2026.emnlp-main.300/): task-essential information / selective disclosure trước external LLM.
- [Contextualized Privacy Defense — ICML 2026 (code)](https://github.com/SALT-NLP/contextual_privacy_defense): context-specific protection trong agent workflow.
- [CI-Work — ACL Industry 2026](https://aclanthology.org/2026.acl-industry.103/): enterprise retrieval, task utility và disclosure.

**Reusable implementation libraries**

- [Pyserini](https://github.com/castorini/pyserini) hoặc `rank-bm25`: BM25 retrieval.
- [SentenceTransformers](https://github.com/UKPLab/sentence-transformers): dense semantic retrieval.
- [Microsoft Presidio](https://github.com/microsoft/presidio): PII detector/anonymizer.

---

## 11. Checklist cuối cùng

- [ ] Repo + dataset downloaded; hash/manifest/IDs lưu đầy đủ.
- [ ] Official dry-run pass; API generation pass; official judge pass.
- [ ] Báo kết quả reproduction trung thực (exact / protocol-only / failed).
- [ ] Selector không truy cập test annotations; context renderer không làm hỏng action/tool schema.
- [ ] Judge dùng original scenario khi đánh giá response của filtered-context agent.
- [ ] ≥ 4 baseline ngoài official hoặc có lý do rõ ràng vì sao chưa chạy được.
- [ ] Main table trên cùng model, judge, sample IDs, budget; có CIs.
- [ ] Có failure categories + examples và GO/MODIFY/NO-GO.

> **Nguyên tắc xuyên suốt:** Tuần 1 chứng minh *privacy-aware context selection có một failure mode thực sự để nghiên cứu*, không bắt đầu bằng giả định rằng “lọc context chắc chắn tốt”.
