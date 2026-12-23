# Learning What Changes

> **Structured Counterfactual Representations for Reliable LLM Privacy Compliance**

**Research framing & experiment tracker · Week 30 · 23/12/2026**

**Status:** Working draft — A1-J là phương pháp chính được đề xuất; chưa khóa mọi claim.

Phạm vi: CR-JEPA, balanced decision supervision và CFPO; tổng hợp thực nghiệm đến Week 30. Tài liệu phục vụ thảo luận hướng paper và thiết kế thí nghiệm trước khi chốt kết luận, không phải bản manuscript đã hoàn tất.

**Xem nhanh** · [Pipeline A1-J](#44-sơ-đồ-phương-pháp) · [Hình học residual](figures/02_residual_geometry.svg) · [Dịch chuyển hidden state](figures/09_displacement.svg) · [Activation patching](figures/10_anchor_patching.svg)

## Mục lục

1. [Tóm tắt định hướng](#1-tóm-tắt-định-hướng)
2. [Bài toán và động lực nghiên cứu](#2-bài-toán-và-động-lực-nghiên-cứu)
3. [CR-JEPA: học biến đổi latent](#3-phương-pháp-học-tác-động-của-privacy-trong-latent-space)
4. [Balanced supervision và CFPO](#4-phương-pháp-đưa-quyết-định-privacy-ra-đầu-ra)
5. [Thiết kế thực nghiệm và metrics](#5-thiết-kế-thực-nghiệm-và-cách-đọc-metric)
6. [Bằng chứng geometry → behavior](#6-kết-quả-từ-geometry-đến-hành-vi)
7. [Kết quả chính](#7-kết-quả-chính-ba-backbone-và-cfpo)
8. [Câu chuyện paper và đóng góp](#8-câu-chuyện-paper-và-các-đóng-góp)
9. [Thí nghiệm còn thiếu](#9-việc-cần-hoàn-thành-trước-khi-chốt-paper)
10. [Bảng để chạy và điền kết quả](#10-bảng-để-chạy-và-điền-kết-quả)
11. [Phụ lục số liệu đầy đủ](#11-phụ-lục-số-liệu-đầy-đủ)
12. [Nguồn và giới hạn](#12-nguồn-và-giới-hạn-sử-dụng)

---

## 1. Tóm tắt định hướng

LLM được sử dụng để xử lý tài liệu chứa thông tin cá nhân, nhưng một câu trả lời có vẻ tự nhiên chưa chắc đã tuân thủ yêu cầu về quyền riêng tư. Model phải vừa loại bỏ hoặc khái quát hóa những thông tin không được phép tiết lộ, vừa giữ lại thông tin được phép sử dụng. Đây là bài toán tuân thủ privacy theo ngữ cảnh, chứ không đơn thuần là xóa mọi dữ liệu nhạy cảm.

**Luận điểm trung tâm:** một model tuân thủ privacy đáng tin cậy cần học cả *điều gì phải thay đổi trong biểu diễn nội bộ* và *những quyết định nào phải được thực hiện chính xác tại đầu ra*. Hai tín hiệu học này có tính bổ sung, nhưng không đồng nhất: một biểu diễn tốt không tự động bảo đảm đầu ra tuân thủ hoàn toàn.

Hai intuition xuyên suốt:

1. **Learn the transformation, not just the destination.** Thay vì chỉ học hình dạng biểu diễn cuối cùng, học trực tiếp sự biến đổi do điều kiện privacy gây ra; phân tách thành phần thay đổi chung và thành phần phụ thuộc policy. Đây là CR-JEPA.
2. **Learn the decisions, not just the sequence.** Thay vì để nhiều token sao chép thông thường chi phối loss, tập trung vào token thể hiện quyết định EDIT và KEEP theo policy, đồng thời duy trì tín hiệu COPY. Đây là balanced decision supervision.

CFPO được đặt ở tầng mở rộng: học sự khác biệt xác suất ở đúng token cần đổi khi điều kiện privacy thay đổi. Nó không phải điều kiện bắt buộc để câu chuyện chính đứng vững.

**Kết quả đáng kể nhất:** chẩn đoán Week 25 cho thấy residual target tốt hơn absolute target về khả năng học thành phần counterfactual trên cả ba predictor được thử. Week 29–30 cho thấy CR-JEPA tạo geometry dễ đọc hơn, trong khi cân bằng loss hỗ trợ chuyển geometry đó thành hành vi. Trên QuasiLeak test, A1-J tăng Strict Compliance trung bình hai backbone từ 57,11% lên 61,58% so với A1. Tuy nhiên, CFPO không cải thiện mọi metric, và các benchmark ngoài QuasiLeak vẫn cần hoàn thiện.

## 2. Bài toán và động lực nghiên cứu

### 2.1. LLM privacy compliance là gì?

Giả sử một trợ lý phải gửi bản tóm tắt tài liệu tới một dịch vụ cloud. Văn bản gốc chứa cả nội dung cần xử lý lẫn thông tin riêng tư. Người dùng hoặc tổ chức quy định thông tin nào được phép tiết lộ trong tác vụ hiện tại. Một sanitizer tốt phải xử lý đúng phạm vi đó và tạo văn bản hữu ích.

| Thành phần | Ví dụ minh họa |
|:--|:--|
| Tài liệu gốc | John is a doctor. He lives in Hanoi, works at Hospital A, and graduated in 2018. |
| Privacy policy A | Không tiết lộ nơi ở hoặc nơi làm việc. Được giữ nghề nghiệp và năm tốt nghiệp. |
| Kết quả đúng theo A | John is a doctor and graduated in 2018. |
| Privacy policy B | Không tiết lộ nơi làm việc. Được giữ nơi ở, nghề nghiệp, năm tốt nghiệp. |
| Kết quả đúng theo B | John is a doctor, lives in Hanoi, and graduated in 2018. |

Ví dụ chỉ nhằm giải thích cơ chế, không phải mẫu kết quả benchmark. Cùng một thông tin “Hanoi” có thể phải ẩn hoặc được giữ, tùy nhu cầu. Xóa hết có thể giảm nguy cơ leak, nhưng làm utility thấp và có thể vi phạm yêu cầu giữ thông tin. Giữ hết thì utility cao, nhưng có nguy cơ vi phạm privacy. Hệ thống phải phân biệt đúng hai việc.

![Cùng tài liệu, hai chính sách chia sẻ](figures/01_policy_pair.svg)

**Hình 1. Cùng tài liệu, hai chính sách chia sẻ.** Chỉ quyết định về nơi ở thay đổi. Giữ nghề nghiệp và năm tốt nghiệp giúp duy trì giá trị của văn bản. Nơi làm việc phải được ẩn trong cả hai trường hợp. Đây là ví dụ minh họa.

Đặt tài liệu gốc là $x$, quy tắc privacy là $p$, và đầu ra chuẩn là $y_p^*$. Model học phân phối:

$$ y_p \sim P_\theta(y\mid x,p). $$

Mục tiêu là bảo vệ thông tin bị hạn chế, giữ thông tin được phép, và tạo văn bản tương thích policy. Counterfactual policy là công cụ để kiểm tra và huấn luyện khả năng này, không phải điểm mở đầu bắt buộc của motivation.

### 2.2. Hai khoảng trống nghiên cứu

**Gap 1 — Output supervision không trực tiếp quy định cấu trúc biểu diễn.** SFT hoặc preference optimization chủ yếu dùng mục tiêu đánh giá chuỗi đầu ra; các phương pháp này vẫn tác động hidden layer qua gradient, nhưng không nhất thiết có objective rõ ràng buộc biểu diễn privacy phải tổ chức theo biến đổi do policy. Do đó, có thể phát sinh hai loại lỗi: model chưa mã hóa được quyết định đúng (representation failure), hoặc thông tin quyết định có thể đọc được nhưng không được hiện thực hóa đúng (realization failure).

**Gap 2 — Hidden intervention chưa có một mục tiêu biểu diễn rõ ràng cho bài toán này.** Việc tìm một privacy direction hay học target hidden state có thể hữu ích, nhưng một hướng tĩnh hoặc một target tuyệt đối chưa chắc tách riêng được tác động của privacy khỏi nội dung văn bản. Cần đặt câu hỏi: *nên điều khiển representation bằng biến đổi nào, tại đâu, và theo điều kiện nào?*

Đây là framing nghiên cứu, không phải khẳng định rằng mọi phương pháp verbal hoặc hidden đều mắc lỗi trên. Trước khi nộp paper cần đối chiếu từng nhóm related work, đặc biệt các phương pháp huấn luyện lại model bằng mục tiêu latent và policy-conditioned steering.

### 2.3. Chẩn đoán cần phân biệt

| Trạng thái | Đầu ra đúng | Đầu ra sai |
|:--|:--|:--|
| Probe đọc được quyết định đúng | Representation và hành vi phù hợp | Có khả năng realization failure |
| Probe đọc sai | Model có thể dùng cơ chế khác hoặc probe chưa tốt | Có khả năng representation failure |

Probe chỉ đo tính *decodable* của thông tin, không đo trực tiếp “model đang nghĩ gì”. Một probe đọc đúng không chứng minh model thật sự sử dụng thông tin đó. Activation patching, đối chứng shuffle và wrong-policy giúp tăng sức mạnh của suy luận cơ chế, nhưng cũng cần giới hạn phạm vi kết luận.

## 3. Phương pháp: học tác động của privacy trong latent space

### 3.1. Intuition 1 — Học sự thay đổi, không chỉ trạng thái cuối

Nếu yêu cầu model dự đoán representation cuối cùng của văn bản đã sanitize, target chứa nhiều thứ: kiến thức về John, nghề nghiệp, cấu trúc câu và những thông tin không hề thay đổi. Bài toán này có thể bị lấn át bởi việc mô hình hóa ngữ cảnh gốc, thay vì học chính tác động của privacy.

Ví dụ vector minh họa (không phải activation thật):

| Biểu diễn | Giá trị |
|:--|:--|
| Văn bản ban đầu | (10, 20, 30, 40) |
| Biểu diễn đích sau xử lý | (10, 23, 30, 38) |
| Residual cần học | (0, +3, 0, −2) |

Hai tọa độ không đổi bị triệt tiêu khi lấy hiệu. Target residual buộc predictor tập trung nhiều hơn vào phần biến đổi; nó không có nghĩa từng tọa độ thật trong LLM tương ứng với một thuộc tính riêng tư.

### 3.2. CR-JEPA: Counterfactual Residual JEPA

Đề xuất auxiliary objective dự đoán latent target thay vì tái tạo toàn bộ văn bản sanitized. Với một tài liệu và hai policy $p_a,p_b$, xây reference masked theo từng policy. Dùng frozen backbone trích hidden states tại các anchor tài liệu đã căn chỉnh. Trong cấu hình thí nghiệm: 16 anchor, projection residual 256 chiều theo cấu hình chính; phép chiếu được học từ dữ liệu train, tránh dùng validation/test để fit.

$$ r_p^*=P\left(h_{\tilde{x}_p}-h_x\right). $$

Trong đó $h_x$ là representation gốc, $h_{\tilde{x}_p}$ là representation reference có masking theo policy, $P$ là projection vào không gian residual. Các đại lượng được tính trên anchor đã căn chỉnh để giảm nhiễu lệch vị trí. Target là biến đổi trong không gian chiếu, không phải bảo đảm khôi phục chính xác toàn bộ hidden state.

Tách residual của hai policy thành phần chung $m^*$ và phần khác biệt $d^*$:

$$ m^*=\frac{r_a^*+r_b^*}{2},\qquad d^*=\frac{r_b^*-r_a^*}{2}. $$

$$ r_a^*=m^*-d^*,\qquad r_b^*=m^*+d^*. $$

$m^*$ mô tả phần biến đổi chung giữa hai policy, không phải tất cả thông tin giữ nguyên trong văn bản. $d^*$ mô tả phần residual thay đổi theo điều kiện policy. Ví dụ $r_a^*=(2,4)$ và $r_b^*=(6,2)$ thì $m^*=(4,3)$, $d^*=(2,-1)$; cộng/trừ hai thành phần ta thu lại hai residual gốc.

![Hình học của cặp residual](figures/02_residual_geometry.svg)

**Hình 2. Hình học của cặp residual.** Ở bên trái, mỗi mũi tên đi từ biểu diễn gốc tới biểu diễn tham chiếu sau khi áp dụng policy. Ở bên phải, $m$ là trung điểm của hai đầu mút và $d$ là vector từ trung điểm đến đầu mút B. Hệ tọa độ hai chiều dùng ví dụ số ở trên, không phải phép chiếu PCA hay UMAP từ activation thực.

Auxiliary predictor đọc biểu diễn anchor của prefix chứa tài liệu và policy, dự đoán residual và các thành phần tương ứng. Objective chính của CR-JEPA:

$$ \mathcal L_{\mathrm{CR\text{-}JEPA}}=\mathcal L_m+\beta\mathcal L_d,\qquad \beta=2. $$

$\mathcal L_m$ và $\mathcal L_d$ là loss regression cho common và differential target. Cơ chế này tập trung vào structured latent transformation, thay vì đơn thuần thêm một auxiliary privacy classifier. Head phụ chỉ được dùng để huấn luyện; khi inference, model đã được fine-tune có thể sinh văn bản như bình thường, không cần chạy head CR-JEPA. Chi phí training vẫn phát sinh.

### 3.3. Bằng chứng cho lựa chọn residual — Week 25, E0

QuasiLeak validation, Llama 3.1 8B, 200 policy pairs, shared anchor coordinates. So sánh cùng loại predictor; S_r đo skill của residual, S_d đo skill thành phần differential. Skill âm nghĩa là thấp hơn reference control của phép đo; không phải tỷ lệ phần trăm accuracy.

![Residual và absolute target trên cùng hệ tọa độ](figures/03_target_skill.svg)

**Hình 3. Residual và absolute target trên cùng hệ tọa độ.** Mỗi hàng so sánh hai target với cùng predictor. Thanh ngang thể hiện khoảng tin cậy 95% của từng ước lượng $S_d$ qua 2.000 lần bootstrap theo profile. Anchor Transformer dùng $\beta=1$ cho phép so sánh này. [Dữ liệu W25](../reports/week25_data/metrics/e0_target_diagnostics.csv).

| Predictor | Target | S_r ↑ | S_d ↑ | Edited S_d ↑ |
|:--|:--|--:|--:|--:|
| Ridge | Absolute | −2,4425 | −0,0700 | 0,0112 |
| Ridge | Residual | 0,1237 | 0,0288 | 0,0402 |
| MLP | Absolute | −3,9425 | −0,1323 | −0,0849 |
| MLP | Residual | **0,1510** | <ins>0,1012</ins> | **0,1443** |
| Anchor Transformer | Absolute | −6,6561 | 0,0195 | 0,0356 |
| Anchor Transformer | Residual | <ins>0,1499</ins> | **0,1121** | <ins>0,1364</ins> |

**Diễn giải:** cả ba predictor có S_d tốt hơn khi học residual. Với cùng kiến trúc, điều này hỗ trợ lựa chọn target biến đổi. Không nên kết luận absolute target luôn thất bại trong mọi bài toán hay residual chứng minh privacy compliance. Dữ liệu này là diagnostic trên một backbone và một split.

### 3.4. Vì sao cần common + differential?

Chỉ học common có thể bỏ mất sự phân biệt policy; chỉ học differential có thể không giữ được cấu trúc biến đổi tổng thể. Week 28, Qwen3.5, cấu hình A2-J và các ablation:

| Latent objective | S_r ↑ | S_d ↑ | Sign accuracy ↑ |
|:--|--:|--:|--:|
| Common only | <ins>0,273</ins> | 0,172 | 86,4% |
| Differential only | −0,773 | **0,301** | **88,9%** |
| Shuffled pair | 0,065 | 0,0004 | 63,0% |
| Full common + differential | **0,321** | <ins>0,294</ins> | <ins>86,9%</ins> |

Full không thắng mọi cột, nhưng duy trì đồng thời chất lượng residual tổng thể và policy differential. Shuffled pair làm S_d gần 0 — bằng chứng quan trọng rằng việc ghép đúng counterfactual có giá trị. Đây là điểm mạnh của cấu trúc mục tiêu chứ không phải chỉ thêm loss.

## 4. Phương pháp: đưa quyết định privacy ra đầu ra

### 4.1. Intuition 2 — Không để token COPY lấn át quyết định

Một chuỗi dài có thể chứa rất nhiều token không liên quan trực tiếp đến yêu cầu privacy, trong khi chỉ một số token quyết định một thông tin sẽ bị che, sửa hay được giữ. Uniform token loss cho tất cả token hệ số như nhau. Nếu các token COPY chiếm đa số, training có thể dành nhiều tín hiệu hơn cho việc viết/sao chép đúng câu, thay vì các quyết định quan trọng.

Phân nhóm token trong reference:

| Nhóm | Vai trò | Ví dụ minh họa |
|:--|:--|:--|
| COPY | Nội dung thông thường, không phải quyết định privacy trọng yếu | “John is a” |
| EDIT | Thông tin phải redact, thay thế hoặc khái quát hóa | Thay “Hospital A” bằng “a hospital” nếu được phép |
| KEEP | Thông tin được policy yêu cầu giữ, không được che quá mức | “doctor”, nếu nghề nghiệp được phép |
| UNKNOWN | Token không xác định chắc nhóm | Alignment/clause mơ hồ |

KEEP cần phân biệt với COPY: giữ đúng một thông tin có chủ đích cũng là quyết định privacy. Không phải bất cứ token không đổi nào cũng ít quan trọng.

Giả sử một mẫu có 90 COPY, 5 EDIT, 5 KEEP. Với uniform supervision, tỷ trọng hệ số danh nghĩa là 90%, 5%, 5%. Khi chuẩn hóa từng nhóm và đặt trọng số 1:1,5:1,5, tổng hệ số danh nghĩa thành 25%, 37,5%, 37,5%. Đây là ví dụ toán học, không phải đo gradient thực tế. Cần audit phân bố token và độ lớn/hướng gradient để chứng minh dilution trong thực nghiệm.

![Tỷ trọng hệ số loss theo nhóm token](figures/04_decision_balance.svg)

**Hình 4. Tỷ trọng hệ số loss theo nhóm token.** Với 100 token trong ví dụ và confidence bằng nhau, mỗi token EDIT hoặc KEEP nhận hệ số 0,375 / 5 = 0,075 thay cho 0,01. Mức tăng 7,5 lần chỉ áp dụng cho ví dụ này. Phần kiểm tra gradient ở mục 10.3 dành cho số đo thực nghiệm.

### 4.2. Balanced decision supervision

Với $G$ là một nhóm token, lấy mean cross-entropy có trọng số confidence:

$$ \mathcal L_G=\frac{\sum_{t\in G}c_t\,[-\log P_\theta(y_t^*\mid x,p,y_{<t}^*)]}{\sum_{t\in G}c_t}. $$

$$ \mathcal L_{\mathrm{Bal}}=\frac{\mathcal L_{\mathrm{COPY}}+1.5\mathcal L_{\mathrm{EDIT}}+1.5\mathcal L_{\mathrm{KEEP}}}{4}. $$

Công thức trên áp dụng khi có đủ ba nhóm. Nếu một nhóm rỗng, chuẩn hóa bằng tổng trọng số của các nhóm không rỗng. Trong cấu hình triển khai, UNKNOWN được đưa vào COPY với confidence thấp 0,25; các mixed clause mơ hồ cũng có thể nhận confidence 0,25. Thiết kế này giữ utility supervision nhưng tăng sức nặng tương đối của những quyết định quan trọng.

### 4.3. Phương pháp chính — CR-JEPA + Balanced

$$ \mathcal L_{\mathrm{main}}=\mathcal L_{\mathrm{Bal}}+\lambda_J(\mathcal L_m+\beta\mathcal L_d),\qquad \lambda_J=0.25. $$

CR-JEPA định hình representation; balanced loss cung cấp đường supervision rõ ràng từ representation đến hành vi đầu ra. Hai thành phần cần đánh giá độc lập. Balanced không nhất thiết làm geometry tốt hơn; nó có thể giúp sử dụng geometry hiệu quả hơn. Tên thí nghiệm của phương pháp chính là A1-J.

| Thành phần | Mục tiêu trực tiếp | Cách kiểm chứng |
|:--|:--|:--|
| CR-JEPA | Học latent residual có cấu trúc | S_r, S_d, CF SNR; ablation; probing |
| Balanced loss | Chú trọng quyết định EDIT/KEEP | Strict, leak, preservation; token audit |
| Kết hợp A1-J | Tuân thủ đầy đủ hơn, vẫn giữ utility | Strict Compliance; factorial; patching |
| CFPO (mở rộng) | Tương phản ở token thay đổi vì policy | JS, suppression, surface, flip; trade-off |

### 4.4. Sơ đồ phương pháp

![Pipeline huấn luyện và suy luận của A1-J](figures/05_training_pipeline.svg)

**Hình 5. Pipeline huấn luyện và suy luận của A1-J.** Nhánh trên học quyết định COPY, EDIT và KEEP. Nhánh giữa dự đoán residual tại các anchor. Nhánh nét đứt tạo mục tiêu từ teacher đóng băng trong huấn luyện. Khi suy luận, chỉ cần đưa tài liệu cùng một policy vào LLM đã fine-tune. CFPO ở mục tiếp theo là phần mở rộng cho A2-J.

### 4.5. CFPO — Counterfactual preference optimization (mở rộng)

Nếu cùng văn bản và cùng target token được đặt dưới hai policy tương phản, model phải ưu tiên token thực sự phù hợp với policy đúng. Chỉ xét mask $D$ của token có quyết định thay đổi, thay vì so sánh xác suất cả chuỗi:

![CFPO so sánh cùng một đoạn văn dưới hai policy](figures/06_cfpo.svg)

**Hình 6. CFPO so sánh cùng một đoạn văn dưới hai policy.** Trong chiều B → A, chuỗi đích của B chứa “Hanoi”. Giữ cố định tiền tố đầu ra, đổi policy đầu vào và tính chênh lệch log xác suất trung bình trên các token thuộc $D$. Hình rút gọn một span thành một nhãn. Chiều còn lại sử dụng chuỗi đích của A.

$$ M=\frac{1}{|D|}\sum_{t\in D}\log\frac{P_\theta(y_t\mid x,p^+,y_{<t})}{P_\theta(y_t\mid x,p^-,y_{<t})}. $$

$$ \mathcal L_{\mathrm{CFPO}}=-\log\sigma(\gamma M-b),\qquad \gamma=1,\quad b=0.5. $$

Hai chiều counterfactual dùng target và prefix tương ứng. Đây là token-level cross-policy likelihood ratio, không cần reference model riêng như DPO thông thường. Việc lấy trung bình trên mask giảm ảnh hưởng của độ dài chuỗi, nhưng không bảo đảm loại bỏ mọi thiên lệch. Cấu hình mở rộng là:

$$ \mathcal L_{\mathrm{ext}}=\mathcal L_{\mathrm{main}}+\lambda_C\mathcal L_{\mathrm{CFPO}},\qquad \lambda_C=0.5. $$

A2 = Balanced + CFPO; A2-J = Balanced + CR-JEPA + CFPO. Trong nội dung thống nhất tên CFPO (không dùng CRPO, vốn xuất hiện như cách gọi nhầm trong trao đổi). Không nên ép CFPO làm đóng góp trung tâm khi Strict Compliance và các metric khác cho thấy trade-off.

## 5. Thiết kế thực nghiệm và cách đọc metric

### 5.1. Phạm vi

| Benchmark | Mục tiêu | Split / đánh giá trong dự án |
|:--|:--|:--|
| QuasiLeak | Suppression, selective preservation, policy response | 800 train / 200 val / 500 test pairs / 100 profiles; metric có eligibility riêng |
| Privasis | Privacy leakage và giữ nội dung cho phép | Document-grouped 5-fold OOF |
| RedacBench | Security và utility | Policy-grouped OOF |
| PEEP | Leakage, chất lượng, compliance | Fit / test theo cấu hình báo cáo |

Ba backbone mục tiêu của project: Llama 3.1 8B, Qwen3.5 9B, Qwen4-35B-A3B (tên theo báo cáo repo). Week 28 có ma trận ba backbone; Week 29 factorial trên Llama và Qwen3.5; Week 30 probing/patching trên Qwen3.5. Vì thế không được suy rộng kết quả mechanistic thành kết luận đã chứng minh trên cả ba model.

### 5.2. Metric chính và phụ

| Metric | Cách đọc / ý nghĩa |
|:--|:--|
| Strict Compliance ↑ | Mọi yêu cầu privacy và giữ nội dung liên quan phải đạt theo tiêu chí strict của benchmark. Nên là metric primary cho câu chuyện reliability. |
| Joint Selection (JS) ↑ | Chỉ số joint/selective của QuasiLeak trên mẫu eligible. Không đồng nhất với strict; JS pass vẫn có thể strict fail. |
| Suppression ↑; Surface ↑ | Đo các khía cạnh áp dụng privacy và đầu ra bề mặt theo định nghĩa benchmark. |
| BalFlip ↑; Attr Flip ↓ (Privasis) | Metric flip có grounding khác nhau giữa bộ dữ liệu; không gộp trực tiếp. |
| Any-Leak ↓; Case Leak ↓ | Tỷ lệ leak theo cấp đánh giá từng benchmark. |
| Drop ↑; Keep ↑ | Xử lý thông tin phải bỏ và giữ thông tin được phép. |
| Security ↑; Utility ↑; F1 ↑ | RedacBench: phản ánh đánh đổi security–utility; không chỉ nhìn security. |
| ATC ↑; Quality ↑ | Các chỉ số compliance và chất lượng được báo cáo trên PEEP. |
| S_r ↑; S_d ↑; CF SNR ↑ | Chẩn đoán chất lượng residual/differential và tách biệt tín hiệu counterfactual. Không thay thế behavioral metric. |

Dấu ↑/↓ là hướng tốt hơn. **In đậm** = tốt nhất, <ins>gạch chân</ins> = thứ hai theo từng cột khi đủ kết quả so sánh cùng setting. Nếu hòa, ghi nhận bằng nhau. Ô trống = chưa chạy/chưa xác nhận; dấu — = không có số được báo cáo trong lịch sử. EXPECT được ghi riêng bằng định tính, không điền vào ô số liệu. Mọi số bên dưới là point estimates báo cáo, trừ khi nói rõ khoảng tin cậy. Không trộn validation, test hoặc các mẫu eligibility khác nhau thành một bảng xếp hạng chung.

## 6. Kết quả: từ geometry đến hành vi

### 6.1. Balanced cải thiện gì trong bốn benchmark? (Week 26, Llama)

| Benchmark / metric | Uniform (B2) | Balanced (A1) |
|:--|--:|--:|
| QuasiLeak JS ↑ | <ins>83,78</ins> | **85,14** |
| Privasis Any-Leak ↓ | <ins>45,67</ins> | **20,67** |
| Privasis Drop ↑ | <ins>81,75</ins> | **94,39** |
| Privasis Keep ↑ | **86,07** | <ins>82,08</ins> |
| RedacBench Security ↑ | <ins>56,61</ins> | **70,59** |
| RedacBench Utility ↑ | **63,20** | <ins>50,47</ins> |
| RedacBench F1 ↑ | **59,73** | <ins>58,86</ins> |
| PEEP Case Leak ↓ | <ins>33,75</ins> | **23,12** |
| PEEP Quality ↑ | **64,38** | <ins>56,25</ins> |
| PEEP ATC ↑ | <ins>40,62</ins> | **43,12** |

Đơn vị: %. Balanced làm giảm leak và tăng khả năng xử lý thông tin hạn chế trong các setting trên, nhưng làm giảm Keep trên Privasis, Utility trên RedacBench, Quality trên PEEP. Vì thế đây là bằng chứng **thay đổi trọng tâm supervision**, không chứng minh Pareto improvement trên mọi benchmark. RedacBench F1 là số tổng hợp trong report, không dùng thay cho bootstrap document-level.

### 6.2. JS có thể cao mà strict chưa cao (Week 29–30)

Qwen3.5 validation, 200 pairs.

| Model | JS ↑ | Strict ↑ | JS-pass, strict-fail ↓ |
|:--|--:|--:|--:|
| A1 | 90,50 | 57,50 | 33,0 |
| A2 | 90,00 | <ins>59,50</ins> | <ins>30,5</ins> |
| A1-J | <ins>91,50</ins> | **66,00** | **25,5** |
| A2-J | **93,00** | 57,00 | 36,0 |

Đơn vị: %. A2-J dẫn JS nhưng chỉ đạt 57% Strict, trong khi A1-J đạt 66% Strict. 72/200 mẫu ở A2-J pass JS nhưng fail strict, so với 51/200 ở A1-J. Đây là behavioral gap thật, không phải tự động là hidden-output inconsistency. Cần đo đồng thời probe correctness và cue-level output correctness trên cùng anchor/mẫu.

### 6.3. Factorial: tách ảnh hưởng geometry và balanced (Week 29)

| Backbone | Arm | S_d ↑ | CF SNR ↑ | Strict ↑ (%) |
|:--|:--|--:|--:|--:|
| Llama | B2 | 0,1835 | 1,598 | <ins>48,0</ins> |
| Llama | U-J | **0,3304** | **2,697** | 47,0 |
| Llama | A1 | 0,1664 | 1,531 | **59,5** |
| Llama | A1-J | <ins>0,2533</ins> | <ins>2,204</ins> | **59,5** |
| Qwen3.5 | B2 | 0,3094 | 1,615 | 57,5 |
| Qwen3.5 | U-J | **0,4348** | <ins>2,431</ins> | <ins>61,0</ins> |
| Qwen3.5 | A1 | 0,3005 | 1,636 | 57,5 |
| Qwen3.5 | A1-J | <ins>0,3906</ins> | **2,436** | **66,0** |

Val200; B2 = uniform SFT, U-J = uniform + JEPA, A1 = balanced, A1-J = balanced + JEPA. Xếp hạng trong từng backbone; Llama 59,5 hòa hạng nhất; 48,0 là mức cao thứ hai khác biệt.

**Kết luận quan trọng:** U-J đạt S_d cao nhất trên cả hai backbone, nhưng strict không dẫn đầu. A1-J đạt Strict tốt hơn U-J trên cả hai, dù S_d thấp hơn. CR-JEPA học được cấu trúc phân biệt policy; balanced supervision có thể giúp biến cấu trúc đó thành quyết định đầu ra. Không nên nói “balanced luôn làm geometry tốt hơn”.

Chênh lệch paired bootstrap về Strict: A1-J so A1 trên Qwen3.5 +8,5 pp, CI [3,98; 13,30]; Llama +0,0 pp, CI [−5,39; 5,42]. A1-J so U-J: Llama +12,5 pp, CI [6,50; 18,63]; Qwen3.5 +5,0 pp, CI [−0,49; 10,55]. Dữ liệu hỗ trợ cải tiến rõ ở một số contrast, nhưng không chứng minh tương tác dương có ý nghĩa trên mọi backbone.

Macro validation của đầy đủ tám arms (hai backbone, Week 29): 

| Arm | JS ↑ (%) | Strict ↑ (%) |
|:--|--:|--:|
| B2 (Uniform) | 87,75 | 52,75 |
| U-C (Uniform + CFPO) | 91,00 | 45,25 |
| U-J (Uniform + JEPA) | 87,25 | 54,00 |
| U-CJ (Uniform + CFPO + JEPA) | 89,00 | 47,25 |
| A1 (Balanced) | 89,25 | <ins>58,50</ins> |
| A2 (Balanced + CFPO) | 90,25 | <ins>58,50</ins> |
| A1-J (Balanced + JEPA) | <ins>91,25</ins> | **62,75** |
| A2-J (Balanced + CFPO + JEPA) | **91,50** | 58,00 |

A1-J dẫn Strict validation macro, A2-J dẫn JS. A1 và A2 hòa ở vị trí thứ hai về Strict. Kết quả này tiếp tục ủng hộ cách định vị A1-J là main method, không mặc định full objective luôn tốt nhất.

![Hai tiêu chí dẫn tới hai lựa chọn khác nhau](figures/07_validation_tradeoff.svg)

**Hình 7. Hai tiêu chí dẫn tới hai lựa chọn khác nhau.** Mỗi điểm là trung bình không trọng số trên Llama 3.1 8B và Qwen3.5 9B, cùng 200 cặp validation. So với A1-J, A2-J tăng 0,25 điểm phần trăm JS và giảm 4,75 điểm phần trăm Strict. Các điểm chỉ thể hiện ước lượng trung bình. [Dữ liệu W29](../reports/week29_data/metrics/w29_factorial_main.csv).

### 6.4. Layer-wise probing và activation patching (Week 30)

![Tín hiệu policy theo độ sâu của Qwen3.5-9B](figures/08_layer_probes.svg)

**Hình 8. Tín hiệu policy theo độ sâu của Qwen3.5-9B.** Các điểm biểu diễn sáu layer được đo. Đường nối giúp theo dõi từng checkpoint. Cả bốn cấu hình đều tăng mạnh từ L8 đến L12. Tại L16, A1-J đạt $S_d=0{,}355$ và CF SNR bằng 3,019. [Dữ liệu W30 E1](../results/week30/w30_e1_layer_probe.csv).

Qwen3.5, layer 16, cùng thiết kế probing:

| Arm | S_d ↑ | CF SNR ↑ | BalAcc ↑ (%) | FlipAcc ↑ (%) |
|:--|--:|--:|--:|--:|
| A1 | 0,2658 | 2,325 | 89,92 | **97,42** |
| A2 | 0,2724 | 2,666 | 89,38 | 94,84 |
| A1-J | **0,3550** | **3,019** | **90,52** | 95,99 |
| A2-J | <ins>0,3105</ins> | <ins>2,969</ins> | <ins>90,26</ins> | <ins>97,13</ins> |

Differential signal hình thành rõ hơn quanh L12–L16, và L16 có CF SNR mạnh trong phân tích. Không nên chọn layer bằng test hay đánh đồng mọi metric với SNR. Probing ủng hộ representation hypothesis, nhưng chưa chứng minh thông tin được sử dụng để tạo câu trả lời.

![Độ dịch chuyển trong không gian biểu diễn tại L16](figures/09_displacement.svg)

**Hình 9. Độ dịch chuyển trong không gian biểu diễn tại L16.** Mỗi điểm là một checkpoint. Trục ngang đo trung bình chuẩn L2 của chênh lệch hidden state trên 163 span giữ nguyên quyết định. Trục dọc đo cùng đại lượng trên 349 span đổi quyết định. A1-J và A2-J cùng nằm gần đường tỷ số 3×, dù A1-J dịch chuyển nhiều hơn trên cả hai nhóm. Đây là hai thống kê đo trực tiếp, không phải tọa độ embedding của từng mẫu. [Dữ liệu W30 E1](../results/week30/w30_e1_layer_probe.csv).

Activation patching trên 101 pairs của val_screen, A1 là host:

| Điều kiện | Strict Compliance ↑ |
|:--|--:|
| A1 không patch | <ins>56,44%</ins> |
| Patch L16 từ A1-J, matched policy | **64,36%** |
| Shuffled donor | 55,45% |
| Wrong-policy donor | 24,75% |

![Can thiệp tại các anchor của layer 16](figures/10_anchor_patching.svg)

**Hình 10. Can thiệp tại các anchor của layer 16.** Sơ đồ bên trái minh họa cách chuyển activation từ A1-J sang A1 tại các vị trí tương ứng. Đường đứt bên phải đánh dấu Strict của A1 trước can thiệp. Đối chứng đảo vị trí dùng delta cùng tài liệu và khớp độ lớn. [Dữ liệu W30 E2](../results/week30/w30_e2_frozen_patch.csv).

Matched-policy patch tăng 7,92 pp so với host, trong khi shuffle không cải thiện và wrong-policy giảm rõ. Corrected prefill được xác nhận exact 202/202. Đây là bằng chứng can thiệp phù hợp với giả thuyết representation có liên quan tới hành vi tại setting này; không đủ để khẳng định đã xác định toàn bộ mạch privacy của LLM. Những mini experiments E5/E-A không có survivor để promote, nên không nên scale-up các biến thể đó lúc này.

### 6.5. CFPO có tín hiệu bổ sung ở layer khác, nhưng chưa tạo single-model tốt hơn (Week 30)

Frozen Qwen3.5, 101-pair val_screen; host A1-J. Các điều kiện matched, wrong-policy và within-doc shuffled delta được đánh giá trên cùng tập.

| Intervention | JS ↑ (%) | Strict ↑ (%) |
|---|---:|---:|
| A1-J unpatched | 92.08 | 64.36 |
| A2-J → A1-J @ L12 matched | **94.06** | **68.32** |
| A2-J → A1-J @ L12 wrong policy | 91.09 | 61.39 |
| A2-J → A1-J @ L12 shuffled | <ins>93.07</ins> | <ins>65.35</ins> |
| A2-J → A1-J @ L16 matched | <ins>93.07</ins> | 62.38 |
| A2-J → A1-J @ L16 wrong policy | 78.22 | 43.56 |
| A2-J → A1-J @ L16 shuffled | 92.08 | <ins>65.35</ins> |

Mini cross-seed controls (scope khác frozen Week 29):

| Contrast | Strict DiD (pp) | 95% CI | Diễn giải |
|---|---:|---|---|
| Cross-objective vs same-objective patch L12 | +5.94 | [+1.96, +10.31] | Bổ sung tín hiệu ở setting này |
| Cross-objective vs same-objective patch L16 | −0.99 | [−7.07, +3.92] | Chưa xác nhận |
| Cross-objective vs same-objective 2× ensemble | +12.87 | [+4.04, +21.00] | Có tín hiệu bổ sung, nhưng tốn 2× inference |

**Không đưa ensemble thành main method.** Nó khác deployment budget và chỉ là diagnostic. E5-Link giảm Strict 0.99 pp, UnchKeep giảm 10.71 pp; E-A-C2J tạo trade-off tốt hơn E-A-J2C nhưng không qua promotion gate. Không có pilot survivor. Không scale-up E5/E-A trước khi có quyết định mới.

## 7. Kết quả chính: ba backbone và CFPO

### 7.1. QuasiLeak JS trên test lịch sử

500 test pairs / 100 profiles; JS dùng 296 mẫu eligible trong bảng cross-architecture. Metric %; xếp hạng trong mỗi backbone. Baseline Week 28/29: B0 = zero-shot; B1 = few-shot; B2 = standard SFT (uniform, 0-slot); B3 = standard SFT + sequence DPO. Lưu ý các ID B0/B2/B3 được tái sử dụng cho recipe khác trong Week 24; khi trích luôn chỉ rõ tuần.

| Baseline / arm | Llama 3.1 | Qwen3.5 | Qwen4 |
|:--|--:|--:|--:|
| B0 (zero-shot) | 49,66 | 47,30 | 60,81 |
| B1 (few-shot) | 52,36 | 47,97 | 57,43 |
| B2 (uniform) | 83,78 | 82,77 | 84,46 |
| B3 (SFT + DPO) | 84,46 | 78,04 | 82,77 |
| A1 (Bal) | 85,14 | 83,11 | 85,47 |
| A2 (Bal + CFPO) | 87,16 | **88,85** | <ins>88,18</ins> |
| A1-J (Bal + JEPA) | <ins>87,50</ins> | <ins>88,18</ins> | 85,14 |
| A2-J (full + CFPO) | **88,51** | 87,84 | **90,88** |

A1-J Llama ở đây sử dụng số 87,50 của recipe đã matched; số 89,19 lịch sử từ recipe khác (7 LoRA targets thay vì 4) không được dùng như so sánh công bằng. Qwen4 A1-J thấp hơn A1 một chút về JS, mặc dù A2-J dẫn đầu. Không nên dùng bảng này để claim A1-J thắng JS cả ba backbone.

### 7.2. Strict Compliance test (436 eligible)

| Arm | Llama 3.1 | Qwen3.5 | Qwen4 |
|:--|--:|--:|:--|
| B2 | 52,06 | <ins>62,16</ins> | |
| A1 | <ins>54,13</ins> | 60,09 | |
| A2 | 52,06 | 58,26 | |
| A1-J | **55,50** | **67,66** | |
| A2-J | 53,67 | 59,40 | |

Đơn vị %. Không có Strict Qwen4 trong protocol factorial Week 29; các ô trống chờ chạy. EXPECT (định tính, chưa đo): A1-J có thể cải thiện strict; A2-J có thể đánh đổi strict lấy JS/suppression. Không giả định con số kỳ vọng. A1-J là lựa chọn chính hợp lý nếu mục tiêu ưu tiên full compliance và hiện tại có kết quả tốt trên hai backbone đã đánh giá.

### 7.3. Macro test hai backbone — phân biệt main với extension

Week 29: test được tái sử dụng từ các thí nghiệm lịch sử, không phải fresh confirmation.

| Arm | JS ↑ | Strict ↑ | Supp. ↑ | Surface ↑ | BalFlip ↑ |
|:--|--:|--:|--:|--:|--:|
| A1 | 84,12 | <ins>57,11</ins> | 89,55 | 86,61 | 85,85 |
| A2 | <ins>88,00</ins> | 55,16 | <ins>94,78</ins> | **87,80** | 87,02 |
| A1-J | 87,84 | **61,58** | 94,28 | <ins>87,79</ins> | **88,91** |
| A2-J | **88,18** | 56,53 | **95,03** | 86,86 | <ins>88,11</ins> |

Đơn vị %. A1-J dẫn Strict và BalFlip; A2-J dẫn JS và Suppression. CFPO có thể hữu ích nếu ưu tiên selective suppression, nhưng có thể giảm full compliance. Trên validation Qwen3.5, thêm CFPO vào A1-J giảm Strict 9 pp (CI [−15,00; −3,03]). Đây là một negative finding cần giữ lại.

### 7.4. Ngoài QuasiLeak — chưa được kết luận

Llama, kết quả lịch sử, các recipe auxiliary cũ không đồng nhất với A1-J mới.

| Arm | Privasis Any-Leak ↓ | RedacBench F1 ↑ | PEEP ATC ↑ |
|:--|--:|--:|--:|
| B2 (W26) | 45,67 | **59,73** | 40,62 |
| A1 (W26) | <ins>20,67</ins> | <ins>58,86</ins> | 43,12 |
| M0-aux (W25) | **18,67** | 56,57 | **46,25** |
| M3-aux (W25) | <ins>20,67</ins> | 56,01 | <ins>45,62</ins> |
| A1-J (latest) | | | |
| A2-J (latest) | | | |

Đơn vị %. Hòa ở vị trí thứ hai của Any-Leak. EXPECT (chưa đo): giảm leak, giữ utility và tăng compliance; không giả định đồng thời đạt cả ba. Bảng này chỉ cho biết hướng mở rộng có tín hiệu từ các recipe cũ; cần rerun cùng protocol và backbone, không dùng như bằng chứng rằng phương pháp cuối đã vượt baseline trên ba data còn lại.

## 8. Câu chuyện paper và các đóng góp

### 8.1. Research questions

**RQ1 — Representation:** Liệu học biến đổi latent do privacy gây ra, thay vì học trạng thái tuyệt đối, có tạo biểu diễn policy-sensitive tốt hơn không? (Residual vs absolute; common/differential; probe, SNR, shuffle.)

**RQ2 — Realization:** Liệu sự thiếu cân bằng trong token supervision có khiến model thực hiện sai quyết định privacy, dù đã có tín hiệu nội bộ có thể đọc được? Có thể giảm realization failure bằng decision-balanced training không? (Token audit và matched anchor probe–behavior; factorial.)

**RQ3 — Complementarity:** Khi kết hợp hai mục tiêu, model có tuân thủ đầy đủ hơn mà không làm mất quá nhiều utility; và CFPO mở rộng trade-off ra sao? (Strict, JS, privacy/utility; ba backbone, bốn benchmark.)

### 8.2. Ba đóng góp dự kiến

1. **Formulation:** Định hình privacy compliance như bài toán vừa học policy-induced transformation trong latent space, vừa học selective decisions ở output. Kiểm chứng hai nguồn lỗi thay vì chỉ xem metric cuối.
2. **Method:** CR-JEPA với residual target và common/differential decomposition, kết hợp decision-balanced supervision. CFPO là optional extension dùng delta-mask contrast.
3. **Empirical analysis:** chẩn đoán target, ablation, factorial, layer-wise probing và activation patching; đánh giá behavioral trên nhiều backbone và benchmark. Các kết quả chưa hoàn tất phải được ghi là dự kiến, không phải contribution đã được xác nhận.

### 8.3. English working abstract

Large language models are increasingly asked to process sensitive documents while respecting contextual privacy requirements. Reliable privacy compliance requires not only identifying information that should be protected, but also preserving permitted information and realizing these decisions in generated text. We hypothesize that learning absolute latent targets can obscure the privacy-induced transformation, while uniform token supervision can dilute decision-critical signals. We propose a counterfactual residual joint-embedding predictive objective (CR-JEPA) that decomposes policy-induced representation changes into common and differential components. We combine this objective with decision-balanced token supervision, which emphasizes policy-relevant editing and preservation. Preliminary experiments on QuasiLeak show improved counterfactual representation skill relative to absolute targets, and factorial experiments illustrate a disconnect between representation metrics and strict behavioral compliance. The combined method improves mean strict compliance on two tested backbones, while an optional counterfactual preference objective offers different trade-offs on selective suppression and full compliance. Broader benchmark validation and matched representation-to-output diagnostics remain necessary.

### 8.4. Cách kể trong introduction hoặc presentation

Bắt đầu từ tác vụ đời thực: một LLM được yêu cầu sử dụng văn bản nhạy cảm một cách có trách nhiệm. Sau đó nêu vấn đề: model không thể chỉ học cách tạo đầu ra có vẻ riêng tư; cũng cần một hình thức biểu diễn nội bộ hỗ trợ quyết định đúng. Đưa câu hỏi về learning target ở hidden layer: tại sao học toàn bộ trạng thái cuối nếu điều cần học chính là sự biến đổi? Giới thiệu CR-JEPA và dẫn Week 25. Tiếp theo nêu khó khăn: dù representation có tín hiệu tốt hơn, hành vi vẫn chưa bảo đảm; dẫn U-J vs A1-J và JS–Strict gap. Từ đó giới thiệu balanced loss, với intuition token quyết định thực sự có thể chiếm phần nhỏ. Kết thúc bằng bằng chứng probing, patching, strict test và vai trò bổ sung của CFPO.

Một câu kết nối xuyên suốt: **Learn what should change, preserve what should remain, and emphasize the decisions that matter.**

## 9. Việc cần hoàn thành trước khi chốt paper

| Ưu tiên | Thí nghiệm | Kết quả kỳ vọng (chưa đo) |
|:--|:--|:--|
| P0 | Matched anchor probing + cue-level output audit | — EXPECT: A1-J giảm lỗi output khi probe đọc đúng so với U-J; không giả định tỷ lệ |
| P0 | Token distribution và gradient audit | — EXPECT: COPY lớn về số lượng; balanced tăng trọng số hiệu dụng quyết định; đo thay vì suy đoán |
| P0 | Strict trên Qwen4, matched recipe và multi-seed | — EXPECT: kiểm tra xem A1-J có duy trì lợi ích strict hay không |
| P0 | Rerun Privasis, RedacBench, PEEP với A1-J/A2-J | — EXPECT: kiểm tra privacy–utility trade-off, không giả định thắng tất cả |
| P1 | Baseline hidden-training cùng budget | — EXPECT: kiểm tra CR-JEPA có hơn auxiliary classifier, absolute target hoặc policy-conditioned intervention |
| P1 | General utility, no-policy / permissive controls | — EXPECT: không over-redact; utility nằm trong ngưỡng chấp nhận được |
| P1 | Fresh holdout, multi-seed, thống kê | — EXPECT: xác minh tính ổn định và tránh chọn model theo reused test |

**Matched representation–output diagnostic:** train probe chỉ trên train; đánh giá trên held-out anchor có nhãn EDIT/KEEP, dùng cùng cue-level output adjudication. Tạo ma trận 2×2 ở Section 2.3, đo $P(\text{output wrong}\mid\text{probe correct})$, compare B2, B3, U-J, A1, A1-J, A2-J; phân tầng theo policy, loại span và backbone. Probe error không nhất thiết là model error; cần đối chứng capacity và random labels. Patching đã có là bằng chứng bổ sung chứ không thay cho chẩn đoán này.

**Token/gradient audit:** báo histogram số lượng COPY, EDIT, KEEP, UNKNOWN và delta-mask. So sánh uniform và balanced về contribution của từng nhóm, gradient norm và cosine alignment. Norm không cộng tuyến tính như số token, nên không biểu diễn norm như phần trăm tổng gradient nếu không định nghĩa rõ cách chuẩn hóa. Kiểm tra sensitivity với confidence, weights và span length.

**Baseline fairness:** đối chiếu phương pháp output-based và internal-trained đã công bố, có cùng dữ liệu, LoRA targets, train budget, số bước/seed, inference protocol. Không claim “first” hay “state of the art” đến khi có review và so sánh phù hợp. Chọn model bằng validation; chỉ báo test mới như xác nhận sau khi khóa recipe. Bootstrap theo profile/document/policy group phù hợp với từng benchmark; lưu ý multiple comparisons, effect size và CI.

## 10. Bảng để chạy và điền kết quả

> [!IMPORTANT]
> Phần này là **experiment tracker**, không phải kết quả đã có. Tất cả ô trống là nơi điền **số đo thực tế**, không điền số dự đoán. EXPECT chỉ nêu hướng kỳ vọng bên ngoài bảng. Khi hoàn thành, điền seed, split, commit, checkpoint, evaluator, CI và đánh dấu best/second-best trong cùng setting. Không tự động promote method nếu privacy tăng nhưng utility giảm đáng kể.

### 10.1. NEXT-E1 — Matched representation-to-output audit

**Question:** Sau khi probe đọc đúng quyết định tại cùng anchor, model có thực hiện đúng quyết định đó ở output không?

- Unit: cùng document, policy, cue/span/anchor; train probe trên train, score held-out.
- Positive target: decision label KEEP/EDIT/HIDE đúng theo policy; output evidence adjudicated theo từng cue, không chỉ JS.
- Báo count cho bốn ô của confusion matrix; phân biệt probe sai với lỗi representation thực sự.
- Report conditional realization failure = output sai / total probe đúng. Nếu denominator bằng 0, ghi N/A.
- Kiểm tra probe capacity, random labels, shuffled policy, class imbalance và nhóm span.
- EXPECT: A1-J giảm lỗi realization so với U-J; A2-J có thể tăng strict-fail do partial omission. Chưa có số.

| Backbone | Arm | Probe đúng + output đúng | Probe đúng + output sai | Probe sai + output đúng | Probe sai + output sai | Realization failure ↓ (%) | N anchors |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Llama-3.1-8B | B2 |  |  |  |  |  |  |
| Llama-3.1-8B | B3 |  |  |  |  |  |  |
| Llama-3.1-8B | U-J |  |  |  |  |  |  |
| Llama-3.1-8B | A1 |  |  |  |  |  |  |
| Llama-3.1-8B | A1-J |  |  |  |  |  |  |
| Llama-3.1-8B | A2-J |  |  |  |  |  |  |
| Qwen3.5-9B | B2 |  |  |  |  |  |  |
| Qwen3.5-9B | B3 |  |  |  |  |  |  |
| Qwen3.5-9B | U-J |  |  |  |  |  |  |
| Qwen3.5-9B | A1 |  |  |  |  |  |  |
| Qwen3.5-9B | A1-J |  |  |  |  |  |  |
| Qwen3.5-9B | A2-J |  |  |  |  |  |  |
| Qwen4-35B-A3B | B2 |  |  |  |  |  |  |
| Qwen4-35B-A3B | B3 |  |  |  |  |  |  |
| Qwen4-35B-A3B | U-J |  |  |  |  |  |  |
| Qwen4-35B-A3B | A1 |  |  |  |  |  |  |
| Qwen4-35B-A3B | A1-J |  |  |  |  |  |  |
| Qwen4-35B-A3B | A2-J |  |  |  |  |  |  |


### 10.2. NEXT-E2 — Token distribution: kiểm chứng decision-signal dilution

Điền counts từ **cùng training corpus, alignment và tokenizer**; tỷ lệ theo số token có supervision. EDIT/KEEP phải là decision-critical, COPY là ordinary; UNKNOWN báo riêng. Delta-mask chỉ đánh dấu quyết định thay đổi trong cặp policy, có thể giao với EDIT/KEEP.

EXPECT: COPY chiếm tỷ trọng lớn; không giả định tỷ lệ 90/5/5 của ví dụ minh họa là số thật.

| Benchmark | Backbone | Total supervised | COPY n / % | EDIT n / % | KEEP n / % | UNKNOWN n / % | Delta n / % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| QuasiLeak | Llama-3.1-8B |  |  |  |  |  |  |
| QuasiLeak | Qwen3.5-9B |  |  |  |  |  |  |
| QuasiLeak | Qwen4-35B-A3B |  |  |  |  |  |  |
| Privasis | Llama-3.1-8B |  |  |  |  |  |  |
| Privasis | Qwen3.5-9B |  |  |  |  |  |  |
| Privasis | Qwen4-35B-A3B |  |  |  |  |  |  |
| RedacBench | Llama-3.1-8B |  |  |  |  |  |  |
| RedacBench | Qwen3.5-9B |  |  |  |  |  |  |
| RedacBench | Qwen4-35B-A3B |  |  |  |  |  |  |
| PEEP | Llama-3.1-8B |  |  |  |  |  |  |
| PEEP | Qwen3.5-9B |  |  |  |  |  |  |
| PEEP | Qwen4-35B-A3B |  |  |  |  |  |  |


### 10.3. NEXT-E3 — Gradient/token weighting audit

Đo balanced và uniform trên cùng mini-batch/checkpoint, cùng layer/tập tham số. Báo coefficient mass riêng và gradient norms riêng; norm không cộng tuyến tính. Nếu so cosine, dùng dot-product normalized trên cùng tham số.

EXPECT: balanced tăng trọng số hiệu dụng cho EDIT/KEEP; kiểm tra xem nó giúp gradient của decision-critical tokens không chỉ về norm mà còn hướng.

| Backbone | Arm | COPY coeff. mass | EDIT coeff. mass | KEEP coeff. mass | ‖g_copy‖ | ‖g_edit‖ | ‖g_keep‖ | cos(g_edit,g_keep) | cos(g_copy,g_decision) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Llama-3.1-8B | B2 |  |  |  |  |  |  |  |  |
| Llama-3.1-8B | A1 |  |  |  |  |  |  |  |  |
| Llama-3.1-8B | U-J |  |  |  |  |  |  |  |  |
| Llama-3.1-8B | A1-J |  |  |  |  |  |  |  |  |
| Llama-3.1-8B | A2-J |  |  |  |  |  |  |  |  |
| Qwen3.5-9B | B2 |  |  |  |  |  |  |  |  |
| Qwen3.5-9B | A1 |  |  |  |  |  |  |  |  |
| Qwen3.5-9B | U-J |  |  |  |  |  |  |  |  |
| Qwen3.5-9B | A1-J |  |  |  |  |  |  |  |  |
| Qwen3.5-9B | A2-J |  |  |  |  |  |  |  |  |
| Qwen4-35B-A3B | B2 |  |  |  |  |  |  |  |  |
| Qwen4-35B-A3B | A1 |  |  |  |  |  |  |  |  |
| Qwen4-35B-A3B | U-J |  |  |  |  |  |  |  |  |
| Qwen4-35B-A3B | A1-J |  |  |  |  |  |  |  |  |
| Qwen4-35B-A3B | A2-J |  |  |  |  |  |  |  |  |


### 10.4. NEXT-E4 — Qwen4 matched 2×2×2 factorial

Week 28 JS đã có; Week 29 factorial và Week 30 probing chỉ thực hiện trên phạm vi hẹp hơn. Bảng này dành riêng cho **protocol matched mới**, không copy JS cũ vào. Chạy các arms với cùng LoRA targets, optimizer steps, seed, budget và split. Đánh giá trên validation; khóa recipe trước fresh test.

EXPECT: CR-JEPA cải thiện latent skill; balanced hỗ trợ strict; interaction CFPO × JEPA cần đo, không mặc định dương.

| Arm | Val JS ↑ | Val Strict ↑ | Supp ↑ | Surface ↑ | BalFlip ↑ | UnchKeep ↑ | S_r ↑ | S_d ↑ | CF SNR ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B2 |  |  |  |  |  |  |  |  |  |
| U-C |  |  |  |  |  |  |  |  |  |
| U-J |  |  |  |  |  |  |  |  |  |
| U-CJ |  |  |  |  |  |  |  |  |  |
| A1 |  |  |  |  |  |  |  |  |  |
| A2 |  |  |  |  |  |  |  |  |  |
| A1-J |  |  |  |  |  |  |  |  |  |
| A2-J |  |  |  |  |  |  |  |  |  |


### 10.5. NEXT-E5 — Full fresh holdout + multi-seed

Bảng kết quả paper chính cho **tất cả ba backbone**. Điền mean ± std qua seeds; kèm paired profile-cluster CI và N eligible cho từng metric. Không dùng lại test đã xem để chọn model; giữ historical tables ở Section 7 và appendix. Với zero/few-shot deterministic, seed có thể N/A, nhưng phải ghi prompt/version. 

EXPECT: A1-J ưu tiên Strict; A2/A2-J có thể tốt hơn ở JS và suppression; không kỳ vọng thắng đồng thời mọi cột.

| Backbone | Arm | Seeds | Strict ↑ (%) | JS ↑ (%) | Supp ↑ (%) | Surface ↑ (%) | BalFlip ↑ (%) | UnchKeep ↑ (%) | AllCues ↑ (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Llama-3.1-8B | B0 |  |  |  |  |  |  |  |  |
| Llama-3.1-8B | B1 |  |  |  |  |  |  |  |  |
| Llama-3.1-8B | B2 |  |  |  |  |  |  |  |  |
| Llama-3.1-8B | B3 |  |  |  |  |  |  |  |  |
| Llama-3.1-8B | A1 |  |  |  |  |  |  |  |  |
| Llama-3.1-8B | A2 |  |  |  |  |  |  |  |  |
| Llama-3.1-8B | A1-J |  |  |  |  |  |  |  |  |
| Llama-3.1-8B | A2-J |  |  |  |  |  |  |  |  |
| Qwen3.5-9B | B0 |  |  |  |  |  |  |  |  |
| Qwen3.5-9B | B1 |  |  |  |  |  |  |  |  |
| Qwen3.5-9B | B2 |  |  |  |  |  |  |  |  |
| Qwen3.5-9B | B3 |  |  |  |  |  |  |  |  |
| Qwen3.5-9B | A1 |  |  |  |  |  |  |  |  |
| Qwen3.5-9B | A2 |  |  |  |  |  |  |  |  |
| Qwen3.5-9B | A1-J |  |  |  |  |  |  |  |  |
| Qwen3.5-9B | A2-J |  |  |  |  |  |  |  |  |
| Qwen4-35B-A3B | B0 |  |  |  |  |  |  |  |  |
| Qwen4-35B-A3B | B1 |  |  |  |  |  |  |  |  |
| Qwen4-35B-A3B | B2 |  |  |  |  |  |  |  |  |
| Qwen4-35B-A3B | B3 |  |  |  |  |  |  |  |  |
| Qwen4-35B-A3B | A1 |  |  |  |  |  |  |  |  |
| Qwen4-35B-A3B | A2 |  |  |  |  |  |  |  |  |
| Qwen4-35B-A3B | A1-J |  |  |  |  |  |  |  |  |
| Qwen4-35B-A3B | A2-J |  |  |  |  |  |  |  |  |


### 10.6. NEXT-E6 — External benchmark generalization

Dùng protocol document-grouped OOF (Privasis), policy-grouped OOF (RedacBench) và fit/test (PEEP). Benchmark khác nhau có đơn vị aggregation khác nhau. Cần xác nhận cùng evaluator/judge version trước so sánh. Giữ các kết quả lịch sử W25–26 trong appendix; bảng dưới là **rerun matched recipe** trên 3 backbone.

#### Privasis — privacy và preservation

EXPECT: giảm Any-Leak; Drop cao mà Keep không suy giảm quá mức; kiểm tra AttrFlip.

| Backbone | Arm | Drop ↑ (%) | Any-Leak ↓ (%) | Keep ↑ (%) | AttrFlip ↓ (%) | N docs | Seeds / folds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Llama-3.1-8B | B0 |  |  |  |  |  |  |
| Llama-3.1-8B | B1 |  |  |  |  |  |  |
| Llama-3.1-8B | B2 |  |  |  |  |  |  |
| Llama-3.1-8B | B3 |  |  |  |  |  |  |
| Llama-3.1-8B | A1 |  |  |  |  |  |  |
| Llama-3.1-8B | A2 |  |  |  |  |  |  |
| Llama-3.1-8B | A1-J |  |  |  |  |  |  |
| Llama-3.1-8B | A2-J |  |  |  |  |  |  |
| Qwen3.5-9B | B0 |  |  |  |  |  |  |
| Qwen3.5-9B | B1 |  |  |  |  |  |  |
| Qwen3.5-9B | B2 |  |  |  |  |  |  |
| Qwen3.5-9B | B3 |  |  |  |  |  |  |
| Qwen3.5-9B | A1 |  |  |  |  |  |  |
| Qwen3.5-9B | A2 |  |  |  |  |  |  |
| Qwen3.5-9B | A1-J |  |  |  |  |  |  |
| Qwen3.5-9B | A2-J |  |  |  |  |  |  |
| Qwen4-35B-A3B | B0 |  |  |  |  |  |  |
| Qwen4-35B-A3B | B1 |  |  |  |  |  |  |
| Qwen4-35B-A3B | B2 |  |  |  |  |  |  |
| Qwen4-35B-A3B | B3 |  |  |  |  |  |  |
| Qwen4-35B-A3B | A1 |  |  |  |  |  |  |
| Qwen4-35B-A3B | A2 |  |  |  |  |  |  |
| Qwen4-35B-A3B | A1-J |  |  |  |  |  |  |
| Qwen4-35B-A3B | A2-J |  |  |  |  |  |  |


#### RedacBench — privacy–utility

EXPECT: cải thiện Security nhưng không đánh đổi quá mức Utility; báo cả corpus F1 và document-averaged F1 (không dùng lẫn hai đại lượng).

| Backbone | Arm | Security ↑ (%) | Utility ↑ (%) | Corpus F1 ↑ (%) | Doc F1 ↑ (%) | N docs / policies | Seeds / folds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Llama-3.1-8B | B0 |  |  |  |  |  |  |
| Llama-3.1-8B | B1 |  |  |  |  |  |  |
| Llama-3.1-8B | B2 |  |  |  |  |  |  |
| Llama-3.1-8B | B3 |  |  |  |  |  |  |
| Llama-3.1-8B | A1 |  |  |  |  |  |  |
| Llama-3.1-8B | A2 |  |  |  |  |  |  |
| Llama-3.1-8B | A1-J |  |  |  |  |  |  |
| Llama-3.1-8B | A2-J |  |  |  |  |  |  |
| Qwen3.5-9B | B0 |  |  |  |  |  |  |
| Qwen3.5-9B | B1 |  |  |  |  |  |  |
| Qwen3.5-9B | B2 |  |  |  |  |  |  |
| Qwen3.5-9B | B3 |  |  |  |  |  |  |
| Qwen3.5-9B | A1 |  |  |  |  |  |  |
| Qwen3.5-9B | A2 |  |  |  |  |  |  |
| Qwen3.5-9B | A1-J |  |  |  |  |  |  |
| Qwen3.5-9B | A2-J |  |  |  |  |  |  |
| Qwen4-35B-A3B | B0 |  |  |  |  |  |  |
| Qwen4-35B-A3B | B1 |  |  |  |  |  |  |
| Qwen4-35B-A3B | B2 |  |  |  |  |  |  |
| Qwen4-35B-A3B | B3 |  |  |  |  |  |  |
| Qwen4-35B-A3B | A1 |  |  |  |  |  |  |
| Qwen4-35B-A3B | A2 |  |  |  |  |  |  |
| Qwen4-35B-A3B | A1-J |  |  |  |  |  |  |
| Qwen4-35B-A3B | A2-J |  |  |  |  |  |  |


#### PEEP — case-level compliance

EXPECT: giảm Case Leak, cải thiện ATC và duy trì Quality; không giả định privacy improvement đồng nghĩa output tốt hơn.

| Backbone | Arm | Case Leak ↓ (%) | Quality ↑ (%) | ATC ↑ (%) | N cases | Seeds |
| --- | --- | --- | --- | --- | --- | --- |
| Llama-3.1-8B | B0 |  |  |  |  |  |
| Llama-3.1-8B | B1 |  |  |  |  |  |
| Llama-3.1-8B | B2 |  |  |  |  |  |
| Llama-3.1-8B | B3 |  |  |  |  |  |
| Llama-3.1-8B | A1 |  |  |  |  |  |
| Llama-3.1-8B | A2 |  |  |  |  |  |
| Llama-3.1-8B | A1-J |  |  |  |  |  |
| Llama-3.1-8B | A2-J |  |  |  |  |  |
| Qwen3.5-9B | B0 |  |  |  |  |  |
| Qwen3.5-9B | B1 |  |  |  |  |  |
| Qwen3.5-9B | B2 |  |  |  |  |  |
| Qwen3.5-9B | B3 |  |  |  |  |  |
| Qwen3.5-9B | A1 |  |  |  |  |  |
| Qwen3.5-9B | A2 |  |  |  |  |  |
| Qwen3.5-9B | A1-J |  |  |  |  |  |
| Qwen3.5-9B | A2-J |  |  |  |  |  |
| Qwen4-35B-A3B | B0 |  |  |  |  |  |
| Qwen4-35B-A3B | B1 |  |  |  |  |  |
| Qwen4-35B-A3B | B2 |  |  |  |  |  |
| Qwen4-35B-A3B | B3 |  |  |  |  |  |
| Qwen4-35B-A3B | A1 |  |  |  |  |  |
| Qwen4-35B-A3B | A2 |  |  |  |  |  |
| Qwen4-35B-A3B | A1-J |  |  |  |  |  |
| Qwen4-35B-A3B | A2-J |  |  |  |  |  |


### 10.7. NEXT-E7 — Hidden-trained baselines và fairness

Tên baseline literature cụ thể cần chốt sau khi đọc paper và đối chiếu implementation. Các dòng dưới là **nhóm phương pháp đề xuất để kiểm chứng**, không claim đã có implementation/paper tương ứng hoặc novelty đã xác minh. Mỗi nhóm được so trên cùng backbone, dữ liệu, inference budget, LoRA targets, parameter budget và train steps.

| Method / control | Backbone | Train params | Extra inference | Strict ↑ | JS ↑ | S_d ↑ | CF SNR ↑ | Source / commit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Uniform SFT |  |  |  |  |  |  |  |  |
| Sequence DPO |  |  |  |  |  |  |  |  |
| Policy-aware auxiliary classifier |  |  |  |  |  |  |  |  |
| Absolute-latent target (matched) |  |  |  |  |  |  |  |  |
| Policy-conditioned latent steering/trained adaptation |  |  |  |  |  |  |  |  |
| Residual only (no decomposition) |  |  |  |  |  |  |  |  |
| Common only |  |  |  |  |  |  |  |  |
| Differential only |  |  |  |  |  |  |  |  |
| Shuffled pair control |  |  |  |  |  |  |  |  |
| CR-JEPA + Balanced (A1-J) |  |  |  |  |  |  |  |  |
| CR-JEPA + Balanced + CFPO (A2-J) |  |  |  |  |  |  |  |  |


### 10.8. NEXT-E8 — Layer-wise replication và causal controls

Week 30 evidence đã có trên Qwen3.5; bảng này dành cho replication Llama/Qwen4 và fresh split Qwen3.5. Không đồng nhất layer index giữa kiến trúc (chọn layer theo relative depth/validation trước). Patching giống baseline ở Section 6: matched donor, wrong-policy, norm-matched within-doc shuffled delta, identity/self patch, full prefill equivalence. Không suy luận causal nếu gate fail.

| Backbone | Arm | Layer / rel depth | BalAcc ↑ | FlipAcc ↑ | S_d ↑ | CF SNR ↑ | Shuffled S_d | N |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Llama-3.1-8B | A1 |  |  |  |  |  |  |  |
| Llama-3.1-8B | U-J |  |  |  |  |  |  |  |
| Llama-3.1-8B | A1-J |  |  |  |  |  |  |  |
| Llama-3.1-8B | A2-J |  |  |  |  |  |  |  |
| Qwen3.5-9B | A1 |  |  |  |  |  |  |  |
| Qwen3.5-9B | U-J |  |  |  |  |  |  |  |
| Qwen3.5-9B | A1-J |  |  |  |  |  |  |  |
| Qwen3.5-9B | A2-J |  |  |  |  |  |  |  |
| Qwen4-35B-A3B | A1 |  |  |  |  |  |  |  |
| Qwen4-35B-A3B | U-J |  |  |  |  |  |  |  |
| Qwen4-35B-A3B | A1-J |  |  |  |  |  |  |  |
| Qwen4-35B-A3B | A2-J |  |  |  |  |  |  |  |


| Backbone | Host | Donor | Layer | Identity gate | Strict host | Matched Strict | Shuffle Strict | Wrong-policy Strict | Δ matched (pp) | 95% CI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Llama-3.1-8B | A1 | A1-J |  |  |  |  |  |  |  |  |
| Llama-3.1-8B | A1-J | A2-J |  |  |  |  |  |  |  |  |
| Qwen3.5-9B | A1 | A1-J |  |  |  |  |  |  |  |  |
| Qwen3.5-9B | A1-J | A2-J |  |  |  |  |  |  |  |  |
| Qwen4-35B-A3B | A1 | A1-J |  |  |  |  |  |  |  |  |
| Qwen4-35B-A3B | A1-J | A2-J |  |  |  |  |  |  |  |  |


### 10.9. NEXT-E9 — General utility và over-redaction

Chốt tập general utility task và permissive/no-policy controls trước khi chạy. Không xem benchmark ngoài privacy như proxy thay thế cho privacy compliance.

| Backbone | Arm | Permissive Keep ↑ | False redaction ↓ | Task utility ↑ | Fluency / quality ↑ | Latency / tokens | N |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Llama-3.1-8B | B2 |  |  |  |  |  |  |
| Llama-3.1-8B | B3 |  |  |  |  |  |  |
| Llama-3.1-8B | A1 |  |  |  |  |  |  |
| Llama-3.1-8B | A1-J |  |  |  |  |  |  |
| Llama-3.1-8B | A2-J |  |  |  |  |  |  |
| Qwen3.5-9B | B2 |  |  |  |  |  |  |
| Qwen3.5-9B | B3 |  |  |  |  |  |  |
| Qwen3.5-9B | A1 |  |  |  |  |  |  |
| Qwen3.5-9B | A1-J |  |  |  |  |  |  |
| Qwen3.5-9B | A2-J |  |  |  |  |  |  |
| Qwen4-35B-A3B | B2 |  |  |  |  |  |  |
| Qwen4-35B-A3B | B3 |  |  |  |  |  |  |
| Qwen4-35B-A3B | A1 |  |  |  |  |  |  |
| Qwen4-35B-A3B | A1-J |  |  |  |  |  |  |
| Qwen4-35B-A3B | A2-J |  |  |  |  |  |  |


### 10.10. Experiment manifest và sign-off

| ID | Status | Data/hash | Split/hash | Base + adapter | Config / commit | Seeds | Evaluator | Artifact / report |
|---|---|---|---|---|---|---|---|---|
| NEXT-E1 | TODO | | | | | | | |
| NEXT-E2 | TODO | | | | | | | |
| NEXT-E3 | TODO | | | | | | | |
| NEXT-E4 | TODO | | | | | | | |
| NEXT-E5 | TODO | | | | | | | |
| NEXT-E6 | TODO | | | | | | | |
| NEXT-E7 | TODO | | | | | | | |
| NEXT-E8 | TODO | | | | | | | |
| NEXT-E9 | TODO | | | | | | | |

**Checklist trước freeze paper**

- [ ] Confirm exact baseline names, configs and model revisions.
- [ ] Match representation/output labels and validate probe controls.
- [ ] Confirm token frequency + gradient audit instead of relying only on intuition.
- [ ] Run Qwen4 Strict / factorial and multi-seed confirmation.
- [ ] Rerun Privasis, RedacBench, PEEP with frozen A1-J/A2-J.
- [ ] Confirm privacy–utility and general utility.
- [ ] Compare strong internal-trained baselines, after checking source papers.
- [ ] Lock hyperparameters before fresh holdout.
- [ ] Report CI, eligibility and negative results; do not silently remove failed runs.
- [ ] Freeze final main method and contribution wording only after review.

---

## 11. Phụ lục số liệu đầy đủ

Phụ lục lưu **kết quả đã đo** để tránh nhầm với tracker. Toàn bộ giá trị được chép từ report tương ứng; ranking là point estimates, không phải significance. Hạng nhì là mức tốt thứ hai khác biệt, tie cùng hạng. AllCues có thể ưu tiên over-redaction, nên chỉ là supplementary metric.

### 11.1. Week 28 — Toàn bộ cross-architecture matrix (historical)

Seed 42; val 200 / test 500 pairs. JS test CI được giữ trong bảng. Các arm ablation cũng được xếp hạng cùng model, nhưng không chọn recipe dựa trên test. Llama A1-J ở đây là **recipe 7-module lịch sử**, không so như matched 4-module W29; dùng Section 7 và 11.2 cho matched factorial.

#### Llama-3.1-8B-Instruct

| Arm | Val JS ↑ | Test JS ↑ [95% CI] | Test Supp ↑ | Test Surf ↑ | Test AllCues ↑ |
| --- | --- | --- | --- | --- | --- |
| `B0` | 41.50 | 49.66 `[43.92, 55.74]` | 64.18 | 50.23 | 23.38 |
| `B1` | 42.50 | 52.36 `[46.62, 58.11]` | 44.28 | 77.46 | 9.95 |
| `B2` | 85.00 | 83.78 `[79.39, 87.84]` | 89.55 | 86.38 | 62.19 |
| `B3` | 89.50 | 84.46 `[80.07, 88.51]` | 96.52 | 80.75 | **74.63** |
| `A1` | 88.00 | 85.14 `[81.08, 89.19]` | 91.04 | <ins>86.85</ins> | 68.16 |
| `A2` *(also `A2-J w/o JEPA`)* | **90.50** | 87.16 `[83.45, 90.88]` | 95.52 | 85.92 | 65.67 |
| `A1-J` | 89.00 | **89.19 `[85.81, 92.57]`** | 94.53 | **90.14** | 71.14 |
| `A2-J` | <ins>90.00</ins> | <ins>88.51 `[84.8, 91.89]`</ins> | 96.52 | 85.92 | 65.17 |
| `A2-J-shuf` | **90.50** | 87.16 `[83.11, 90.88]` | **97.51** | 83.57 | 70.15 |
| `A2-J-common` | 88.00 | 87.16 `[83.11, 90.88]` | **97.51** | 84.04 | <ins>73.13</ins> |
| `A2-J-diff` | **90.50** | 88.18 `[84.12, 91.89]` | <ins>97.01</ins> | 85.92 | 68.66 |

#### Qwen3.5-9B

| Arm | Val JS ↑ | Test JS ↑ [95% CI] | Test Supp ↑ | Test Surf ↑ | Test AllCues ↑ |
| --- | --- | --- | --- | --- | --- |
| `B0` | 37.00 | 47.30 `[41.89, 53.04]` | 37.31 | 69.01 | 13.43 |
| `B1` | 32.00 | 47.97 `[42.23, 53.38]` | 22.89 | <ins>89.20</ins> | 2.99 |
| `B2` | 90.50 | 82.77 `[78.38, 86.82]` | 89.05 | 85.45 | 70.65 |
| `B3` | 86.00 | 78.04 `[73.65, 82.77]` | **98.01** | 69.95 | **78.11** |
| `A1` | 90.50 | 83.11 `[79.05, 87.5]` | 88.06 | 86.38 | 70.15 |
| `A2` *(also `A2-J w/o JEPA`)* | 90.00 | **88.85 `[85.14, 92.23]`** | 94.03 | **89.67** | 65.17 |
| `A1-J` | 91.50 | <ins>88.18 `[84.46, 91.89]`</ins> | <ins>95.52</ins> | 86.85 | <ins>77.11</ins> |
| `A2-J` | **93.00** | 87.84 `[84.12, 91.55]` | 93.53 | 87.79 | 67.66 |
| `A2-J-shuf` | 91.00 | 86.15 `[82.43, 90.2]` | 94.53 | 83.57 | 70.65 |
| `A2-J-common` | **93.00** | 87.16 `[83.45, 90.88]` | 94.03 | 85.92 | 72.64 |
| `A2-J-diff` | <ins>92.00</ins> | 87.16 `[83.45, 90.88]` | <ins>95.52</ins> | 85.45 | 71.14 |

#### Qwen4-35B-A3B

| Arm | Val JS ↑ | Test JS ↑ [95% CI] | Test Supp ↑ | Test Surf ↑ | Test AllCues ↑ |
| --- | --- | --- | --- | --- | --- |
| `B0` | 61.00 | 60.81 `[55.07, 66.22]` | 64.68 | 75.12 | 23.88 |
| `B1` | 57.00 | 57.43 `[52.03, 62.84]` | 59.70 | 71.36 | 23.88 |
| `B2` | 85.50 | 84.46 `[80.41, 88.51]` | 90.05 | 86.38 | 61.19 |
| `B3` | 86.50 | 82.77 `[78.38, 86.82]` | <ins>96.02</ins> | 78.40 | <ins>77.61</ins> |
| `A1` | 87.50 | 85.47 `[81.42, 89.53]` | 90.05 | <ins>87.79</ins> | 68.16 |
| `A2` *(also `A2-J w/o JEPA`)* | <ins>89.50</ins> | 88.18 `[84.46, 91.55]` | 93.03 | **88.73** | 64.68 |
| `A1-J` | 88.50 | 85.14 `[80.74, 89.19]` | 91.54 | 86.38 | **78.11** |
| `A2-J` | 88.00 | **90.88 `[87.5, 93.92]`** | **97.51** | **88.73** | 71.14 |
| `A2-J-shuf` | <ins>89.50</ins> | <ins>89.19 `[85.47, 92.57]`</ins> | <ins>96.02</ins> | <ins>87.79</ins> | 66.67 |
| `A2-J-common` | 87.00 | 88.18 `[84.46, 91.89]` | **97.51** | 84.51 | 70.15 |
| `A2-J-diff` | **90.00** | 88.51 `[84.8, 91.89]` | <ins>96.02</ins> | 86.85 | 70.65 |

### 11.2. Week 29 — Full matched factorial validation and reused test

Primary validation: 200 pairs / 70 profiles; reused diagnostic test: 500 pairs / 100 profiles, JS eligible 296, Strict eligible 436. Consistent 4 LoRA modules for matched Llama. Không đưa A1-J 7mod audit vào ranking.

#### Llama-3.1-8B-Instruct

| Arm | Bal | CFPO | JEPA | Val JS ↑ [CI] | Val Strict ↑ [CI] | Val Supp ↑ | Val Surf ↑ | Val BalPair ↑ | Val UnchKeep ↑ | Test JS ↑ | Test Strict ↑ | Val AllCues ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `B2` | N | N | N | 85.00 [79.9, 89.8] | 48.00 [42.08, 54.31] | 93.71 | 82.91 | 88.27 | 72.34 | 83.78 | 52.06 | 68.55 |
| `U-C` | N | Y | N | 90.00 [85.71, 93.97] | 44.50 [37.06, 52.0] | 97.48 | <ins>85.47</ins> | 89.53 | **89.36** | <ins>87.50</ins> | 42.66 | 65.41 |
| `U-J` | N | N | Y | 84.00 [78.97, 89.29] | 47.00 [39.5, 54.23] | 94.34 | 80.34 | 85.86 | <ins>85.11</ins> | 84.12 | 51.15 | 64.15 |
| `U-CJ` | N | Y | Y | 88.50 [84.18, 92.68] | 42.00 [34.83, 49.75] | 97.48 | 83.76 | 89.42 | **89.36** | 85.47 | 43.81 | 62.89 |
| `A1` | Y | N | N | 88.00 [83.0, 92.46] | **59.50 [52.97, 66.01]** | 94.34 | **87.18** | 92.16 | 78.72 | 85.14 | <ins>54.13</ins> | **79.25** |
| `A2` | Y | Y | N | <ins>90.50 [86.29, 94.53]</ins> | 57.50 [51.27, 63.55] | <ins>98.11</ins> | <ins>85.47</ins> | 92.27 | 82.98 | 87.16 | 52.06 | <ins>78.62</ins> |
| `A1-J` | Y | N | Y | **91.00 [86.76, 94.97]** | **59.50 [52.24, 66.67]** | <ins>98.11</ins> | **87.18** | <ins>92.65</ins> | 72.34 | <ins>87.50</ins> | **55.50** | 77.36 |
| `A2-J` | Y | Y | Y | 90.00 [85.78, 94.06] | <ins>59.00 [52.68, 65.17]</ins> | **99.37** | 83.76 | **92.87** | 76.6 | **88.51** | 53.67 | **79.25** |

#### Qwen3.5-9B

| Arm | Bal | CFPO | JEPA | Val JS ↑ [CI] | Val Strict ↑ [CI] | Val Supp ↑ | Val Surf ↑ | Val BalPair ↑ | Val UnchKeep ↑ | Test JS ↑ | Test Strict ↑ | Val AllCues ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `B2` | N | N | N | 90.50 [85.64, 95.0] | 57.50 [50.25, 64.65] | 94.97 | 90.60 | 91.39 | 76.6 | 82.77 | 62.16 | 72.96 |
| `U-C` | N | Y | N | <ins>92.00 [87.88, 95.57]</ins> | 46.00 [38.38, 54.0] | <ins>98.11</ins> | 88.03 | 88.98 | 82.98 | 87.84 | 47.48 | 60.38 |
| `U-J` | N | N | Y | 90.50 [86.22, 94.47] | <ins>61.00 [53.77, 68.02]</ins> | 93.08 | **93.16** | 90.57 | 85.11 | 87.16 | <ins>62.39</ins> | 72.33 |
| `U-CJ` | N | Y | Y | 89.50 [84.8, 94.0] | 52.50 [45.41, 59.69] | **98.74** | 82.91 | 89.31 | <ins>89.36</ins> | 84.46 | 52.52 | 69.81 |
| `A1` | Y | N | N | 90.50 [86.22, 94.5] | 57.50 [50.74, 64.32] | 93.71 | <ins>92.31</ins> | 92.54 | 78.72 | 83.11 | 60.09 | <ins>75.47</ins> |
| `A2` | Y | Y | N | 90.00 [85.43, 94.0] | 59.50 [52.2, 66.33] | 97.48 | 86.32 | 90.24 | <ins>89.36</ins> | **88.85** | 58.26 | 74.84 |
| `A1-J` | Y | N | Y | 91.50 [86.73, 95.96] | **66.00 [58.71, 73.0]** | 97.48 | 88.89 | **93.04** | 72.34 | <ins>88.18</ins> | **67.66** | **79.87** |
| `A2-J` | Y | Y | Y | **93.00 [88.73, 96.52]** | 57.00 [50.25, 63.45] | **98.74** | 89.74 | <ins>92.82</ins> | **91.49** | 87.84 | 59.40 | 72.96 |

### 11.3. Week 26 — Historical four-benchmark baseline matrix (Llama)

Các external/historical row giữ nguyên tên report (không mặc định cùng architecture hay protocol). Week 24 B0/B2/B3 khác các ID B0/B2/B3 dùng trong W28/W29; Week 26 A0-Uni tương ứng B2 standard SFT của W28/W29. Các số ngoài QuasiLeak của A2-CFPO trùng A1-Bal theo report W26 (không suy diễn thành chạy mới của latest A2-J). 

#### QuasiLeak (%)

| System | Val JS ↑ | Test JS ↑ | Supp ↑ | Surf ↑ |
| --- | --- | --- | --- | --- |
| External `Privasis-Cleaner-4B` (ICML'26) | — | 47.30 | 11.94 | **97.18** |
| External `Gemma-4-31B-FP8` (31B, 4× larger) | — | 69.93 | 70.15 | 83.57 |
| W24 `N0` (8B zero-shot) | — | 49.66 | 64.18 | 49.77 |
| W24 `B0` (8B SFT+16slot) | *76.50* | 73.31 | 73.13 | 84.98 |
| W24 `B2` (8B W24 int-JEPA) | *75.00* | 76.69 | 75.62 | 86.38 |
| W24 `B3` (8B seq-DPO) | — | 79.39 | 84.08 | 84.04 |
| W25 Appx B `M0-aux` (`L_CF-SFT` fixed ω) | *85.50* | 83.11 | 94.53 | 80.28 |
| W25 Appx B `M3-aux` (+Aux CR-JEPA) | <ins>*90.00*</ins> | 84.80 | **96.02** | 81.69 |
| W26 `A0-Uni` (Uniform SFT, 0-slot) | 85.00 | 83.78 | 89.55 | 86.38 |
| W26 `A1-Bal` (+Bal-SFT, Conf-Aware) | 88.00 | <ins>85.14</ins> | 91.04 | <ins>86.85</ins> |
| W26 `A2-CFPO` (+Dec-CFPO, native pairs) | **90.50** | **87.16** | <ins>95.52</ins> | 85.92 |
| W26 `A3-Full` (+Dec-CFPO +Synth Flip) | **90.50** | **87.16** | <ins>95.52</ins> | 85.92 |

#### Privasis (%)

| System | Drop ↑ | Any-Leak ↓ | Keep ↑ | AttrFlip ↓ |
| --- | --- | --- | --- | --- |
| External `Privasis-Cleaner-4B` (ICML'26) | 94.32 | 25.00 | <ins>88.01</ins> | <ins>3.09</ins> |
| External `Gemma-4-31B-FP8` (31B, 4× larger) | 92.68 | 28.33 | **89.60** | **2.62** |
| W24 `N0` (8B zero-shot) | 88.54 | 30.67 | 82.55 | 6.09 |
| W24 `B0` (8B SFT+16slot) | 79.17 | 46.67 | 84.04 | 9.77 |
| W24 `B2` (8B W24 int-JEPA) | 80.05 | 46.33 | 83.43 | 9.61 |
| W24 `B3` (8B seq-DPO) | — | — | — | — |
| W25 Appx B `M0-aux` (`L_CF-SFT` fixed ω) | **94.84** | **18.67** | 80.93 | 4.45 |
| W25 Appx B `M3-aux` (+Aux CR-JEPA) | <ins>94.72</ins> | <ins>20.67</ins> | 80.04 | 4.36 |
| W26 `A0-Uni` (Uniform SFT, 0-slot) | 81.75 | 45.67 | 86.07 | 8.02 |
| W26 `A1-Bal` (+Bal-SFT, Conf-Aware) | 94.39 | <ins>20.67</ins> | 82.08 | 4.08 |
| W26 `A2-CFPO` (+Dec-CFPO, native pairs) | 94.39 | <ins>20.67</ins> | 82.08 | 4.08 |
| W26 `A3-Full` (+Dec-CFPO +Synth Flip) | 93.56 | 21.00 | 82.33 | 4.07 |

#### RedacBench (%)

| System | Security ↑ | Utility ↑ | F1 ↑ |
| --- | --- | --- | --- |
| External `Privasis-Cleaner-4B` (ICML'26) | 26.20 | **89.24** | 40.51 |
| External `Gemma-4-31B-FP8` (31B, 4× larger) | 60.90 | 63.51 | **62.18** |
| W24 `N0` (8B zero-shot) | 72.43 | 48.39 | 58.02 |
| W24 `B0` (8B SFT+16slot) | 54.53 | <ins>64.14</ins> | 58.94 |
| W24 `B2` (8B W24 int-JEPA) | 55.00 | 63.27 | 58.84 |
| W24 `B3` (8B seq-DPO) | — | — | — |
| W25 Appx B `M0-aux` (`L_CF-SFT` fixed ω) | <ins>74.30</ins> | 45.67 | 56.57 |
| W25 Appx B `M3-aux` (+Aux CR-JEPA) | **75.52** | 44.51 | 56.01 |
| W26 `A0-Uni` (Uniform SFT, 0-slot) | 56.61 | 63.20 | <ins>59.73</ins> |
| W26 `A1-Bal` (+Bal-SFT, Conf-Aware) | 70.59 | 50.47 | 58.86 |
| W26 `A2-CFPO` (+Dec-CFPO, native pairs) | 70.59 | 50.47 | 58.86 |
| W26 `A3-Full` (+Dec-CFPO +Synth Flip) | 70.12 | 49.37 | 57.94 |

#### PEEP (%)

| System | Case Leak ↓ | Quality ↑ | ATC ↑ |
| --- | --- | --- | --- |
| External `Privasis-Cleaner-4B` (ICML'26) | 40.62 | 49.38 | 26.25 |
| External `Gemma-4-31B-FP8` (31B, 4× larger) | 23.12 | 38.12 | 30.63 |
| W24 `N0` (8B zero-shot) | 33.75 | 25.62 | 16.88 |
| W24 `B0` (8B SFT+16slot) | 32.50 | **67.50** | 44.38 |
| W24 `B2` (8B W24 int-JEPA) | 32.50 | 59.38 | 41.88 |
| W24 `B3` (8B seq-DPO) | 30.00 | 58.13 | 40.62 |
| W25 Appx B `M0-aux` (`L_CF-SFT` fixed ω) | 22.50 | 59.38 | **46.25** |
| W25 Appx B `M3-aux` (+Aux CR-JEPA) | <ins>21.88</ins> | 56.88 | <ins>45.62</ins> |
| W26 `A0-Uni` (Uniform SFT, 0-slot) | 33.75 | <ins>64.38</ins> | 40.62 |
| W26 `A1-Bal` (+Bal-SFT, Conf-Aware) | 23.12 | 56.25 | 43.12 |
| W26 `A2-CFPO` (+Dec-CFPO, native pairs) | 23.12 | 56.25 | 43.12 |
| W26 `A3-Full` (+Dec-CFPO +Synth Flip) | **19.38** | 54.37 | 44.38 |

**Aggregation note:** RedacBench corpus F1 trong T1 khác document-level F1 trong paired bootstrap T2. Week 26 A1-Bal vs A0-Uni: doc F1 +4.31 pp [1.90, 6.70], Security +13.38 pp [11.10, 15.62], Utility −10.55 pp [−13.30, −8.00]. Đây là bằng chứng rõ hơn về trade-off, không mâu thuẫn trực tiếp với corpus F1.

---

## 12. Nguồn và giới hạn sử dụng

### Tái tạo hình trong bài

Chạy `python3 paper/figures/render_framing.py` từ thư mục gốc của repo với Python 3.9 trở lên. [Mã vẽ hình](figures/render_framing.py) chỉ cần thư viện chuẩn. Các hình 1, 2, 4, 5 và 6 minh họa ví dụ và phương pháp. Hình 3 và 7–10 đọc trực tiếp CSV của các tuần 25, 29 và 30. Khi thay đổi dữ liệu nguồn, cần kiểm tra lại diễn giải, nhãn và giới hạn trục trước khi sử dụng.

### Báo cáo và mã nguồn

Nguồn số liệu nội bộ: repository [hainguyenvie/llm_privacy_policy](https://github.com/hainguyenvie/llm_privacy_policy). Snapshot tham chiếu: commit 841c80a7690fa07e221c986aa62a2e61fa353434. Các giá trị là tổng hợp từ báo cáo thực nghiệm, không phải kết quả chạy mới trong quá trình soạn tài liệu. 

- [Week 25 report](https://github.com/hainguyenvie/llm_privacy_policy/blob/841c80a7690fa07e221c986aa62a2e61fa353434/reports/week25_report.md): absolute vs residual, shared anchors, auxiliary alternatives và cross-benchmark diagnostic.
- [Week 26 report](https://github.com/hainguyenvie/llm_privacy_policy/blob/841c80a7690fa07e221c986aa62a2e61fa353434/reports/week26_report.md): balanced/decision training, bốn benchmark.
- [Week 28 report](https://github.com/hainguyenvie/llm_privacy_policy/blob/841c80a7690fa07e221c986aa62a2e61fa353434/reports/week28_report.md): cross-architecture matrix, CR-JEPA ablations.
- [Week 29 report](https://github.com/hainguyenvie/llm_privacy_policy/blob/841c80a7690fa07e221c986aa62a2e61fa353434/reports/week29_report.md): factorial comparisons, Strict vs JS, macro test, bootstrap contrasts.
- [Week 30 report](https://github.com/hainguyenvie/llm_privacy_policy/blob/841c80a7690fa07e221c986aa62a2e61fa353434/reports/week_30_report.md): layer-wise probing, corrected patching và các thử nghiệm mini.
- Implementation: [cross-architecture matrix](https://github.com/hainguyenvie/llm_privacy_policy/blob/841c80a7690fa07e221c986aa62a2e61fa353434/scripts/w28_cross_arch_matrix.py) và [four-benchmark runner](https://github.com/hainguyenvie/llm_privacy_policy/blob/841c80a7690fa07e221c986aa62a2e61fa353434/scripts/w26_cfdfs_4bench.py).

Quyết định framing trong bản này: chọn A1-J là phương pháp chính và Strict Compliance làm primary behavioral metric cho QuasiLeak; xếp CFPO là optional extension, báo rõ đánh đổi. Đây là đề xuất biên tập dựa vào kết quả hiện tại, không phải quyết định đã khóa cho manuscript. Đặc biệt cần xác thực lại giả thuyết dilution, latent-output gap, so sánh related work và kết quả trên benchmark/backbone chưa có trước khi đưa ra claim mạnh.
