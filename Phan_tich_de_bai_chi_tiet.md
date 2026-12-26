# Phân tích chi tiết đề bài — Customer Churn Prediction & Segmentation for a Digital Bank

> **Tài liệu phân tích đề bài** dựa trên `Business_Analytics_Project_Announcement.md` / `.pdf`
> Mục đích: giúp nhóm hiểu đúng yêu cầu, nhìn ra các "ẩn ý" chấm điểm, và có checklist triển khai.

---

## 1. Tóm tắt đề bài trong một câu

Đóng vai **bộ phận analytics của một ngân hàng số**, xây dựng một **sản phẩm analytics end-to-end** gồm:

1. **Mô hình phân loại** dự đoán khách hàng nào sắp churn trong quý tới.
2. **Mô hình phân cụm** chia khách hàng thành các segment hành vi có thể diễn giải (persona).
3. **Triển khai thật** (API + giao diện demo + link live).
4. **Giám sát sau triển khai** (data drift, performance, ngưỡng retrain).

Trọng tâm không phải "model accuracy cao" mà là **độ chặt chẽ, tính hợp lý, khả năng triển khai và câu chuyện kinh doanh**.

---

## 2. Giải mã các yêu cầu cốt lõi (và ẩn ý)

### 2.1. Câu hỏi kinh doanh trung tâm

> "Which customers are likely to churn in the next quarter, and which segment do they belong to, so that retention efforts can be targeted effectively?"

Câu hỏi này chứa **3 tầng yêu cầu**:

| Tầng | Câu hỏi con | Sản phẩm tương ứng |
|---|---|---|
| Dự đoán | Ai có khả năng churn? | Xác suất churn + danh sách khách hàng rủi ro |
| Phân khúc | Họ thuộc nhóm nào? | Cluster ID + persona + đặc điểm hành vi |
| Hành động | Can thiệp thế nào cho hiệu quả? | Chiến lược retention theo segment, ưu tiên theo CLV/rủi ro |

**Ẩn ý:** Đề không chỉ chấm mô hình. Đề chấm việc nhóm có trả lời được câu hỏi **"vậy ngân hàng nên làm gì?"** hay không.

### 2.2. Hai mô hình trên cùng một dataset

- **Branch A — Classification:** dự đoán `churn` (nhị phân).
- **Branch B — Segmentation:** phân cụm khách hàng theo hành vi/RFM.
- **Bắt buộc tích hợp:** phân tích churn rate theo segment, hoặc dùng segment như một feature.

**Ẩn ý:** Đề muốn thấy hai mô hình **bổ trợ nhau**, không phải hai bài tập rời rạc. Ví dụ mạnh nhất:
- Phân khúc trước → thấy segment nào churn cao nhất.
- Dự đoán churn trong từng segment → ưu tiên can thiệp.
- Kết hợp: "Segment A (khách trẻ, giao dịch giảm, ít login) chiếm 45% churn nhưng chỉ 15% dân số → đây là mục tiêu retention chính."

### 2.3. Dữ liệu: Kaggle + synthetic (bắt buộc)

- **Base:** Kaggle "Bank Customer Churn Prediction" (demographic + account profile).
- **Extension bắt buộc:** tự sinh dữ liệu giao dịch/hành vi bằng Python (Faker + business logic):
  - lịch sử giao dịch theo tháng,
  - tần suất đăng nhập app,
  - khiếu nại (customer service complaints),
  - kênh sử dụng (ATM / mobile / branch),
  - các tín hiệu hành vi khác.

**Ẩn ý quan trọng:**
- Đề **cấm lối tắt "download-and-train"**. Synthetic data là nơi thể hiện tư duy kinh doanh và sự sáng tạo.
- Synthetic data phải **realistic** và **được justify**, không phải random cho có.
- Phải **document rigor** — data dictionary là deliverable bắt buộc.

### 2.4. Code phải do thành viên viết

- Không dùng nền tảng **no-code/AutoML**.
- Được dùng thư viện (scikit-learn, XGBoost, imbalanced-learn, Evidently, Faker...), nhưng **logic, pipeline, feature engineering, đánh giá phải do nhóm tự viết**.
- **Ẩn ý:** Trình bày được code, giải thích được từng quyết định, và chứng minh tính original.

### 2.5. Deployment là điều kiện bắt buộc

- API: FastAPI hoặc Flask.
- Demo UI: Streamlit (mô phỏng công cụ tra cứu cho nhân viên ngân hàng).
- **Live link** trên cloud free tier: Render / Hugging Face Spaces / Streamlit Community Cloud.

**Ẩn ý:** Đây là điểm dễ mất nhất. "Working, accessible deployment" được liệt kê rõ trong tiêu chí chấm. Một notebook đẹp nhưng không có link live = mất điểm nặng.

### 2.6. Monitoring là yêu cầu thật, không phải trang trí

- So sánh phân phối dữ liệu mới với dữ liệu train (**data drift**).
- Theo dõi performance theo thời gian.
- Dashboard monitoring (Evidently) + **định nghĩa ngưỡng retrain**.

**Ẩn ý:** Đề muốn thấy nhóm hiểu vòng đời model sau deployment. Cần **con số cụ thể** cho trigger (ví dụ PSI > 0.2, AUC giảm > 0.05) và **hành động** khi trigger.

---

## 3. Phân tích nguồn dữ liệu

### 3.1. Kaggle base dataset

Phiên bản phổ biến của bộ "Bank Customer Churn Prediction" thường có **10.000 dòng**, các cột:

| Cột | Kiểu | Ý nghĩa | Ghi chú |
|---|---|---|---|
| `RowNumber` | int | Số thứ tự | **Bỏ** — không có giá trị dự báo |
| `CustomerId` | int | ID khách hàng | Giữ để join, **không đưa vào model** |
| `Surname` | string | Họ tên | **Bỏ** — nguy cơ leakage/không hợp lệ |
| `CreditScore` | int | Điểm tín dụng | Giữ |
| `Geography` | category | France / Germany / Spain | Encode |
| `Gender` | category | Male / Female | Encode |
| `Age` | int | Tuổi | Kiểm tra outlier |
| `Tenure` | int | Số năm gắn bó | Giữ |
| `Balance` | float | Số dư | Nhiều giá trị 0 — cần xử lý khéo |
| `NumOfProducts` | int | Số sản phẩm | Tín hiệu mạnh |
| `HasCrCard` | binary | Có thẻ tín dụng | Giữ |
| `IsActiveMember` | binary | Thành viên active | Tín hiệu mạnh |
| `EstimatedSalary` | float | Lương ước tính | Giữ |
| `Exited` | binary | **Target churn** | Tỷ lệ churn thường ~20% |

**Điểm cần lưu ý:**
- **Class imbalance ~80/20** → phải xử lý và chọn metric phù hợp (AUC-ROC, PR-AUC, Recall, F1), không chỉ Accuracy.
- `CustomerId` và `Surname` **không được dùng làm feature** (ID leak / vô nghĩa).
- Dữ liệu **không có chiều thời gian** → đây chính là lý do phải sinh thêm dữ liệu hành vi.
- Cần **xác minh phiên bản dataset** (số dòng, tên cột) trước khi viết data dictionary.

### 3.2. Synthetic extension — phần ăn điểm nhất

Đề gợi ý các nhóm dữ liệu nên sinh:

| Nhóm | Ví dụ field | Gợi ý logic sinh |
|---|---|---|
| Giao dịch | `monthly_txn_count`, `monthly_txn_amount`, `avg_txn_value`, `txn_trend_3m` | Log-normal cho amount; mùa vụ; trend giảm dần theo mức engagement |
| Digital engagement | `app_logins_per_month`, `last_login_days_ago`, `session_minutes` | Poisson/Negative Binomial; gắn với latent engagement |
| Khiếu nại | `num_complaints_6m`, `complaint_type`, `resolved_flag` | Poisson; tăng khi engagement thấp |
| Kênh | `pct_atm`, `pct_mobile`, `pct_branch` | Dirichlet; phụ thuộc tuổi/segment |
| Dịch vụ | `products_used`, `direct_debit_count`, `has_salary_account` | Logic nghiệp vụ |

**Nguyên tắc vàng để synthetic data "realistic":**

1. **Sinh latent variable trước** (ví dụ `engagement_score`, `financial_stress`, `churn_propensity`), rồi sinh các hành vi có điều kiện theo latent đó.
2. **Churn nên được sinh từ propensity + nhiễu**, không phải deterministic từ một feature — nếu không sẽ tạo **leakage** và model học ra "đáp án".
3. **Giữ phân phối hợp lý**: thu nhập, số dư, tần suất giao dịch không được âm; tuổi trong khoảng hợp lệ; xác suất channel cộng lại = 1.
4. **Có correlation hợp lý với churn**: giao dịch giảm, ít login, nhiều complaint → churn cao hơn; nhưng **không quá mạnh** (tránh AUC 0.99 giả tạo).
5. **Kiểm chứng realism**: so sánh thống kê mô tả với base data ở các cột tương đương; kiểm tra phân phối; nêu giả định nghiệp vụ.
6. **Join key**: dùng `CustomerId` để gắn dữ liệu synthetic vào từng khách hàng, đảm bảo 1:1 hoặc 1:N nhất quán.

> **Cảnh báo lớn:** Nếu synthetic data được sinh trực tiếp từ `Exited` (ví dụ "nếu churn thì login = 0"), model sẽ đạt accuracy gần 100% nhưng **vô nghĩa**. Giảng viên rất dễ phát hiện điều này qua EDA/feature importance. Hãy sinh hành vi từ **latent engagement**, và để churn là hệ quả xác suất.

### 3.3. Data Dictionary — yêu cầu bắt buộc

Mỗi field synthetic phải có tối thiểu:

| Thành phần | Ví dụ |
|---|---|
| Column name | `app_logins_per_month` |
| Data type | `int` |
| Unit | số lần / tháng |
| Valid range | 0–120 |
| Generation logic / business assumption | Poisson(λ), λ phụ thuộc engagement score và tuổi; giả định khách trẻ dùng app nhiều hơn |

Nên bổ sung: **missing rate dự kiến**, **lý do chọn phân phối**, **rủi ro leakage**. Trình bày dạng Markdown hoặc Excel — đúng format deliverable.

---

## 4. Phân tích 8 module: cần làm gì & giám khảo nhìn gì

### Module 1 — Business Understanding & Data Generation

**Cần làm:**
- Viết **business problem statement** rõ ràng: ngân hàng mất gì khi khách churn? Retention budget bao nhiêu?
- Định nghĩa **KPI**:
  - **Churn rate** = số khách rời / tổng khách trong kỳ.
  - **CLV** (Customer Lifetime Value) — công thức và giả định.
  - **Retention cost** — chi phí giữ chân mỗi khách.
  - Nên thêm: **ROI của campaign**, **số khách giữ chân được**, **lift** so với baseline.
- Sinh synthetic data bằng Python (Faker + logic).
- Viết **data dictionary đầy đủ**.

**Giám khảo nhìn gì:** Giả định có hợp lý không? KPI có gắn với quyết định kinh doanh không? Synthetic data có "kể chuyện" không?

**Lỗi thường gặp:** KPI chung chung; synthetic data random vô hồn; dictionary thiếu đơn vị/range/logic.

### Module 2 — EDA

**Cần làm:**
- Phân phối từng biến, outlier, correlation matrix.
- **Churn rate theo segment**: tuổi, giới tính, geography, số sản phẩm, balance, activity, tenure.
- Phân tích hành vi kiểu **RFM**: Recency, Frequency, Monetary; trend giao dịch; login; complaint.
- Trực quan hóa có **insight**, không phải "chart dump".

**Giám khảo nhìn gì:** Insight có dẫn tới hành động không? Có phát hiện bất thường/điểm đáng chú ý không? Visualization có sạch, có chú thích không?

**Lỗi thường gặp:** Chỉ vẽ histogram; không so sánh churn theo segment; không nhận ra class imbalance; kết luận correlation = causation.

### Module 3 — Data Cleaning

**Cần làm:**
- Missing values, duplicates, inconsistent categories.
- Outlier: tuổi bất khả thi, balance âm, salary bất thường.
- **Document before/after**: số dòng trước/sau, % thay đổi, lý do.
- Quyết định **giữ hay bỏ** outlier phải có lý do nghiệp vụ, không máy móc.

**Giám khảo nhìn gì:** Có audit trail không? Quyết định có biện minh không? Có phân biệt "outlier lỗi dữ liệu" vs "outlier thật" không?

**Lỗi thường gặp:** Xóa outlier hàng loạt làm mất tín hiệu; impute không hợp lý; không ghi lại quyết định.

### Module 4 — Feature Engineering

**Cần làm:**
- **Behavioral features**:
  - `txn_trend` (slope 3 tháng gần nhất vs 3 tháng trước),
  - `login_frequency`, `days_since_last_login`,
  - **RFM metrics**,
  - `complaint_rate`, `channel_diversity`,
  - tỷ lệ sụt giảm số dư, số sản phẩm/người.
- Encode categorical (One-Hot / Target encoding cẩn thận leakage).
- Scale numerical (StandardScaler / RobustScaler).
- **Class imbalance**: SMOTE / class weights — **chỉ áp dụng trong training fold của cross-validation**, không trước khi split.
- **Feature selection**: correlation, mutual information, permutation importance, VIF.

**Giám khảo nhìn gì:** Feature có ý nghĩa nghiệp vụ không? Có xử lý leakage không? Pipeline có reproducible không?

**Lỗi thường gặp:** **SMOTE trước train/test split** (leakage kinh điển); dùng target để tạo feature; scale trên toàn bộ dữ liệu trước khi split; feature rác từ ID.

### Module 5 — Model Development

**Branch A — Classification:**
- Bắt buộc thử: **Logistic Regression, Random Forest, XGBoost**.
- Metrics: **AUC-ROC, Precision, Recall, F1** (thêm PR-AUC vì imbalance).
- Cross-validation (Stratified K-Fold).
- **Threshold tuning** theo chi phí kinh doanh: bỏ sót khách churn đắt hơn gọi nhầm? → tối ưu Recall/F-beta.
- Có thể calibration (Platt/Isotonic) để xác suất đáng tin.
- So sánh model bằng bảng + lý do chọn.

**Branch B — Segmentation:**
- **K-Means** hoặc **hierarchical clustering** trên RFM/behavioral features.
- Chọn `k`: elbow, silhouette, gap statistic; kiểm tra stability.
- Chuẩn hóa trước khi cluster (K-Means nhạy scale).
- Đặt **persona name** dễ hiểu: "Digital-savvy Young Spenders", "Dormant High-Balance", "Loyal Low-Value", "At-risk Complainers"...
- Mô tả từng cluster bằng profile (mean/median các feature, size, churn rate).

**Tích hợp:**
- Bảng churn rate theo segment, hoặc segment như feature (cẩn thận vòng lặp logic).
- Khuyến nghị: **cluster trước, rồi phân tích churn theo cluster** — dễ diễn giải hơn.

**Giám khảo nhìn gì:** Chọn model có lý do; metric phù hợp bối cảnh; persona có ý nghĩa; tích hợp hai nhánh thuyết phục.

**Lỗi thường gặp:** Chỉ báo Accuracy; không tune threshold; cluster không ổn định; persona đặt tên vô nghĩa; hai nhánh rời rạc.

### Module 6 — Model Deployment

**Cần làm:**
- **API** (FastAPI/Flask): endpoint nhận customer features → trả về churn probability + segment + persona.
- **Streamlit demo**: mô phỏng nhân viên ngân hàng tra cứu `CustomerId` hoặc nhập feature → xem risk score, segment, gợi ý hành động.
- **Deploy cloud free tier**: Render / Hugging Face Spaces / Streamlit Community Cloud.
- Lưu model + preprocessing pipeline bằng `joblib`/`pickle`; load lúc khởi động.
- Repo có `requirements.txt`, README hướng dẫn chạy, biến môi trường (không commit secret).

**Giám khảo nhìn gì:** Link có sống không? UI có dùng được không? API trả kết quả đúng? Có xử lý input xấu không?

**Lỗi thường gặp:** Deploy chỉ notebook; link chết/cold start quá lâu; model load lỗi do thiếu file/version; UI không phản ánh đúng pipeline lúc train.

> **Mẹo:** Test deployment sớm từ tuần 5–6, đừng để tuần cuối. Free tier có thể ngủ đông (cold start 30–60s) — ghi chú trong README/demo.

### Module 7 — Model Monitoring

**Cần làm:**
- **Data drift**: so sánh phân phối feature mới vs train (PSI, KS test, Evidently DataDriftPreset).
- **Performance monitoring**: AUC, Recall, F1 theo thời gian — lưu ý label churn đến trễ.
- **Dashboard**: Evidently report hoặc notebook/report định kỳ.
- **Retraining triggers** cụ thể:
  - PSI > 0.2 trên feature quan trọng,
  - AUC giảm > 0.05 so với baseline,
  - churn rate thực tế lệch > X% so với dự đoán,
  - tỷ lệ missing/outlier tăng bất thường.
- Nêu **quy trình**: trigger → điều tra → retrain → validate → redeploy.

**Giám khảo nhìn gì:** Có mô phỏng dữ liệu "mới" không? Ngưỡng có biện minh không? Có hành động khi vượt ngưỡng không?

**Lỗi thường gặp:** Chỉ chụp ảnh Evidently; không có ngưỡng; không mô phỏng batch mới; monitoring tách rời deployment.

> **Cách làm thực tế khi không có traffic thật:** chia dữ liệu theo thời gian (train quá khứ → test "tương lai"), hoặc tạo các batch mô phỏng với drift cố ý (tăng complaint, giảm login) để chứng minh dashboard hoạt động.

### Module 8 — Final Report & Presentation

**Cần làm:**
- **Retention strategy theo segment**: segment nào ưu tiên, kênh nào, ưu đãi gì, chi phí bao nhiêu, kỳ vọng giữ chân bao nhiêu.
- **Định lượng tác động**: ví dụ "nhắm 1.000 khách rủi ro cao nhất, giả định giữ chân 20%, CLV trung bình $X → giá trị kỳ vọng $Y so với chi phí $Z".
- **Limitations**: synthetic data, label trễ, imbalance, drift, giả định CLV.
- **Future improvements**: real-time scoring, A/B test, causal uplift modeling, deep learning, feature store.
- **Demo live hoặc recorded** — phải chạy được.

**Giám khảo nhìn gì:** Câu chuyện mạch lạc từ data → model → hành động → tác động; slide sạch; trả lời Q&A; demo không lỗi.

**Lỗi thường gặp:** Báo cáo nặng kỹ thuật, nhẹ kinh doanh; không có con số tác động; demo live bị lỗi; slide quá nhiều chữ.

---

## 5. Mapping tiêu chí chấm điểm → việc cần làm

| Tiêu chí trong đề | "Làm tốt" trông như thế nào | Bằng chứng cần có |
|---|---|---|
| Chất lượng & độ thực tế của synthetic data | Có latent logic, phân phối hợp lý, không leakage, có kiểm chứng | Data dictionary, EDA so sánh, scatter/distribution plots |
| Độ sâu EDA & insight | Insight dẫn tới giả thuyết/hành động, không chỉ mô tả | Bảng churn theo segment, RFM, commentary |
| Cleaning & feature engineering hợp lý | Có audit trail, quyết định có lý do, pipeline reproducible | Before/after log, notebook, sklearn Pipeline |
| Chọn model & metric phù hợp | So sánh nhiều model, threshold theo chi phí, không chỉ accuracy | Bảng metrics, ROC/PR curves, confusion matrix |
| Deployment hoạt động | Link live, API + UI dùng được, load đúng pipeline | URL, screenshot, README |
| Monitoring hoạt động | Drift dashboard + ngưỡng + quy trình retrain | Evidently report, trigger table |
| Code original | Giải thích được, commit history rõ, không AutoML | GitHub, demo Q&A |

---

## 6. Kiến trúc & tech stack gợi ý

### 6.1. Kiến trúc tổng thể

```
Kaggle CSV ──┐
             ├──> Cleaning ──> Feature Engineering ──> Training Pipeline
Synthetic ───┘                                              │
   (Faker)                                                  ├──> Churn model (classifier)
                                                            └──> Segment model (K-Means)
                                                                      │
                                                                      ▼
                                                          Saved artifacts (joblib)
                                                                      │
                                        ┌─────────────────────────────┴──────────────┐
                                        ▼                                            ▼
                                  FastAPI / Flask                            Streamlit UI
                                        │                                            │
                                        └──────────────> Cloud (Render/HF/Streamlit)
                                                                      │
                                                                      ▼
                                                        Monitoring (Evidently + report)
```

### 6.2. Stack

| Thành phần | Công cụ |
|---|---|
| Ngôn ngữ | Python 3.10+ |
| Data | pandas, numpy, Faker |
| Modeling | scikit-learn, XGBoost/LightGBM, imbalanced-learn |
| Visualization | matplotlib, seaborn, plotly |
| API | FastAPI (khuyến nghị) hoặc Flask |
| UI | Streamlit |
| Monitoring | Evidently |
| Artifact | joblib |
| Repo | GitHub, `requirements.txt`, README |
| Deploy | Render / Hugging Face Spaces / Streamlit Community Cloud |

### 6.3. Cấu trúc repo gợi ý

```
├── data/
│   ├── raw/                  # Kaggle gốc
│   ├── synthetic/            # dữ liệu sinh ra
│   └── processed/
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_cleaning.ipynb
│   ├── 03_features.ipynb
│   ├── 04_modeling.ipynb
│   └── 05_monitoring.ipynb
├── src/
│   ├── data_generation.py
│   ├── preprocessing.py
│   ├── features.py
│   ├── train.py
│   ├── predict.py
│   └── monitoring.py
├── models/
│   ├── churn_model.joblib
│   ├── segment_model.joblib
│   └── preprocessor.joblib
├── api/
│   └── main.py
├── app/
│   └── streamlit_app.py
├── reports/
│   ├── data_dictionary.md
│   ├── monitoring_report.html
│   └── final_report.pdf
├── requirements.txt
└── README.md
```

---

## 7. Lộ trình 8 tuần gợi ý

| Tuần | Module | Mốc bàn giao nội bộ |
|---|---|---|
| 1 | M1 | Business problem, KPI, thiết kế schema synthetic, data dictionary draft |
| 2 | M1 + M2 | Sinh xong synthetic data, EDA sơ bộ, xác minh join |
| 3 | M2 + M3 | EDA hoàn chỉnh, cleaning + before/after log → **Checkpoint 1–3** |
| 4 | M4 | Feature engineering, pipeline, xử lý imbalance đúng cách |
| 5 | M5 | Train + so sánh model, clustering + persona → **Checkpoint 4–5** |
| 6 | M6 | API + Streamlit chạy local, deploy bản beta lên cloud |
| 7 | M6 + M7 | Deploy chính thức, monitoring dashboard, định nghĩa trigger → **Checkpoint 6–7** |
| 8 | M8 | Report, slides, retention strategy, tổng duyệt demo, nộp |

> Đề ghi timeline 8 tuần "adjustable" và các mốc ngày còn để trống — cần giảng viên điền. Nhóm nên chốt deadline thực tế ngay từ tuần 1.

---

## 8. Phân công nhóm (4–5 người)

| Vai trò | Trách nhiệm chính | Output |
|---|---|---|
| Data Engineer | Sinh synthetic data, data dictionary, cleaning | `data_generation.py`, dictionary, cleaned data |
| Data Analyst | EDA, visualization, insight | Notebook EDA, bảng churn theo segment |
| ML Engineer — Classification | Feature engineering, model churn, evaluation | Pipeline, metrics, threshold |
| ML Engineer — Segmentation | Clustering, persona, tích hợp | Cluster model, persona profile |
| MLOps Lead | API, Streamlit, deploy, monitoring | Link live, dashboard, trigger |

**Với nhóm 4 người:** gộp MLOps vào Classification hoặc Data Engineer; vẫn phải đảm bảo đủ 5 nhóm việc.

**Lưu ý phối hợp:**
- Chốt **schema dữ liệu chung** từ tuần 1 (tên cột, join key, đơn vị) để tránh lệch giữa các thành viên.
- Dùng chung một `preprocessing.py`/Pipeline cho cả train và inference — tránh "train một kiểu, demo một kiểu".
- Commit thường xuyên, mỗi người có nhánh riêng, PR review chéo → vừa thể hiện originality vừa giảm rủi ro.

---

## 9. Rủi ro & lỗi cần tránh (checklist phòng ngừa)

### 9.1. Lỗi kỹ thuật nghiêm trọng

- [ ] **Data leakage**: SMOTE/scale/impute trước khi split; dùng `CustomerId`/`Surname`; feature sinh từ target.
- [ ] **Synthetic data quá "hoàn hảo"**: AUC 0.99+ là dấu hiệu leakage, không phải thành tích.
- [ ] **Chỉ báo Accuracy** trên dữ liệu imbalance.
- [ ] **Không lưu pipeline**: demo dùng preprocessing khác lúc train.
- [ ] **Cluster không chuẩn hóa** hoặc chọn `k` tùy ý.
- [ ] **Không có baseline**: không so sánh với mô hình đơn giản (DummyClassifier, logistic regression).

### 9.2. Lỗi sản phẩm/deployment

- [ ] Link live chết, cold start quá lâu, thiếu README.
- [ ] API không validate input, trả lỗi 500 với dữ liệu thiếu.
- [ ] Deploy muộn, không kịp sửa.
- [ ] UI hiển thị kết quả khó hiểu với người dùng nghiệp vụ.

### 9.3. Lỗi học thuật/trình bày

- [ ] Data dictionary thiếu đơn vị/range/logic.
- [ ] EDA chỉ là chart dump, không có insight.
- [ ] Không giải thích được quyết định trước Q&A.
- [ ] Report không có khuyến nghị retention cụ thể, không định lượng tác động.
- [ ] Monitoring chỉ là ảnh chụp, không có ngưỡng/trigger.

---

## 10. Checklist nộp bài

### Deliverables bắt buộc

- [ ] GitHub repository (code sạch, README, requirements, commit history)
- [ ] Data dictionary (Excel hoặc Markdown)
- [ ] Deployed API + dashboard demo (**live link**)
- [ ] Monitoring dashboard/report (notebook hoặc Evidently)
- [ ] Final report (PDF) + slides (PPTX)

### Chất lượng

- [ ] Synthetic data có logic, được kiểm chứng, không leakage
- [ ] EDA có insight theo segment + RFM
- [ ] Cleaning có before/after
- [ ] Feature engineering có behavioral features + xử lý imbalance đúng
- [ ] So sánh ≥ 3 model classification + clustering có persona
- [ ] Tích hợp 2 nhánh (churn theo segment hoặc segment là feature)
- [ ] Threshold chọn theo chi phí kinh doanh
- [ ] Live demo chạy được, có ảnh dự phòng
- [ ] Monitoring có PSI/KS + ngưỡng retrain cụ thể
- [ ] Khuyến nghị retention theo segment + ước tính tác động
- [ ] Limitations & future work rõ ràng

---

## 11. Những điểm đề còn mơ hồ — nên hỏi giảng viên

1. **Deadline chính xác** cho 5 mốc (đề đang để `[insert date]`).
2. **Phiên bản dataset Kaggle** có bắt buộc không, hay được dùng bản tương đương?
3. **Quy mô synthetic data** kỳ vọng: bao nhiêu tháng giao dịch? Bao nhiêu khách? Có yêu cầu tối thiểu số field không?
4. **"No AutoML"** hiểu thế nào: có được dùng `AutoSklearn`/`H2O` không, hay chỉ cấm nền tảng no-code? (Nên hiểu theo hướng: được dùng thư viện, nhưng phải tự viết pipeline và giải thích được.)
5. **Free tier** có giới hạn cụ thể không (thời gian sống của link, cold start)?
6. **Trọng số điểm** giữa các module và deliverable.
7. Có yêu cầu **kiểm tra originality** (plagiarism code) không?

---

## 12. Kết luận: đề này thực sự muốn gì?

Đề không tìm kiếm "model tốt nhất". Đề tìm kiếm **một sản phẩm analytics hoàn chỉnh và đáng tin**, trong đó:

1. **Dữ liệu** phải do nhóm hiểu và tạo ra một cách có lý luận (không phải tải về rồi fit model).
2. **Phân tích** phải dẫn tới **quyết định kinh doanh** (ai cần giữ chân, giữ bằng cách nào, tốn bao nhiêu, hiệu quả ra sao).
3. **Mô hình** phải được đánh giá **đúng bối cảnh** (imbalance, chi phí sai sót, khả năng diễn giải).
4. **Sản phẩm** phải **chạy thật** và **được giám sát thật**.

> Nếu phải tóm gọn chiến lược: hãy làm nổi bật **synthetic data có tư duy**, **tích hợp segmentation × classification**, **deployment sớm**, và **một câu chuyện retention có con số**. Đó là bốn điểm tạo khác biệt lớn nhất giữa các nhóm.
