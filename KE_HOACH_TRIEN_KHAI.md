# KẾ HOẠCH TRIỂN KHAI PROJECT
## Customer Churn Prediction & Segmentation for a Digital Bank

| | |
|---|---|
| **Môn học** | Business Analytics |
| **Loại** | Group Project (4–5 thành viên) |
| **Nguồn đề** | `Business_Analytics_Project_Announcement.md` |
| **Tài liệu phân tích** | `Phan_tich_de_bai_chi_tiet.md` |
| **Ngày lập kế hoạch** | 12/12/2026 |
| **Thời lượng** | 8 tuần (đã chốt) |
| **Quy mô nhóm** | 5 thành viên (đã chốt) |
| **Ngôn ngữ** | Report + slides: **English**; trao đổi nội bộ: tiếng Việt |
| **Trạng thái** | Đang triển khai — chờ điền tên thành viên và deadline chính thức |

> **Cách dùng file này:** Đây là bản kế hoạch + tracker. Mỗi task đã có checkbox `[ ]`.
> Khi hoàn thành, đổi thành `[x]`. Cập nhật cột **Trạng thái** và **Ghi chú** trong dashboard
> mỗi cuối tuần. Không xóa task — nếu bỏ phạm vi, đánh dấu `~~task~~` và ghi lý do.

---

## 0. Dashboard theo dõi tiến độ

**Chú thích trạng thái:** ⬜ Chưa bắt đầu · 🟨 Đang làm · ✅ Hoàn thành · ⛔ Blocked · ➖ Không làm

### 0.1. Tiến độ theo giai đoạn

| Giai đoạn | Tuần | Owner chính | Bắt đầu | Kết thúc | Trạng thái | Ghi chú |
|---|---|---|---|---|---|---|
| 0 — Khởi động | Trước W1 | Cả nhóm | | | ⬜ | Repo, schema, phân công |
| 1 — Business & Data Generation | W1 | Data Engineer | | | ✅ | 10k customers, 4 behavioural tables, dictionary, business doc |
| 2 — EDA | W2 | Data Analyst | | | ✅ | 12 quantified insights + 8 figures (Python script, no notebook) |
| 3 — Cleaning | W3 | Data Engineer | | | ✅ | Before/after log + cleaned parquet |
| 4 — Feature Engineering | W4 | ML Classification | | | ✅ | 57-col modelling table, reproducible pipeline, smoke-test AUC 0.80 |
| 5 — Modeling | W5 | 2 ML Engineers | | | ⬜ | Checkpoint 4–5 |
| 6 — Deployment beta | W6 | MLOps Lead | | | ⬜ | API + UI + link beta |
| 7 — Monitoring & Deploy chính thức | W7 | MLOps Lead | | | ⬜ | Checkpoint 6–7 |
| 8 — Report & Presentation | W8 | Cả nhóm | | | ⬜ | Nộp bài |

### 0.2. Mốc checkpoint

| # | Mốc | Deadline dự kiến | Trạng thái | Bằng chứng |
|---|---|---|---|---|
| M1 | Team formation & topic confirmation | | ⬜ | Danh sách nhóm + đề tài |
| M2 | Module 1–3 checkpoint (data + EDA + cleaning) | | ✅ | Synthetic data, `reports/eda_insights.md`, `reports/cleaning_log.md` |
| M3 | Module 4–5 checkpoint (features + models) | | ⬜ | Pipeline, bảng metrics, persona |
| M4 | Module 6–7 checkpoint (deployment + monitoring) | | ⬜ | Live link, Evidently report |
| M5 | Final submission & presentation | | ⬜ | Repo, PDF, PPTX, demo |

### 0.3. Nhật ký cập nhật

| Ngày | Người cập nhật | Nội dung thay đổi |
|---|---|---|
| 12/12/2026 | | Tạo file kế hoạch ban đầu |

---

## Mục lục

1. [Mục tiêu & phạm vi](#1-mục-tiêu--phạm-vi)
2. [Sản phẩm bàn giao](#2-sản-phẩm-bàn-giao-definition-of-done)
3. [Kiến trúc & tech stack](#3-kiến-trúc-hệ-thống--tech-stack)
4. [Cấu trúc repository](#4-cấu-trúc-repository)
5. [Thiết kế dữ liệu](#5-thiết-kế-dữ-liệu)
6. [Kế hoạch theo giai đoạn](#6-kế-hoạch-theo-giai-đoạn-8-tuần)
7. [Chi tiết kỹ thuật mô hình](#7-chi-tiết-kỹ-thuật-mô-hình)
8. [Kế hoạch deployment](#8-kế-hoạch-deployment)
9. [Kế hoạch monitoring](#9-kế-hoạch-monitoring)
10. [Kiểm thử & QA](#10-kế-hoạch-kiểm-thử--đảm-bảo-chất-lượng)
11. [Quản lý rủi ro](#11-quản-lý-rủi-ro)
12. [Phân công & quy trình](#12-phân-công--quy-trình-làm-việc)
13. [Checklist nộp bài](#13-checklist-nộp-bài)
14. [Câu hỏi cho giảng viên](#14-câu-hỏi-cần-chốt-với-giảng-viên)
15. [Timeline tổng](#15-tổng-kết-timeline)
16. [Tiêu chí thành công](#16-tiêu-chí-thành-công-cuối-cùng)

---

## 1. Mục tiêu & phạm vi

### 1.1. Mục tiêu tổng quát

Xây dựng một **sản phẩm analytics end-to-end** cho ngân hàng số, trả lời câu hỏi:

> "Khách hàng nào có khả năng churn trong quý tới, họ thuộc phân khúc nào, và ngân hàng nên can thiệp ra sao để giữ chân hiệu quả?"

Sản phẩm gồm 4 thành phần bắt buộc:

1. **Dữ liệu**: Kaggle base + synthetic behavioral data + data dictionary.
2. **Mô hình**: churn classification + customer segmentation, có tích hợp.
3. **Deployment**: API + Streamlit demo + live link.
4. **Monitoring**: data drift + performance tracking + retrain triggers.

### 1.2. Mục tiêu cụ thể (SMART)

| # | Mục tiêu | Thước đo hoàn thành |
|---|---|---|
| G1 | Dữ liệu synthetic realistic | ≥ 5 nhóm hành vi, ≥ 12 tháng lịch sử, 100% field có data dictionary, có kiểm chứng phân phối |
| G2 | EDA có insight | ≥ 8 insight định lượng, có phân tích churn theo ≥ 6 chiều segment, có RFM |
| G3 | Model churn đủ tốt & đúng bối cảnh | AUC-ROC ≥ 0.80, Recall ≥ 0.65 ở threshold tối ưu chi phí, so sánh ≥ 3 model |
| G4 | Segmentation diễn giải được | 4–6 cluster ổn định (silhouette hợp lý), mỗi cluster có persona + profile + churn rate |
| G5 | Deployment hoạt động | Live link truy cập được, API trả kết quả < 3s (sau warm-up), UI tra cứu được |
| G6 | Monitoring hoạt động | Evidently report + bảng trigger + mô phỏng ít nhất 3 batch drift |
| G7 | Câu chuyện kinh doanh | Khuyến nghị retention theo segment + ước tính tác động định lượng (CLV/chi phí/ROI) |

### 1.3. Ngoài phạm vi (không làm)

- Không xây hệ thống ngân hàng thật, không tích hợp core banking.
- Không dùng no-code/AutoML platform.
- Không xử lý dữ liệu cá nhân thật; toàn bộ dữ liệu là công khai + synthetic.
- Không tối ưu model đến mức "đẹp số" bằng mọi giá — ưu tiên tính hợp lý và khả năng diễn giải.

### 1.4. Nguyên tắc chỉ đạo (grading-driven)

1. **Rigor hơn accuracy**: mọi quyết định phải có lý do và bằng chứng.
2. **Không leakage**: split trước, fit preprocessing chỉ trên train.
3. **Reproducible**: một lệnh/notebook chạy lại được toàn bộ pipeline.
4. **Deploy sớm**: có bản chạy trên cloud từ tuần 6, không đợi tuần cuối.
5. **Business-first**: mỗi kỹ thuật phải gắn với một quyết định kinh doanh.

---

## 2. Sản phẩm bàn giao (Definition of Done)

| # | Deliverable | Định dạng | Điều kiện hoàn thành |
|---|---|---|---|
| D1 | Source code | GitHub repo | Có README, requirements, cấu trúc rõ, commit history của cả nhóm |
| D2 | Data dictionary | Markdown + Excel | Đủ cột: name, dtype, unit, range, generation logic, missing rate |
| D3 | Deployed API | FastAPI trên Render/HF | Có `/health`, `/predict`, `/segment`, `/explain` |
| D4 | Demo UI | Streamlit | Tra cứu theo CustomerId + nhập tay; hiển thị risk, segment, gợi ý hành động |
| D5 | Monitoring | Evidently + report | Drift dashboard + trigger table + 3 batch mô phỏng |
| D6 | Final report | PDF (English) | 15–25 trang, đủ 8 module, có khuyến nghị + limitations |
| D7 | Slides | PPTX (English) | 12–18 slide, có demo live/recorded |
| D8 | Live link | URL | Truy cập được tại thời điểm chấm, có ảnh/video dự phòng |

---

## 3. Kiến trúc hệ thống & tech stack

### 3.1. Kiến trúc tổng thể

```
┌──────────────────┐     ┌──────────────────┐
│ Kaggle CSV (10k) │     │ Synthetic data   │
│ demographic      │     │ Faker + logic    │
└────────┬─────────┘     └────────┬─────────┘
         └──────────┬─────────────┘
                    ▼
          ┌───────────────────┐
          │ Data validation   │  (schema, range, join 1:1)
          └────────┬──────────┘
                   ▼
          ┌───────────────────┐
          │ Cleaning          │  before/after log
          └────────┬──────────┘
                   ▼
          ┌───────────────────┐
          │ Feature pipeline  │  sklearn Pipeline + ColumnTransformer
          │ (fit on train)    │  RFM, trend, engagement
          └────────┬──────────┘
                   ├────────────────────────┐
                   ▼                        ▼
        ┌────────────────────┐   ┌────────────────────┐
        │ Churn classifier   │   │ Segmentation       │
        │ LR / RF / XGBoost  │   │ K-Means / Hier.    │
        └─────────┬──────────┘   └─────────┬──────────┘
                  └───────────┬────────────┘
                              ▼
                   ┌────────────────────┐
                   │ Artifacts (joblib) │
                   └─────────┬──────────┘
              ┌──────────────┴──────────────┐
              ▼                             ▼
     ┌─────────────────┐          ┌──────────────────┐
     │ FastAPI service │◄────────►│ Streamlit UI     │
     └────────┬────────┘          └──────────────────┘
              ▼
     ┌─────────────────┐
     │ Cloud free tier │
     └────────┬────────┘
              ▼
     ┌─────────────────┐
     │ Evidently drift │──► trigger table ──► retrain procedure
     └─────────────────┘
```

### 3.2. Tech stack

| Layer | Công cụ | Ghi chú |
|---|---|---|
| Ngôn ngữ | Python 3.10+ | Pin version trong README |
| Data | pandas, numpy, Faker | Faker cho tên/địa chỉ/ngày |
| Modeling | scikit-learn, XGBoost, imbalanced-learn | LR, RF, XGB; SMOTE trong Pipeline |
| Visualization | matplotlib, seaborn, plotly | Plotly cho report tương tác |
| API | FastAPI + Uvicorn + Pydantic | Tự sinh Swagger docs |
| UI | Streamlit | Multi-page: Lookup, Segment Explorer, Monitoring |
| Monitoring | Evidently | DataDriftPreset + TargetDriftPreset |
| Artifact | joblib | Lưu cả model + preprocessor |
| Testing | pytest | Unit test cho feature + API |
| Deploy | Render / HF Spaces / Streamlit Cloud | Ưu tiên Render cho API, Streamlit Cloud cho UI |

---

## 4. Cấu trúc repository

```
project/
├── data/
│   ├── raw/
│   │   └── bank_churn.csv
│   ├── synthetic/
│   │   ├── transactions.csv
│   │   ├── engagement.csv
│   │   ├── complaints.csv
│   │   └── channel_usage.csv
│   └── processed/
│       ├── train.parquet
│       ├── test.parquet
│       └── monitoring_batches/
├── notebooks/
│   ├── 01_business_and_data_generation.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_cleaning.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_modeling_classification.ipynb
│   ├── 06_modeling_segmentation.ipynb
│   └── 07_monitoring.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py              # paths, constants, seed
│   ├── data_generation.py     # sinh synthetic + validate
│   ├── cleaning.py            # missing, outlier, duplicate
│   ├── features.py            # RFM, trend, engagement
│   ├── pipeline.py            # build sklearn Pipeline
│   ├── train_classifier.py
│   ├── train_segmenter.py
│   ├── evaluate.py
│   ├── predict.py
│   └── monitoring.py
├── api/
│   ├── main.py
│   ├── schemas.py
│   └── service.py
├── app/
│   ├── Home.py
│   └── pages/
│       ├── 1_Lookup.py
│       ├── 2_Segments.py
│       └── 3_Monitoring.py
├── models/
│   ├── churn_pipeline.joblib
│   ├── segment_pipeline.joblib
│   └── metadata.json
├── reports/
│   ├── data_dictionary.md
│   ├── data_dictionary.xlsx
│   ├── eda_insights.md
│   ├── monitoring_report.html
│   ├── final_report.pdf
│   └── slides.pptx
├── tests/
│   ├── test_features.py
│   ├── test_api.py
│   └── test_pipeline.py
├── .github/workflows/ci.yml
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## 5. Thiết kế dữ liệu

### 5.1. Base dataset (Kaggle)

- File: `data/raw/bank_churn.csv` (~10.000 dòng).
- Cột dự kiến: `RowNumber`, `CustomerId`, `Surname`, `CreditScore`, `Geography`, `Gender`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary`, `Exited`.
- **Loại bỏ khỏi feature**: `RowNumber`, `CustomerId`, `Surname`.
- **Target**: `Exited` (~20% churn).
- **Việc cần làm ngay**: xác minh số dòng/cột thực tế, ghi lại version/nguồn tải.

### 5.2. Synthetic tables (gắn qua `CustomerId`)

#### Bảng `transactions` (aggregate theo tháng, 12 tháng/khách)

| Cột | Kiểu | Đơn vị | Range | Logic sinh |
|---|---|---|---|---|
| `customer_id` | int | — | khớp base | Join key |
| `month` | date | — | 12 tháng gần nhất | Time index |
| `txn_count` | int | giao dịch/tháng | 0–200 | Poisson(λ), λ ~ engagement × mùa vụ |
| `txn_amount` | float | VND | 0–500M | Log-normal, scale theo salary |
| `avg_txn_value` | float | VND | 0–50M | txn_amount / max(txn_count,1) |
| `balance_eom` | float | VND | 0–2B | Random walk có trend |
| `channel` | category | — | mobile/atm/branch/online | Dirichlet theo tuổi |

#### Bảng `engagement`

| Cột | Kiểu | Đơn vị | Range | Logic sinh |
|---|---|---|---|---|
| `customer_id` | int | — | khớp base | Join key |
| `app_logins_30d` | int | lần/30 ngày | 0–120 | Poisson(λ), λ ~ engagement score |
| `days_since_last_login` | int | ngày | 0–365 | Min-geometric theo engagement |
| `session_minutes_avg` | float | phút | 0–60 | Gamma |
| `push_opt_in` | binary | — | 0/1 | Bernoulli ~ tuổi |

#### Bảng `complaints`

| Cột | Kiểu | Đơn vị | Range | Logic sinh |
|---|---|---|---|---|
| `customer_id` | int | — | khớp base | Join key |
| `complaint_count_6m` | int | khiếu nại/6 tháng | 0–10 | Poisson, tăng khi engagement thấp |
| `complaint_type` | category | — | card/fee/app/service/other | Categorical |
| `resolved_rate` | float | % | 0–1 | Beta |
| `avg_resolution_days` | float | ngày | 0–30 | Gamma |

#### Bảng `channel_usage`

| Cột | Kiểu | Đơn vị | Range | Logic sinh |
|---|---|---|---|---|
| `customer_id` | int | — | khớp base | Join key |
| `pct_atm` | float | % | 0–1 | Dirichlet, tổng = 1 |
| `pct_mobile` | float | % | 0–1 | Dirichlet |
| `pct_branch` | float | % | 0–1 | Dirichlet |
| `pct_online` | float | % | 0–1 | Dirichlet |

### 5.3. Nguyên tắc sinh dữ liệu chống leakage

1. Sinh **latent variables** trước:
   - `engagement_score ~ Beta(...)`, phụ thuộc tuổi, tenure, IsActiveMember.
   - `financial_stress ~ Beta(...)`, phụ thuộc balance, NumOfProducts.
   - `service_friction ~ Beta(...)`, phụ thuộc complaint propensity.
2. Sinh hành vi có điều kiện theo latent (login, txn trend, complaint...).
3. Sinh `churn_propensity = sigmoid(w·latent + noise)`.
4. `Exited` (nếu cần mô phỏng lại) ~ Bernoulli(churn_propensity) — **không** dùng để sinh feature.
5. **Tuyệt đối không** đặt rule kiểu "nếu churn thì login = 0".
6. Kiểm chứng: AUC của một model đơn giản trên synthetic-only không được quá cao (> 0.95 là dấu hiệu leakage).

### 5.4. Data dictionary — template bắt buộc

| Column | Table | Data type | Unit | Valid range | Missing % | Generation logic / assumption |
|---|---|---|---|---|---|---|
| `txn_count` | transactions | int | giao dịch/tháng | 0–200 | 0 | Poisson(λ), λ = base × engagement × seasonality |
| ... | ... | ... | ... | ... | ... | ... |

Xuất cả `.md` và `.xlsx`. Bổ sung mục "Business rationale" cho từng nhóm field.

### 5.5. Data quality checks (tự động)

- Join 1:1 giữa base và các bảng aggregate; 1:12 cho transactions.
- Không có `customer_id` lạ; không mất khách sau join.
- Range validation (không âm, % cộng = 1, ngày hợp lệ).
- Phân phối: so sánh synthetic vs base ở các cột tương đương (age, balance).
- Missing rate thực tế khớp thiết kế.

---

## 6. Kế hoạch theo giai đoạn (8 tuần)

> Quy ước: mỗi giai đoạn có **Owner**, **Output**, **Acceptance Criteria (AC)** và **Definition of Done (DoD)**. Timeline đã chốt **8 tuần**; nếu có tuần buffer thì dùng để hardening deployment và viết report, không dồn việc.

### Giai đoạn 0 — Khởi động (2–3 ngày, trước tuần 1)

**Mục tiêu:** chốt nền tảng chung để tránh lệch giữa các thành viên.

**Tasks:**
- [ ] Họp nhóm: chốt phạm vi, KPI, timeline thực tế, vai trò.
- [ ] Tạo GitHub repo, branch protection, template PR.
- [ ] Chốt coding convention: Python 3.10, black/ruff, seed = 42.
- [ ] Chốt schema dữ liệu synthetic (tên cột, đơn vị, join key).
- [ ] Setup môi trường: `venv`, `requirements.txt`, `.gitignore`.
- [ ] Gửi giảng viên 7 câu hỏi còn mơ hồ (xem mục 14).

**Output:** repo khung + tài liệu `docs/decisions.md` + phân công.

**AC:** mọi thành viên clone và chạy được `pip install -r requirements.txt`.

---

### Giai đoạn 1 (Tuần 1) — Business Understanding & Data Generation

**Module:** 1

**Mục tiêu:** hiểu bài toán, định nghĩa KPI, sinh xong synthetic data + dictionary.

**Tasks:**
- [ ] Viết `docs/business_problem.md`:
  - Bối cảnh ngân hàng số, chi phí churn.
  - Định nghĩa churn: `Exited = 1` trong kỳ quan sát.
  - KPI: churn rate, CLV, retention cost, ROI campaign, lift.
  - Giả định CLV (công thức + nguồn).
- [ ] Thiết kế schema synthetic (4 bảng) và review chéo.
- [ ] Viết `src/data_generation.py`:
  - Sinh latent variables.
  - Sinh 4 bảng aggregate.
  - Validate schema + range.
  - Lưu CSV/Parquet.
- [ ] Viết `reports/data_dictionary.md` + `.xlsx`.
- [ ] Viết `notebooks/01_business_and_data_generation.ipynb` minh họa.

**Output:** synthetic data + dictionary + business doc.

**AC:**
- 100% khách trong base có đủ dữ liệu synthetic.
- Không có giá trị ngoài range; không leakage rõ ràng.
- Dictionary đủ 6 cột thông tin cho mọi field synthetic.
- Một người ngoài nhóm đọc dictionary hiểu cách sinh dữ liệu.

**Owner:** Data Engineer (+ Data Analyst review).

---

### Giai đoạn 2 (Tuần 2) — EDA

**Module:** 2

**Mục tiêu:** tìm insight định lượng về churn và hành vi.

**Tasks:**
- [ ] `notebooks/02_eda.ipynb`:
  - Univariate: phân phối, outlier, missing.
  - Bivariate: churn rate theo age group, geography, gender, NumOfProducts, balance bucket, IsActiveMember, tenure.
  - Correlation matrix + điểm đáng chú ý.
  - **RFM analysis**: recency (days_since_last_login), frequency (txn_count), monetary (txn_amount).
  - Trend giao dịch 12 tháng: nhóm churn vs non-churn.
  - Complaint vs churn; channel mix vs churn.
- [ ] Viết `reports/eda_insights.md`: ≥ 8 insight, mỗi insight kèm số liệu + hàm ý.
- [ ] Chuẩn bị 5–7 figure chất lượng cho report.

**Output:** notebook + insights doc + figures.

**AC:**
- Mỗi insight có số liệu cụ thể (%, chênh lệch, p-value nếu có).
- Có ít nhất 1 phát hiện bất ngờ/phi hiển nhiên.
- Figure có title, axis label, chú thích nguồn.

**Owner:** Data Analyst.

---

### Giai đoạn 3 (Tuần 3) — Data Cleaning

**Module:** 3

**Mục tiêu:** làm sạch có kiểm soát và ghi lại mọi quyết định.

**Tasks:**
- [ ] `src/cleaning.py`:
  - Chuẩn hóa category (Geography, Gender).
  - Xử lý missing (nếu có) — chọn median/mode và giải thích.
  - Duplicate check theo `CustomerId`.
  - Outlier: age ≤ 0 hoặc > 100, balance < 0, salary bất thường.
  - Quyết định giữ/bỏ/winsorize từng loại outlier.
- [ ] `notebooks/03_cleaning.ipynb`: before/after comparison.
- [ ] `reports/cleaning_log.md`: bảng trước/sau (số dòng, % thay đổi, lý do).

**Output:** cleaned dataset + cleaning log.

**AC:**
- Không còn duplicate theo `CustomerId`.
- Mọi outlier được phân loại "lỗi dữ liệu" vs "giá trị thật".
- Log đủ để tái lập.
- **Checkpoint 1–3** sẵn sàng nộp.

**Owner:** Data Engineer (+ Analyst).

---

### Giai đoạn 4 (Tuần 4) — Feature Engineering

**Module:** 4

**Mục tiêu:** tạo feature hành vi có ý nghĩa, pipeline reproducible, xử lý imbalance đúng.

**Tasks:**
- [ ] `src/features.py`:
  - **RFM**: recency, frequency, monetary.
  - **Trend**: slope 3 tháng gần nhất, ratio 3m gần / 3m trước, `txn_decline_flag`.
  - **Engagement**: login frequency, days since last login, session avg.
  - **Complaints**: count, resolved rate, resolution days.
  - **Channel**: entropy/diversity, % mobile.
  - **Account**: balance/salary, products per tenure, credit score bucket.
- [ ] `src/pipeline.py`: `ColumnTransformer` + `Pipeline`:
  - Numeric: imputer + scaler.
  - Categorical: imputer + OneHot.
  - **SMOTE chỉ trong training fold** (imblearn Pipeline).
- [ ] Feature selection: correlation, mutual information, permutation importance.
- [ ] `notebooks/04_feature_engineering.ipynb`.

**Output:** feature pipeline + feature list + importance sơ bộ.

**AC:**
- Không leakage: split train/test **trước** khi fit bất kỳ transformer nào.
- Pipeline chạy được trên raw input (dùng cho inference).
- Có bảng lý do cho từng feature.
- Số feature cuối cùng hợp lý (15–30).

**Owner:** ML Engineer Classification (+ Seg ML review).

---

### Giai đoạn 5 (Tuần 5) — Model Development

**Module:** 5

#### 5A. Classification

**Tasks:**
- [ ] `src/train_classifier.py`:
  - Split stratified 80/20, seed cố định.
  - Baseline: DummyClassifier.
  - Models: Logistic Regression, Random Forest, XGBoost.
  - `StratifiedKFold(5)` + `GridSearchCV`/`RandomizedSearchCV`.
  - Metrics: ROC-AUC, PR-AUC, Precision, Recall, F1, confusion matrix.
  - **Threshold tuning** theo cost matrix (FN đắt hơn FP).
  - Calibration (Platt/Isotonic) nếu cần.
- [ ] `notebooks/05_modeling_classification.ipynb`: so sánh bảng + ROC/PR curve + giải thích chọn model.
- [ ] Lưu `models/churn_pipeline.joblib` + `metadata.json` (version, metrics, threshold, feature list).

#### 5B. Segmentation

**Tasks:**
- [ ] `src/train_segmenter.py`:
  - Chọn feature RFM/behavioral, scale.
  - K-Means với `k` 3–8; elbow + silhouette + stability (ARI qua nhiều seed).
  - So sánh hierarchical (Ward) nếu thời gian cho phép.
  - Gán persona name + profile table.
  - Tính churn rate từng cluster.
- [ ] `notebooks/06_modeling_segmentation.ipynb`: scatter (PCA 2D), profile heatmap, persona cards.
- [ ] Lưu `models/segment_pipeline.joblib`.

#### 5C. Tích hợp

- [ ] Bảng `segment × churn_rate × size × avg_CLV`.
- [ ] Quyết định: dùng segment như feature hay chỉ để phân tích? (khuyến nghị: phân tích + rule ưu tiên).
- [ ] Viết `reports/model_integration.md`.

**Output:** 2 model + bảng so sánh + persona + tích hợp.

**AC:**
- AUC-ROC ≥ 0.80; Recall ≥ 0.65 tại threshold chọn.
- Có baseline + ít nhất 3 model so sánh.
- Mỗi cluster có size ≥ 5% dân số (tránh cluster rác).
- Persona name + mô tả đọc hiểu được với người ngoài ngành.
- **Checkpoint 4–5** sẵn sàng.

**Owner:** ML Engineer Classification + ML Engineer Segmentation.

---

### Giai đoạn 6 (Tuần 6) — Deployment (bản beta)

**Module:** 6

**Mục tiêu:** có sản phẩm chạy được trên cloud trước tuần 7.

**Tasks:**
- [ ] `api/schemas.py`: Pydantic models cho input/output.
- [ ] `api/service.py`: load artifacts, hàm `predict_churn`, `assign_segment`, `explain`.
- [ ] `api/main.py`:
  - `GET /health`
  - `POST /predict` → churn probability + risk tier + threshold
  - `POST /segment` → cluster + persona
  - `POST /score` → kết hợp cả hai + gợi ý hành động
  - `GET /metadata` → model version, metrics
- [ ] `app/Streamlit`:
  - Page 1 — Lookup: nhập CustomerId hoặc form → risk gauge, segment card, top-3 lý do (SHAP/permutation), gợi ý.
  - Page 2 — Segments: bảng persona, size, churn rate, CLV.
  - Page 3 — Monitoring: nhúng Evidently hoặc hiển thị summary.
- [ ] `Dockerfile` + `render.yaml` (hoặc HF config).
- [ ] README: hướng dẫn chạy local + deploy.

**Output:** API + UI chạy local, deploy beta.

**AC:**
- API trả kết quả đúng với 5 test cases.
- UI dùng được trên mobile/desktop.
- Link beta truy cập được từ máy ngoài.
- Cold start được ghi chú rõ.

**Owner:** MLOps Lead (+ Classification hỗ trợ explainability).

---

### Giai đoạn 7 (Tuần 7) — Hoàn thiện Deployment & Monitoring

**Module:** 6 + 7

**Tasks:**
- [ ] Hardening API: validation, error handling, logging, rate limit cơ bản.
- [ ] `src/monitoring.py`:
  - Load reference data (train) + current batch.
  - Evidently `DataDriftPreset`, `TargetDriftPreset` (nếu có label).
  - Tính PSI cho feature quan trọng, KS test.
  - Xuất HTML report + JSON summary.
- [ ] Tạo 3 batch mô phỏng:
  - Batch 1: phân phối bình thường (không drift).
  - Batch 2: drift nhẹ (login giảm 20%, complaint tăng).
  - Batch 3: drift mạnh (thay đổi channel mix + balance).
- [ ] `notebooks/07_monitoring.ipynb`: chạy 3 batch, hiển thị kết quả.
- [ ] Bảng trigger:

| Trigger | Ngưỡng | Hành động |
|---|---|---|
| PSI feature quan trọng | > 0.2 | Điều tra nguyên nhân, cảnh báo |
| ROC-AUC giảm | > 0.05 so với baseline | Retrain |
| Recall giảm | > 0.10 | Retrain + review threshold |
| Churn rate thực tế lệch dự báo | > 20% tương đối | Review model + data |
| Missing rate tăng | > 10% | Kiểm tra pipeline dữ liệu |
| Complaint rate tăng | > 2σ | Kiểm tra yếu tố bên ngoài |

- [ ] Viết `docs/retraining_runbook.md`: trigger → điều tra → retrain → validate → redeploy.
- [ ] Deploy bản chính thức; cập nhật link vào README + report.

**Output:** monitoring report + trigger table + runbook + link chính thức.

**AC:**
- Dashboard hiển thị đúng 3 batch với mức drift khác nhau.
- Có ít nhất 1 trigger kích hoạt và được giải thích.
- Link chính thức ổn định ≥ 48h trước khi nộp.
- **Checkpoint 6–7** sẵn sàng.

**Owner:** MLOps Lead.

---

### Giai đoạn 8 (Tuần 8) — Report, Slides & Presentation

**Module:** 8

**Tasks:**
- [ ] Viết `reports/final_report.pdf` (**English**) theo cấu trúc:
  1. Executive Summary (1 page).
  2. Business Problem & KPIs.
  3. Data: Base + Synthetic + Data Dictionary + Quality.
  4. EDA Insights.
  5. Cleaning Decisions.
  6. Feature Engineering.
  7. Modeling: Classification + Segmentation + Integration.
  8. Deployment Architecture + Demo.
  9. Monitoring + Retraining Triggers.
  10. Retention Strategy by Segment + ROI Estimate.
  11. Limitations & Future Work.
  12. Appendix: Data Dictionary, Hyperparameters, Links.
- [ ] Làm slides (**English**, 12–18 trang), mỗi slide 1 thông điệp.
- [ ] Tập demo 2 lần: một lần live, một lần recorded (dự phòng).
- [ ] Mock Q&A: mỗi thành viên chuẩn bị 3 câu hỏi có thể bị hỏi.
- [ ] Kiểm tra checklist nộp bài (mục 13).
- [ ] Nộp: repo + report PDF + slides PPTX + link.

**Output:** report + slides + demo.

**AC:**
- Report có ít nhất 3 khuyến nghị định lượng.
- Mỗi thành viên trình bày được phần của mình.
- Demo không lỗi trong 2 lần tập liên tiếp.
- Tất cả link trong report hoạt động.

**Owner:** Cả nhóm (Data Analyst lead report, MLOps lead demo).

---

## 7. Chi tiết kỹ thuật mô hình

### 7.1. Preprocessing pipeline (bắt buộc dùng chung train/inference)

```python
# src/pipeline.py (pseudo)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

numeric = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])
categorical = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(handle_unknown="ignore")),
])
pre = ColumnTransformer([
    ("num", numeric, NUM_COLS),
    ("cat", categorical, CAT_COLS),
])
model = ImbPipeline([
    ("pre", pre),
    ("smote", SMOTE(random_state=42)),
    ("clf", XGBClassifier(...)),
])
```

**Quy tắc:**
- Split **trước** mọi bước fit.
- SMOTE chỉ trong `ImbPipeline` và chỉ trên training fold.
- Lưu nguyên pipeline, không lưu riêng scaler/model.

### 7.2. Metric & threshold

- Primary: **ROC-AUC** (so sánh tổng thể) + **PR-AUC** (imbalance).
- Business metric: **Recall @ threshold**, **Expected cost**.
- Cost matrix gợi ý:
  - FN (bỏ sót churn) = CLV × margin × xác suất cứu được.
  - FP (gọi nhầm) = chi phí campaign.
- Threshold = argmin expected cost trên validation.
- Báo cáo cả confusion matrix ở threshold mặc định 0.5 và threshold tối ưu.

### 7.3. Segmentation

- Feature: R, F, M + login + complaint + channel entropy.
- Scale: StandardScaler hoặc RobustScaler.
- `k`: thử 3–8, chọn bằng silhouette + elbow + stability.
- Đánh giá: silhouette, Davies–Bouldin, ARI giữa các seed.
- Persona: đặt tên theo 2 trục (engagement × value), ví dụ:
  - "Digital Loyal High-Value"
  - "Dormant High-Balance"
  - "At-risk Complainers"
  - "Young Low-Value Spenders"
  - "Traditional Branch Users"

### 7.4. Explainability

- Logistic Regression: hệ số.
- Tree models: SHAP (`shap.TreeExplainer`) hoặc permutation importance.
- UI: hiển thị top-3 yếu tố tăng/giảm risk cho từng khách.
- Lưu ý: SHAP có thể chậm — cache hoặc dùng `shap.Explainer` nhẹ.

---

## 8. Kế hoạch Deployment

### 8.1. API contract

| Endpoint | Method | Input | Output |
|---|---|---|---|
| `/health` | GET | — | `{status, model_version}` |
| `/metadata` | GET | — | metrics, threshold, features |
| `/predict` | POST | customer features | `{churn_prob, risk_tier, threshold}` |
| `/segment` | POST | RFM/behavioral | `{cluster_id, persona}` |
| `/score` | POST | customer features | kết hợp + `{top_reasons, action}` |

### 8.2. Streamlit UI

**Page 1 — Customer Lookup**
- Nhập `CustomerId` (load từ dataset) hoặc form.
- Hiển thị: risk gauge, risk tier, segment card, top-3 reasons, recommended action, estimated CLV at risk.

**Page 2 — Segment Explorer**
- Bảng persona, size, churn rate, avg balance, avg CLV.
- Bar chart churn rate theo segment.
- Filter theo geography/gender.

**Page 3 — Monitoring**
- Chọn batch → hiển thị drift summary, PSI table, trigger status.
- Link tới Evidently HTML report.

### 8.3. Deployment checklist

- [ ] `requirements.txt` pin version.
- [ ] Model artifacts < 100MB (free tier limit).
- [ ] Không hardcode đường dẫn tuyệt đối.
- [ ] Không commit secret/API key.
- [ ] Health check endpoint cho Render.
- [ ] Cold start note trong README + UI.
- [ ] Test từ thiết bị/mạng ngoài.
- [ ] Ảnh screenshot + video demo dự phòng.

### 8.4. Phương án dự phòng

| Rủi ro | Dự phòng |
|---|---|
| Render free tier ngủ đông | Ghi chú cold start; dùng cron ping hoặc chuyển HF Spaces |
| Streamlit Cloud lỗi dependency | Dockerfile + pin version; thử HF Spaces |
| Link chết khi chấm | Video demo + screenshot + hướng dẫn chạy local |
| Model quá nặng | Giảm feature, dùng LR thay XGB, nén joblib |

---

## 9. Kế hoạch Monitoring

### 9.1. Reference vs current

- Reference: tập train (hoặc cửa sổ 3 tháng đầu).
- Current: batch mới (mô phỏng theo tháng).
- Lưu `monitoring_batches/batch_01..03.parquet`.

### 9.2. Metrics theo dõi

| Loại | Metric | Công cụ |
|---|---|---|
| Data drift | PSI, KS, chi-square | Evidently / tự tính |
| Prediction drift | phân phối churn_prob | Evidently |
| Performance | ROC-AUC, Recall, F1 (khi có label) | sklearn |
| Business | churn rate thực tế, campaign acceptance | tự tính |
| Data quality | missing %, outlier %, schema mismatch | pandas |

### 9.3. Quy trình retrain

```
Trigger → Điều tra (data? concept? pipeline?) → Thu thập label mới
→ Retrain trên cửa sổ trượt → Validate (AUC, Recall, calibration)
→ So sánh champion/challenger → Redeploy → Cập nhật metadata
```

Ghi rõ **ai làm**, **trong bao lâu**, **tiêu chí rollback**.

---

## 10. Kế hoạch kiểm thử & đảm bảo chất lượng

### 10.1. Unit tests

- `test_features.py`: RFM/trend tính đúng trên fixture nhỏ.
- `test_pipeline.py`: pipeline fit/predict không lỗi, shape đúng.
- `test_api.py`: 200/422/500 cases; schema đúng.
- `test_data_generation.py`: range, join, missing rate.

### 10.2. Integration tests

- Train end-to-end trên sample 10% dữ liệu < 2 phút.
- API + UI gọi được model thật.
- Monitoring chạy trên 3 batch.

### 10.3. QA trước nộp

- [ ] Chạy `pytest` xanh.
- [ ] Chạy lại toàn bộ pipeline từ raw → model trong môi trường sạch.
- [ ] Kiểm tra link trên 3 mạng/thiết bị khác nhau.
- [ ] Đọc report như người ngoài ngành — hiểu được không?
- [ ] Kiểm tra không có dữ liệu cá nhân thật/secret trong repo.

---

## 11. Quản lý rủi ro

| # | Rủi ro | Xác suất | Tác động | Giảm thiểu |
|---|---|---|---|---|
| R1 | Synthetic data leakage → model "ảo" | Cao | Cao | Sinh từ latent; kiểm tra AUC synthetic-only; review chéo |
| R2 | Deploy muộn/link chết | Trung bình | Cao | Deploy beta từ tuần 6; có video dự phòng |
| R3 | SMOTE/scale trước split | Trung bình | Cao | Dùng Pipeline; code review checklist |
| R4 | Nhóm lệch schema dữ liệu | Trung bình | Trung bình | Chốt schema tuần 0; data contract |
| R5 | Model không đạt AUC 0.80 | Thấp | Trung bình | Feature engineering kỹ; thử nhiều model; chấp nhận nếu giải thích tốt |
| R6 | Cluster không ổn định | Trung bình | Trung bình | Stability test; chọn k đơn giản; hierarchical backup |
| R7 | Thành viên nghỉ/ốm | Thấp | Cao | Pair work; tài liệu hóa; branch riêng |
| R8 | Hết thời gian tuần cuối | Trung bình | Cao | Buffer tuần 8; report viết dần từ tuần 5 |
| R9 | Free tier giới hạn | Trung bình | Trung bình | Model nhẹ; Docker; phương án HF |
| R10 | Không định lượng được ROI | Trung bình | Trung bình | Chốt giả định CLV/campaign từ tuần 1 |

---

## 12. Phân công & quy trình làm việc

### 12.1. Vai trò (nhóm 5 — đã chốt)

| Vai trò | Người phụ trách | Module chính | Deliverable |
|---|---|---|---|
| Data Engineer | TBD | 1, 3 | synthetic data, dictionary, cleaning |
| Data Analyst | TBD | 2, 8 | EDA, insights, report |
| ML Engineer — Classification | TBD | 4, 5A | feature pipeline, churn model |
| ML Engineer — Segmentation | TBD | 5B, 5C | cluster model, persona, integration |
| MLOps Lead | TBD | 6, 7 | API, UI, deploy, monitoring |

**Ghi chú:** giữ đủ 5 vai trò. Nếu một người vắng dài ngày, áp dụng pair-work theo cặp (Data Engineer ↔ Analyst, Classification ↔ Segmentation, MLOps ↔ Classification) để không tắc critical path.

### 12.2. Quy trình Git

- `main` bảo vệ; mỗi feature một branch `feat/<ten>`.
- PR bắt buộc 1 reviewer; CI chạy pytest + lint.
- Commit message: `feat:`, `fix:`, `docs:`, `exp:`.
- Không commit data lớn — dùng `.gitignore` + sample nhỏ.
- Cuối mỗi tuần: merge + tag milestone.

### 12.3. Nhịp họp

| Hoạt động | Tần suất | Nội dung |
|---|---|---|
| Stand-up | 2 lần/tuần (15') | blocker, tiến độ |
| Review chéo | Cuối mỗi giai đoạn | demo output, feedback |
| Retro | Cuối tuần 4 & 8 | điều chỉnh kế hoạch |

### 12.4. Kênh liên lạc & tài liệu

- Chat nhóm cho trao đổi nhanh.
- `docs/decisions.md` ghi lại quyết định quan trọng (ADR).
- `docs/glossary.md` thống nhất thuật ngữ (churn, CLV, persona...).

---

## 13. Checklist nộp bài

### Deliverables
- [ ] GitHub repo public (hoặc mời giảng viên).
- [x] `reports/data_dictionary.md` + `.xlsx`.
- [ ] Live API link + Streamlit link.
- [ ] `reports/monitoring_report.html` + notebook.
- [ ] `reports/final_report.pdf`.
- [ ] `reports/slides.pptx`.

### Chất lượng
- [x] Synthetic data có logic + kiểm chứng + không leakage.
- [x] EDA ≥ 8 insight, có RFM.
- [x] Cleaning có before/after log.
- [x] Feature pipeline reproducible, không leakage.
- [ ] ≥ 3 model classification + baseline; threshold theo cost.
- [ ] Clustering có persona + churn rate theo cluster.
- [ ] Tích hợp 2 nhánh rõ ràng.
- [ ] API + UI hoạt động, có error handling.
- [ ] Monitoring có 3 batch + trigger table + runbook.
- [ ] Khuyến nghị retention định lượng + ROI.
- [ ] Limitations & future work.
- [ ] Demo dự phòng (video/screenshot).
- [ ] Không có secret/dữ liệu cá nhân trong repo.

---

## 14. Câu hỏi cần chốt với giảng viên

1. Deadline chính xác cho 5 mốc (đề đang để trống).
2. Phiên bản dataset Kaggle có bắt buộc không?
3. Quy mô synthetic data tối thiểu (số khách, số tháng, số field)?
4. "No AutoML" hiểu thế nào — có được dùng AutoSklearn/H2O không?
5. Free tier có yêu cầu gì về uptime/URL không?
6. Trọng số điểm giữa các module/deliverable?
7. Có kiểm tra originality của code không, hình thức nào?
8. Report/slides bằng tiếng Anh có yêu cầu template hay độ dài cụ thể không?

---

## 15. Tổng kết timeline

| Tuần | Giai đoạn | Milestone | Owner chính |
|---|---|---|---|
| 0 | Khởi động | Repo + schema + phân công | Cả nhóm |
| 1 | M1 | Business doc + synthetic data + dictionary | Data Engineer |
| 2 | M2 | EDA + insights | Data Analyst |
| 3 | M3 | Cleaning + log → **Checkpoint 1–3** | Data Engineer |
| 4 | M4 | Feature pipeline | ML Classification |
| 5 | M5 | 2 model + persona + integration → **Checkpoint 4–5** | 2 ML Engineers |
| 6 | M6 | API + UI + deploy beta | MLOps |
| 7 | M6–M7 | Deploy chính thức + monitoring → **Checkpoint 6–7** | MLOps |
| 8 | M8 | Report + slides + demo → **Nộp** | Cả nhóm |

### Critical path

```
Schema → Synthetic data → Cleaning → Features → Classification ─┐
                                                              ├→ Integration → API/UI → Deploy → Monitoring → Report
              Segmentation ───────────────────────────────────┘
```

**Điểm nghẽn cần bảo vệ:**
- Synthetic data phải xong trước tuần 3 (nếu trễ, EDA/features bị dồn).
- Deploy beta phải có trước tuần 7 (nếu trễ, monitoring không kịp).
- Report viết song song từ tuần 5, không dồn tuần 8.

---

## 16. Tiêu chí thành công cuối cùng

Dự án được coi là thành công khi:

1. Một người ngoài nhóm đọc report hiểu được **vấn đề, cách làm, kết quả, và nên làm gì**.
2. Mọi con số trong report **tái lập được** từ repo.
3. Live link **truy cập được** và demo **chạy đúng**.
4. Nhóm giải thích được **tại sao** chọn từng bước, không chỉ **làm gì**.
5. Có ít nhất một khuyến nghị retention **định lượng** gắn với segment cụ thể.

> **Tư duy xuyên suốt:** đề bài chấm "một sản phẩm analytics đáng tin", không chấm "một model điểm cao". Hãy tối ưu cho **tính hợp lý, khả năng tái lập, khả năng vận hành và câu chuyện kinh doanh**.

---

## Phụ lục A — Nhật ký tuần (điền mỗi cuối tuần)

| Tuần | Ngày họp | Đã hoàn thành | Đang làm | Blocker | Quyết định quan trọng | Người tham gia |
|---|---|---|---|---|---|---|
| W0 | | | | | | |
| W1 | | | | | | |
| W2 | | | | | | |
| W3 | | | | | | |
| W4 | | | | | | |
| W5 | | | | | | |
| W6 | | | | | | |
| W7 | | | | | | |
| W8 | | | | | | |

---

## Phụ lục B — Việc cần làm ngay (Tuần 0)

- [ ] Điền tên 5 thành viên vào bảng phân công (mục 12.1).
- [ ] Chốt deadline thực tế cho 5 mốc checkpoint (mục 0.2).
- [ ] Gửi giảng viên 8 câu hỏi ở mục 14, ghi lại câu trả lời vào `docs/decisions.md`.
- [ ] Tạo GitHub repo + branch protection + template PR.
- [ ] Chốt coding convention (Python 3.10, seed = 42, black/ruff).
- [ ] Chốt schema 4 bảng synthetic và review chéo giữa Data Engineer ↔ ML Engineers.
- [ ] Setup `venv`, `requirements.txt`, `.gitignore`.
- [ ] Tạo khung thư mục theo mục 4.
- [ ] Lên lịch 2 buổi stand-up/tuần và buổi review cuối mỗi giai đoạn.

---

## Phụ lục C — Lệnh kiểm tra nhanh trước khi nộp

```bash
# 1. Cài đặt sạch
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Chạy test
pytest -q

# 3. Train lại từ raw (kiểm tra reproducible)
python -m src.train_classifier
python -m src.train_segmenter

# 4. Chạy API local
uvicorn api.main:app --reload

# 5. Chạy UI local
streamlit run app/Home.py

# 6. Chạy monitoring trên 3 batch
python -m src.monitoring --batch all

# 7. Kiểm tra link & artifact
# - Mở live URL trên điện thoại + máy khác mạng
# - Kiểm tra models/*.joblib tồn tại và load được
# - Kiểm tra reports/*.pdf, *.pptx, monitoring_report.html
```

---

*File này là bản theo dõi chính. Bản gốc trong thư mục plan: `/home/hieu/.opencode/plan/Ke_hoach_trien_khai_project.md`.*
