# 📊 Smart CSV Analyzer

**Smart CSV Analyzer** is a modular Python web application built with **Streamlit**, **Pandas**, **Plotly**, and **Scikit-Learn**. It provides an intelligent, no-code analytical workspace where users can upload any tabular CSV dataset and instantly explore, clean, visualize, analyze, and train machine learning models.

---

## 🚀 Key Modules & Capabilities

### 1. 📤 Dataset Upload & Ingestion
- **Resilient File Parsing:** Automatic delimiter sniffing (comma, semicolon, tab, pipe) and progressive text encoding fallback (`UTF-8`, `Latin-1`, `CP1252`).
- **Instant Profiling:** Displays dimensions, deep memory footprint, numerical vs. categorical feature breakdowns, missing cell counts, and duplicate records.
- **Pre-bundled Datasets:** Includes instant sample loaders for both Regression (Tech Salaries) and Classification (Customer Churn).

### 2. 🔍 Interactive Dataset Explorer
- **Multi-Mode Browsing:** Switch seamlessly between First N (Head), Last N (Tail), Random Sample, and Full dataset viewing modes.
- **Column Dictionary:** Deep metadata inspection including data types, non-null counts, null percentages, uniqueness, and memory consumption.
- **Value Query Filters:** Interactive numerical dual-handle range sliders and multi-select category filters.

### 3. 📈 Automated Exploratory Data Analysis (EDA)
- **Descriptive Statistics:** Five-number summaries, mean, standard deviation, variance, skewness, and kurtosis.
- **Missingness Diagnostics:** Missing values severity ranking accompanied by interactive Plotly bar charts.
- **Anomaly Detection (IQR):** Identifies mild and extreme outliers across numerical features using customizable Interquartile Range thresholds ($1.0 \le k \le 3.5$).
- **Correlation Engine:** Pearson, Spearman, and Kendall rank correlation matrices with interactive heatmaps and ranked association pairs.

### 4. 🧹 Data Cleaning Workbench
- **Deduplication:** Remove exact or column-scoped duplicate rows with first/last occurrence preservation.
- **Missing Value Treatments:** Row dropping (`any` or `all`), numerical imputation (mean, median, custom value), and categorical imputation (mode, custom value).
- **Outlier Pruning:** Remove detected IQR anomalies dynamically.
- **Column Transformations:** Rename columns, cast data types (integer, float, string, category, datetime, boolean), and drop unnecessary features.
- **Audit Trail & Rollback:** Maintains a chronological transformation log and provides a one-click rollback to the original raw dataset.

### 5. 📊 Interactive Data Visualization Studio
- **Supported Chart Types:** Line Plots, Bar Charts, Scatter Plots, Histograms, Box Plots, Pie/Donut Charts, Correlation Heatmaps, and Pair Plots (Scatter Matrices).
- **Customizable Aesthetics:** Control axis titles, orientation, binning, marginal box/rug overlays, and color palettes (Plotly, D3, Vivid, Bold, Safe, Pastel).
- **Standalone HTML Export:** Download interactive Plotly charts as self-contained HTML files.

### 6. 🤖 Automated Machine Learning Studio
- **Zero Data Leakage:** Preprocessing transformations (imputation, scaling, one-hot encoding) are encapsulated within `sklearn.pipeline.Pipeline` and fit solely on training partitions.
- **Auto-Task Identification:** Automatically classifies datasets into Regression or Classification based on target cardinality and data types.
- **Supported Algorithms:**
  - *Regression:* Linear Regression, Decision Tree Regressor, Random Forest Regressor.
  - *Classification:* Logistic Regression, Decision Tree Classifier, Random Forest Classifier.
- **Model Evaluation:**
  - Regression Metrics: MAE, MSE, RMSE, and $R^2$ Score.
  - Classification Metrics: Accuracy, Precision, Recall, and weighted F1-Score.
- **Visual Diagnostics:** Interactive Actual vs. Predicted scatter plots, Confusion Matrix heatmaps, and Top Feature Importance bar charts.

### 7. 📑 Automated Executive Reports
- Generates downloadable, publication-grade HTML analysis reports.
- Synthesizes KPI summaries, data previews, missingness diagnostics, statistical profiles, outlier boundaries, correlation insights, ML metrics, and data cleaning audit logs.
- Features embedded CSS with print-optimized styles (`@media print`) for instant PDF generation.

### 8. 📜 SQLite Session History
- Persistent local session recording powered by SQLite.
- Tracks dataset filename, upload timestamp, dimensions, transformations applied, and model metrics.
- Interactive search, session inspection, CSV history export, and record deletion.

---

## 🛠️ Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend & UI** | Streamlit |
| **Data Manipulation** | Pandas, NumPy |
| **Visualizations** | Plotly Express, Plotly Graph Objects, Seaborn, Matplotlib |
| **Machine Learning** | Scikit-Learn |
| **Persistence** | SQLite3 |
| **Testing** | Pytest |
| **Language** | Python 3.10+ |

---

## 📂 Project Architecture

```
smart-csv-analyzer/
├── app.py                     # Main dashboard, upload hub, and session controller
├── requirements.txt           # Project dependencies
├── README.md                  # Comprehensive documentation
├── LICENSE                    # Open-source software license
├── .gitignore                 # Version control exclusion rules
│
├── pages/                     # Streamlit multi-page interface
│   ├── 1_Dataset_Explorer.py  # Tabular inspection, slicers, and column dictionary
│   ├── 2_Automated_EDA.py     # Distributions, correlations, and IQR outlier diagnostics
│   ├── 3_Data_Cleaning.py     # Deduplication, imputation, pruning, and type casting
│   ├── 4_Data_Visualization.py # Interactive Plotly charting studio
│   ├── 5_Machine_Learning.py  # Zero-leakage Scikit-Learn training and metrics
│   ├── 6_Reports.py           # Self-contained HTML report compiler
│   └── 7_Analysis_History.py  # SQLite historical session inspector
│
├── modules/                   # Reusable, stateless domain logic
│   ├── __init__.py
│   ├── data_loader.py         # CSV ingestion, auto-delimiter/encoding, metadata
│   ├── eda.py                 # Statistical summaries, correlations, IQR outliers
│   ├── data_cleaning.py       # Deterministic data transformation functions
│   ├── visualization.py       # Plotly chart generation engine
│   ├── ml_models.py           # Scikit-learn pipelines & evaluation metrics
│   ├── report_generator.py    # Executive HTML report synthesizer
│   └── database.py            # SQLite schema, queries, and history management
│
├── sample_data/               # Pre-bundled demonstration datasets
│   ├── sample_employees.csv   # Workplace dataset (Regression - Salary prediction)
│   └── sample_churn.csv       # Telecom dataset (Classification - Churn prediction)
│
└── tests/                     # Automated unit test suite
    ├── __init__.py
    ├── test_data_loader.py
    ├── test_eda.py
    ├── test_data_cleaning.py
    ├── test_visualization.py
    ├── test_ml_models.py
    ├── test_report_generator.py
    └── test_database.py
```

---

## ⚡ Installation & Getting Started

### 1. Prerequisites
- Python 3.10 or higher installed on your system.
- Git installed.

### 2. Clone the Repository
```bash
git clone https://github.com/your-username/smart-csv-analyzer.git
cd smart-csv-analyzer
```

### 3. Set Up Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. Launch the Application
```bash
streamlit run app.py
```
Open your browser and navigate to `http://localhost:8501`.

---

## 🧪 Running the Unit Test Suite

Execute the full automated test suite using `pytest`:
```bash
pytest
```
Expected output:
```text
============================= 43 passed in ~12s =============================
```

---

## 🔮 Future Roadmap

- [ ] Support for Excel (`.xlsx`), Parquet (`.parquet`), and JSON dataset uploads.
- [ ] Automated hyperparameter tuning via `GridSearchCV` and `RandomizedSearchCV`.
- [ ] Advanced time-series forecasting (ARIMA / Prophet integration).
- [ ] Direct export of trained Scikit-Learn models as serialized `.joblib` files.
- [ ] PDF report generation engine with custom corporate watermarking.

---

## 📄 License
This project is licensed under the terms of the MIT / Permissive Open-Source License. See the [LICENSE](file:///c:/Users/Harijith/Desktop/GenAI/CSV_Analyzer/LICENSE) file for details.
