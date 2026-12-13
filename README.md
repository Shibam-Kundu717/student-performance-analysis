# Student Performance Analysis

An end-to-end Data Science and Machine Learning portfolio project that explores secondary-school student academic performance through reproducible Exploratory Data Analysis (EDA), an interactive 8-section Streamlit dashboard, and leakage-aware grade prediction experiments.

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Regression-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Dataset](https://img.shields.io/badge/Dataset-UCI%20CC%20BY%204.0-2F6DB0)](https://archive.ics.uci.edu/dataset/320/student+performance)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)

---

## Project Preview

![Dashboard Overview](images/screenshots/dashboard-overview.png)

---

## Project Overview

Understanding what drives academic outcomes requires looking beyond raw final scores. This project transforms the **UCI Student Performance** datasets (Mathematics and Portuguese secondary-school records) into both a structured Jupyter Notebook analysis and an interactive web application built with Streamlit.

**What this project explores:**
- How final grades (`G3`) are distributed across the 0–20 grading scale and how zero-valued scores affect summary statistics.
- How strongly first-period (`G1`) and second-period (`G2`) grades relate to final outcomes (`G3`).
- Whether study habits, past class failures, school absences, free time, social activity, and self-reported alcohol consumption correlate with academic performance.
- How much predictive power demographic and behavioral features actually hold **before** mid-term grades exist (early-term prediction) versus **after** `G1` and `G2` are recorded (late-term prediction).

**What users can learn:**
- Practical EDA workflows, data-quality validation, and visual storytelling.
- Why correlation does not imply causation—and how hidden edge cases (like `G3 = 0` with `absences = 0`) can distort naive statistics.
- How **data leakage** and temporal feature availability dramatically change machine learning evaluation metrics.

---

## Key Features

- **Interactive 8-Section Streamlit Dashboard** (`app.py`) with clean responsive layout and custom metric styling.
- **Multi-Dataset Support:** Switch seamlessly between **Mathematics** (`student-mat.csv`, 395 records) and **Portuguese** (`student-por.csv`, 649 records).
- **Dynamic Sidebar Filters:** Filter cohorts in real time by gender (`sex`), school (`GP`/`MS`), weekly study time, home address (`U`/`R`), age range, and final grade (`G3`) range.
- **Data Exploration & Quality Checks:** Interactive row preview, column schema inspection, missing-value and duplicate checks, statistical summaries, and a single-column Feature Explorer.
- **Academic Performance Analysis:** Period-by-period (`G1`, `G2`, `G3`) distributions, exact grade frequency chart, and an adjustable Pass/Fail benchmark slider.
- **Study Habits & Behavioral Analysis:** Visual comparisons for study time, absences (with linear trendline), past failures, free time, going out, and workday alcohol consumption (`Dalc`).
- **Correlation Analysis:** Toggle between Core Grades (`G1`, `G2`, `G3`) and All Numerical Features heatmaps, paired with ranked top positive and negative correlations with `G3`.
- **Searchable Student Records & CSV Export:** Case-insensitive literal search across text attributes, sortable interactive table, and one-click CSV download of the filtered cohort.
- **Machine Learning Grade Prediction:** Compares **Linear Regression** and **Random Forest Regressor** across explicit **Early-Term** (no `G1`/`G2`) and **Late-Term** (with `G1`/`G2`) scenarios, complete with Random Forest top-10 feature importance plots.
- **Supporting Jupyter Notebook:** Clean, top-to-bottom executable EDA notebook (`notebooks/student_analysis.ipynb`).

---

## Dashboard Screenshots

All screenshots below were captured directly from the live Streamlit application running locally at `http://localhost:8501`.

#### 1. Dashboard Overview
![Dashboard Overview](images/screenshots/dashboard-overview.png)

#### 2. Dataset Exploration
![Dataset Exploration](images/screenshots/dataset-exploration.png)

#### 3. Academic Performance Analysis
![Academic Performance](images/screenshots/academic-performance.png)

#### 4. Study Habits Analysis
![Study Habits](images/screenshots/study-habits.png)

#### 5. Correlation Analysis
![Correlation Analysis](images/screenshots/correlation-analysis.png)

#### 6. Interactive Filters
![Interactive Filters](images/screenshots/interactive-filters.png)

#### 7. Student Records
![Student Records](images/screenshots/student-records.png)

#### 8. Machine Learning Analysis
![Machine Learning Analysis](images/screenshots/machine-learning-analysis.png)

---

## Dataset Information

The datasets originate from the **[UCI Machine Learning Repository — Student Performance Dataset](https://archive.ics.uci.edu/dataset/320/student+performance)** (ID: `320`, DOI: [`10.24432/C5TG7T`](https://doi.org/10.24432/C5TG7T)), collected from two Portuguese secondary schools (Gabriel Pereira and Mousinho da Silveira) during the 2005–2006 academic year.

| File | Subject | Rows | Features | Missing Values | Duplicate Rows | Mean G3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `data/student-mat.csv` | Mathematics | 395 | 33 | 0 | 0 | 10.42 / 20 |
| `data/student-por.csv` | Portuguese | 649 | 33 | 0 | 0 | 11.91 / 20 |

**Key Column Groups (33 Attributes):**
- **Demographics & Family:** `school`, `sex`, `age`, `address` (`U`/`R`), `famsize`, `Pstatus`, `Medu`, `Fedu`, `Mjob`, `Fjob`, `guardian`.
- **Study & School Support:** `reason`, `traveltime`, `studytime` (1–4 scale), `failures`, `schoolsup`, `famsup`, `paid`, `activities`, `nursery`, `higher`, `internet`.
- **Lifestyle & Attendance:** `romantic`, `famrel`, `freetime`, `goout`, `Dalc`, `Walc`, `health`, `absences`.
- **Academic Grades (0–20 scale):** `G1` (first period), `G2` (second period), `G3` (final grade — target variable).

**Data Quality Note:** Both CSV files are semicolon-delimited (`sep=";"`) and contain zero missing values or exact duplicate rows. As documented in the original dataset notes, `G3 = 0` values (38 students in Mathematics; 15 in Portuguese) typically reflect students who did not sit the final exam rather than an earned score of zero—something the notebook and dashboard explicitly highlight rather than hiding.

**Dataset License & Official Citation:**
- Distributed under **Creative Commons Attribution 4.0 International (CC BY 4.0)**.
- Cortez, P., & Silva, A. M. G. (2008). *Using Data Mining to Predict Secondary School Student Performance*. In A. Brito & J. Teixeira (Eds.), *Proceedings of the 5th Annual Future Business Technology Conference (FUBUTEC 2008)* (pp. 5–12). EUROSIS.

---

## Technologies Used

- **Python** — Core programming language
- **Pandas** — Semicolon CSV ingestion, filtering, aggregation, and schema checks
- **NumPy** — Numerical operations and pass/fail array calculations
- **Matplotlib** & **Seaborn** — Histograms with KDE, boxplots, regression scatter plots, bar charts, and correlation heatmaps
- **Scikit-learn** — `ColumnTransformer`, `StandardScaler`, `OneHotEncoder`, `Pipeline`, `LinearRegression`, `RandomForestRegressor`, and regression metrics
- **Streamlit** — Interactive multi-section web dashboard and CSV export
- **Jupyter Notebook** — Reproducible step-by-step exploratory analysis

---

## Exploratory Data Analysis

Key verified findings from `notebooks/student_analysis.ipynb` and the Streamlit dashboard:

### Mathematics (`student-mat.csv`, 395 students)
- **Grade Central Tendency:** Mean `G3 = 10.42`, median `11.00`, mode `10` (range `0–20`). At an adjustable passing threshold of `>= 10/20`, **67.1%** (265/395) pass.
- **Exam Progression & Correlation:** Prior grades strongly track final performance—`G2–G3` Pearson correlation is **`0.905`** and `G1–G3` is **`0.801`**. Average scores drift slightly downward across periods (`G1 = 10.91`, `G2 = 10.71`, `G3 = 10.42`).
- **Past Failures:** The strongest non-grade predictor. Students with `0` past failures average **`11.25`** on `G3`, dropping to `8.12` (1 failure), `6.24` (2 failures), and **`5.69`** (3 failures; `failures–G3 r = -0.360`).
- **Weekly Study Time:** Mean `G3` increases modestly from **`10.05`** (`<2 hrs/week`, n=105) and `10.17` (`2–5 hrs/week`, n=198) to **`11.40`** (`5–10 hrs/week`, n=65), and `11.26` (`>10 hrs/week`, n=27).
- **The Absences & Zero-Grade Caveat:** Across all 395 students, `absences–G3` correlation appears negligible (`r = 0.034`). However, **all 38 students with `G3 = 0` recorded `0` absences** (consistent with not taking the final exam). Among graded students (`G3 > 0`), the correlation is **`-0.213`**, revealing the expected negative association.

### Portuguese (`student-por.csv`, 649 students)
- **Grade Central Tendency:** Higher overall scores than Mathematics, with mean `G3 = 11.91`, median `12.00`, mode `11`, and an **`84.6%`** (549/649) pass rate at `>= 10/20`.
- **Exam Correlation:** `G2–G3 r = 0.919` and `G1–G3 r = 0.826`.

*(All metrics are observational associations, not causal claims.)*

---

## Machine Learning

The dashboard's **Grade Prediction (ML)** section compares two regression pipelines—**Linear Regression (Baseline)** and **Random Forest Regressor** (`n_estimators=150, max_depth=8, random_state=42`)—using an **80/20 train/test split** (`random_state=42`) with `StandardScaler` on numeric columns and `OneHotEncoder(handle_unknown="ignore")` on categorical columns.

### Why Early-Term vs. Late-Term Scenarios Are Separated (Data Leakage Control)

Predicting a student's final grade `G3` at the start of the academic year is fundamentally different from predicting it right before finals:
- **Early-Term Scenario (Excludes `G1` and `G2`):** Only demographic, family, and self-reported behavioral variables are available at term start. Including `G1` or `G2` here would cause **temporal data leakage**—using future exam scores that do not yet exist when early intervention decisions are made.
- **Late-Term Scenario (Includes `G1` and `G2`):** Valid only after first- and second-period grades are recorded. Because `G2` is strongly correlated with `G3` (`r > 0.90`), accuracy jumps substantially, with `G2` dominating Random Forest feature importance.

### Verified Model Performance (Full Cohort, 80/20 Split)

#### Mathematics (`train = 316`, `test = 79`)
| Scenario | Model | R² Score | MAE (Grade Points) | RMSE (Grade Points) |
| --- | --- | ---: | ---: | ---: |
| **Early-Term** (no `G1`, `G2`) | Linear Regression (Baseline) | `0.1415` | `3.3953` | `4.1957` |
| **Early-Term** (no `G1`, `G2`) | Random Forest Regressor | `0.2932` | `3.0328` | `3.8070` |
| **Late-Term** (with `G1`, `G2`) | Linear Regression (Baseline) | `0.7241` | `1.6467` | `2.3784` |
| **Late-Term** (with `G1`, `G2`) | Random Forest Regressor | `0.7972` | `1.2101` | `2.0393` |

#### Portuguese (`train = 519`, `test = 130`)
| Scenario | Model | R² Score | MAE (Grade Points) | RMSE (Grade Points) |
| --- | --- | ---: | ---: | ---: |
| **Early-Term** (no `G1`, `G2`) | Linear Regression (Baseline) | `0.1602` | `2.1564` | `2.8618` |
| **Early-Term** (no `G1`, `G2`) | Random Forest Regressor | `0.1732` | `2.0646` | `2.8395` |
| **Late-Term** (with `G1`, `G2`) | Linear Regression (Baseline) | `0.8487` | `0.7651` | `1.2149` |
| **Late-Term** (with `G1`, `G2`) | Random Forest Regressor | `0.8395` | `0.7483` | `1.2509` |

**Takeaway:** Modest early-term R² (`0.14–0.29`) demonstrates an honest data science insight: survey demographics and habits alone cannot deterministically predict student grades, whereas prior academic performance (`G1`, `G2`) carries most of the predictive signal once available.

---

## Project Structure

```text
student-performance-analysis/
├── .streamlit/
│   └── config.toml                 # Custom theme and headless server config
├── data/
│   ├── student-mat.csv             # UCI Mathematics dataset (395 x 33)
│   └── student-por.csv             # UCI Portuguese dataset (649 x 33)
├── images/
│   ├── screenshots/                # Live Streamlit dashboard screenshots (8 PNGs)
│   └── *.png / *.jpeg              # Supporting EDA chart exports
├── notebooks/
│   └── student_analysis.ipynb      # Reproducible EDA Jupyter Notebook
├── reports/                        # Reserved directory for future exported reports
├── .gitignore                      # Excludes .venv, caches, backups, raw archive
├── app.py                          # Main Streamlit dashboard application
├── LICENSE                         # MIT License for source code & documentation
├── README.md                       # Project documentation
└── requirements.txt                # Python package dependencies
```

---

## Installation and Setup

Run the following commands in **Windows PowerShell**:

```powershell
git clone https://github.com/Shibam-Kundu717/student-performance-analysis.git

cd student-performance-analysis

python -m venv .venv

.venv\Scripts\Activate.ps1

pip install -r requirements.txt

python -m streamlit run app.py
```

*(If PowerShell blocks script activation, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once, or run `.venv\Scripts\python.exe -m streamlit run app.py` directly.)*

---

## Run the Application

Once Streamlit starts, open the local server in your browser:

`http://localhost:8501`

To explore or re-run the Jupyter Notebook instead:

```powershell
jupyter notebook notebooks/student_analysis.ipynb
```

---

## How to Use

1. **Select a Dataset:** Use the **Dataset** dropdown in the sidebar to switch between Mathematics and Portuguese student records.
2. **Navigate Sections:** Choose any of the 8 sections from the **Dashboard Section** radio menu (`1. Overview` through `8. Grade Prediction (ML)`).
3. **Filter Cohorts:** Adjust sidebar filters (`Gender`, `School`, `Study Time`, `Address`, `Age Range`, and `Final Grade (G3) Range`)—all KPIs, charts, insights, and ML experiments update dynamically.
4. **Adjust Assumptions:** Use the **Pass Threshold** slider in *Academic Performance* or toggle **Correlation Scope** in *Correlation Analysis*.
5. **Search & Export:** In *Student Records*, filter rows with the text search bar, click column headers to sort, and click **Download Filtered Records as CSV** to export the visible subset.
6. **Compare ML Scenarios:** In *Grade Prediction (ML)*, switch between Early-Term and Late-Term scenarios to observe the impact of `G1` and `G2` on test metrics and feature importances.

---

## Key Learnings

- **Data Cleaning & Validation:** Enforcing semicolon parsing (`sep=";"`), verifying required schemas, and checking duplicates/nulls before analysis.
- **Exploratory Data Analysis:** Investigating anomalies such as `G3 = 0` spikes and how subgroup filtering changes correlations (`absences` vs `G3`).
- **Data Visualization:** Selecting readable chart types (KDE histograms, boxplots, regression scatter plots, heatmaps, and horizontal importance bars).
- **Feature Relationships:** Distinguishing statistical association from causation and recognizing noisy small-sample subgroups.
- **Regression & Evaluation:** Building Scikit-learn preprocessing pipelines (`StandardScaler` + `OneHotEncoder`) and interpreting R², MAE, and RMSE.
- **Data Leakage Prevention:** Separating early-term features from mid-term exam scores (`G1`, `G2`) to model realistic prediction timing.
- **Interactive Dashboard Engineering:** Structuring caching (`@st.cache_data`, `@st.cache_resource`), session state, and modular plotting helpers in Streamlit.

---

## Future Improvements

The items below are planned future enhancements (not yet implemented):
- Add **k-fold cross-validation** and hyperparameter tuning for more stable performance estimates on small cohorts.
- Support a **merged dual-course analysis** that accounts for the 382 overlapping students across `student-mat.csv` and `student-por.csv`.
- Add **SHAP or permutation feature importance** plots for deeper model explainability.
- Implement automated **PDF/HTML summary report export** into the `reports/` directory.

---

## Author

**Shibam Kundu**  
GitHub: [https://github.com/Shibam-Kundu717](https://github.com/Shibam-Kundu717)

---

## Acknowledgements

- **[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/320/student+performance)** for hosting the Student Performance dataset.
- **Paulo Cortez and Alice Silva (2008)** for collecting, documenting, and publishing the original secondary-school dataset and research paper.
- The open-source maintainers of Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Streamlit, and Jupyter.

---

## License

- **Code & Documentation:** The Python application (`app.py`), Jupyter Notebook (`notebooks/student_analysis.ipynb`), and documentation in this repository are licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
- **Datasets:** The bundled CSV files (`data/student-mat.csv` and `data/student-por.csv`) are **not** covered by the MIT License. They remain the work of Paulo Cortez and Alice Silva and are distributed under the **[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)** license via the UCI Machine Learning Repository.
