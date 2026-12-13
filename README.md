# Student Performance Analysis

An end-to-end data science project for exploring secondary-school student performance through exploratory data analysis, interactive visualisation, and leakage-aware machine-learning experiments.

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/) [![Dataset](https://img.shields.io/badge/dataset-UCI%20Student%20Performance-2F6DB0)](https://archive.ics.uci.edu/dataset/320/student+performance)

## Project preview

The repository includes a Streamlit dashboard and supporting analysis charts for academic outcomes, study habits, attendance, and prior exam grades.

![Dashboard overview](images/dashboard-overview.jpeg)

## Project overview

This project turns the UCI Student Performance datasets into an interactive dashboard. Users can switch between Mathematics and Portuguese records, filter the cohort, inspect data quality, compare grades, explore study-related variables, examine correlations, download filtered records, and run simple regression baselines.

It is a learning-focused portfolio project demonstrating validation, analysis, visualisation, and reproducible Python application development.

## Key features

- Interactive Streamlit dashboard with eight navigable sections.
- Mathematics and Portuguese dataset selection.
- Filters for gender, school, study time, address, age, and final grade.
- Exploratory data analysis with summary statistics and data-quality checks.
- Academic performance, study-habits, and correlation analysis.
- Searchable student-record table with CSV download.
- Linear Regression and Random Forest comparison for early-term and late-term scenarios.
- Supporting Jupyter notebook.

## Dashboard sections

| Section | What it shows |
| --- | --- |
| Overview | Cohort KPIs and final-grade distributions |
| Data Exploration | Preview, schema, missing values, duplicates, and summaries |
| Academic Performance | G1/G2/G3 comparisons, frequencies, and adjustable pass threshold |
| Study Habits Analysis | Study time, absences, failures, free time, social activity, and alcohol-use measures |
| Correlation Analysis | Grade or all-numeric heatmaps and ranked relationships with G3 |
| Student Records | Filtered records with search, sorting, and CSV export |
| Insights & Conclusions | Findings calculated from the current filtered cohort |
| Grade Prediction (ML) | Early-term versus late-term regression experiments |

## Dataset

The data comes from the [UCI Machine Learning Repository Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student+performance), described by Cortez and Silva (2008), *Using Data Mining to Predict Secondary School Student Performance*.

| File | Rows | Columns | Mean G3 |
| --- | ---: | ---: | ---: |
| `data/student-mat.csv` | 395 | 33 | 10.42 / 20 |
| `data/student-por.csv` | 649 | 33 | 11.91 / 20 |

Both files are semicolon-separated and contain no blank values in the checked copy. Important fields include demographics (`school`, `sex`, `age`, `address`), study and lifestyle variables (`studytime`, `failures`, `absences`, `freetime`, `goout`, `Dalc`, `Walc`), parental education (`Medu`, `Fedu`), and exam grades (`G1`, `G2`, `G3`).

The UCI documentation notes that `G3 = 0` can indicate that the final exam was not taken. The dashboard presents the raw values and explains this interpretation rather than silently treating every zero as a genuine exam score.

## Exploratory findings

For the Mathematics file, the checked data has a mean final grade of 10.42, a median of 11, a modal grade of 10, and 38 zero-valued final grades. Prior exam grades have the strongest relationships with G3: G2–G3 correlation is approximately 0.905 and G1–G3 correlation is approximately 0.801. These are associations, not causal effects.

The dashboard calculates findings dynamically for the selected dataset and filters. The notebook contains the detailed analysis and chart outputs.

## Machine learning

The optional ML section compares Linear Regression and Random Forest Regressor models using a fixed 80/20 train/test split with `random_state=42`. It reports R², MAE, and RMSE for two scenarios:

- **Early-term:** excludes G1 and G2 because those exam grades would not be available at the start of the term.
- **Late-term:** includes G1 and G2 because prior-period grades are available later in the academic process.

The late-term scenario is expected to perform better because G1 and especially G2 are close to the target. This is a timing and leakage lesson, not evidence that the model can predict an individual student with certainty. Results are recomputed from the selected dataset and filters.

## Project structure

```text
STUDENT_PERFORMANCE_ANALYSIS/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/config.toml
├── data/
│   ├── student-mat.csv
│   └── student-por.csv
├── images/                 # Dashboard captures and analysis charts
├── notebooks/
│   └── student_analysis.ipynb
└── reports/
```

Backup notebooks, generated caches, the local environment, and the original archive folder are excluded by `.gitignore`.

## Installation and setup

### Windows PowerShell

```powershell
git clone https://github.com/Shibam-Kundu717/student-performance-analysis.git
cd student-performance-analysis
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Run the application

```powershell
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in a browser. Choose a dataset, select a dashboard section, and adjust the sidebar filters. The Student Records section can export the currently filtered rows as CSV.

### Run the notebook

```powershell
jupyter notebook notebooks/student_analysis.ipynb
```

Run the notebook from top to bottom. Its data path is relative to the notebook directory.

## Technologies

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Streamlit, and Jupyter Notebook.

## Key learnings

- Data validation and reproducible relative paths.
- Exploratory data analysis and visual communication.
- Correlation versus causation.
- Regression modelling and evaluation metrics.
- Feature availability and data leakage.
- Interactive dashboard development with Streamlit.

## Limitations and future improvements

The data represents two Portuguese schools from the 2005–2006 period. It is observational, includes self-reported measures, and may not generalise to other populations. The ML results use a single split on relatively small datasets and are for learning rather than student-level decision-making.

Possible future work includes cross-validation, combining both courses with a course indicator, calibrated risk estimates, model explainability, and a report export workflow.

## Attribution and licensing

Dataset attribution: Cortez, P. and Silva, A. (2008), *Using Data Mining to Predict Secondary School Student Performance*, UCI Machine Learning Repository, [dataset page](https://archive.ics.uci.edu/dataset/320/student+performance).

The repository does not add a license for the bundled dataset without a verified redistribution license. The source dataset's terms should be reviewed on the official UCI page before reuse. No separate software license is asserted for this portfolio repository.

## Author

**Shibam Kundu**  
[GitHub: Shibam-Kundu717](https://github.com/Shibam-Kundu717)

## Acknowledgements

Thanks to the UCI Machine Learning Repository and the original dataset authors for making the Student Performance data available for research and learning.
