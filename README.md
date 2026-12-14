# Phase 2 — Data Preparation and Exploratory Analysis

Teaching materials and a complete worked practical assignment for **Meetings 4–6** of a data literacy course:

| Meeting | Topic | Covered in |
|---|---|---|
| 4 | Data cleaning and preprocessing | Notebook §4, report §3–4 |
| 5 | Descriptive statistics | Notebook §5, report §5 |
| 6 | Exploratory data analysis | Notebook §6, report §6–7 |

The project uses a deliberately messy synthetic dataset of **320 undergraduate students** so that every cleaning decision, statistic and chart can be traced from raw value to conclusion.

## Deliverables

| File | What it is |
|---|---|
| `notebooks/phase2_eda.ipynb` | Executed teaching notebook: 58 cells covering cleaning, descriptive statistics and EDA, with narrative and outputs |
| `notebooks/phase2_eda.html` | The same notebook as a standalone HTML page (easy to read without Jupyter) |
| `reports/descriptive_statistics_report.md` | Written descriptive statistics report (Markdown) |
| `reports/descriptive_statistics_report.html` | Self-contained report with embedded figures (print to PDF from a browser) |
| `reports/assignment_brief.md` | Standalone student brief, submission checklist and marking rubric |
| `data/raw/student_performance_raw.csv` | Messy raw dataset (332 records) |
| `data/clean/student_performance_clean.csv` | Validated analysis dataset (320 students) |
| `outputs/*.csv` | 15 statistics, quality and audit tables |
| `figures/*.png` | 10 labelled figures at 160 dpi |

## Quick start

Read, in this order:

1. `reports/descriptive_statistics_report.html` — the finished report.
2. `notebooks/phase2_eda.html` — how every number was produced.
3. `reports/assignment_brief.md` — the task, rubric and submission checklist.

## Reproduce everything

Requires Python 3.10+ (tested with Python 3.14 / pandas 3.1).

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
bash scripts/run_all.sh
```

`run_all.sh` regenerates the raw dataset, rebuilds and executes the notebook, exports the notebook HTML and rebuilds the report.

To run only the analysis after the dataset exists:

```bash
.venv/bin/python scripts/build_notebook.py
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/phase2_eda.ipynb
.venv/bin/python scripts/build_report.py
```

## Project structure

```
.
├── data/
│   ├── raw/            student_performance_raw.csv, data_dictionary.csv
│   └── clean/          student_performance_clean.csv
├── notebooks/          executed .ipynb and exported .html
├── figures/            fig01 ... fig10
├── outputs/            descriptive statistics, group summaries, correlations,
│                       outlier summary, cleaning log, validation checks
├── reports/            report (.md/.html) and assignment brief
└── scripts/
    ├── make_raw_dataset.py   generates the messy raw data + dictionary
    ├── build_notebook.py     builds the notebook from source cells
    ├── build_report.py       builds the report from the computed outputs
    └── run_all.sh            end-to-end pipeline
```

## The dataset

One row is one student enrolment record for a first-year data-literacy module. Variables cover demographics, engagement (attendance, study hours, library visits, internet access, part-time work), prior GPA and assessment marks.

The raw file intentionally contains the defects that appear in real institutional exports:

* 12 extra rows (8 exact duplicates + 4 conflicting duplicate IDs);
* missing values in 14 variables (202 cells), including systematic missing exam marks for withdrawals;
* inconsistent labels (`F`/`female`/`FEMALE`, 30 programme spellings, `Year 1` vs `1`, `C+`/`PASS`/`INC`);
* numbers stored as text (`"85%"`, `"12 hrs"`, padded strings);
* impossible values (age 7 and 99, attendance 132%, negative study hours, marks above 100);
* a mixed GPA scale (12 records on 0–100, one value 4.6);
* three date formats plus blanks.

`data/raw/data_dictionary.csv` documents every variable, its valid range and its known issues.

## Headline findings

Among the 273 students who completed the module:

* mean final score **64.2%**, median **63.4%**, SD **11.1**, IQR **15.0**;
* pass rate **90.5%**; **26** students below 50; **22** at 80% or above;
* strongest correlates of final score: **previous GPA (r = 0.61)** and **attendance (r = 0.59)**, followed by study hours (0.49) and library use (0.42);
* programme means range only from **61.7%** to **66.8%**, less than the within-programme spread;
* **47 students withdrew** and have no final score. They are reported separately as `Incomplete`; imputing an exam they never sat would fabricate evidence.

The data are observational. The report explicitly separates association from causation and discusses withdrawal bias, imputation and self-report bias.

## Design notes for instructors

* The notebook is the **worked example**; `reports/assignment_brief.md` is the **student-facing task**. Both can be used together, or the brief can be given with a different dataset.
* Every cleaning step writes to an audit log (`outputs/cleaning_log.csv`), and the cleaned data must pass 15 validation checks before any statistic is computed. This makes "show your working" assessable.
* The report uses only tables and figures exported by the notebook, so the narrative and the code cannot drift apart.
* The dataset is synthetic and contains no real personal data. The ethics discussion in §8.3 of the report is deliberately included for classroom debate.
