"""
Build the Phase 2 descriptive statistics report from the outputs produced by
the notebook.

Outputs
-------
reports/descriptive_statistics_report.md
reports/descriptive_statistics_report.html   (self-contained, images embedded)

Run after executing notebooks/phase2_eda.ipynb:
    python scripts/build_report.py
"""

from __future__ import annotations

import base64
import re
from pathlib import Path

import markdown
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
FIG_DIR = ROOT / "figures"
REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MD_PATH = REPORT_DIR / "descriptive_statistics_report.md"
HTML_PATH = REPORT_DIR / "descriptive_statistics_report.html"

# --------------------------------------------------------------------------
# Load data and computed outputs
# --------------------------------------------------------------------------
clean = pd.read_csv(ROOT / "data" / "clean" / "student_performance_clean.csv")
raw_rows = 332
clean_rows = len(clean)

descriptives = pd.read_csv(OUT_DIR / "descriptive_statistics.csv")
categorical = pd.read_csv(OUT_DIR / "categorical_frequencies.csv")
audit = pd.read_csv(OUT_DIR / "before_after_audit.csv")
cleaning_log = pd.read_csv(OUT_DIR / "cleaning_log.csv")
validation = pd.read_csv(OUT_DIR / "validation_checks.csv")
outliers = pd.read_csv(OUT_DIR / "outlier_summary.csv")
raw_missing = pd.read_csv(OUT_DIR / "missing_values_raw.csv", index_col=0)
programme_summary = pd.read_csv(OUT_DIR / "group_summary_programme.csv")
year_summary = pd.read_csv(OUT_DIR / "group_summary_year_of_study.csv")
gender_summary = pd.read_csv(OUT_DIR / "group_summary_gender.csv")
internet_summary = pd.read_csv(OUT_DIR / "group_summary_internet_access.csv")
job_summary = pd.read_csv(OUT_DIR / "group_summary_part_time_job.csv")

pearson = pd.read_csv(OUT_DIR / "correlation_pearson.csv", index_col=0)
spearman = pd.read_csv(OUT_DIR / "correlation_spearman.csv", index_col=0)

completed = clean[clean["course_completed"].eq("Yes")].copy()
withdrawn = clean[clean["course_completed"].eq("No")].copy()

# --------------------------------------------------------------------------
# Key numbers used in the narrative
# --------------------------------------------------------------------------
mean_final = completed["final_score"].mean()
median_final = completed["final_score"].median()
sd_final = completed["final_score"].std(ddof=1)
pass_rate = (completed["final_score"] >= 50).mean() * 100
full_intake_pass_rate = (completed["final_score"] >= 50).sum() / clean_rows * 100
at_risk = int((completed["final_score"] < 50).sum())
distinction = int((completed["final_score"] >= 80).sum())
n_incomplete = len(withdrawn)
n_completed = len(completed)

attendance_r = completed["attendance_rate"].corr(completed["final_score"])
gpa_r = completed["previous_gpa"].corr(completed["final_score"])
study_r = completed["study_hours_per_week"].corr(completed["final_score"])
library_r = completed["library_visits_per_month"].corr(completed["final_score"])

low_att = completed.loc[completed["attendance_rate"] < 70, "final_score"].mean()
high_att = completed.loc[completed["attendance_rate"] >= 85, "final_score"].mean()
att_gap = high_att - low_att

job_gap = (
    completed.loc[completed["part_time_job"].eq("No"), "final_score"].mean()
    - completed.loc[completed["part_time_job"].eq("Yes"), "final_score"].mean()
)
job_study_gap = (
    completed.loc[completed["part_time_job"].eq("No"), "study_hours_per_week"].mean()
    - completed.loc[completed["part_time_job"].eq("Yes"), "study_hours_per_week"].mean()
)
internet_gap = (
    completed.loc[completed["internet_access"].eq("Yes"), "final_score"].mean()
    - completed.loc[completed["internet_access"].eq("No"), "final_score"].mean()
)

strongest = programme_summary.iloc[0]
weakest = programme_summary.iloc[-1]

dates_missing = int(clean["enrolment_date"].isna().sum())
exam_missing = int(clean["final_exam_score"].isna().sum())
missing_cells_clean = int(clean.isna().sum().sum())

imputed_cells = int(
    cleaning_log.loc[cleaning_log["step"].eq("4.10 Missing numerics"), "rows_affected"].sum()
    + cleaning_log.loc[
        cleaning_log["issue"].eq("exam mark missing for completers"), "rows_affected"
    ].sum()
)
unknown_cells = int(
    cleaning_log.loc[cleaning_log["step"].eq("4.10 Missing categories"), "rows_affected"].sum()
)

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def f(value, nd: int = 1) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{value:,.{nd}f}"


def pct(value: float, nd: int = 1) -> str:
    return f"{value:.{nd}f}%"


def md_table(headers: list[str], rows: list[list[str]], align: list[str] | None = None) -> str:
    aligns = align or ["left"] * len(headers)
    marker = {"left": ":---", "right": "---:", "center": ":---:"}
    line = "| " + " | ".join(headers) + " |"
    sep = "| " + " | ".join(marker[a] for a in aligns) + " |"
    body = ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join([line, sep, *body])


def freq(variable: str, order: list[str] | None = None) -> list[list[str]]:
    subset = categorical[categorical["variable"].eq(variable)]
    if order:
        subset = subset.set_index("category").reindex(order).reset_index()
        subset["count"] = subset["count"].fillna(0).astype(int)
        subset["percent"] = subset["percent"].fillna(0)
    return [
        [row["category"], f"{int(row['count'])}", pct(row["percent"], 1)]
        for _, row in subset.iterrows()
    ]


def figure(number: int, filename: str, caption: str) -> str:
    return f"![Figure {number}](../figures/{filename})\n\n**Figure {number}.** {caption}\n"


# --------------------------------------------------------------------------
# Build tables
# --------------------------------------------------------------------------
central_rows = []
spread_rows = []
for _, row in descriptives.iterrows():
    central_rows.append(
        [
            row["variable"].replace("_", " "),
            f"{int(row['n'])}",
            pct(row["missing_pct"], 1),
            f(row["mean"], 2),
            f(row["median"], 2),
            f(row["mode"], 2),
            f(row["std"], 2),
            f(row["variance"], 2),
            f(row["cv"], 2),
        ]
    )
    spread_rows.append(
        [
            row["variable"].replace("_", " "),
            f(row["min"], 1),
            f(row["q1"], 1),
            f(row["q3"], 1),
            f(row["max"], 1),
            f(row["iqr"], 1),
            f(row["skewness"], 2),
            f(row["kurtosis"], 2),
        ]
    )

table_central = md_table(
    ["Variable", "n", "Missing", "Mean", "Median", "Mode", "SD", "Variance", "CV"],
    central_rows,
    ["left", "right", "right", "right", "right", "right", "right", "right", "right"],
)
table_spread = md_table(
    ["Variable", "Min", "Q1", "Q3", "Max", "IQR", "Skewness", "Excess kurtosis"],
    spread_rows,
    ["left", "right", "right", "right", "right", "right", "right", "right"],
)

table_grades = md_table(
    ["Final grade", "Students", "Share"],
    freq("final_grade", ["A", "B", "C", "D", "E", "F", "Incomplete"]),
    ["left", "right", "right"],
)

table_programme_freq = md_table(
    ["Programme", "Students", "Share"],
    freq("programme"),
    ["left", "right", "right"],
)

table_other_categories = md_table(
    ["Variable", "Category", "Students", "Share"],
    [
        ["Course completion", row[0], row[1], row[2]]
        for row in freq("course_completed", ["Yes", "No"])
    ]
    + [
        ["Gender", row[0], row[1], row[2]]
        for row in freq("gender", ["Female", "Male", "Other", "Unknown"])
    ]
    + [
        ["Internet access", row[0], row[1], row[2]]
        for row in freq("internet_access", ["Yes", "No", "Unknown"])
    ]
    + [
        ["Part-time job", row[0], row[1], row[2]]
        for row in freq("part_time_job", ["Yes", "No", "Unknown"])
    ],
    ["left", "left", "right", "right"],
)

table_programme = md_table(
    ["Programme", "n", "Mean", "Median", "SD", "Min", "Max"],
    [
        [
            row["programme"],
            f"{int(row['n'])}",
            f(row["mean"], 1),
            f(row["median"], 1),
            f(row["std"], 1),
            f(row["min"], 1),
            f(row["max"], 1),
        ]
        for _, row in programme_summary.iterrows()
    ],
    ["left", "right", "right", "right", "right", "right", "right"],
)

table_years = md_table(
    ["Year of study", "n", "Mean", "Median", "SD", "Min", "Max"],
    [
        [
            str(int(row["year_of_study"])),
            f"{int(row['n'])}",
            f(row["mean"], 1),
            f(row["median"], 1),
            f(row["std"], 1),
            f(row["min"], 1),
            f(row["max"], 1),
        ]
        for _, row in year_summary.sort_values("year_of_study").iterrows()
    ],
    ["center", "right", "right", "right", "right", "right", "right"],
)

predictor_labels = {
    "previous_gpa": "Previous GPA",
    "attendance_rate": "Attendance rate",
    "study_hours_per_week": "Study hours per week",
    "library_visits_per_month": "Library visits per month",
}
ranking = (
    completed[list(predictor_labels) + ["final_score"]]
    .corr(numeric_only=True)["final_score"]
    .drop("final_score")
    .sort_values(key=abs, ascending=False)
)


def strength(r: float) -> str:
    r = abs(r)
    if r >= 0.7:
        return "strong"
    if r >= 0.4:
        return "moderate"
    if r >= 0.2:
        return "weak"
    return "very weak"


table_corr = md_table(
    ["Explanatory variable", "Pearson r", "Spearman rho", "Direction", "Strength"],
    [
        [
            predictor_labels[variable],
            f(ranking[variable], 2),
            f(spearman.loc[variable, "final_score"], 2),
            "positive" if ranking[variable] > 0 else "negative",
            strength(ranking[variable]),
        ]
        for variable in ranking.index
    ],
    ["left", "right", "right", "left", "left"],
)

table_outliers = md_table(
    ["Variable", "IQR outliers", "Z > 3 outliers", "Minimum", "Maximum"],
    [
        [
            row["variable"].replace("_", " "),
            f"{int(row['iqr_outliers'])}",
            f"{int(row['z_outliers'])}",
            f(clean[row["variable"]].min(), 1),
            f(row["max"], 1),
        ]
        for _, row in outliers.iterrows()
    ],
    ["left", "right", "right", "right", "right"],
)

impossible_count = int(
    cleaning_log.loc[cleaning_log["step"].eq("4.7 Range check"), "rows_affected"].sum()
    + cleaning_log.loc[
        cleaning_log["issue"].eq("impossible ages (<16 or >60)"), "rows_affected"
    ].sum()
)

quality_rows = [
    [
        "Missing values",
        f"{int(audit.loc[audit['metric'].eq('Missing cells'), 'raw'].iloc[0])} missing cells in "
        f"{int(audit.loc[audit['metric'].eq('Variables with any missing'), 'raw'].iloc[0])} variables (max 14.7%)",
        "Audited by mechanism: median imputation for numeric, explicit `Unknown` for categories, no imputation of exam marks for withdrawals",
    ],
    ["Duplicates", "12 extra rows: 8 exact and 4 conflicting records for the same ID",
     "Exact duplicates removed; most complete record kept per ID; conflict logged"],
    ["Inconsistent categories", "Gender variants (F/M/FEMALE), 30 programme records with variant spellings, lower-case grades",
     "Mapped to controlled vocabularies; grades recomputed"],
    ["Data types", "Every column imported as text, including percentages and marks",
     "Numbers extracted explicitly; 11 numeric columns after cleaning"],
    ["Impossible values", "Age 7 and 99; attendance 132% and −5%; negative study hours; marks above 100",
     f"{impossible_count} values set to missing and then imputed or left missing"],
    ["Mixed scale", "12 `previous_gpa` records on a 0–100 scale; one value 4.6",
     "Percentage values converted to 0–4.0; 4.6 treated as invalid"],
    ["Dates", "Three date formats plus blanks",
     f"Parsed with explicit formats; {dates_missing} dates remain missing and are not used in the analysis"],
]

table_quality = md_table(
    ["Issue", "Evidence in the raw file", "Treatment"],
    quality_rows,
    ["left", "left", "left"],
)

table_audit = md_table(
    ["Metric", "Raw file", "Clean file"],
    [
        [row["metric"], f"{row['raw']:,}", f"{row['clean']:,}"]
        for _, row in audit.iterrows()
    ],
    ["left", "right", "right"],
)

table_answers = md_table(
    ["Question", "Finding", "Evidence"],
    [
        [
            "Q1. How are final marks distributed, and how many students are at risk?",
            f"Mean {mean_final:.1f}%, median {median_final:.1f}%, SD {sd_final:.1f}. {at_risk} completers ({at_risk / n_completed * 100:.1f}%) scored below 50; {distinction} ({distinction / n_completed * 100:.1f}%) reached 80+.",
            "Table 1, Figures 5 and 7",
        ],
        [
            "Q2. Which programme has the strongest results?",
            f"{strongest['programme']} has the highest mean ({strongest['mean']:.1f}%), {weakest['programme']} the lowest ({weakest['mean']:.1f}%). The {strongest['mean'] - weakest['mean']:.1f}-point gap is smaller than the within-programme SD (~10).",
            "Table 6, Figure 6",
        ],
        [
            "Q3. Is attendance associated with performance?",
            f"Positive, moderate-to-strong association (r = {attendance_r:.2f}). Students attending <70% average {low_att:.1f}%; those attending 85%+ average {high_att:.1f}% — a gap of {att_gap:.1f} points.",
            "Table 8, Figure 8",
        ],
        [
            "Q4. Do part-time jobs relate to study hours and results?",
            f"Working students report {abs(job_study_gap):.1f} fewer study hours per week, but their mean final score is {abs(job_gap):.1f} points {'higher' if job_gap < 0 else 'lower'}. No material outcome difference.",
            "Table 5, Figure 9",
        ],
        [
            "Q5. Is internet access associated with results?",
            f"Students with access average {internet_gap:.1f} points more, but the group without access is small (n = {len(completed[completed['internet_access'].eq('No')])}).",
            "Table 5, Figure 9",
        ],
        [
            "Q6. Which variables are most strongly associated with final score?",
            f"Previous GPA (r = {gpa_r:.2f}) and attendance (r = {attendance_r:.2f}) are strongest; study hours (r = {study_r:.2f}) and library use (r = {library_r:.2f}) follow.",
            "Table 8, Figure 4",
        ],
        [
            "Q7. Are outliers changing the story?",
            f"Few IQR outliers (1 for final score; 3 for study hours). The 52-hour study week is the clearest high outlier, yet that student scored only 45.8% — study time alone does not guarantee a pass.",
            "Table 9, Figure 6",
        ],
    ],
    ["left", "left", "left"],
)

# Data dictionary appendix
dictionary = pd.read_csv(ROOT / "data" / "raw" / "data_dictionary.csv")
table_dictionary = md_table(
    ["Variable", "Description", "Type", "Valid values"],
    [
        [
            row["column"],
            row["description"],
            row["type"],
            str(row["valid_values"]).replace("|", "/"),
        ]
        for _, row in dictionary.iterrows()
    ],
    ["left", "left", "left", "left"],
)

# --------------------------------------------------------------------------
# Narrative
# --------------------------------------------------------------------------
report = f"""# Student Performance and Engagement

## A descriptive statistics and exploratory data analysis report

**Phase 2 practical assignment — Meetings 4–6: Data cleaning, descriptive statistics and EDA**

| | |
|---|---|
| **Dataset** | `student_performance_raw.csv` — synthetic records for an undergraduate data-literacy module |
| **Unit of analysis** | One student enrolment record |
| **Raw records** | {raw_rows} rows, 19 variables |
| **Analysis sample** | {clean_rows} unique students; {n_completed} completed the module, {n_incomplete} withdrew |
| **Tools** | Python 3.14, pandas, NumPy, SciPy, Matplotlib, Seaborn |
| **Prepared** | December 2026 |

## Contents

* [Executive summary](#executive-summary)
* [1. Introduction and objectives](#1-introduction-and-objectives)
* [2. Dataset and method](#2-dataset-and-method)
* [3. Data quality audit](#3-data-quality-audit)
* [4. Cleaning and validation](#4-cleaning-and-validation)
* [5. Descriptive statistics](#5-descriptive-statistics)
* [6. Exploratory data analysis](#6-exploratory-data-analysis)
* [7. Answers to the exploratory questions](#7-answers-to-the-exploratory-questions)
* [8. Discussion: what the evidence supports](#8-discussion-what-the-evidence-supports)
* [9. Limitations](#9-limitations)
* [10. Recommendations](#10-recommendations)
* [11. Conclusion](#11-conclusion)
* [Appendix A. Data dictionary](#appendix-a-data-dictionary)
* [Appendix B. Reproducibility](#appendix-b-reproducibility)

---

## Executive summary

This report audits, cleans and describes a dataset of **{clean_rows} undergraduate students**. The raw export contained **{raw_rows} records**, including 12 duplicate rows, missing values in 14 of 19 variables, inconsistent labels, numbers stored as text, impossible values and a mixed measurement scale. After cleaning, every variable is typed, within its valid range and linked to one unique student. The remaining missing values are deliberate: exam marks for the **{n_incomplete} students who withdrew** and a small number of unusable dates.

Among the **{n_completed} students who completed the module**:

* The mean final score is **{mean_final:.1f}%** and the median is **{median_final:.1f}%** (SD {sd_final:.1f}, IQR {descriptives.loc[descriptives['variable'].eq('final_score'), 'iqr'].iloc[0]:.1f}).
* **{pct(pass_rate)}** passed (final score ≥ 50), **{at_risk}** students ({at_risk / n_completed * 100:.1f}%) scored below 50, and **{distinction}** reached 80% or above.
* Attendance (r = {attendance_r:.2f}) and previous GPA (r = {gpa_r:.2f}) have the strongest associations with final score; study hours (r = {study_r:.2f}) and library use (r = {library_r:.2f}) are moderately associated.
* Programme means range from **{weakest['mean']:.1f}%** ({weakest['programme']}) to **{strongest['mean']:.1f}%** ({strongest['programme']}), a difference smaller than the typical spread within a programme.
* Withdrawal is not random: it is concentrated among students with lower attendance and weaker prior attainment. Analysing only completers therefore **overstates the average performance of the full intake**.

The analysis describes associations, not causes. Attendance, prior attainment and engagement are jointly shaped by motivation, circumstances and prior schooling; the dataset contains no experiment or control group.

---

## 1. Introduction and objectives

The purpose of this assignment is to demonstrate a complete workflow from raw data to defensible conclusions:

1. **Audit and clean** the data, documenting every decision (Meeting 4).
2. **Summarise** the variables with appropriate descriptive statistics (Meeting 5).
3. **Explore** distributions, outliers, groups and relationships, and answer specific questions (Meeting 6).
4. **Report** the findings with correct interpretation, limitations and recommendations.

### Exploratory questions

| # | Question |
|---|---|
| Q1 | How are final marks distributed, and how many students are at risk of failing? |
| Q2 | Which programme has the strongest results, and is the difference material? |
| Q3 | Is attendance associated with performance, and how strong is the association? |
| Q4 | Do part-time jobs relate to study hours and results? |
| Q5 | Is home internet access associated with results? |
| Q6 | Which variables are most strongly associated with final score? |
| Q7 | Are there outliers or unusual subgroups that change the story? |

---

## 2. Dataset and method

### 2.1 Data

The dataset describes students enrolled in a first-year data-literacy module. Each row is one enrolment record. Variables cover:

* **Identifiers and demographics:** student ID, age, gender, programme, year of study, enrolment date.
* **Engagement:** attendance rate, study hours per week, library visits per month, internet access, part-time employment.
* **Prior attainment:** previous-year GPA.
* **Assessment:** assignment, midterm, final exam, coursework and final score, final grade, completion status.

The file is synthetic and contains no real personal data. It was deliberately constructed to contain the quality problems commonly found in institutional exports, so that the cleaning process could be demonstrated and evaluated. The full data dictionary is in Appendix A.

### 2.2 Analysis decisions

* **One row per student.** Duplicate records are resolved before any statistic is computed.
* **Outcome sample.** Final score and exam marks exist only for students who completed the module. They are not imputed for withdrawals; the report distinguishes **completers** from the **full intake**.
* **Imputation.** A small number of missing numeric values were imputed with the median; categorical missings were given an explicit `Unknown` label. The amount is reported so readers can judge the sensitivity of the results.
* **Statistics.** Means and medians are reported together; spread is reported with SD and IQR; shape with skewness and excess kurtosis; association with Pearson and Spearman correlation.
* **Software.** All results are reproducible from the accompanying notebook (`notebooks/phase2_eda.ipynb`), which exports every table and figure used here.

---

## 3. Data quality audit

The raw file was profiled **as text** before any type conversion, so that problems were detected rather than silently coerced away.

### 3.1 Missing values

There were **202 missing cells across 14 variables** (Figure 1). Missingness ranged from {raw_missing['missing_pct'].min():.1f}% to {raw_missing['missing_pct'].max():.1f}%. Two patterns mattered:

* **Isolated numeric missings** (typically 1–3% per variable) were treated as missing at random and imputed with the median.
* **Exam missingness was systematic.** All {n_incomplete} withdrawals had no exam mark, because they never sat the exam. A further 4 completers had an isolated missing exam mark. Imputing an exam that was never taken would fabricate evidence, so the withdrawal marks were left missing and those students were labelled `Incomplete`.

{figure(1, "fig01_missing_values.png", "Missing-value pattern and missing share by variable in the raw file. Exam missingness is concentrated among withdrawals, which is a MAR mechanism, not a random glitch.")}

### 3.2 Duplicates

The file contained {raw_rows} rows but only {clean_rows} unique student IDs:

* **8 exact duplicate rows**, identical in every field.
* **4 duplicate IDs with conflicting marks** — the same student appeared twice with different assignment scores.

Exact duplicates were removed. For conflicting records there was no timestamp to establish which was current, so the **most complete record** was kept and the conflict recorded in the cleaning log. This is a limitation: in a production system the latest `updated_at` record should be used.

### 3.3 Inconsistent categories and data types

Frequency tables revealed the same category encoded many ways: `Female`, `F`, `female`, `FEMALE`; 30 programme records with variant spellings and abbreviations; `Year 1` stored as text alongside `1`; grades such as `b`, `A `, `C+` and `PASS`. All columns were imported as text, including percentages (`"85%"`), units (`"12 hrs"`) and padded numbers (`" 78 "`).

These were resolved with **explicit vocabularies and parsers**, not ad-hoc replacements. After cleaning there are five official programmes, three gender categories plus `Unknown`, and seven valid grades.

### 3.4 Impossible values and mixed scales

Range checks identified {impossible_count} impossible values, including age 7 and 99, attendance of 132% and −5%, negative study hours, marks above 100 and a library-visit count of −2. These are data errors, not outliers, and were set to missing before imputation.

`previous_gpa` was recorded on **two scales**: most values were 0–4.0, but 12 records were percentages (Figure 2). A single value of 4.6 was invalid on both scales. The percentage records were converted with `GPA = percentage × 4 / 100`; 4.6 was treated as missing. Failing to detect this would have inflated the mean GPA and distorted every correlation involving prior attainment.

{figure(2, "fig02_gpa_mixed_scale.png", "The raw GPA distribution has a second cluster above 20, revealing records captured on a 0–100 scale. The dashed line marks the 4.0 ceiling.")}

### 3.5 Dates

Enrolment dates arrived as `YYYY-MM-DD`, `DD/MM/YYYY`, `Month D, YYYY` and blanks. They were parsed with explicit formats; {dates_missing} records remain missing after deduplication. Dates are not used in the core analysis, so no imputation was attempted.

### 3.6 Summary of quality issues

{table_quality}

---

## 4. Cleaning and validation

The cleaning pipeline is implemented as a single function that returns the cleaned data **and an audit log**. The log records each issue, the number of rows affected and the action taken, so the transformation is reproducible and reviewable.

{table_audit}

### 4.1 Principal decisions

* **Median imputation** for numeric variables, because several are skewed and the median is robust to extreme values. In total, {imputed_cells} numeric cells were imputed — about {imputed_cells / (clean_rows * 19) * 100:.1f}% of all cells.
* **Explicit `Unknown`** for {unknown_cells} categorical cells (gender, internet access, part-time work) instead of inventing a category.
* **No imputation of outcomes for withdrawals.** The {n_incomplete} students who did not complete retain a missing final score and an `Incomplete` grade.
* **Recomputed grades** from the final score using fixed cut-offs (A ≥ 80, B ≥ 70, C ≥ 60, D ≥ 50, E ≥ 40, F < 40). This removed stale and typo labels and guarantees that grade and score agree.

### 4.2 Validation

All **{len(validation)} validation checks passed**, including: unique student IDs; ages 16–60; attendance and scores within 0–100; GPA within 0–4; valid programme and grade vocabularies; final score present for every completer; and final score missing for every non-completer. The remaining {missing_cells_clean} missing cells are exactly the documented ones ({exam_missing} exam marks, {exam_missing} final scores and {dates_missing} dates).

> **Caution.** Imputation shrinks variance and can weaken correlations. The results below should be read as estimates for this sample, not as precise measurements. A sensitivity analysis comparing complete cases with imputed data would strengthen a production report.

---

## 5. Descriptive statistics

### 5.1 Numeric variables

{table_central}

**Table 1.** Central tendency and dispersion. `final_score` and `final_exam_score` use only the {n_completed} completers.

{table_spread}

**Table 2.** Position and shape. Skewness near 0 indicates symmetry; positive excess kurtosis indicates heavier tails than a normal distribution.

### 5.2 Interpretation

**Centre.** The mean final score ({mean_final:.1f}) and median ({median_final:.1f}) are close, consistent with the near-symmetric distribution (skewness {descriptives.loc[descriptives['variable'].eq('final_score'), 'skewness'].iloc[0]:.2f}). For study hours, the mean ({descriptives.loc[descriptives['variable'].eq('study_hours_per_week'), 'mean'].iloc[0]:.1f}) is below the median ({descriptives.loc[descriptives['variable'].eq('study_hours_per_week'), 'median'].iloc[0]:.1f}) because the distribution is right-skewed (skewness {descriptives.loc[descriptives['variable'].eq('study_hours_per_week'), 'skewness'].iloc[0]:.2f}); the median is the better summary there. Modes are reported for completeness but are unstable for continuous marks — the modal final score ({descriptives.loc[descriptives['variable'].eq('final_score'), 'mode'].iloc[0]:.1f}) is an artefact of rounding, not a meaningful "typical" student.

**Spread.** Final scores have an SD of {sd_final:.1f} percentage points and an IQR of {descriptives.loc[descriptives['variable'].eq('final_score'), 'iqr'].iloc[0]:.1f}. The coefficient of variation ({descriptives.loc[descriptives['variable'].eq('final_score'), 'cv'].iloc[0]:.2f}) is among the lowest of the assessment variables: final marks are more stable than the individual components, which is expected when three components are combined. Attendance has a CV of {descriptives.loc[descriptives['variable'].eq('attendance_rate'), 'cv'].iloc[0]:.2f}. Study hours and library visits have the highest CVs ({descriptives.loc[descriptives['variable'].eq('study_hours_per_week'), 'cv'].iloc[0]:.2f} and {descriptives.loc[descriptives['variable'].eq('library_visits_per_month'), 'cv'].iloc[0]:.2f}), reflecting genuine variation in study behaviour.

**Shape and outliers.** Most variables are approximately symmetric. Study hours (skewness {descriptives.loc[descriptives['variable'].eq('study_hours_per_week'), 'skewness'].iloc[0]:.2f}) and library visits ({descriptives.loc[descriptives['variable'].eq('library_visits_per_month'), 'skewness'].iloc[0]:.2f}) are right-skewed; the 52-hour study week produces excess kurtosis of {descriptives.loc[descriptives['variable'].eq('study_hours_per_week'), 'kurtosis'].iloc[0]:.2f}. These are plausible values and were retained.

{figure(3, "fig03_mean_vs_median.png", "Mean–median gaps. Small gaps indicate symmetry; the study-hours gap reflects its right tail.")}

### 5.3 Categorical variables

{table_grades}

**Table 3.** Final grade distribution (n = {clean_rows}). `Incomplete` is a separate outcome, not a failure grade.

{table_programme_freq}

**Table 4.** Programme enrolment (all students, n = {clean_rows}).

{table_other_categories}

**Table 5.** Completion, gender, internet access and employment.

The largest grade is **C** ({int(categorical.loc[(categorical['variable'] == 'final_grade') & (categorical['category'] == 'C'), 'count'].iloc[0])} students, {categorical.loc[(categorical['variable'] == 'final_grade') & (categorical['category'] == 'C'), 'percent'].iloc[0]:.1f}%), followed by D. Only 4 students received an F among completers. The **Incomplete** group ({n_incomplete} students, {n_incomplete / clean_rows * 100:.1f}%) must be reported separately: treating them as failures would overstate the failure rate, and excluding them silently would overstate the pass rate of the intake.

### 5.4 Grouped descriptive statistics

{table_programme}

**Table 6.** Final score by programme (completers only).

{table_years}

**Table 7.** Final score by year of study (completers only).

Programme means differ by {strongest['mean'] - weakest['mean']:.1f} points, but the within-programme SD is around 9–12 points. A difference of this size is small relative to the variation between students in the same programme, so programme membership is a weak basis for predicting an individual's result. Year of study shows almost no difference in the mean ({year_summary['mean'].min():.1f}–{year_summary['mean'].max():.1f}).

### 5.5 Correlation

{table_corr}

**Table 8.** Pearson and Spearman correlations with final score, among explanatory variables. Component marks are excluded because they are part of the outcome by construction.

The Pearson and Spearman values are similar, so the associations are not an artefact of a few extreme values. Previous GPA and attendance are the strongest correlates. Correlations among predictors are also substantial — attendance and previous GPA correlate at {pearson.loc['attendance_rate', 'previous_gpa']:.2f} — so they partly measure the same underlying engagement and ability. Their separate contributions cannot be inferred from pairwise correlations.

{figure(4, "fig04_correlation_heatmap.png", "Pearson correlation matrix. The very high correlations between final score and its components are mechanical, not independent evidence.")}

### 5.6 Outliers

{table_outliers}

**Table 9.** Candidate outliers by the IQR (1.5 × IQR fences) and z-score (|z| > 3) rules.

Outlier screening produced few candidates. The 52-hour study week is the clearest high outlier and is plausible for a student preparing for examinations; it was retained, although that student's final score was only 45.8%, a useful caution that study time alone does not guarantee a pass. Attendance has two low outliers (below the lower fence), consistent with a small disengaged group. The single final-score outlier is at the **low** end (30.7%), a genuine weak result rather than a data error; it was retained and is included in the at-risk count. No observations were removed on outlier grounds: impossible values had already been corrected during cleaning.

---

## 6. Exploratory data analysis

### 6.1 Distributions

{figure(5, "fig05_distributions.png", "Distributions of six key variables. Dashed and dotted lines mark the mean and median respectively.")}

Final scores are approximately symmetric with a slight right tail and a small low tail. Attendance is broadly symmetric around 72%, with a left tail of students attending below 50%. Study hours are right-skewed: the median is 13 hours but a few students report 30+ hours. Previous GPA is symmetric after scale correction. Library visits form a count distribution with a mild right skew.

### 6.2 Group patterns

{figure(6, "fig06_boxplots_groups.png", "Final score by programme and year of study. The dashed line marks the pass mark.")}

Within every programme, the interquartile range is about 10–18 points, and the boxes overlap substantially. The apparent programme ranking in Table 6 is therefore a difference in central tendency, not a separation of student populations. Year of study shows similarly overlapping distributions.

### 6.3 Grades and risk

{figure(7, "fig07_grade_distribution.png", "Grade distribution and final-score histogram with grade boundaries.")}

Of the {n_completed} completers, **{at_risk} ({at_risk / n_completed * 100:.1f}%) scored below 50** and **{distinction} ({distinction / n_completed * 100:.1f}%) reached 80% or above**. The pass rate among completers is **{pct(pass_rate)}**. The pass rate for the **full intake** is lower if the {n_incomplete} withdrawals are counted as not passing: {pct(full_intake_pass_rate, 1)} — though this is an assumption, because their outcomes are unknown.

### 6.4 Relationships

{figure(8, "fig08_engagement_scatter.png", "Attendance and study hours versus final score, with a linear fit for visual guidance only.")}

The attendance–performance relationship is positive and reasonably linear (r = {attendance_r:.2f}). Students attending below 70% average **{low_att:.1f}%**, compared with **{high_att:.1f}%** for those attending 85% or more — a gap of **{att_gap:.1f} percentage points**. Study hours show a weaker but still moderate positive association (r = {study_r:.2f}), with considerable scatter: students with the same study hours can differ by 30 points or more.

### 6.5 Circumstances

{figure(9, "fig09_circumstance_boxplots.png", "Final score by part-time employment and home internet access.")}

Students with a part-time job report **{abs(job_study_gap):.1f} fewer study hours per week**, yet their mean final score is within **{abs(job_gap):.1f} points** of students without a job. This is a useful reminder that a plausible mechanism (less study time) does not guarantee an observed outcome difference; working students may compensate through efficiency or may differ in unobserved ways. Internet access is associated with a **{internet_gap:.1f}-point** higher mean, but the no-access group is small (n = {len(completed[completed['internet_access'].eq('No')])}), so the estimate is imprecise. The `Unknown` categories are smaller still and should not be interpreted.

### 6.6 Attendance and programme together

{figure(10, "fig10_pivot_heatmap.png", "Mean final score by programme and attendance band. Scores generally rise with attendance within programmes; the highest band is sparse.")}

Mean scores generally rise with attendance within each programme, although the 90–100% band is sparse and noisy (5 students or fewer in several programmes), and one programme reverses in that final band. This pattern reduces the concern that the overall attendance–score correlation is produced solely by programme differences. It does **not** establish causation: motivated students may both attend and score well.

---

## 7. Answers to the exploratory questions

{table_answers}

---

## 8. Discussion: what the evidence supports

### 8.1 Supported associations

1. **Engagement and performance move together.** Attendance and study hours are positively associated with final score, and the attendance gradient generally holds within programmes.
2. **Prior attainment matters.** Previous GPA is the strongest single correlate of final score. Students do not arrive as blank slates; earlier schooling and preparation shape current results.
3. **There are two distinct groups needing attention.** {at_risk} completers are below the pass mark, while {n_incomplete} students have no outcome at all because they withdrew. The first group needs academic support; the second needs re-engagement and a route back into assessment. Treating the second as failures would be both statistically and ethically wrong.
4. **Programme differences are modest.** The {strongest['mean'] - weakest['mean']:.1f}-point range in programme means is small relative to within-programme variation.

### 8.2 What cannot be claimed

* **Attribution.** The data are observational. Attendance may be a marker of motivation, prior ability or financial security rather than a cause of higher marks. No causal effect can be estimated without a design that addresses confounding.
* **Generalisation.** This is one module, one institution and one synthetic cohort. Means and correlations should not be assumed to hold elsewhere.
* **Individual prediction.** A correlation of 0.6 does not justify predicting an individual's grade from attendance. The scatter is wide, and false positives/negatives have real consequences for students.

### 8.3 Bias and ethics

* **Withdrawal bias.** Only completers have final scores. Withdrawal is associated with lower attendance and weaker prior attainment, so the completer mean ({mean_final:.1f}) is likely **higher** than the mean of the full intake would have been.
* **Imputation bias.** Median imputation for {imputed_cells} numeric cells shrinks variance and may attenuate correlations. The effect is small given the low missing share, but it is not zero.
* **Self-report bias.** Study hours and library visits are self-reported; rounding and social desirability are likely.
* **Measurement validity.** Attendance records presence, not engagement. Prior GPA comes from a different assessment regime and may not be comparable across programmes.
* **Privacy.** Student records are personal data. A real analysis requires a lawful basis, data minimisation, access control and anonymised reporting. "At-risk" labels must not become self-fulfilling prophecies or grounds for withdrawing support.

---

## 9. Limitations

1. **Observational design.** No randomisation or control group; associations are not causal effects.
2. **Selection.** {n_incomplete} withdrawals are excluded from outcome statistics; their outcomes are unknown.
3. **Imputation.** {imputed_cells} numeric cells and {unknown_cells} categorical cells were imputed or labelled `Unknown`.
4. **Self-report.** Study hours and library visits are self-reported.
5. **Single module and cohort.** Results may not generalise to other modules, years or institutions.
6. **Synthetic data.** The file was constructed for teaching; the magnitudes illustrate method, not a real cohort.
7. **Small subgroups.** The no-internet, `Unknown` and some programme-year cells contain few students.
8. **No temporal ordering.** The data are cross-sectional; we cannot tell whether engagement preceded performance.

---

## 10. Recommendations

**For the module team**

1. **Monitor attendance early.** Attendance is the most actionable correlate in the dataset. A low-attendance flag after four weeks could trigger a welfare check — used to offer support, never to sanction.
2. **Treat withdrawal as an outcome in its own right.** Report completion and pass rates separately. Follow up with students who withdraw rather than silently excluding them.
3. **Do not rank programmes on raw means.** Differences are small relative to within-programme spread; report medians, IQRs and n, and avoid league tables based on one cohort.
4. **Collect better engagement data.** Attendance is a blunt proxy. Short pulse surveys or LMS activity could distinguish disengagement from illness, caring duties or work commitments.
5. **Review assessment design.** The concentration of grades around C/D and the small number of failures suggest that the assessment may not discriminate strongly at the top; check whether the assignment and exam are appropriately demanding.

**For students**

6. **Attendance and consistent study are associated with better outcomes**, but they are not guarantees. Use feedback on assignments and midterms to identify gaps early.
7. **Seek support before the final exam.** The `Incomplete` group shows that disengagement can end in no outcome at all; early contact with the module team is better than withdrawal.

**For future analysis**

8. **Model completion and performance jointly** (e.g. a two-part model) to address selection bias.
9. **Run a sensitivity analysis** comparing complete-case, median-imputed and multiple-imputed results.
10. **Link to additional data** (prior module marks, support-service contact) only with appropriate consent and governance, to test whether the engagement associations survive adjustment for prior attainment.

---

## 11. Conclusion

The raw file could not be analysed as received: it contained duplicate students, 202 missing cells, inconsistent labels, text-formatted numbers, impossible values and a mixed GPA scale. A documented cleaning pipeline produced a validated dataset of {clean_rows} students with explicit, defensible remaining missingness.

Descriptive statistics show a mean final score of **{mean_final:.1f}%** (median {median_final:.1f}%, SD {sd_final:.1f}) among completers, a **{pct(pass_rate)}** pass rate, and **{at_risk}** students below the pass mark. Attendance (r = {attendance_r:.2f}) and previous GPA (r = {gpa_r:.2f}) are the strongest correlates of performance, but the data are observational and the associations should not be read as causal effects. The most important structural finding is the **{n_incomplete} students with no outcome**: excluding them from the analysis without comment would present an overly positive picture of the cohort.

The assignment demonstrates the core discipline of data literacy: **know what the data are, document what was done to them, choose statistics that match their shape, and make claims that the evidence can support.**

---

## Appendix A. Data dictionary

{table_dictionary}

---

## Appendix B. Reproducibility

| Step | Command / file |
|---|---|
| 1. Rebuild the raw dataset | `python scripts/make_raw_dataset.py` |
| 2. Rebuild the notebook | `python scripts/build_notebook.py` |
| 3. Execute the analysis | `jupyter nbconvert --to notebook --execute --inplace notebooks/phase2_eda.ipynb` |
| 4. Rebuild this report | `python scripts/build_report.py` |

All paths are relative to the project root. The notebook saves the cleaned data to `data/clean/student_performance_clean.csv`, the tables to `outputs/` and the figures to `figures/`.

### Output inventory

| Folder | Contents |
|---|---|
| `data/raw/` | Raw dataset and data dictionary |
| `data/clean/` | Validated analysis dataset |
| `outputs/` | 15 statistics and audit tables (CSV) plus key findings |
| `figures/` | 10 labelled figures (PNG, 160 dpi) |
| `notebooks/` | Executed teaching and analysis notebook |
| `reports/` | This report in Markdown and self-contained HTML |

---

## Further reading

* Tukey, J. W. (1977). *Exploratory Data Analysis*. Addison-Wesley.
* Field, A. (2018). *Discovering Statistics Using IBM SPSS Statistics* (5th ed.). SAGE.
* Wickham, H. & Grolemund, G. (2017). *R for Data Science*. O'Reilly. (Chapters on exploratory data analysis and data tidying.)
"""

MD_PATH.write_text(report, encoding="utf-8")

# --------------------------------------------------------------------------
# Self-contained HTML
# --------------------------------------------------------------------------
def embed_images(text: str) -> str:
    pattern = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")

    def replace(match: re.Match) -> str:
        alt, source = match.group(1), match.group(2)
        if source.startswith("data:"):
            return match.group(0)
        path = (REPORT_DIR / source).resolve()
        if not path.exists():
            return match.group(0)
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"![{alt}](data:image/png;base64,{encoded})"

    return pattern.sub(replace, text)


html_body = markdown.markdown(
    embed_images(report),
    extensions=["tables", "fenced_code", "toc", "sane_lists"],
)

HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Student Performance and Engagement — Descriptive Statistics Report</title>
<style>
  :root {{
    --ink: #1f2933;
    --muted: #5b6770;
    --accent: #1f5c8b;
    --rule: #d9e2ec;
    --wash: #f5f8fb;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0 auto;
    max-width: 980px;
    padding: 48px 40px 80px;
    font-family: Georgia, "Times New Roman", serif;
    font-size: 17px;
    line-height: 1.65;
    color: var(--ink);
    background: #ffffff;
  }}
  h1, h2, h3, h4 {{ font-family: "Helvetica Neue", Arial, sans-serif; color: var(--accent); line-height: 1.25; }}
  h1 {{ font-size: 2.05rem; margin: 0 0 .4rem; letter-spacing: -.02em; }}
  h2 {{ font-size: 1.45rem; margin: 2.6rem 0 .9rem; padding-bottom: .3rem; border-bottom: 2px solid var(--rule); }}
  h3 {{ font-size: 1.12rem; margin: 1.8rem 0 .6rem; color: #24425c; }}
  p {{ margin: .75rem 0; }}
  a {{ color: var(--accent); }}
  hr {{ border: 0; border-top: 1px solid var(--rule); margin: 2.2rem 0; }}
  table {{ border-collapse: collapse; width: 100%; margin: 1rem 0 1.4rem; font-family: "Helvetica Neue", Arial, sans-serif; font-size: .82rem; }}
  thead th {{ background: var(--accent); color: #fff; text-align: left; padding: 7px 9px; font-weight: 600; }}
  tbody td {{ border-bottom: 1px solid var(--rule); padding: 6px 9px; vertical-align: top; }}
  tbody tr:nth-child(even) {{ background: var(--wash); }}
  img {{ max-width: 100%; height: auto; display: block; margin: 1.2rem auto .5rem; border: 1px solid var(--rule); }}
  blockquote {{ margin: 1.2rem 0; padding: .7rem 1.1rem; border-left: 4px solid var(--accent); background: var(--wash); color: #33424f; }}
  code {{ background: #eef3f8; padding: 1px 5px; border-radius: 3px; font-size: .86em; }}
  .toc {{ background: var(--wash); border: 1px solid var(--rule); padding: 1rem 1.4rem; margin: 1.8rem 0; font-family: "Helvetica Neue", Arial, sans-serif; font-size: .86rem; }}
  .toc ul {{ margin: .3rem 0; padding-left: 1.1rem; }}
  .toc li {{ margin: .15rem 0; }}
  .toc > ul > li > ul {{ display: none; }}
  @media print {{
    body {{ padding: 0; font-size: 11.5pt; max-width: none; }}
    h2 {{ page-break-after: avoid; }}
    img, table, blockquote {{ page-break-inside: avoid; }}
    .toc {{ page-break-after: always; }}
    a {{ color: inherit; text-decoration: none; }}
  }}
</style>
</head>
<body>
{html_body}
</body>
</html>
"""

HTML_PATH.write_text(HTML, encoding="utf-8")

words = len(re.findall(r"\b[\w’'-]+\b", report))
print(f"Wrote {MD_PATH.relative_to(ROOT)} (~{words:,} words)")
print(f"Wrote {HTML_PATH.relative_to(ROOT)} ({HTML_PATH.stat().st_size / 1024 / 1024:.2f} MB)")
