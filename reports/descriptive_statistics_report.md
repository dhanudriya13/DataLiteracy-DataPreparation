# Student Performance and Engagement

## A descriptive statistics and exploratory data analysis report

**Phase 2 practical assignment — Meetings 4–6: Data cleaning, descriptive statistics and EDA**

| | |
|---|---|
| **Dataset** | `student_performance_raw.csv` — synthetic records for an undergraduate data-literacy module |
| **Unit of analysis** | One student enrolment record |
| **Raw records** | 332 rows, 19 variables |
| **Analysis sample** | 320 unique students; 273 completed the module, 47 withdrew |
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

This report audits, cleans and describes a dataset of **320 undergraduate students**. The raw export contained **332 records**, including 12 duplicate rows, missing values in 14 of 19 variables, inconsistent labels, numbers stored as text, impossible values and a mixed measurement scale. After cleaning, every variable is typed, within its valid range and linked to one unique student. The remaining missing values are deliberate: exam marks for the **47 students who withdrew** and a small number of unusable dates.

Among the **273 students who completed the module**:

* The mean final score is **64.2%** and the median is **63.4%** (SD 11.1, IQR 15.0).
* **90.5%** passed (final score ≥ 50), **26** students (9.5%) scored below 50, and **22** reached 80% or above.
* Attendance (r = 0.59) and previous GPA (r = 0.61) have the strongest associations with final score; study hours (r = 0.49) and library use (r = 0.42) are moderately associated.
* Programme means range from **61.7%** (BA Communication) to **66.8%** (BSc Computer Science), a difference smaller than the typical spread within a programme.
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

There were **202 missing cells across 14 variables** (Figure 1). Missingness ranged from 0.9% to 15.4%. Two patterns mattered:

* **Isolated numeric missings** (typically 1–3% per variable) were treated as missing at random and imputed with the median.
* **Exam missingness was systematic.** All 47 withdrawals had no exam mark, because they never sat the exam. A further 4 completers had an isolated missing exam mark. Imputing an exam that was never taken would fabricate evidence, so the withdrawal marks were left missing and those students were labelled `Incomplete`.

![Figure 1](../figures/fig01_missing_values.png)

**Figure 1.** Missing-value pattern and missing share by variable in the raw file. Exam missingness is concentrated among withdrawals, which is a MAR mechanism, not a random glitch.


### 3.2 Duplicates

The file contained 332 rows but only 320 unique student IDs:

* **8 exact duplicate rows**, identical in every field.
* **4 duplicate IDs with conflicting marks** — the same student appeared twice with different assignment scores.

Exact duplicates were removed. For conflicting records there was no timestamp to establish which was current, so the **most complete record** was kept and the conflict recorded in the cleaning log. This is a limitation: in a production system the latest `updated_at` record should be used.

### 3.3 Inconsistent categories and data types

Frequency tables revealed the same category encoded many ways: `Female`, `F`, `female`, `FEMALE`; 30 programme records with variant spellings and abbreviations; `Year 1` stored as text alongside `1`; grades such as `b`, `A `, `C+` and `PASS`. All columns were imported as text, including percentages (`"85%"`), units (`"12 hrs"`) and padded numbers (`" 78 "`).

These were resolved with **explicit vocabularies and parsers**, not ad-hoc replacements. After cleaning there are five official programmes, three gender categories plus `Unknown`, and seven valid grades.

### 3.4 Impossible values and mixed scales

Range checks identified 12 impossible values, including age 7 and 99, attendance of 132% and −5%, negative study hours, marks above 100 and a library-visit count of −2. These are data errors, not outliers, and were set to missing before imputation.

`previous_gpa` was recorded on **two scales**: most values were 0–4.0, but 12 records were percentages (Figure 2). A single value of 4.6 was invalid on both scales. The percentage records were converted with `GPA = percentage × 4 / 100`; 4.6 was treated as missing. Failing to detect this would have inflated the mean GPA and distorted every correlation involving prior attainment.

![Figure 2](../figures/fig02_gpa_mixed_scale.png)

**Figure 2.** The raw GPA distribution has a second cluster above 20, revealing records captured on a 0–100 scale. The dashed line marks the 4.0 ceiling.


### 3.5 Dates

Enrolment dates arrived as `YYYY-MM-DD`, `DD/MM/YYYY`, `Month D, YYYY` and blanks. They were parsed with explicit formats; 36 records remain missing after deduplication. Dates are not used in the core analysis, so no imputation was attempted.

### 3.6 Summary of quality issues

| Issue | Evidence in the raw file | Treatment |
| :--- | :--- | :--- |
| Missing values | 202 missing cells in 14 variables (max 14.7%) | Audited by mechanism: median imputation for numeric, explicit `Unknown` for categories, no imputation of exam marks for withdrawals |
| Duplicates | 12 extra rows: 8 exact and 4 conflicting records for the same ID | Exact duplicates removed; most complete record kept per ID; conflict logged |
| Inconsistent categories | Gender variants (F/M/FEMALE), 30 programme records with variant spellings, lower-case grades | Mapped to controlled vocabularies; grades recomputed |
| Data types | Every column imported as text, including percentages and marks | Numbers extracted explicitly; 11 numeric columns after cleaning |
| Impossible values | Age 7 and 99; attendance 132% and −5%; negative study hours; marks above 100 | 12 values set to missing and then imputed or left missing |
| Mixed scale | 12 `previous_gpa` records on a 0–100 scale; one value 4.6 | Percentage values converted to 0–4.0; 4.6 treated as invalid |
| Dates | Three date formats plus blanks | Parsed with explicit formats; 36 dates remain missing and are not used in the analysis |

---

## 4. Cleaning and validation

The cleaning pipeline is implemented as a single function that returns the cleaned data **and an audit log**. The log records each issue, the number of rows affected and the action taken, so the transformation is reproducible and reviewable.

| Metric | Raw file | Clean file |
| :--- | ---: | ---: |
| Rows | 332 | 320 |
| Unique student IDs | 320 | 320 |
| Columns | 19 | 19 |
| Duplicate rows (by ID) | 12 | 0 |
| Missing cells | 202 | 130 |
| Variables with any missing | 14 | 3 |
| Numeric-typed columns | 0 | 11 |

### 4.1 Principal decisions

* **Median imputation** for numeric variables, because several are skewed and the median is robust to extreme values. In total, 60 numeric cells were imputed — about 1.0% of all cells.
* **Explicit `Unknown`** for 15 categorical cells (gender, internet access, part-time work) instead of inventing a category.
* **No imputation of outcomes for withdrawals.** The 47 students who did not complete retain a missing final score and an `Incomplete` grade.
* **Recomputed grades** from the final score using fixed cut-offs (A ≥ 80, B ≥ 70, C ≥ 60, D ≥ 50, E ≥ 40, F < 40). This removed stale and typo labels and guarantees that grade and score agree.

### 4.2 Validation

All **15 validation checks passed**, including: unique student IDs; ages 16–60; attendance and scores within 0–100; GPA within 0–4; valid programme and grade vocabularies; final score present for every completer; and final score missing for every non-completer. The remaining 130 missing cells are exactly the documented ones (47 exam marks, 47 final scores and 36 dates).

> **Caution.** Imputation shrinks variance and can weaken correlations. The results below should be read as estimates for this sample, not as precise measurements. A sensitivity analysis comparing complete cases with imputed data would strengthen a production report.

---

## 5. Descriptive statistics

### 5.1 Numeric variables

| Variable | n | Missing | Mean | Median | Mode | SD | Variance | CV |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| age | 320 | 0.0% | 19.89 | 20.00 | 20.00 | 1.82 | 3.31 | 0.09 |
| attendance rate | 320 | 0.0% | 72.36 | 72.00 | 72.00 | 11.13 | 123.82 | 0.15 |
| study hours per week | 320 | 0.0% | 12.61 | 13.00 | 13.00 | 6.94 | 48.15 | 0.55 |
| previous gpa | 320 | 0.0% | 2.69 | 2.67 | 2.32 | 0.53 | 0.28 | 0.20 |
| assignment score | 320 | 0.0% | 66.41 | 66.00 | 66.00 | 11.56 | 133.56 | 0.17 |
| midterm score | 320 | 0.0% | 62.12 | 62.00 | 58.00 | 13.06 | 170.68 | 0.21 |
| final exam score | 273 | 14.7% | 62.82 | 63.00 | 64.00 | 14.33 | 205.39 | 0.23 |
| final score | 273 | 14.7% | 64.19 | 63.40 | 55.50 | 11.08 | 122.71 | 0.17 |
| library visits per month | 320 | 0.0% | 5.83 | 6.00 | 6.00 | 3.29 | 10.80 | 0.56 |

**Table 1.** Central tendency and dispersion. `final_score` and `final_exam_score` use only the 273 completers.

| Variable | Min | Q1 | Q3 | Max | IQR | Skewness | Excess kurtosis |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| age | 17.0 | 18.8 | 21.0 | 24.0 | 2.2 | 0.09 | -0.78 |
| attendance rate | 39.0 | 65.0 | 79.0 | 100.0 | 14.0 | -0.03 | -0.00 |
| study hours per week | 1.0 | 8.0 | 17.0 | 52.0 | 9.0 | 0.67 | 2.53 |
| previous gpa | 1.2 | 2.4 | 3.0 | 4.0 | 0.7 | 0.04 | 0.13 |
| assignment score | 28.0 | 58.8 | 75.0 | 99.0 | 16.2 | 0.03 | -0.09 |
| midterm score | 24.0 | 53.0 | 72.0 | 100.0 | 19.0 | 0.07 | -0.30 |
| final exam score | 21.0 | 52.0 | 73.0 | 100.0 | 21.0 | 0.13 | -0.31 |
| final score | 30.7 | 56.5 | 71.5 | 92.4 | 15.0 | 0.14 | -0.07 |
| library visits per month | 0.0 | 4.0 | 8.0 | 18.0 | 4.0 | 0.41 | 0.59 |

**Table 2.** Position and shape. Skewness near 0 indicates symmetry; positive excess kurtosis indicates heavier tails than a normal distribution.

### 5.2 Interpretation

**Centre.** The mean final score (64.2) and median (63.4) are close, consistent with the near-symmetric distribution (skewness 0.14). For study hours, the mean (12.6) is below the median (13.0) because the distribution is right-skewed (skewness 0.67); the median is the better summary there. Modes are reported for completeness but are unstable for continuous marks — the modal final score (55.5) is an artefact of rounding, not a meaningful "typical" student.

**Spread.** Final scores have an SD of 11.1 percentage points and an IQR of 15.0. The coefficient of variation (0.17) is among the lowest of the assessment variables: final marks are more stable than the individual components, which is expected when three components are combined. Attendance has a CV of 0.15. Study hours and library visits have the highest CVs (0.55 and 0.56), reflecting genuine variation in study behaviour.

**Shape and outliers.** Most variables are approximately symmetric. Study hours (skewness 0.67) and library visits (0.41) are right-skewed; the 52-hour study week produces excess kurtosis of 2.53. These are plausible values and were retained.

![Figure 3](../figures/fig03_mean_vs_median.png)

**Figure 3.** Mean–median gaps. Small gaps indicate symmetry; the study-hours gap reflects its right tail.


### 5.3 Categorical variables

| Final grade | Students | Share |
| :--- | ---: | ---: |
| A | 22 | 6.9% |
| B | 57 | 17.8% |
| C | 92 | 28.7% |
| D | 76 | 23.8% |
| E | 22 | 6.9% |
| F | 4 | 1.2% |
| Incomplete | 47 | 14.7% |

**Table 3.** Final grade distribution (n = 320). `Incomplete` is a separate outcome, not a failure grade.

| Programme | Students | Share |
| :--- | ---: | ---: |
| BSc Computer Science | 89 | 27.8% |
| BBA | 76 | 23.8% |
| BSc Statistics | 55 | 17.2% |
| BSc Information Systems | 51 | 15.9% |
| BA Communication | 49 | 15.3% |

**Table 4.** Programme enrolment (all students, n = 320).

| Variable | Category | Students | Share |
| :--- | :--- | ---: | ---: |
| Course completion | Yes | 273 | 85.3% |
| Course completion | No | 47 | 14.7% |
| Gender | Female | 165 | 51.6% |
| Gender | Male | 137 | 42.8% |
| Gender | Other | 9 | 2.8% |
| Gender | Unknown | 9 | 2.8% |
| Internet access | Yes | 272 | 85.0% |
| Internet access | No | 45 | 14.1% |
| Internet access | Unknown | 3 | 0.9% |
| Part-time job | Yes | 112 | 35.0% |
| Part-time job | No | 205 | 64.1% |
| Part-time job | Unknown | 3 | 0.9% |

**Table 5.** Completion, gender, internet access and employment.

The largest grade is **C** (92 students, 28.7%), followed by D. Only 4 students received an F among completers. The **Incomplete** group (47 students, 14.7%) must be reported separately: treating them as failures would overstate the failure rate, and excluding them silently would overstate the pass rate of the intake.

### 5.4 Grouped descriptive statistics

| Programme | n | Mean | Median | SD | Min | Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BSc Computer Science | 77 | 66.8 | 65.0 | 11.8 | 39.0 | 92.4 |
| BSc Statistics | 50 | 64.2 | 64.0 | 9.4 | 36.3 | 91.2 |
| BBA | 63 | 63.6 | 62.0 | 11.7 | 37.3 | 89.7 |
| BSc Information Systems | 41 | 62.9 | 62.3 | 11.9 | 30.7 | 83.3 |
| BA Communication | 42 | 61.7 | 60.4 | 9.2 | 41.7 | 79.3 |

**Table 6.** Final score by programme (completers only).

| Year of study | n | Mean | Median | SD | Min | Max |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 71 | 64.1 | 63.5 | 12.0 | 30.7 | 89.7 |
| 2 | 75 | 64.7 | 63.7 | 9.9 | 36.3 | 90.0 |
| 3 | 78 | 64.2 | 63.6 | 11.1 | 37.3 | 92.4 |
| 4 | 49 | 63.6 | 61.9 | 11.6 | 45.3 | 87.0 |

**Table 7.** Final score by year of study (completers only).

Programme means differ by 5.1 points, but the within-programme SD is around 9–12 points. A difference of this size is small relative to the variation between students in the same programme, so programme membership is a weak basis for predicting an individual's result. Year of study shows almost no difference in the mean (63.6–64.7).

### 5.5 Correlation

| Explanatory variable | Pearson r | Spearman rho | Direction | Strength |
| :--- | ---: | ---: | :--- | :--- |
| Previous GPA | 0.61 | 0.58 | positive | moderate |
| Attendance rate | 0.59 | 0.58 | positive | moderate |
| Study hours per week | 0.49 | 0.55 | positive | moderate |
| Library visits per month | 0.42 | 0.41 | positive | moderate |

**Table 8.** Pearson and Spearman correlations with final score, among explanatory variables. Component marks are excluded because they are part of the outcome by construction.

The Pearson and Spearman values are similar, so the associations are not an artefact of a few extreme values. Previous GPA and attendance are the strongest correlates. Correlations among predictors are also substantial — attendance and previous GPA correlate at 0.55 — so they partly measure the same underlying engagement and ability. Their separate contributions cannot be inferred from pairwise correlations.

![Figure 4](../figures/fig04_correlation_heatmap.png)

**Figure 4.** Pearson correlation matrix. The very high correlations between final score and its components are mechanical, not independent evidence.


### 5.6 Outliers

| Variable | IQR outliers | Z > 3 outliers | Minimum | Maximum |
| :--- | ---: | ---: | ---: | ---: |
| age | 0 | 0 | 17.0 | 24.0 |
| attendance rate | 2 | 0 | 39.0 | 100.0 |
| study hours per week | 3 | 1 | 1.0 | 52.0 |
| previous gpa | 4 | 0 | 1.2 | 4.0 |
| assignment score | 1 | 1 | 28.0 | 99.0 |
| midterm score | 1 | 0 | 24.0 | 100.0 |
| final exam score | 0 | 0 | 21.0 | 100.0 |
| final score | 1 | 1 | 30.7 | 92.4 |
| library visits per month | 4 | 4 | 0.0 | 18.0 |

**Table 9.** Candidate outliers by the IQR (1.5 × IQR fences) and z-score (|z| > 3) rules.

Outlier screening produced few candidates. The 52-hour study week is the clearest high outlier and is plausible for a student preparing for examinations; it was retained, although that student's final score was only 45.8%, a useful caution that study time alone does not guarantee a pass. Attendance has two low outliers (below the lower fence), consistent with a small disengaged group. The single final-score outlier is at the **low** end (30.7%), a genuine weak result rather than a data error; it was retained and is included in the at-risk count. No observations were removed on outlier grounds: impossible values had already been corrected during cleaning.

---

## 6. Exploratory data analysis

### 6.1 Distributions

![Figure 5](../figures/fig05_distributions.png)

**Figure 5.** Distributions of six key variables. Dashed and dotted lines mark the mean and median respectively.


Final scores are approximately symmetric with a slight right tail and a small low tail. Attendance is broadly symmetric around 72%, with a left tail of students attending below 50%. Study hours are right-skewed: the median is 13 hours but a few students report 30+ hours. Previous GPA is symmetric after scale correction. Library visits form a count distribution with a mild right skew.

### 6.2 Group patterns

![Figure 6](../figures/fig06_boxplots_groups.png)

**Figure 6.** Final score by programme and year of study. The dashed line marks the pass mark.


Within every programme, the interquartile range is about 10–18 points, and the boxes overlap substantially. The apparent programme ranking in Table 6 is therefore a difference in central tendency, not a separation of student populations. Year of study shows similarly overlapping distributions.

### 6.3 Grades and risk

![Figure 7](../figures/fig07_grade_distribution.png)

**Figure 7.** Grade distribution and final-score histogram with grade boundaries.


Of the 273 completers, **26 (9.5%) scored below 50** and **22 (8.1%) reached 80% or above**. The pass rate among completers is **90.5%**. The pass rate for the **full intake** is lower if the 47 withdrawals are counted as not passing: 77.2% — though this is an assumption, because their outcomes are unknown.

### 6.4 Relationships

![Figure 8](../figures/fig08_engagement_scatter.png)

**Figure 8.** Attendance and study hours versus final score, with a linear fit for visual guidance only.


The attendance–performance relationship is positive and reasonably linear (r = 0.59). Students attending below 70% average **57.3%**, compared with **74.5%** for those attending 85% or more — a gap of **17.2 percentage points**. Study hours show a weaker but still moderate positive association (r = 0.49), with considerable scatter: students with the same study hours can differ by 30 points or more.

### 6.5 Circumstances

![Figure 9](../figures/fig09_circumstance_boxplots.png)

**Figure 9.** Final score by part-time employment and home internet access.


Students with a part-time job report **1.6 fewer study hours per week**, yet their mean final score is within **0.5 points** of students without a job. This is a useful reminder that a plausible mechanism (less study time) does not guarantee an observed outcome difference; working students may compensate through efficiency or may differ in unobserved ways. Internet access is associated with a **1.7-point** higher mean, but the no-access group is small (n = 38), so the estimate is imprecise. The `Unknown` categories are smaller still and should not be interpreted.

### 6.6 Attendance and programme together

![Figure 10](../figures/fig10_pivot_heatmap.png)

**Figure 10.** Mean final score by programme and attendance band. Scores generally rise with attendance within programmes; the highest band is sparse.


Mean scores generally rise with attendance within each programme, although the 90–100% band is sparse and noisy (5 students or fewer in several programmes), and one programme reverses in that final band. This pattern reduces the concern that the overall attendance–score correlation is produced solely by programme differences. It does **not** establish causation: motivated students may both attend and score well.

---

## 7. Answers to the exploratory questions

| Question | Finding | Evidence |
| :--- | :--- | :--- |
| Q1. How are final marks distributed, and how many students are at risk? | Mean 64.2%, median 63.4%, SD 11.1. 26 completers (9.5%) scored below 50; 22 (8.1%) reached 80+. | Table 1, Figures 5 and 7 |
| Q2. Which programme has the strongest results? | BSc Computer Science has the highest mean (66.8%), BA Communication the lowest (61.7%). The 5.1-point gap is smaller than the within-programme SD (~10). | Table 6, Figure 6 |
| Q3. Is attendance associated with performance? | Positive, moderate-to-strong association (r = 0.59). Students attending <70% average 57.3%; those attending 85%+ average 74.5% — a gap of 17.2 points. | Table 8, Figure 8 |
| Q4. Do part-time jobs relate to study hours and results? | Working students report 1.6 fewer study hours per week, but their mean final score is 0.5 points higher. No material outcome difference. | Table 5, Figure 9 |
| Q5. Is internet access associated with results? | Students with access average 1.7 points more, but the group without access is small (n = 38). | Table 5, Figure 9 |
| Q6. Which variables are most strongly associated with final score? | Previous GPA (r = 0.61) and attendance (r = 0.59) are strongest; study hours (r = 0.49) and library use (r = 0.42) follow. | Table 8, Figure 4 |
| Q7. Are outliers changing the story? | Few IQR outliers (1 for final score; 3 for study hours). The 52-hour study week is the clearest high outlier, yet that student scored only 45.8% — study time alone does not guarantee a pass. | Table 9, Figure 6 |

---

## 8. Discussion: what the evidence supports

### 8.1 Supported associations

1. **Engagement and performance move together.** Attendance and study hours are positively associated with final score, and the attendance gradient generally holds within programmes.
2. **Prior attainment matters.** Previous GPA is the strongest single correlate of final score. Students do not arrive as blank slates; earlier schooling and preparation shape current results.
3. **There are two distinct groups needing attention.** 26 completers are below the pass mark, while 47 students have no outcome at all because they withdrew. The first group needs academic support; the second needs re-engagement and a route back into assessment. Treating the second as failures would be both statistically and ethically wrong.
4. **Programme differences are modest.** The 5.1-point range in programme means is small relative to within-programme variation.

### 8.2 What cannot be claimed

* **Attribution.** The data are observational. Attendance may be a marker of motivation, prior ability or financial security rather than a cause of higher marks. No causal effect can be estimated without a design that addresses confounding.
* **Generalisation.** This is one module, one institution and one synthetic cohort. Means and correlations should not be assumed to hold elsewhere.
* **Individual prediction.** A correlation of 0.6 does not justify predicting an individual's grade from attendance. The scatter is wide, and false positives/negatives have real consequences for students.

### 8.3 Bias and ethics

* **Withdrawal bias.** Only completers have final scores. Withdrawal is associated with lower attendance and weaker prior attainment, so the completer mean (64.2) is likely **higher** than the mean of the full intake would have been.
* **Imputation bias.** Median imputation for 60 numeric cells shrinks variance and may attenuate correlations. The effect is small given the low missing share, but it is not zero.
* **Self-report bias.** Study hours and library visits are self-reported; rounding and social desirability are likely.
* **Measurement validity.** Attendance records presence, not engagement. Prior GPA comes from a different assessment regime and may not be comparable across programmes.
* **Privacy.** Student records are personal data. A real analysis requires a lawful basis, data minimisation, access control and anonymised reporting. "At-risk" labels must not become self-fulfilling prophecies or grounds for withdrawing support.

---

## 9. Limitations

1. **Observational design.** No randomisation or control group; associations are not causal effects.
2. **Selection.** 47 withdrawals are excluded from outcome statistics; their outcomes are unknown.
3. **Imputation.** 60 numeric cells and 15 categorical cells were imputed or labelled `Unknown`.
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

The raw file could not be analysed as received: it contained duplicate students, 202 missing cells, inconsistent labels, text-formatted numbers, impossible values and a mixed GPA scale. A documented cleaning pipeline produced a validated dataset of 320 students with explicit, defensible remaining missingness.

Descriptive statistics show a mean final score of **64.2%** (median 63.4%, SD 11.1) among completers, a **90.5%** pass rate, and **26** students below the pass mark. Attendance (r = 0.59) and previous GPA (r = 0.61) are the strongest correlates of performance, but the data are observational and the associations should not be read as causal effects. The most important structural finding is the **47 students with no outcome**: excluding them from the analysis without comment would present an overly positive picture of the cohort.

The assignment demonstrates the core discipline of data literacy: **know what the data are, document what was done to them, choose statistics that match their shape, and make claims that the evidence can support.**

---

## Appendix A. Data dictionary

| Variable | Description | Type | Valid values |
| :--- | :--- | :--- | :--- |
| student_id | Unique student identifier (STU-nnnn) | identifier | STU-0001 to STU-0320 |
| age | Age in years at enrolment | integer | 17-38 |
| gender | Self-reported gender | category | Female / Male / Other / Unknown |
| programme | Degree programme | category | 5 programme names |
| year_of_study | Current year of study | integer | 1-4 |
| enrolment_date | Date of first enrolment | date | 2023-09-04 to 2024-10-28 |
| attendance_rate | Share of scheduled classes attended (%) | float | 0-100 |
| study_hours_per_week | Self-reported weekly study hours | float | 1-52 |
| previous_gpa | Prior-year GPA | float | 1.2-4.0 |
| assignment_score | Coursework assignment mark (%) | float | 0-100 |
| midterm_score | Midterm test mark (%) | float | 0-100 |
| final_exam_score | Final examination mark (%) | float | 0-100 |
| coursework_score | Weighted assignment + midterm mark (%) | float | 0-100 |
| final_score | Weighted final module mark (%) | float | 0-100 |
| final_grade | Letter grade A-F, or Incomplete | category | A-F / Incomplete |
| course_completed | Whether the student completed the module | category | Yes / No |
| internet_access | Reliable internet access at home | category | Yes / No / Unknown |
| part_time_job | Whether the student works part-time | category | Yes / No / Unknown |
| library_visits_per_month | Self-reported library visits per month | integer | 0-30 |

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
