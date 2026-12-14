# Phase 2 Practical Assignment — Complete EDA and Descriptive Statistics Report

**Course phase:** Data preparation and exploratory analysis (Meetings 4–6)
**Weighting:** 100 marks
**Submission:** notebook + cleaned dataset + report

---

## 1. Task

Choose **one** dataset (the provided synthetic student-performance dataset, or an approved dataset of your own with at least 200 rows and 8 variables) and conduct a complete exploratory analysis. Your work must show the full chain from raw data to defensible conclusions.

### Part A — Data audit and cleaning (Meeting 4)

1. Describe the dataset: unit of analysis, variables, types and intended ranges.
2. Profile the raw file **before** type conversion and report:
   * missing values by variable, with a discussion of the likely **mechanism** (MCAR / MAR / MNAR);
   * exact duplicates and duplicate identifiers with conflicting values;
   * inconsistent categories and spelling variants;
   * numbers stored as text, and columns with the wrong data type;
   * impossible values and out-of-range values;
   * mixed measurement scales, if any;
   * date formats and parse failures.
3. Build a **reproducible cleaning pipeline** (a function or a sequence of documented steps).
4. Keep an **audit log**: issue, rows affected, action, rationale.
5. State what you did **not** fix, and why.
6. Validate the cleaned file against explicit rules (unique IDs, valid ranges, allowed categories, no unexpected missingness).

### Part B — Descriptive statistics (Meeting 5)

For every numeric variable report:

* n and missing %;
* mean, median and mode;
* variance and standard deviation;
* minimum, Q1, Q3, maximum and IQR;
* coefficient of variation;
* skewness and kurtosis.

Then:

1. Compare mean and median and explain what the gap implies about shape.
2. Explain which measure of centre and spread is most appropriate for each variable, and why.
3. Report frequency tables for categorical variables.
4. Produce grouped summaries (at least two grouping variables) with n, mean, median and SD.
5. Report a correlation matrix and identify the strongest associations.
6. Apply both the IQR and z-score rules for outliers and interpret the candidates.

### Part C — Exploratory data analysis (Meeting 6)

1. Plot the distribution of each key numeric variable and describe its shape.
2. Use boxplots to compare at least two groups.
3. Use scatter plots to examine at least two relationships.
4. Answer **at least five exploratory questions** with evidence. Suggested questions:
   * How are the outcome values distributed, and how many observations are "at risk"?
   * Which group performs best, and is the difference material relative to within-group spread?
   * Is engagement associated with the outcome, and how strong is the association?
   * Do circumstance variables (employment, access, location) relate to the outcome?
   * Which variables are most strongly associated with the outcome?
   * Are outliers or unusual subgroups changing the story?
5. Distinguish **association from causation** explicitly.
6. Discuss at least three sources of bias or limitation.

### Part D — Report

Write a structured report of **2,500–3,500 words** (excluding tables, figures and appendices) containing:

* title page and executive summary;
* introduction, data description and method;
* data-quality audit and cleaning decisions;
* descriptive statistics with interpretation;
* EDA findings, organised around your questions;
* discussion of bias, limitations and ethics;
* recommendations;
* appendix with the data dictionary and reproduction instructions.

Every table and figure must be **numbered, titled and referred to in the text**. Tables should be readable without the code. Figures need axis labels, units and a caption.

---

## 2. Deliverables checklist

| Item | Required |
|---|---|
| Executed notebook (runs top to bottom) | Yes |
| Clean dataset (CSV) | Yes |
| Cleaning log with row counts and rationale | Yes |
| Validation checks | Yes |
| Numeric descriptive statistics table | Yes |
| Categorical frequency tables | Yes |
| Grouped summaries (≥ 2 grouping variables) | Yes |
| Correlation matrix | Yes |
| Outlier summary (IQR and z-score) | Yes |
| ≥ 6 labelled figures | Yes |
| ≥ 5 answered exploratory questions | Yes |
| Written report (2,500–3,500 words) | Yes |
| Limitations and ethics section | Yes |

---

## 3. Marking rubric

| Criterion | Marks | Excellent (full marks) | Satisfactory | Needs work |
|---|---|---|---|---|
| **Data audit and cleaning** | 25 | Every defect type detected with evidence; decisions justified by mechanism and domain; audit log complete; validation checks pass; remaining missingness explained | Main defects found; cleaning works; some rationale missing | `dropna()` without audit; defects missed; no validation |
| **Descriptive statistics** | 25 | Correct statistics; appropriate centre/spread for skew; interpretation goes beyond the table; grouped and correlation analysis | Correct tables; limited interpretation | Wrong statistics; mean used blindly for skewed data |
| **EDA and visualisation** | 25 | Purposeful charts, correctly labelled; patterns and outliers investigated; groups compared with n and spread | Charts present but descriptive only | Unlabelled or misleading charts; no grouping |
| **Interpretation and argument** | 15 | Claims proportionate to evidence; association vs causation; bias and uncertainty discussed | Some interpretation; caveats thin | Overclaiming; correlation treated as causation |
| **Reproducibility and presentation** | 10 | Notebook runs end-to-end; relative paths; numbered tables/figures; clear structured report | Minor reproducibility issues | Notebook fails; hard-coded paths; unstructured report |

**Total: 100 marks**

---

## 4. Submission format

```
student_number/
├── notebook.ipynb            # executed
├── data/clean.csv
├── report.pdf                # or .docx / .html
└── figures/                  # optional if embedded in the report
```

Name files with your student number, not your name, if submissions are anonymised.

---

## 5. Academic integrity and data ethics

* You may discuss the method with classmates, but the code, analysis and writing must be your own.
* Cite any external data source and any code you did not write.
* **Do not use real, identifiable student data** without a lawful basis and ethics approval. The provided dataset is synthetic.
* In the report, do not present information that could identify an individual (small cells, names, student numbers).
* "At-risk" analysis must be framed as support, not punishment. Discuss the risk of self-fulfilling predictions.

---

## 6. Common mistakes

1. Dropping every row with a missing value and not reporting how many rows were lost.
2. Imputing the outcome for participants who never produced one (e.g. exam marks for students who withdrew).
3. Reporting a mean for a strongly skewed variable without the median.
4. Treating a correlation as a causal effect.
5. Removing outliers without checking whether they are data errors.
6. Using a pie chart with 12 categories, or a 3D chart.
7. Charts without axis labels, units or sample size.
8. A "conclusion" that repeats the tables instead of answering the questions.
9. Copying output tables without interpreting them.
10. Hiding cleaning decisions instead of documenting them.

---

## 7. Self-check before submission

- [ ] The notebook runs from a fresh kernel without errors.
- [ ] Every cleaning step appears in the audit log with a row count.
- [ ] The cleaned file passes all validation checks.
- [ ] Numeric descriptives include n, mean, median, mode, variance, SD, quartiles, IQR, CV and skewness.
- [ ] At least five exploratory questions are answered with evidence.
- [ ] Figures are numbered, titled, labelled and referred to in the text.
- [ ] Association and causation are distinguished.
- [ ] Withdrawal/selection bias and imputation are discussed.
- [ ] The report is within the word limit and has an executive summary.
- [ ] No individual is identifiable and data ethics are discussed.
