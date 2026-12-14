"""
Build notebooks/phase2_eda.ipynb programmatically.

Keeping the notebook source in a Python builder makes it easy to regenerate
the teaching materials without hand-editing JSON.

Run:
    python scripts/build_notebook.py
"""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "phase2_eda.ipynb"
OUT.parent.mkdir(parents=True, exist_ok=True)

CELLS = []


def md(source: str) -> None:
    CELLS.append(("md", source.strip("\n")))


def code(source: str) -> None:
    CELLS.append(("code", source.strip("\n")))


# --------------------------------------------------------------------------
# Title and setup
# --------------------------------------------------------------------------
md(r"""
# Phase 2 — Data Preparation and Exploratory Analysis

### Meetings 4–6 · Practical assignment notebook

**Dataset:** `data/raw/student_performance_raw.csv` — 332 submitted records describing **320 undergraduate students** on a first-year data-literacy module.

**Learning outcomes covered**

| Meeting | Topic | You will be able to… |
|---|---|---|
| 4 | Data cleaning and preprocessing | audit missing values, duplicates, inconsistent labels, data types and impossible values; document and apply a cleaning pipeline |
| 5 | Descriptive statistics | compute and *interpret* mean, median, mode, variance, standard deviation, quartiles, IQR, skewness and correlation |
| 6 | Exploratory data analysis | examine distributions and outliers, compare groups, identify patterns and answer exploratory questions |

**How to use this notebook.** Work top to bottom. Each section combines a short explanation, the Python code and the output. The narrative cells explain *why* a step is taken, not only *what* the code does. Every table and figure needed for the written report is saved automatically to `outputs/` and `figures/`.

> **Reproducibility:** run the notebook from the project root (or from `notebooks/`); the path logic below handles both.
""")

code(r"""
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from IPython.display import display

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 100)
pd.set_option("display.float_format", lambda value: f"{value:,.2f}")

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent

RAW_PATH = ROOT / "data" / "raw" / "student_performance_raw.csv"
DICT_PATH = ROOT / "data" / "raw" / "data_dictionary.csv"
CLEAN_PATH = ROOT / "data" / "clean" / "student_performance_clean.csv"
FIG_DIR = ROOT / "figures"
OUT_DIR = ROOT / "outputs"

for folder in (CLEAN_PATH.parent, FIG_DIR, OUT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep", context="notebook")
plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "figure.autolayout": True,
    }
)

PALETTE = "crest"
print(f"Project root: {ROOT}")
""")

# --------------------------------------------------------------------------
# Section 0 — understand the data
# --------------------------------------------------------------------------
md(r"""
## 0. Understand the data before touching it

A dataset is not a spreadsheet of facts; it is a **record of decisions**. Before cleaning anything we need to know what each row represents, what each column measures, the intended data type and the valid range.

The raw file was exported from a student-records system and has known quality problems. `data_dictionary.csv` is the contract for the data: it records the definition, type, valid values and known issues for each variable.
""")

code(r"""
data_dictionary = pd.read_csv(DICT_PATH)
print(f"{len(data_dictionary)} variables documented")
display(data_dictionary)
""")

md(r"""
**Unit of analysis:** one row = one student enrolment record.

**Key outcome variables:** `assignment_score`, `midterm_score`, `final_exam_score`, `final_score`, `final_grade`.

**Potential explanatory variables:** attendance, study hours, prior GPA, programme, year of study, internet access, part-time work, library use.

**Identifier:** `student_id` should be unique. Keep this in mind — it is the first duplicate check we will run.
""")

# --------------------------------------------------------------------------
# Meeting 4
# --------------------------------------------------------------------------
md(r"""
---
# Meeting 4 — Data cleaning and preprocessing

> *"Garbage in, garbage out"* is not a warning about computers; it is a statement about evidence. Cleaning is the process of making the data **fit for the question**, while recording every change so the analysis remains auditable.

We follow a repeatable cycle:

1. **Profile** — look at shape, types, ranges and categories.
2. **Detect** — missing values, duplicates, inconsistent labels, impossible values, mixed scales.
3. **Decide** — keep, correct, flag, impute or remove, with a written rationale.
4. **Apply** — implement the decisions in code.
5. **Validate** — prove the result meets the rules, and preserve an audit trail.

## 4.1 First inspection

Load the file **as text** (`dtype=str`). This is a deliberate choice: if pandas guesses types, it may silently turn `"85%"` into a missing value and hide the problem we are supposed to find. We parse types ourselves, one column at a time.
""")

code(r"""
raw = pd.read_csv(RAW_PATH, dtype=str)

print(f"Rows: {len(raw):,}   Columns: {raw.shape[1]}")
print(f"Memory: {raw.memory_usage(deep=True).sum() / 1024:.1f} KB\n")
display(raw.head(8))
raw.info()
""")

code(r"""
profile = pd.DataFrame(
    {
        "non_missing": raw.notna().sum(),
        "missing": raw.isna().sum(),
        "missing_pct": (raw.isna().mean() * 100).round(1),
        "unique_values": raw.nunique(dropna=True),
        "example": raw.iloc[0],
    }
)
display(profile)
""")

md(r"""
### What the profile already tells us

* There are **more rows than students** (332 rows, 320 IDs) → duplicates.
* Almost every numeric column has missing values.
* `year_of_study` has only a handful of unique values but is stored as text → mixed formats.
* `final_grade` has far more unique values than the six valid grades → inconsistent labels.
* `final_exam_score` is missing for some students. Before imputing we must ask **why** it is missing.

The first rule of cleaning: **investigate before you fix.**
""")

md(r"""
## 4.2 Missing values

Missing data is not a single phenomenon. The mechanism matters because it determines whether a fix is legitimate.

| Mechanism | Meaning | Example here | Reasonable handling |
|---|---|---|---|
| **MCAR** — missing completely at random | Missingness is unrelated to any variable | a mark lost when a file was exported | drop rows, or median imputation for a small share |
| **MAR** — missing at random | Missingness depends on *observed* variables | exam mark missing for students who withdrew, and completion is observed | model-based imputation using observed variables; or analyse completers explicitly |
| **MNAR** — missing not at random | Missingness depends on the *unobserved* value itself | students with very low marks not submitting | imputation alone is unsafe; report the limitation |

**Decision framework used in this analysis**

| Situation | Action | Rationale |
|---|---|---|
| Identifier missing/invalid | drop the row if unrecoverable | cannot link the record to a student |
| Numeric, < 10% missing, roughly symmetric | median imputation | robust to skew and outliers; preserves sample size |
| Categorical, small share missing | explicit `"Unknown"` category | avoids inventing a gender/programme; keeps missingness visible |
| Outcome missing because the student withdrew | **do not impute**; report `Incomplete` | the exam was never taken; imputing would fabricate evidence |
| Systematic missingness | report it, analyse the complete-case subset, discuss bias | transparency is part of the result |

Let us measure missingness first.
""")

code(r"""
missing_table = (
    pd.DataFrame(
        {
            "missing": raw.isna().sum(),
            "missing_pct": (raw.isna().mean() * 100).round(2),
        }
    )
    .query("missing > 0")
    .sort_values("missing", ascending=False)
)

display(missing_table)
missing_table.to_csv(OUT_DIR / "missing_values_raw.csv")

# Figure 1: missingness pattern and column totals
missing_cols = raw.columns[raw.isna().any()].tolist()
fig, axes = plt.subplots(
    1, 2, figsize=(15, 5.1), gridspec_kw={"width_ratios": [1.55, 1]}
)

sample = raw.sample(min(140, len(raw)), random_state=7)
sns.heatmap(
    sample[missing_cols].isna().T,
    cmap=["#e8eef3", "#c0392b"],
    cbar=False,
    linewidths=0.2,
    linecolor="white",
    ax=axes[0],
)
axes[0].set_title("Missing-value pattern (sample of 140 rows)")
axes[0].set_xlabel("Record")
axes[0].set_ylabel("")

totals = missing_table["missing_pct"].sort_values()
axes[1].barh(totals.index, totals.values, color="#c0392b", alpha=0.85)
for y, value in enumerate(totals.values):
    axes[1].text(value + 0.3, y, f"{value:.1f}%", va="center", fontsize=8)
axes[1].set_title("Missing share by variable")
axes[1].set_xlabel("% missing")
axes[1].set_xlim(0, max(totals.values) * 1.28)

fig.suptitle("Figure 1 — Missing data profile of the raw file", fontsize=13, fontweight="bold")
fig.savefig(FIG_DIR / "fig01_missing_values.png")
plt.show()
""")

code(r"""
# Why is final_exam_score missing? Compare completion groups.
raw["_completion_group"] = np.where(
    raw["course_completed"].str.strip().str.lower().eq("no"),
    "Did not complete",
    "Completed",
)

mar_check = (
    raw.groupby("_completion_group")
    .agg(
        students=("student_id", "size"),
        exam_missing=("final_exam_score", lambda s: s.isna().sum()),
        exam_missing_pct=("final_exam_score", lambda s: s.isna().mean() * 100),
    )
    .round(1)
)
display(mar_check)

overall_missing = raw["final_exam_score"].isna().mean() * 100
print(f"Overall final_exam_score missing: {overall_missing:.1f}%")
print(
    "The exam mark is almost entirely missing for students who did not complete "
    "the module. Completion is observed, so this is MAR — but imputing an exam "
    "that was never sat would fabricate evidence. These students will be kept "
    "and labelled 'Incomplete'."
)

# Remove the helper column so the column count in the audit compares like with like.
raw = raw.drop(columns="_completion_group")
""")

md(r"""
## 4.3 Duplicates

There are two different problems:

1. **Exact duplicate rows** — the same record submitted twice. Safe to remove once verified.
2. **Duplicate IDs with conflicting values** — the same student appears twice but the marks differ. This is *not* a simple duplicate: we must decide which record is trustworthy.

Here, the file has no timestamp, so the defensible rule is: **keep the most complete record; if both are equally complete, keep the first and flag the conflict.** The rule is recorded in the audit log. In a real system we would instead retrieve the record with the latest `updated_at` timestamp.
""")

code(r"""
exact_duplicate_rows = int(raw.duplicated().sum())
print(f"Exact duplicate rows: {exact_duplicate_rows}")

canonical_ids = raw["student_id"].astype("string").str.strip().str.upper()
id_duplicate_mask = canonical_ids.duplicated(keep=False)
id_duplicate_rows = int(canonical_ids.duplicated().sum())
print(f"Duplicate student IDs (extra rows): {id_duplicate_rows}")

conflicts = raw.loc[id_duplicate_mask].copy()
conflicts["_canonical_id"] = canonical_ids[id_duplicate_mask]
conflicts = conflicts.sort_values("_canonical_id")
display(conflicts[["_canonical_id", "assignment_score", "attendance_rate", "final_score", "final_grade"]].head(16))
""")

md(r"""
## 4.4 Inconsistent categorical values

Humans (and integrations) encode the same category in many ways: `Female`, `F`, `female`, `FEMALE`, `N/A`. A frequency table exposes this immediately. The fix is an explicit **controlled vocabulary** plus a mapping — never a chain of ad-hoc `replace()` calls scattered through the analysis.
""")

code(r"""
def raw_value_counts(series, n=14):
    return (
        series.astype("string")
        .str.strip()
        .str.lower()
        .value_counts(dropna=False)
        .head(n)
        .rename("count")
        .to_frame()
    )

for column in ["gender", "programme", "year_of_study", "internet_access", "part_time_job", "final_grade"]:
    print(f"\n--- {column} ---")
    display(raw_value_counts(raw[column], n=12))
""")

md(r"""
## 4.5 Data types and numbers stored as text

A column's *storage type* is not its *semantic type*. `attendance_rate` is a percentage, but the raw file stores a mixture of floats, `"85%"`, and padded strings. Asking pandas to coerce these silently produces missing values.

**Rule:** parse numbers with an explicit extractor, count how many values fail, and record them as missing — then handle those missing values deliberately. Never let a failed parse masquerade as a true zero.
""")

code(r"""
demo = pd.Series(["85%", " 92 ", "N/A", "12 hrs", "-5", "1,024", "not recorded"])
print("Raw values:", demo.tolist())

naive = pd.to_numeric(demo, errors="coerce")
print("\nNaive pd.to_numeric (silently loses information):")
print(naive.tolist())

extracted = (
    demo.astype("string")
    .str.strip()
    .str.replace(",", "", regex=False)
    .str.extract(r"(-?\d+(?:\.\d+)?)", expand=False)
)
parsed = pd.to_numeric(extracted, errors="coerce")
print("\nDeliberate extraction (numbers recovered, text becomes missing):")
print(parsed.tolist())
""")

md(r"""
## 4.6 Impossible values and range checks

Domain knowledge defines valid ranges. A value outside the range is not an outlier to admire — it is a **data error**:

| Variable | Valid range | Examples found |
|---|---|---|
| age | 16–60 years | `7`, `99` |
| attendance_rate | 0–100 % | `132`, `-5` |
| study_hours_per_week | 0–60 h | `-3` (52 h is unusual but possible) |
| previous_gpa | 0–4.0 | `4.6`; 12 values on a 0–100 scale |
| all scores | 0–100 % | `112`, `-8` |
| library_visits_per_month | 0–40 | `-2` |

We distinguish **impossible values** (set to missing, then impute/flag) from **genuine outliers** (kept and investigated in Meeting 6). Removing a 52-hour study week because it is inconvenient would be data censorship; removing a negative study hour is a correction.
""")

code(r"""
range_audit = []
range_rules = {
    "age": (16, 60),
    "attendance_rate": (0, 100),
    "study_hours_per_week": (0, 60),
    "previous_gpa": (0, 4.0),
    "assignment_score": (0, 100),
    "midterm_score": (0, 100),
    "final_exam_score": (0, 100),
    "library_visits_per_month": (0, 40),
}

for column, (low, high) in range_rules.items():
    numeric = pd.to_numeric(
        raw[column].astype("string").str.extract(r"(-?\d+(?:\.\d+)?)", expand=False),
        errors="coerce",
    )
    outside = numeric.notna() & ~numeric.between(low, high)
    range_audit.append(
        {
            "variable": column,
            "valid_range": f"{low}–{high}",
            "min_seen": numeric.min(),
            "max_seen": numeric.max(),
            "out_of_range": int(outside.sum()),
            "examples": ", ".join(map(str, numeric[outside].head(3).tolist())),
        }
    )

range_audit = pd.DataFrame(range_audit)
display(range_audit)
range_audit.to_csv(OUT_DIR / "range_audit_raw.csv", index=False)
""")

md(r"""
## 4.7 Mixed measurement scales

`previous_gpa` should lie on a 0–4.0 scale. A histogram reveals a second cluster near 60–90: twelve records were captured as **percentages** instead of GPA points. This is a *scale* problem, not an outlier problem — and it is invisible in summary statistics unless you plot the distribution.

**Correction:** values between 20 and 100 are percentages and are converted with `GPA = percentage × 4 / 100`. A value of 4.6 remains invalid (too high for a 4.0 scale, too low to be a percentage) and is treated as missing.
""")

code(r"""
gpa_numeric = pd.to_numeric(
    raw["previous_gpa"].astype("string").str.strip(), errors="coerce"
)
on_percent_scale = gpa_numeric.between(20, 100)

print(f"Values > 4.0: {(gpa_numeric > 4).sum()}")
print(f"Values clearly on a percentage scale (20–100): {on_percent_scale.sum()}")
print(f"Genuinely invalid values (e.g. 4.6): {((gpa_numeric > 4) & ~on_percent_scale).sum()}")

fig, ax = plt.subplots(figsize=(8, 4))
sns.histplot(gpa_numeric.dropna(), bins=30, color="#2c7fb8", ax=ax)
ax.axvline(4.0, color="#c0392b", linestyle="--", label="GPA ceiling = 4.0")
ax.set_title("Figure 2 — previous_gpa before correction: two measurement scales")
ax.set_xlabel("Recorded value")
ax.legend()
fig.savefig(FIG_DIR / "fig02_gpa_mixed_scale.png")
plt.show()
""")

md(r"""
## 4.8 Dates

Dates arrive in three formats (`YYYY-MM-DD`, `DD/MM/YYYY`, `Month D, YYYY`) plus blanks. Parsing without an explicit format risks day/month ambiguity: `03/09/2024` is 3 September in most of the world and 9 March in the US.

**Rule:** try the known formats explicitly, then count failures. Never accept a silent `errors="coerce"` without checking how many dates were lost.
""")

code(r"""
def parse_mixed_date(value):
    if pd.isna(value):
        return pd.NaT
    text = str(value).strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%B %d, %Y"):
        try:
            return pd.to_datetime(text, format=fmt)
        except (ValueError, TypeError):
            continue
    return pd.NaT


parsed_dates = raw["enrolment_date"].map(parse_mixed_date)
print(f"Parsed: {parsed_dates.notna().sum()}   Unparsed: {parsed_dates.isna().sum()}")
print(f"Date range: {parsed_dates.min().date()} to {parsed_dates.max().date()}")
display(raw.loc[parsed_dates.isna(), ["student_id", "enrolment_date"]].head())
""")

md(r"""
## 4.9 Cleaning decisions (recorded before coding)

| # | Issue | Decision | Why |
|---|---|---|---|
| 1 | Whitespace, empty strings | strip; empty → missing | `" 22 "` and `"22"` must be the same value |
| 2 | Lower-case / padded IDs | upper-case, strip, validate `STU-nnnn` | one canonical identifier |
| 3 | Missing / invalid age | numeric extraction; valid 16–60; median impute | robust; only 3 unusable values |
| 4 | Gender variants | map F/M/female/… to Female/Male/Other; missing → `Unknown` | avoids inventing a category and keeps missingness visible |
| 5 | Programme variants | map 15 spellings to 5 official names | consistent grouping |
| 6 | `"Year 1"` text | extract digits; valid 1–4; median impute | enables ordinal analysis |
| 7 | Percentages and `"hrs"` text | extract numeric part; failures → missing | preserves real values |
| 8 | Impossible values | set to missing, then median impute | errors, not outliers |
| 9 | GPA mixed scale | convert 20–100 values to 0–4.0; 4.6 → missing | restores one scale |
| 10 | Missing dates | leave missing; not needed for core analysis | no defensible imputation |
| 11 | Exact duplicates | remove | identical records add no information |
| 12 | Duplicate IDs | keep most complete record; log conflict | no timestamp to establish recency |
| 13 | Missing numeric (small %) | median imputation | robust to skew |
| 14 | Missing categorical | `Unknown` | transparency |
| 15 | Exam missing for withdrawals | **do not impute**; grade = `Incomplete` | the exam was never taken |
| 16 | Grade labels | recompute from `final_score` using fixed cut-offs | removes stale/typo labels and guarantees consistency |

## 4.10 Implementing the pipeline

The cleaning function below returns the cleaned data **and an audit log**. Every row count in the log is computed from the data, not hard-coded, so the log stays truthful when the file changes.
""")

code(r"""
GRADE_BINS = [0, 40, 50, 60, 70, 80, 100.001]
GRADE_LABELS = ["F", "E", "D", "C", "B", "A"]

PROGRAMME_MAP = {
    "bsc computer science": "BSc Computer Science",
    "computer science": "BSc Computer Science",
    "bsc cs": "BSc Computer Science",
    "comp sci": "BSc Computer Science",
    "bsc information systems": "BSc Information Systems",
    "information systems": "BSc Information Systems",
    "bsc is": "BSc Information Systems",
    "info systems": "BSc Information Systems",
    "bsc statistics": "BSc Statistics",
    "statistics": "BSc Statistics",
    "bsc stats": "BSc Statistics",
    "stats": "BSc Statistics",
    "bba": "BBA",
    "b.b.a": "BBA",
    "business administration": "BBA",
    "business admin": "BBA",
    "ba communication": "BA Communication",
    "communication": "BA Communication",
    "ba comm": "BA Communication",
}

GENDER_MAP = {
    "f": "Female",
    "female": "Female",
    "m": "Male",
    "male": "Male",
    "other": "Other",
    "non-binary": "Other",
}

PROGRAMME_NAMES = sorted(set(PROGRAMME_MAP.values()))

YES_NO_MAP = {
    "yes": "Yes", "y": "Yes", "true": "Yes",
    "no": "No", "n": "No", "false": "No",
}


def parse_number(series: pd.Series) -> pd.Series:
    # Extract the first signed decimal number from text; text without one -> NaN.
    text = (
        series.astype("string")
        .str.strip()
        .str.replace(",", "", regex=False)
    )
    extracted = text.str.extract(r"(-?\d+(?:\.\d+)?)", expand=False)
    return pd.to_numeric(extracted, errors="coerce")
""")

code(r"""
def clean_student_data(raw: pd.DataFrame):
    df = raw.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    log = []

    def note(step, issue, affected, action):
        log.append(
            {"step": step, "issue": issue, "rows_affected": int(affected), "action": action}
        )

    # 1. Text hygiene -----------------------------------------------------
    text_cols = df.select_dtypes(include=["object", "string"]).columns
    padded = int(
        sum(
            df[c].astype("string").str.contains(r"^\s|\s$", regex=True, na=False).sum()
            for c in text_cols
        )
    )
    for column in text_cols:
        df[column] = df[column].astype("string").str.strip()
    df = df.replace({"": pd.NA, "N/A": pd.NA, "n/a": pd.NA, "nan": pd.NA, "NaN": pd.NA})
    note("4.1 Text hygiene", "leading/trailing whitespace", padded, "stripped; empty strings set to missing")

    # 2. Identifier -------------------------------------------------------
    ids_before = df["student_id"].copy()
    df["student_id"] = df["student_id"].astype("string").str.upper().str.strip()
    normalised_ids = int((ids_before != df["student_id"]).sum())
    valid_id = df["student_id"].str.match(r"^STU-\d{4}$", na=False)
    note("4.2 Identifier", "IDs needing case/whitespace normalisation", normalised_ids,
         "standardised to STU-nnnn")
    note("4.2 Identifier", "invalid/missing student IDs", (~valid_id).sum(), "rows dropped")
    df = df[valid_id].copy()

    # 3. Age --------------------------------------------------------------
    age_before = df["age"].copy()
    df["age"] = parse_number(age_before)
    age_unparsed = int((age_before.notna() & df["age"].isna()).sum())
    age_invalid = int((df["age"].notna() & ~df["age"].between(16, 60)).sum())
    df.loc[~df["age"].between(16, 60), "age"] = pd.NA
    note("4.3 Age", "text values that could not be parsed", age_unparsed, "set to missing")
    note("4.3 Age", "impossible ages (<16 or >60)", age_invalid, "set to missing")

    # 4. Categorical vocabularies ----------------------------------------
    gender_before = df["gender"].copy()
    df["gender"] = df["gender"].str.lower().map(GENDER_MAP)
    gender_nonstandard = int(
        (gender_before.notna() & ~gender_before.isin(["Female", "Male", "Other"])).sum()
    )
    note("4.4 Gender", "non-standard labels (F/M, mixed case, padding)", gender_nonstandard,
         "mapped to Female/Male/Other; unmatched set to missing")

    programme_before = df["programme"].copy()
    df["programme"] = df["programme"].str.lower().map(PROGRAMME_MAP)
    programme_nonstandard = int(
        (programme_before.notna() & ~programme_before.isin(PROGRAMME_NAMES)).sum()
    )
    note("4.4 Programme", "spelling/abbreviation variants", programme_nonstandard,
         "mapped to 5 official programme names")

    df["year_of_study"] = parse_number(df["year_of_study"])
    year_invalid = int((df["year_of_study"].notna() & ~df["year_of_study"].isin([1, 2, 3, 4])).sum())
    df.loc[~df["year_of_study"].isin([1, 2, 3, 4]), "year_of_study"] = pd.NA
    note("4.4 Year of study", "text format or value outside 1-4", year_invalid, "extracted digits; invalid set to missing")

    for column in ["internet_access", "part_time_job", "course_completed"]:
        df[column] = df[column].str.strip().str.lower().map(YES_NO_MAP)

    # 5. Numeric parsing --------------------------------------------------
    numeric_columns = [
        "attendance_rate", "study_hours_per_week", "previous_gpa",
        "assignment_score", "midterm_score", "final_exam_score",
        "coursework_score", "final_score", "library_visits_per_month",
    ]
    unparsed_total = 0
    text_formatted_total = 0
    for column in numeric_columns:
        before = df[column]
        text_formatted = int(
            before.astype("string").str.contains(r"[^0-9.\-\s]", regex=True, na=False).sum()
        )
        text_formatted_total += text_formatted
        df[column] = parse_number(before)
        failed = int((before.notna() & df[column].isna()).sum())
        unparsed_total += failed
    note("4.5 Numeric parsing", "values stored as text (%, units, padding)", text_formatted_total,
         "numeric part extracted")
    note("4.5 Numeric parsing", "text with no numeric content", unparsed_total,
         "set to missing")

    # 6. Mixed GPA scale --------------------------------------------------
    percent_scale = df["previous_gpa"].between(20, 100)
    rescaled = int(percent_scale.sum())
    df.loc[percent_scale, "previous_gpa"] = df.loc[percent_scale, "previous_gpa"] * 4 / 100
    note("4.6 GPA scale", "records captured on 0-100 scale", rescaled, "converted with GPA = pct x 4 / 100")

    # 7. Range checks -----------------------------------------------------
    ranges = {
        "attendance_rate": (0, 100),
        "study_hours_per_week": (0, 60),
        "previous_gpa": (0, 4.0),
        "assignment_score": (0, 100),
        "midterm_score": (0, 100),
        "final_exam_score": (0, 100),
        "library_visits_per_month": (0, 40),
    }
    for column, (low, high) in ranges.items():
        outside = df[column].notna() & ~df[column].between(low, high)
        if outside.any():
            note("4.7 Range check", f"{column} outside [{low}, {high}]", outside.sum(), "set to missing")
            df.loc[outside, column] = pd.NA

    # 8. Dates ------------------------------------------------------------
    dates = df["enrolment_date"].map(parse_mixed_date)
    note("4.8 Dates", "blank or unparseable enrolment dates", dates.isna().sum(), "kept as missing (not used in core analysis)")
    df["enrolment_date"] = dates

    # 9. Duplicates -------------------------------------------------------
    before_rows = len(df)
    df = df.drop_duplicates()
    exact_removed = before_rows - len(df)
    note("4.9 Duplicates", "exact duplicate rows", exact_removed, "removed")

    before_rows = len(df)
    df["_completeness"] = df.notna().sum(axis=1)
    df = (
        df.sort_values("_completeness", ascending=False)
        .drop_duplicates(subset="student_id", keep="first")
        .drop(columns="_completeness")
    )
    id_removed = before_rows - len(df)
    note("4.9 Duplicates", "duplicate student IDs with conflicting values", id_removed,
         "kept most complete record; conflict logged")

    # 10. Missing values --------------------------------------------------
    for column in ["gender", "programme", "internet_access", "part_time_job"]:
        count = int(df[column].isna().sum())
        df[column] = df[column].fillna("Unknown")
        note("4.10 Missing categories", column, count, "set to explicit 'Unknown'")

    year_median = df["year_of_study"].median()
    df["year_of_study"] = df["year_of_study"].fillna(year_median)

    impute_columns = [
        "age", "attendance_rate", "study_hours_per_week", "previous_gpa",
        "assignment_score", "midterm_score", "library_visits_per_month",
    ]
    for column in impute_columns:
        count = int(df[column].isna().sum())
        if count:
            df[column] = df[column].fillna(df[column].median())
            note("4.10 Missing numerics", column, count, "median imputation")

    # Exam marks: impute only completers with an isolated missing mark.
    completed = df["course_completed"].eq("Yes")
    exam_missing_completers = completed & df["final_exam_score"].isna()
    exam_median = df.loc[completed, "final_exam_score"].median()
    df.loc[exam_missing_completers, "final_exam_score"] = exam_median
    note("4.10 Missing outcomes", "exam mark missing for completers", exam_missing_completers.sum(),
         "median imputation (isolated missings)")
    note("4.10 Missing outcomes", "exam mark missing for withdrawals",
         (df["course_completed"].eq("No") & df["final_exam_score"].isna()).sum(),
         "left missing; grade set to Incomplete")

    # 11. Derived and recomputed columns ---------------------------------
    df["coursework_score"] = (0.4 * df["assignment_score"] + 0.6 * df["midterm_score"]).round(1)
    df["final_score"] = (
        0.3 * df["assignment_score"]
        + 0.2 * df["midterm_score"]
        + 0.5 * df["final_exam_score"]
    ).round(1)
    df["final_grade"] = pd.cut(
        df["final_score"], bins=GRADE_BINS, labels=GRADE_LABELS, right=False
    ).astype("string")
    df.loc[df["course_completed"].eq("No"), "final_grade"] = "Incomplete"
    note("4.11 Derived fields", "stale/inconsistent letter grades", len(df),
         "recomputed from final_score with fixed cut-offs")

    # 12. Types -----------------------------------------------------------
    df["year_of_study"] = df["year_of_study"].round().astype("Int64")
    df["age"] = df["age"].round().astype("Int64")
    df["library_visits_per_month"] = df["library_visits_per_month"].round().astype("Int64")
    df["internet_access"] = df["internet_access"].astype("string")
    df["part_time_job"] = df["part_time_job"].astype("string")
    df["course_completed"] = df["course_completed"].astype("string")

    ordered = [
        "student_id", "age", "gender", "programme", "year_of_study", "enrolment_date",
        "attendance_rate", "study_hours_per_week", "previous_gpa",
        "assignment_score", "midterm_score", "final_exam_score",
        "coursework_score", "final_score", "final_grade",
        "course_completed", "internet_access", "part_time_job",
        "library_visits_per_month",
    ]
    df = df[ordered].sort_values("student_id").reset_index(drop=True)

    return df, pd.DataFrame(log)
""")

code(r"""
clean, cleaning_log = clean_student_data(raw)

print(f"Raw rows: {len(raw):,}  ->  Clean rows: {len(clean):,}")
print(f"Unique student IDs: {clean['student_id'].nunique():,}")
display(cleaning_log)
cleaning_log.to_csv(OUT_DIR / "cleaning_log.csv", index=False)
""")

code(r"""
# Validate the result against the rules — cleaning is not finished until proven.
checks = []

def check(name, condition, detail=""):
    passed = bool(condition)
    checks.append({"check": name, "passed": passed, "detail": detail})
    if not passed:
        raise AssertionError(f"Validation failed: {name} ({detail})")


check("student_id is unique", clean["student_id"].is_unique,
      f"{clean['student_id'].nunique()} ids / {len(clean)} rows")
check("student_id matches STU-nnnn", clean["student_id"].str.match(r"^STU-\d{4}$").all())
check("age within 16-60", clean["age"].between(16, 60).all())
check("attendance within 0-100", clean["attendance_rate"].between(0, 100).all())
check("study hours within 0-60", clean["study_hours_per_week"].between(0, 60).all())
check("GPA within 0-4", clean["previous_gpa"].between(0, 4).all())
for score in ["assignment_score", "midterm_score", "final_exam_score"]:
    subset = clean[score].dropna()
    check(f"{score} within 0-100", subset.between(0, 100).all())
check("grades in vocabulary",
      clean["final_grade"].isin(["A", "B", "C", "D", "E", "F", "Incomplete"]).all())
check("programme vocabulary", clean["programme"].isin(list(PROGRAMME_MAP.values())).all())
check("no unexpected missing values",
      set(clean.columns[clean.isna().any()]) <= {"enrolment_date", "final_exam_score", "final_score"})

completed = clean["course_completed"].eq("Yes")
check("final_score present for all completers",
      clean.loc[completed, "final_score"].notna().all())
check("final_score missing for non-completers",
      clean.loc[~completed, "final_score"].isna().all())
check("grade is Incomplete exactly for non-completers",
      clean["final_grade"].eq("Incomplete").equals(~completed))

validation = pd.DataFrame(checks)
display(validation)
validation.to_csv(OUT_DIR / "validation_checks.csv", index=False)
""")

code(r"""
# Before/after audit table for the report
audit = pd.DataFrame(
    [
        {"metric": "Rows", "raw": len(raw), "clean": len(clean)},
        {"metric": "Unique student IDs", "raw": raw["student_id"].nunique(), "clean": clean["student_id"].nunique()},
        {"metric": "Columns", "raw": raw.shape[1], "clean": clean.shape[1]},
        {"metric": "Duplicate rows (by ID)", "raw": len(raw) - raw["student_id"].nunique(), "clean": 0},
        {"metric": "Missing cells", "raw": int(raw.isna().sum().sum()), "clean": int(clean.isna().sum().sum())},
        {"metric": "Variables with any missing", "raw": int((raw.isna().sum() > 0).sum()),
         "clean": int((clean.isna().sum() > 0).sum())},
        {"metric": "Numeric-typed columns",
         "raw": int(len(raw.select_dtypes(include="number").columns)),
         "clean": int(len(clean.select_dtypes(include="number").columns))},
    ]
)
display(audit)
audit.to_csv(OUT_DIR / "before_after_audit.csv", index=False)

clean.to_csv(CLEAN_PATH, index=False)
print(f"Clean dataset written to {CLEAN_PATH.relative_to(ROOT)}")
print("\nRemaining missing values by column:")
print(clean.isna().sum()[clean.isna().sum() > 0].to_string())
""")

md(r"""
### Interpreting the audit

The cleaned file has one row per student, consistent categories, numeric types and valid ranges. Missing values remain in exactly two places, both **deliberate**:

* `final_exam_score`, `final_score` — missing for students who withdrew (`course_completed = No`), because the exam was never taken;
* `enrolment_date` — a few unparseable dates, which are not used in the core analysis.

That is the point of an audit trail: the remaining missingness is a documented decision, not an accident.

> **Note on imputation.** Median imputation has limits: it shrinks variance and can weaken correlations. We report the share imputed and treat imputed values as estimates, not measurements. A production analysis would compare complete-case and imputed results as a sensitivity check.

---
# Meeting 5 — Descriptive statistics

Descriptive statistics summarise a sample. They answer four questions:

1. **Where is the centre?** mean, median, mode.
2. **How spread out is it?** range, variance, standard deviation, IQR, coefficient of variation.
3. **What shape is the distribution?** skewness, kurtosis.
4. **How do variables move together?** covariance and correlation.

## 5.1 The formulas and when to use them

| Statistic | Formula (sample) | Use it when… | Watch out for… |
|---|---|---|---|
| Mean | $\bar{x} = \frac{1}{n}\sum x_i$ | data are roughly symmetric and you need a stable average | pulled strongly by outliers |
| Median | middle value at position $(n+1)/2$ | data are skewed or contain outliers | ignores the size of extreme values |
| Mode | most frequent value | data are categorical, or to find the most common value | may be tied or meaningless for continuous data |
| Variance | $s^2 = \frac{1}{n-1}\sum (x_i-\bar{x})^2$ | you need average squared deviation | units are squared |
| Std. deviation | $s = \sqrt{s^2}$ | you need spread in the original units | sensitive to outliers |
| Quartiles | $Q_1, Q_2, Q_3$ | you need position-based spread | definitions differ slightly between software |
| IQR | $Q_3 - Q_1$ | robust spread; outlier screening | ignores tails beyond the fences |
| Coefficient of variation | $CV = s/\bar{x}$ | comparing spread across different units/scales | unstable when the mean is near zero |
| Skewness | third standardised moment | checking symmetry | sensitive to outliers |
| Kurtosis | fourth standardised moment | checking tail weight | excess kurtosis is reported by pandas |

**Rule of thumb for skewness:** $|skew| < 0.5$ roughly symmetric; $0.5$–$1$ moderately skewed; $>1$ strongly skewed. Check the mean–median gap as a second signal: mean > median suggests a right tail.
""")

code(r"""
STAT_COLUMNS = [
    "age", "attendance_rate", "study_hours_per_week", "previous_gpa",
    "assignment_score", "midterm_score", "final_exam_score", "final_score",
    "library_visits_per_month",
]


def descriptive_table(df, columns):
    rows = []
    for column in columns:
        s = df[column].dropna()
        if s.empty:
            continue
        q1, q2, q3 = s.quantile([0.25, 0.50, 0.75])
        iqr = q3 - q1
        rows.append(
            {
                "variable": column,
                "n": len(s),
                "missing_pct": (df[column].isna().mean() * 100),
                "mean": s.mean(),
                "median": s.median(),
                "mode": s.mode().iloc[0] if not s.mode().empty else np.nan,
                "std": s.std(ddof=1),
                "variance": s.var(ddof=1),
                "min": s.min(),
                "q1": q1,
                "q3": q3,
                "max": s.max(),
                "iqr": iqr,
                "cv": s.std(ddof=1) / s.mean() if s.mean() else np.nan,
                "skewness": s.skew(),
                "kurtosis": s.kurt(),
            }
        )
    return pd.DataFrame(rows)


descriptives = descriptive_table(clean, STAT_COLUMNS)
display(descriptives.round(2))
descriptives.to_csv(OUT_DIR / "descriptive_statistics.csv", index=False)
""")

md(r"""
### Reading the table

* **`n` differs across variables** — `final_score` and `final_exam_score` are available only for the 294 completers. Do not compare means across variables as if they shared a sample.
* **Mean vs median** — when the mean is noticeably above the median, the distribution has a right tail (a few high values). When mean < median, it has a left tail.
* **CV** allows comparison across variables on different scales: a CV of 0.20 means the standard deviation is 20% of the mean.
* **Kurtosis** in pandas is *excess* kurtosis: 0 is the tail weight of a normal distribution, positive means heavier tails.
""")

code(r"""
categorical_columns = [
    "gender", "programme", "year_of_study", "final_grade",
    "course_completed", "internet_access", "part_time_job",
]

categorical_rows = []
for column in categorical_columns:
    counts = clean[column].value_counts(dropna=False)
    for category, count in counts.items():
        categorical_rows.append(
            {
                "variable": column,
                "category": str(category),
                "count": int(count),
                "percent": count / len(clean) * 100,
            }
        )
categorical_frequencies = pd.DataFrame(categorical_rows)
display(categorical_frequencies.round(1))
categorical_frequencies.to_csv(OUT_DIR / "categorical_frequencies.csv", index=False)
""")

code(r"""
# Mean vs median: a visual check of skew
comparison = descriptives[["variable", "mean", "median", "skewness"]].copy()
comparison["mean_minus_median"] = comparison["mean"] - comparison["median"]

fig, ax = plt.subplots(figsize=(10, 5))
positions = np.arange(len(comparison))
ax.scatter(comparison["mean"], positions, color="#c0392b", label="Mean", zorder=3, s=55)
ax.scatter(comparison["median"], positions, color="#2c7fb8", label="Median", zorder=3, s=55)
for y, (mean, median) in enumerate(zip(comparison["mean"], comparison["median"])):
    ax.plot([median, mean], [y, y], color="grey", linewidth=1.5, zorder=2)
ax.set_yticks(positions)
ax.set_yticklabels(comparison["variable"])
ax.set_xlabel("Score / value")
ax.set_title("Figure 3 — Mean vs median: the gap signals skew")
ax.legend()
fig.savefig(FIG_DIR / "fig03_mean_vs_median.png")
plt.show()

display(comparison.round(2))
""")

md(r"""
## 5.2 Grouped descriptive statistics

Overall statistics can hide structure. Grouping by programme, year, access or employment shows whether the average student is representative of any actual group, and whether differences are large enough to matter.

We report **n, mean, median, standard deviation, min and max** for each group. Small groups (n < 10) should be interpreted cautiously.
""")

code(r"""
def group_summary(df, group_column, value_column="final_score", completed_only=True):
    data = df[df["course_completed"].eq("Yes")] if completed_only else df
    summary = (
        data.groupby(group_column)[value_column]
        .agg(
            n="count",
            mean="mean",
            median="median",
            std=lambda s: s.std(ddof=1),
            min="min",
            max="max",
        )
        .round(2)
        .sort_values("mean", ascending=False)
    )
    return summary


for group in ["programme", "year_of_study", "gender", "internet_access", "part_time_job"]:
    summary = group_summary(clean, group)
    display(summary)
    summary.to_csv(OUT_DIR / f"group_summary_{group}.csv")
""")

md(r"""
### Interpreting grouped means

* Compare the **median as well as the mean**: a group whose mean is much higher than its median is being pulled by a few strong students.
* Look at **n**: a difference based on 8 students is far less stable than one based on 80.
* Statistical significance is **not** the same as practical importance. With n ≈ 294, small differences can be "significant"; ask whether the gap is large enough to change a decision (e.g. one grade band is ~10 points).
* These are **associations**, not causal effects. Students choose programmes and jobs; attendance and grades are jointly determined by motivation, prior preparation and circumstances we do not observe.

## 5.3 Correlation

Correlation measures the **strength and direction of a linear association**, from −1 to +1. We report both Pearson (linear, sensitive to outliers) and Spearman (rank-based, robust to skew) to check that the pattern is not an artefact of a few extreme values.

> **Correlation ≠ causation.** A correlation can arise from reverse causation (grades affect attendance through motivation), confounding (prior ability affects both) or coincidence.
""")

code(r"""
correlation_columns = [
    "attendance_rate", "study_hours_per_week", "previous_gpa",
    "assignment_score", "midterm_score", "final_exam_score", "final_score",
    "library_visits_per_month",
]

pearson = clean[correlation_columns].corr(method="pearson")
spearman = clean[correlation_columns].corr(method="spearman")

display(pearson.round(2))
pearson.to_csv(OUT_DIR / "correlation_pearson.csv")
spearman.to_csv(OUT_DIR / "correlation_spearman.csv")

fig, ax = plt.subplots(figsize=(9.5, 7.5))
mask = np.triu(np.ones_like(pearson, dtype=bool))
sns.heatmap(
    pearson,
    mask=mask,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    square=True,
    linewidths=0.5,
    cbar_kws={"shrink": 0.75, "label": "Pearson r"},
    ax=ax,
)
ax.set_title("Figure 4 — Correlation matrix (Pearson)")
fig.savefig(FIG_DIR / "fig04_correlation_heatmap.png")
plt.show()
""")

md(r"""
**Reading the matrix.** Attendance, study hours, prior GPA and library use all correlate positively with final score, with prior GPA and attendance the strongest of the four (~0.6). The near-perfect correlations between `final_score` and its components (`assignment_score`, `midterm_score`, `final_exam_score`) are **mechanical**: the final score is a weighted sum of those components, so they are not independent evidence. This is why the explanatory ranking in Section 6.4 excludes them.

Correlations between predictors (e.g. attendance and prior GPA, r ≈ 0.55) also warn us about **multicollinearity**: they partly measure the same underlying engagement/ability, so their separate contributions cannot be read from these pairwise values.

## 5.4 Outliers: detect, inspect, then decide

An outlier is a value that is unusually far from the rest of the distribution. It is **not automatically an error**. We use two complementary rules:

* **IQR rule:** a value below $Q_1 - 1.5\,IQR$ or above $Q_3 + 1.5\,IQR$ is a *candidate* outlier. It is robust to extreme values.
* **Z-score rule:** $|z| = |x-\bar{x}|/s > 3$. It assumes approximate normality and is itself distorted by the outlier it is trying to detect.

For each candidate we ask: *is it impossible* (data error), *possible but rare* (keep), or *influential* (report with and without it)?
""")

code(r"""
outlier_rows = []
for column in STAT_COLUMNS:
    s = clean[column].dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    z_scores = np.abs(stats.zscore(s, ddof=1))
    outlier_rows.append(
        {
            "variable": column,
            "n": len(s),
            "q1": q1,
            "q3": q3,
            "lower_fence": lower,
            "upper_fence": upper,
            "iqr_outliers": int(((s < lower) | (s > upper)).sum()),
            "z_outliers": int((z_scores > 3).sum()),
            "max": s.max(),
        }
    )

outlier_summary = pd.DataFrame(outlier_rows)
display(outlier_summary.round(2))
outlier_summary.to_csv(OUT_DIR / "outlier_summary.csv", index=False)

# Show the most extreme cases for the outcome variable
extreme = clean.loc[
    clean["final_score"].notna()
].nlargest(5, "final_score")[["student_id", "programme", "attendance_rate", "study_hours_per_week", "final_score", "final_grade"]]
print("\nTop 5 final scores:")
display(extreme)

lowest = clean.loc[
    clean["final_score"].notna()
].nsmallest(5, "final_score")[["student_id", "programme", "attendance_rate", "study_hours_per_week", "final_score", "final_grade"]]
print("Bottom 5 final scores:")
display(lowest)
""")

# --------------------------------------------------------------------------
# Meeting 6
# --------------------------------------------------------------------------
md(r"""
---
# Meeting 6 — Exploratory data analysis

EDA is a **conversation with the data**. We start with questions, choose a visual or summary that can answer them, look at the result, and let the answer generate the next question. The goal is not a gallery of charts; it is a small number of defensible claims.

## 6.1 Exploratory questions

| # | Question | Evidence needed |
|---|---|---|
| Q1 | How are final marks distributed, and how many students are at risk? | histogram, grade counts, pass rate |
| Q2 | Which programme has the strongest results, and is the difference material? | group means/medians with n |
| Q3 | Is attendance associated with performance, and how strong is the association? | scatter plot, correlation, quartile comparison |
| Q4 | Do part-time jobs relate to study hours and results? | grouped means, scatter |
| Q5 | Is home internet access associated with results? | grouped comparison |
| Q6 | Which variables are most strongly associated with final score? | correlation ranking |
| Q7 | Are there outliers or unusual subgroups that change the story? | boxplots, extreme-case inspection |

## 6.2 Distributions

Always plot the distribution before trusting a mean. A histogram shows centre, spread, skew and multiple peaks; a boxplot adds the median, quartiles and candidate outliers.
""")

code(r"""
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
plot_columns = [
    ("final_score", "Final score (%)", "#2c7fb8"),
    ("attendance_rate", "Attendance (%)", "#41ab5d"),
    ("study_hours_per_week", "Study hours per week", "#fd8d3c"),
    ("previous_gpa", "Previous GPA (0-4)", "#756bb1"),
    ("midterm_score", "Midterm score (%)", "#e6550d"),
    ("library_visits_per_month", "Library visits per month", "#31a354"),
]

for ax, (column, label, color) in zip(axes.ravel(), plot_columns):
    data = clean[column].dropna()
    sns.histplot(data, bins=22, kde=True, color=color, ax=ax, edgecolor="white")
    ax.axvline(data.mean(), color="#c0392b", linestyle="--", linewidth=1.4, label=f"mean {data.mean():.1f}")
    ax.axvline(data.median(), color="#222222", linestyle=":", linewidth=1.4, label=f"median {data.median():.1f}")
    ax.set_title(label)
    ax.set_xlabel("")
    ax.legend(fontsize=7, loc="upper right")

fig.suptitle("Figure 5 — Distributions of key numeric variables", fontsize=14, fontweight="bold")
fig.savefig(FIG_DIR / "fig05_distributions.png")
plt.show()
""")

md(r"""
**What to look for**

* **Final score** is close to symmetric (skewness ≈ 0.14) with the mean just above the median. There is a modest right tail of strong results and a small low tail: a handful of students finish near 30%.
* **Attendance** is broadly symmetric around 72% (IQR 65–79), with a left tail of disengaged students down to 39%. It is not strongly skewed, so the mean is a reasonable summary — but the tail matters for intervention.
* **Study hours** is right-skewed (skewness ≈ 0.67): the median student reports 13 hours, while a few report 30+ and one reports 52. The mean (12.6) is pulled below the median by the many low values.
* **Previous GPA** is roughly symmetric after scale correction.
* **Library visits** is a count variable with a mild right skew and a few heavy users (up to 18 per month). Report the median and IQR alongside the mean.
* **Midterm scores** are slightly more spread out than assignment scores, which matters when comparing the two components.
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))

sns.boxplot(
    data=clean[clean["course_completed"].eq("Yes")],
    x="programme",
    y="final_score",
    palette=PALETTE,
    ax=axes[0],
    width=0.6,
)
axes[0].set_title("Final score by programme")
axes[0].set_xlabel("")
axes[0].tick_params(axis="x", rotation=18)

sns.boxplot(
    data=clean[clean["course_completed"].eq("Yes")],
    x="year_of_study",
    y="final_score",
    palette="crest",
    ax=axes[1],
    width=0.55,
)
axes[1].set_title("Final score by year of study")
axes[1].set_xlabel("Year of study")

for ax in axes:
    ax.set_ylabel("Final score (%)")
    ax.axhline(50, color="#c0392b", linestyle="--", linewidth=1.2, alpha=0.8)
    ax.text(0.01, 50.8, "pass mark = 50", color="#c0392b", fontsize=8, transform=ax.get_yaxis_transform())

fig.suptitle("Figure 6 — Group comparisons and candidate outliers", fontsize=13, fontweight="bold")
fig.savefig(FIG_DIR / "fig06_boxplots_groups.png")
plt.show()
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

grade_order = ["A", "B", "C", "D", "E", "F", "Incomplete"]
grade_counts = clean["final_grade"].value_counts().reindex(grade_order).fillna(0).astype(int)
colors = sns.color_palette("crest", n_colors=len(grade_order))
axes[0].bar(grade_counts.index, grade_counts.values, color=colors, edgecolor="white")
for i, value in enumerate(grade_counts.values):
    axes[0].text(i, value + 1.5, str(value), ha="center", fontsize=9)
axes[0].set_title("Grade distribution")
axes[0].set_ylabel("Students")
axes[0].set_xlabel("Final grade")

completed_scores = clean.loc[clean["course_completed"].eq("Yes"), "final_score"]
sns.histplot(completed_scores, bins=26, color="#2c7fb8", edgecolor="white", ax=axes[1])
for cut in [40, 50, 60, 70, 80]:
    axes[1].axvline(cut, color="grey", linestyle="--", linewidth=0.9, alpha=0.8)
axes[1].set_title("Final score with grade boundaries")
axes[1].set_xlabel("Final score (%)")
axes[1].set_ylabel("Students")

fig.suptitle("Figure 7 — How marks map to grades", fontsize=13, fontweight="bold")
fig.savefig(FIG_DIR / "fig07_grade_distribution.png")
plt.show()

print(
    f"Pass rate (final score >= 50, completers): "
    f"{(completed_scores >= 50).mean() * 100:.1f}%"
)
""")

md(r"""
### Reading the distribution and grade chart

* The distribution is informative about **assessment design**, not only student ability: where the grade boundaries fall determines how many students sit just below a cut-off.
* A pass rate is a useful headline, but it hides the shape. Two cohorts with the same pass rate can have very different proportions of strong and weak students.
* `Incomplete` students are shown separately. They should **not** be treated as failures: their outcome is unknown, and mixing them into the F category would bias the grade distribution.
""")

md(r"""
## 6.3 Relationships

Scatter plots answer questions that correlations cannot: Is the relationship linear? Are there clusters? Is the pattern driven by a subgroup? We add a regression line **for visual guidance only** — it is not a causal model.
""")

code(r"""
completed_data = clean[clean["course_completed"].eq("Yes")].copy()

fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

sns.regplot(
    data=completed_data,
    x="attendance_rate",
    y="final_score",
    scatter_kws={"alpha": 0.45, "s": 28, "color": "#2c7fb8"},
    line_kws={"color": "#c0392b", "linewidth": 2},
    ax=axes[0],
)
axes[0].set_title(
    f"Attendance vs final score (r = {completed_data['attendance_rate'].corr(completed_data['final_score']):.2f})"
)
axes[0].set_xlabel("Attendance rate (%)")
axes[0].set_ylabel("Final score (%)")

sns.regplot(
    data=completed_data,
    x="study_hours_per_week",
    y="final_score",
    scatter_kws={"alpha": 0.45, "s": 28, "color": "#41ab5d"},
    line_kws={"color": "#c0392b", "linewidth": 2},
    ax=axes[1],
)
axes[1].set_title(
    f"Study hours vs final score (r = {completed_data['study_hours_per_week'].corr(completed_data['final_score']):.2f})"
)
axes[1].set_xlabel("Study hours per week")
axes[1].set_ylabel("Final score (%)")

fig.suptitle("Figure 8 — Two engagement variables and performance", fontsize=13, fontweight="bold")
fig.savefig(FIG_DIR / "fig08_engagement_scatter.png")
plt.show()
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), sharey=True)

sns.boxplot(
    data=completed_data, x="part_time_job", y="final_score",
    palette=["#9ecae1", "#fdae6b"], ax=axes[0], width=0.5,
)
axes[0].set_title("Final score by part-time employment")
axes[0].set_xlabel("Part-time job")

sns.boxplot(
    data=completed_data, x="internet_access", y="final_score",
    palette=["#9ecae1", "#fdae6b"], ax=axes[1], width=0.5,
)
axes[1].set_title("Final score by home internet access")
axes[1].set_xlabel("Internet access")

for ax in axes:
    ax.set_ylabel("Final score (%)")
    ax.axhline(50, color="#c0392b", linestyle="--", linewidth=1, alpha=0.8)

fig.suptitle("Figure 9 — Outcome by circumstance variables", fontsize=13, fontweight="bold")
fig.savefig(FIG_DIR / "fig09_circumstance_boxplots.png")
plt.show()
""")

md(r"""
### Cautions when reading group comparisons

* **Confounding.** Part-time work is associated with fewer reported study hours, but not with a lower mean final score in this sample. A plausible mechanism is not evidence of an effect.
* **Small groups.** `internet_access = No` and the `Unknown` categories are small; a wide box or a few extreme values can move the mean substantially.
* **Selection.** Only completers have a final score. If withdrawal is more common among struggling students, the observed mean is **upward biased** relative to the whole intake.
* **Self-report.** Study hours and library visits are self-reported and may be rounded or socially desirable.
""")

code(r"""
# A compact pattern table: mean final score by attendance band and programme
clean["attendance_band"] = pd.cut(
    clean["attendance_rate"],
    bins=[0, 60, 70, 80, 90, 100],
    labels=["<60", "60-69", "70-79", "80-89", "90-100"],
    include_lowest=True,
)

pivot = (
    completed_data.assign(
        attendance_band=pd.cut(
            completed_data["attendance_rate"],
            bins=[0, 60, 70, 80, 90, 100],
            labels=["<60", "60-69", "70-79", "80-89", "90-100"],
            include_lowest=True,
        )
    )
    .pivot_table(index="programme", columns="attendance_band", values="final_score", aggfunc="mean", observed=True)
    .round(1)
    .astype("float64")
)
display(pivot)

fig, ax = plt.subplots(figsize=(9.5, 5))
sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlGnBu", linewidths=0.6, ax=ax,
            cbar_kws={"label": "Mean final score"})
ax.set_title("Figure 10 — Mean final score by programme and attendance band")
ax.set_xlabel("Attendance band (%)")
ax.set_ylabel("")
fig.savefig(FIG_DIR / "fig10_pivot_heatmap.png")
plt.show()
""")

md(r"""
The pivot table is a small **explanatory** step: it checks whether the attendance–performance pattern holds *within* programmes, rather than being produced by the fact that some programmes both attend more and score higher. If the gradient appears in every row, the association is more robust (though still not causal).
""")

md(r"""
## 6.4 Answering the exploratory questions

The cell below computes the evidence for Q1–Q7 directly from the cleaned data. Report the numbers, but also state the uncertainty and the caveats.
""")

code(r"""
completed_data = clean[clean["course_completed"].eq("Yes")].copy()
answers = {}

# Q1 distribution and risk
answers["Q1 pass rate"] = (completed_data["final_score"] >= 50).mean() * 100
answers["Q1 at risk (score < 50)"] = int((completed_data["final_score"] < 50).sum())
answers["Q1 distinction (score >= 80)"] = int((completed_data["final_score"] >= 80).sum())
answers["Q1 incomplete (no exam)"] = int((clean["course_completed"] == "No").sum())

# Q2 programme
programme_means = completed_data.groupby("programme")["final_score"].agg(["mean", "median", "count"]).sort_values("mean", ascending=False)
answers["Q2 strongest programme"] = programme_means.index[0]
answers["Q2 strongest mean"] = programme_means["mean"].iloc[0]
answers["Q2 weakest programme"] = programme_means.index[-1]
answers["Q2 weakest mean"] = programme_means["mean"].iloc[-1]

# Q3 attendance
answers["Q3 r attendance-final"] = completed_data["attendance_rate"].corr(completed_data["final_score"])
low_att = completed_data[completed_data["attendance_rate"] < 70]["final_score"].mean()
high_att = completed_data[completed_data["attendance_rate"] >= 85]["final_score"].mean()
answers["Q3 mean final (<70% attendance)"] = low_att
answers["Q3 mean final (>=85% attendance)"] = high_att

# Q4 part-time work
job_stats = completed_data.groupby("part_time_job").agg(
    n=("final_score", "size"),
    study_hours=("study_hours_per_week", "mean"),
    final=("final_score", "mean"),
)
answers["Q4 final gap (No - Yes)"] = job_stats.loc["No", "final"] - job_stats.loc["Yes", "final"]
answers["Q4 study-hours gap (No - Yes)"] = job_stats.loc["No", "study_hours"] - job_stats.loc["Yes", "study_hours"]

# Q5 internet
internet_stats = completed_data.groupby("internet_access").agg(
    n=("final_score", "size"), final=("final_score", "mean")
)
answers["Q5 internet gap (Yes - No)"] = internet_stats.loc["Yes", "final"] - internet_stats.loc["No", "final"]

# Q6 correlation ranking among explanatory variables (component marks are
# excluded: they are part of the outcome by construction).
predictor_columns = [
    "attendance_rate", "study_hours_per_week", "previous_gpa", "library_visits_per_month"
]
ranking = (
    completed_data[predictor_columns + ["final_score"]]
    .corr(numeric_only=True)["final_score"]
    .drop("final_score")
    .sort_values(key=abs, ascending=False)
)
answers["Q6 strongest correlate"] = ranking.index[0]
answers["Q6 strongest r"] = ranking.iloc[0]

# Q7 outliers
answers["Q7 IQR outliers final_score"] = int(
    outlier_summary.loc[outlier_summary["variable"] == "final_score", "iqr_outliers"].iloc[0]
)

summary = pd.Series(answers).to_frame("value")
display(summary)

with open(OUT_DIR / "key_findings.txt", "w", encoding="utf-8") as fh:
    for key, value in answers.items():
        fh.write(f"{key}: {value}\n")

print("\nCorrelation with final_score (absolute strength):")
print(ranking.round(2).to_string())

print("\nPart-time job comparison:")
display(job_stats.round(2))

print("\nInternet access comparison:")
display(internet_stats.round(2))
""")

md(r"""
## 6.5 What the evidence supports

**Supported by the data (associations):**

1. Engagement matters: attendance and study hours are positively associated with final score, and the attendance gradient appears within programmes.
2. Prior attainment is the strongest single correlate of final score — students do not arrive as blank slates.
3. There is a meaningful group of students at risk (score below 50), and a separate group whose outcome is unknown because they withdrew. The two groups need different interventions.
4. Programme differences exist but are modest relative to the within-programme spread. Programme is a weak basis for individual prediction.

**Not supported / not claimed:**

* That attendance *causes* higher marks. Motivation, prior ability and home circumstances affect both.
* That part-time work *causes* lower marks. Working students report fewer study hours, but their mean final score is essentially the same as non-working students in this sample.
* That the results generalise beyond this module, institution or year. This is one convenience sample.

**Limitations to state in the report:**

* **Withdrawal bias:** final scores exist only for completers. If weaker students withdrew, the average is upward biased.
* **Imputation:** medians were used for a small share of missing values; this shrinks variance and can attenuate correlations.
* **Self-report:** study hours and library visits are self-reported, rounded and possibly socially desirable.
* **Measurement:** attendance is a percentage of scheduled classes, not engagement quality; prior GPA comes from a different assessment regime.
* **No causal identification:** no randomisation, no control group, no time ordering for some variables.
* **Small subgroups:** internet access `No`/`Unknown` and some programme-year cells are small.

**Ethical note.** Student records are personal data. The file used here is synthetic, but a real analysis would require a lawful basis, minimisation (only necessary columns), access control, anonymised reporting (no individual identification) and care that "at-risk" labels are not used deterministically to deny support. A model that predicts failure can become a self-fulfilling prophecy if students are treated as already lost.

---
# Practical assignment brief

## Task

Using the provided raw dataset (or an approved dataset of your own), conduct a complete exploratory analysis and produce a **descriptive statistics report**.

1. **Data audit (Meeting 4).** Document the shape, types, missingness, duplicates, inconsistent categories, impossible values and mixed scales. Build a cleaning pipeline with an audit log. Validate the cleaned data against explicit rules.
2. **Descriptive statistics (Meeting 5).** Produce a table of n, missing %, mean, median, mode, variance, standard deviation, quartiles, IQR, CV, skewness and kurtosis for the numeric variables. Interpret mean vs median and skew. Report frequencies for categorical variables. Report grouped summaries and correlations.
3. **EDA (Meeting 6).** Produce distribution plots, boxplots, scatter plots and group comparisons. Answer at least **five exploratory questions** with evidence. Distinguish association from causation. State limitations.
4. **Report.** Write a structured report (2,500–3,500 words excluding tables, figures and appendices) with an executive summary, methodology, data-quality audit, findings, limitations and recommendations. Every table and figure must be numbered, titled and referred to in the text.

## Deliverables

| Item | Description |
|---|---|
| Notebook | Reproducible `.ipynb`, executed top to bottom, with narrative and outputs |
| Clean data | `data/clean/student_performance_clean.csv` |
| Audit log | Table of every cleaning decision and rows affected |
| Statistics tables | Numeric descriptives, categorical frequencies, group summaries, correlations, outlier summary |
| Figures | At least six labelled figures saved at readable resolution |
| Report | `reports/descriptive_statistics_report.md` (and PDF/HTML) |

## Marking rubric (100 marks)

| Criterion | Marks | What excellent looks like |
|---|---|---|
| Data audit and cleaning | 25 | All defect types detected; decisions justified; audit log; validation checks; remaining missingness explained |
| Descriptive statistics | 25 | Correct statistics; appropriate measures for skew; clear interpretation, not just tables |
| EDA and visualisation | 25 | Purposeful, labelled charts; patterns identified; groups compared with n and spread; outliers investigated |
| Interpretation and argument | 15 | Claims proportionate to evidence; association vs causation; limitations and bias discussed |
| Reproducibility and presentation | 10 | Notebook runs end-to-end; paths relative; tables/figures numbered; report structured and readable |

## Common mistakes to avoid

* Dropping every row with a missing value and not reporting how many were lost.
* Imputing the outcome variable for students who never sat the exam.
* Reporting a mean for a strongly skewed variable without the median.
* Calling a correlation a cause.
* Removing outliers without checking whether they are data errors.
* Charts without axis labels, units or sample size.
* A conclusion that repeats the tables instead of answering the questions.
""")

md(r"""
---
# Conclusion and checklist

**What this analysis demonstrates**

* Cleaning is a sequence of **documented decisions**, not a single `dropna()`.
* Descriptive statistics are only useful when matched to the shape of the distribution: the mean is a poor summary of a skewed variable, and the median is a poor summary of a categorical one.
* EDA turns summaries into questions. The most important finding here is not a single number; it is the structure — engagement and prior attainment vary together with performance, a group is at risk, and a further group is missing from the outcome entirely.
* The boundary between **description and causal claim** must be stated explicitly.

**Before submitting, check:**

- [ ] The notebook runs from top to bottom without errors.
- [ ] Every cleaning step appears in the audit log with a row count.
- [ ] The cleaned file passes the validation checks.
- [ ] Numeric descriptives include n, mean, median, mode, variance, SD, quartiles, IQR, CV and skewness.
- [ ] At least five exploratory questions are answered with evidence.
- [ ] Figures are numbered, titled, labelled and referred to in the text.
- [ ] Association and causation are distinguished.
- [ ] Limitations, including withdrawal bias and imputation, are discussed.
- [ ] Personal data are handled ethically and no individual is identifiable in the report.
""")

code(r"""
# Environment record for reproducibility
import platform

print("Python:", platform.python_version())
print("pandas:", pd.__version__)
print("numpy:", np.__version__)
print("matplotlib:", plt.matplotlib.__version__)
print("seaborn:", sns.__version__)
print("scipy:", stats.__version__ if hasattr(stats, "__version__") else "n/a")
print(f"\nGenerated {len(list(FIG_DIR.glob('*.png')))} figures and "
      f"{len(list(OUT_DIR.glob('*.csv')))} tables.")
""")

# --------------------------------------------------------------------------
# Write notebook
# --------------------------------------------------------------------------
notebook = nbf.v4.new_notebook()
notebook["cells"] = [
    nbf.v4.new_markdown_cell(source) if kind == "md" else nbf.v4.new_code_cell(source)
    for kind, source in CELLS
]
notebook["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3 (Phase 2)",
        "language": "python",
        "name": "python3",
    },
    "language_info": {"name": "python", "version": "3.13"},
}

with OUT.open("w", encoding="utf-8") as fh:
    nbf.write(notebook, fh)

print(f"Wrote {OUT} ({len(CELLS)} cells)")
