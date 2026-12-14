"""
Create a deliberately messy raw dataset for the Phase 2 practical assignment.

The dataset describes 320 undergraduate students on a first-year data literacy
module.  A clean "ground truth" is generated first, then realistic data-quality
defects are injected: missing values, duplicates, inconsistent labels, numbers
stored as text, impossible values, a mixed measurement scale and mixed date
formats.

Output
------
data/raw/student_performance_raw.csv   (messy, ~332 rows)
data/raw/data_dictionary.csv           (variable documentation)

Run from the project root:
    python scripts/make_raw_dataset.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

RNG = np.random.default_rng(2026)
N = 320

PROGRAMMES = [
    ("BSc Computer Science", 0.30),
    ("BSc Information Systems", 0.18),
    ("BSc Statistics", 0.16),
    ("BBA", 0.22),
    ("BA Communication", 0.14),
]
PROGRAMME_NAMES = [p for p, _ in PROGRAMMES]
PROGRAMME_PROBS = [w for _, w in PROGRAMMES]


def pick(k: int, exclude=()) -> np.ndarray:
    """Pick k distinct row positions, optionally excluding some positions."""
    pool = np.setdiff1d(np.arange(N), np.asarray(exclude, dtype=int))
    return RNG.choice(pool, size=k, replace=False)


def build_clean() -> pd.DataFrame:
    """Generate the underlying, complete student records."""
    gender = RNG.choice(["Female", "Male", "Other"], N, p=[0.52, 0.45, 0.03])
    programme = RNG.choice(PROGRAMME_NAMES, N, p=PROGRAMME_PROBS)
    year = RNG.choice([1, 2, 3, 4], N, p=[0.31, 0.28, 0.23, 0.18])

    # Age rises gently with year of study; most students are 18-24.
    age = np.clip(np.round(17.2 + year * 1.15 + RNG.normal(0, 1.7, N)), 17, 38)

    ability = RNG.normal(0, 1, N)  # latent academic preparation
    internet = RNG.choice(["Yes", "No"], N, p=[0.88, 0.12])
    job = RNG.choice(["Yes", "No"], N, p=[0.34, 0.66])

    attendance = np.clip(
        np.round(74 + 8 * ability + RNG.normal(0, 8, N)), 35, 100
    )
    study_hours = np.clip(
        np.round(14 + 5 * ability - 3 * (job == "Yes") + RNG.normal(0, 5, N)), 1, 40
    )
    previous_gpa = np.clip(
        np.round(2.75 + 0.42 * ability + RNG.normal(0, 0.30, N), 2), 1.2, 4.0
    )

    assignment = np.clip(
        np.round(67 + 8 * ability + 0.12 * (attendance - 74) + RNG.normal(0, 8, N)),
        0,
        100,
    )
    midterm = np.clip(
        np.round(63 + 9 * ability + 0.18 * (study_hours - 14) + RNG.normal(0, 9, N)),
        0,
        100,
    )

    # Completion depends on engagement: weaker/less engaged students are more
    # likely to withdraw.  This creates missing final-exam marks that are MAR.
    logit = 2.1 + 0.05 * (attendance - 74) + 0.35 * ability
    completed = RNG.random(N) < 1 / (1 + np.exp(-logit))

    final_exam = np.clip(
        np.round(
            60
            + 11 * ability
            + 0.20 * (study_hours - 14)
            + 0.10 * (attendance - 74)
            + 3 * (internet == "Yes")
            + RNG.normal(0, 10, N)
        ),
        0,
        100,
    ).astype(float)
    final_exam[~completed] = np.nan

    coursework = 0.4 * assignment + 0.6 * midterm
    final_score = 0.3 * assignment + 0.2 * midterm + 0.5 * final_exam

    def letter_grade(score: float) -> str:
        if pd.isna(score):
            return "Incomplete"
        if score >= 80:
            return "A"
        if score >= 70:
            return "B"
        if score >= 60:
            return "C"
        if score >= 50:
            return "D"
        if score >= 40:
            return "E"
        return "F"

    grades = [letter_grade(s) for s in final_score]

    start = pd.Timestamp("2023-09-04")
    enrolment = start + pd.to_timedelta(RNG.integers(0, 420, N), unit="D")

    library_visits = np.clip(
        np.round(6 + 2 * ability + RNG.normal(0, 3, N)), 0, 30
    ).astype(int)

    df = pd.DataFrame(
        {
            "student_id": [f"STU-{i:04d}" for i in range(1, N + 1)],
            "age": age.astype(int),
            "gender": gender,
            "programme": programme,
            "year_of_study": year.astype(int),
            "enrolment_date": enrolment,
            "attendance_rate": attendance.astype(float),
            "study_hours_per_week": study_hours.astype(float),
            "previous_gpa": previous_gpa,
            "assignment_score": assignment.astype(float),
            "midterm_score": midterm.astype(float),
            "final_exam_score": final_exam,
            "coursework_score": np.round(coursework, 1),
            "final_score": np.round(final_score, 1),
            "final_grade": grades,
            "course_completed": np.where(completed, "Yes", "No"),
            "internet_access": internet,
            "part_time_job": job,
            "library_visits_per_month": library_visits,
        }
    )
    return df


def build_raw(clean: pd.DataFrame) -> pd.DataFrame:
    """Inject realistic defects into a copy of the clean records."""
    raw = clean.copy()
    raw = raw.astype(object)  # allow mixed types, exactly like a messy CSV

    # ---------------------------------------------------------------- IDs
    for i in pick(3):
        raw.loc[i, "student_id"] = f"  {raw.loc[i, 'student_id'].lower()} "

    # ---------------------------------------------------------------- age
    age_missing = pick(4)
    age_text = pick(2, exclude=age_missing)
    for i in age_missing:
        raw.loc[i, "age"] = np.nan
    raw.loc[age_text[0], "age"] = "twenty"
    raw.loc[age_text[1], "age"] = " 22 "
    raw.loc[pick(1, exclude=age_missing)[0], "age"] = 7       # impossible
    raw.loc[pick(1, exclude=age_missing)[0], "age"] = 99      # impossible

    # ------------------------------------------------------------- gender
    gender_map = {"Female": "female", "Male": "male", "Other": "other"}
    for i in pick(12):
        value = raw.loc[i, "gender"]
        raw.loc[i, "gender"] = RNG.choice(
            ["F", "M", "Female ", " male", "FEMALE", "N/A", value]
        )
    for i in pick(4):
        raw.loc[i, "gender"] = np.nan

    # ---------------------------------------------------------- programme
    programme_variants = {
        "BSc Computer Science": ["Computer Science", "BSc CS", "comp sci"],
        "BSc Information Systems": ["Information Systems", "BSc IS", "info systems"],
        "BSc Statistics": ["Statistics", "BSc Stats", "stats"],
        "BBA": ["Business Administration", "business admin", "B.B.A"],
        "BA Communication": ["Communication", "BA Comm", "communication"],
    }
    for i in pick(28):
        current = raw.loc[i, "programme"]
        raw.loc[i, "programme"] = RNG.choice(programme_variants[current])

    # ------------------------------------------------------- year of study
    for i in pick(10):
        raw.loc[i, "year_of_study"] = f"Year {raw.loc[i, 'year_of_study']}"
    for i in pick(2):
        raw.loc[i, "year_of_study"] = np.nan
    for i in pick(2):  # impossible for a 3-year / 4-year programme
        raw.loc[i, "year_of_study"] = 5

    # --------------------------------------------------------- attendance
    att_missing = pick(8)
    for i in att_missing:
        raw.loc[i, "attendance_rate"] = np.nan
    for i in pick(24, exclude=att_missing):
        raw.loc[i, "attendance_rate"] = f"{float(raw.loc[i, 'attendance_rate']):.0f}%"
    for i in pick(6, exclude=att_missing):
        raw.loc[i, "attendance_rate"] = f"  {raw.loc[i, 'attendance_rate']}  "
    raw.loc[pick(1, exclude=att_missing)[0], "attendance_rate"] = 132.0  # impossible
    raw.loc[pick(1, exclude=att_missing)[0], "attendance_rate"] = -5.0   # impossible

    # ---------------------------------------------------------- study hours
    study_missing = pick(6)
    for i in study_missing:
        raw.loc[i, "study_hours_per_week"] = np.nan
    for i in pick(14, exclude=study_missing):
        raw.loc[i, "study_hours_per_week"] = (
            f"{float(raw.loc[i, 'study_hours_per_week']):.0f} hrs"
        )
    for i in pick(2, exclude=study_missing):
        raw.loc[i, "study_hours_per_week"] = -3.0
    raw.loc[pick(1, exclude=study_missing)[0], "study_hours_per_week"] = 52.0  # genuine outlier

    # ------------------------------------------------------------ GPA scale
    gpa_missing = pick(5)
    for i in gpa_missing:
        raw.loc[i, "previous_gpa"] = np.nan
    for i in pick(12, exclude=gpa_missing):
        # These records were captured on the 0-100 scale instead of 0-4.0.
        raw.loc[i, "previous_gpa"] = round(float(raw.loc[i, "previous_gpa"]) * 25, 1)
    raw.loc[pick(1, exclude=gpa_missing)[0], "previous_gpa"] = 4.6  # out of range
    for i in pick(3, exclude=gpa_missing):
        raw.loc[i, "previous_gpa"] = f" {raw.loc[i, 'previous_gpa']} "

    # ------------------------------------------------------------- scores
    for column, missing_n in [
        ("assignment_score", 7),
        ("midterm_score", 6),
        ("final_exam_score", 4),
    ]:
        missing = pick(missing_n)
        for i in missing:
            if pd.notna(raw.loc[i, column]):
                raw.loc[i, column] = np.nan
        for i in pick(10, exclude=missing):
            if pd.notna(raw.loc[i, column]):
                raw.loc[i, column] = f" {raw.loc[i, column]} "
        # A marker typo pushes a handful of marks above 100.
        for i in pick(3, exclude=missing):
            if pd.notna(raw.loc[i, column]):
                raw.loc[i, column] = float(raw.loc[i, column]) + RNG.integers(5, 19)
        for i in pick(1, exclude=missing):
            if pd.notna(raw.loc[i, column]):
                raw.loc[i, column] = -8.0

    # -------------------------------------------------- categorical binaries
    for column, variants in [
        ("internet_access", ["Yes", "yes", "Y", "TRUE", "No", "no", "N", "FALSE"]),
        ("part_time_job", ["Yes", "yes ", "Y", "No", "no", "N"]),
    ]:
        for i in pick(20):
            raw.loc[i, column] = RNG.choice(variants)
        for i in pick(3):
            raw.loc[i, column] = np.nan

    # --------------------------------------------------- library visits
    lib_missing = pick(9)
    for i in lib_missing:
        raw.loc[i, "library_visits_per_month"] = np.nan
    for i in pick(8, exclude=lib_missing):
        raw.loc[i, "library_visits_per_month"] = (
            f"{int(raw.loc[i, 'library_visits_per_month'])} visits"
        )
    raw.loc[pick(1, exclude=lib_missing)[0], "library_visits_per_month"] = -2

    # --------------------------------------------------------- dates
    dates = pd.to_datetime(raw["enrolment_date"])
    formats = RNG.choice(["iso", "slash", "long", "missing"], N, p=[0.42, 0.30, 0.20, 0.08])
    formatted = []
    for value, fmt in zip(dates, formats):
        if fmt == "iso":
            formatted.append(value.strftime("%Y-%m-%d"))
        elif fmt == "slash":
            formatted.append(value.strftime("%d/%m/%Y"))
        elif fmt == "long":
            formatted.append(value.strftime("%B %d, %Y"))
        else:
            formatted.append(np.nan)
    raw["enrolment_date"] = formatted

    # --------------------------------------------------------- grades
    grade_typos = pick(6)
    for i in grade_typos:
        if raw.loc[i, "final_grade"] != "Incomplete":
            raw.loc[i, "final_grade"] = RNG.choice(["a", "b", "A ", "C+", "PASS"])
    raw.loc[pick(2), "final_grade"] = "INC"  # inconsistent incomplete label

    # ------------------------------------------------------- duplicates
    # (a) exact duplicate submissions
    exact_dupes = raw.iloc[pick(8)].copy()
    # (b) same student submitted twice with conflicting marks
    conflicting = raw.iloc[pick(4)].copy()
    for pos in conflicting.index:
        if pd.notna(conflicting.loc[pos, "assignment_score"]):
            conflicting.loc[pos, "assignment_score"] = (
                float(conflicting.loc[pos, "assignment_score"]) - 6
            )

    raw = pd.concat([raw, exact_dupes, conflicting], ignore_index=True)
    raw = raw.sample(frac=1, random_state=11).reset_index(drop=True)
    return raw


def write_dictionary() -> None:
    rows = [
        ("student_id", "Unique student identifier (STU-nnnn)", "identifier",
         "STU-0001 to STU-0320", "3 IDs lower-case with stray spaces"),
        ("age", "Age in years at enrolment", "integer", "17-38",
         "missing; 'twenty'; 7 and 99; whitespace"),
        ("gender", "Self-reported gender", "category", "Female / Male / Other / Unknown",
         "F/M/N/A variants, mixed case, blanks"),
        ("programme", "Degree programme", "category",
         "5 programme names", "8 spelling/abbreviation variants"),
        ("year_of_study", "Current year of study", "integer", "1-4",
         "stored as 'Year 1'; missing; impossible value 5"),
        ("enrolment_date", "Date of first enrolment", "date", "2023-09-04 to 2024-10-28",
         "ISO, DD/MM/YYYY and 'Month D, YYYY' mixed; missing"),
        ("attendance_rate", "Share of scheduled classes attended (%)", "float", "0-100",
         "missing; '85%'; whitespace; 132; -5"),
        ("study_hours_per_week", "Self-reported weekly study hours", "float", "1-52",
         "missing; '12 hrs'; -3; genuine outlier 52"),
        ("previous_gpa", "Prior-year GPA", "float", "1.2-4.0",
         "missing; 12 records on 0-100 scale; 4.6; text"),
        ("assignment_score", "Coursework assignment mark (%)", "float", "0-100",
         "missing; whitespace; marks above 100; -8"),
        ("midterm_score", "Midterm test mark (%)", "float", "0-100",
         "missing; whitespace; marks above 100; -8"),
        ("final_exam_score", "Final examination mark (%)", "float", "0-100",
         "missing for withdrawals (MAR); whitespace; out-of-range"),
        ("coursework_score", "Weighted assignment + midterm mark (%)", "float", "0-100",
         "Missing where a component is missing"),
        ("final_score", "Weighted final module mark (%)", "float", "0-100",
         "Missing for students who did not complete"),
        ("final_grade", "Letter grade A-F, or Incomplete", "category", "A-F / Incomplete",
         "lower-case, 'A ', 'C+', 'PASS', 'INC' variants"),
        ("course_completed", "Whether the student completed the module", "category", "Yes / No",
         "No defects"),
        ("internet_access", "Reliable internet access at home", "category", "Yes / No / Unknown",
         "yes/Y/TRUE/FALSE variants; missing"),
        ("part_time_job", "Whether the student works part-time", "category", "Yes / No / Unknown",
         "yes/Y/N variants; missing"),
        ("library_visits_per_month", "Self-reported library visits per month", "integer", "0-30",
         "missing; '8 visits'; -2"),
    ]

    dictionary = pd.DataFrame(
        rows,
        columns=["column", "description", "type", "valid_values", "known_issues_in_raw"],
    )
    dictionary.to_csv(RAW_DIR / "data_dictionary.csv", index=False)


def main() -> None:
    clean = build_clean()
    raw = build_raw(clean)

    raw.to_csv(RAW_DIR / "student_performance_raw.csv", index=False)
    write_dictionary()

    print(f"Raw rows: {len(raw)}  |  valid student IDs: {clean['student_id'].nunique()}")
    print(f"Raw shape: {raw.shape}")
    print(f"Written to: {RAW_DIR / 'student_performance_raw.csv'}")


if __name__ == "__main__":
    main()
