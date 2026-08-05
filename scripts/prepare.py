"""Build the analysis dataset and write it as a real SPSS .sav file.

Joins the NHANES components, derives the outcome variables, and writes a `.sav`
carrying the metadata an SPSS user expects: variable labels, value labels,
and measure levels. That file is then read by BOTH implementations -- Python
here and R via `haven` -- so the parity comparison cannot be confounded by the
two sides having been fed different data.

THE JOIN IS ON SEQN, the respondent sequence number, and it is a LEFT join from
demographics. Inner-joining every component would silently drop everyone who
skipped a component, and since attendance is related to age and health, that
drop is not random -- it would bias the estimates in the same direction the
weights exist to correct.

MISSING VALUES ARE NOT ZEROS. NHANES codes refusals and don't-knows as 7/9 or
77/99 depending on the item; treating those as data turns a refusal into a
diagnosis. Each is mapped explicitly.
"""

import logging
import pathlib

import numpy as np
import pandas as pd
import pyreadstat

from ingest import nhanes

log = logging.getLogger(__name__)
ROOT = pathlib.Path(__file__).parent.parent
DATA = ROOT / "data"

# SPSS measure levels, per variable. Getting these right is what makes the .sav
# usable rather than merely readable -- SPSS uses them to decide which
# procedures a variable may enter.
MEASURE = {
    "SEQN": "nominal", "SDMVSTRA": "nominal", "SDMVPSU": "nominal",
    "WTMEC2YR": "scale", "WTINT2YR": "scale", "RIDAGEYR": "scale",
    "RIAGENDR": "nominal", "RIDRETH3": "nominal", "INDFMPIR": "scale",
    "BMXBMI": "scale", "BMXWT": "scale", "BMXHT": "scale", "BPXSY1": "scale",
    "obese": "nominal", "diabetes": "nominal", "older": "nominal",
    "female": "nominal",
}

VARIABLE_LABELS = {
    "SEQN": "Respondent sequence number",
    "SDMVSTRA": "Masked variance pseudo-stratum",
    "SDMVPSU": "Masked variance pseudo-PSU",
    "WTMEC2YR": "Full sample 2 year MEC exam weight",
    "WTINT2YR": "Full sample 2 year interview weight",
    "RIDAGEYR": "Age in years at screening",
    "RIAGENDR": "Gender",
    "RIDRETH3": "Race/Hispanic origin with NH Asian",
    "INDFMPIR": "Ratio of family income to poverty",
    "BMXBMI": "Body Mass Index (kg/m**2)",
    "BMXWT": "Weight (kg)",
    "BMXHT": "Standing Height (cm)",
    "BPXSY1": "Systolic blood pressure, first reading (mm Hg)",
    "obese": "Obese (BMI >= 30)",
    "diabetes": "Told by a doctor they have diabetes",
    "older": "Aged 60 or over",
    "female": "Female",
}

VALUE_LABELS = {
    "RIAGENDR": {1.0: "Male", 2.0: "Female"},
    "RIDRETH3": {1.0: "Mexican American", 2.0: "Other Hispanic",
                 3.0: "Non-Hispanic White", 4.0: "Non-Hispanic Black",
                 6.0: "Non-Hispanic Asian", 7.0: "Other/Multi-Racial"},
    "obese": {0.0: "Not obese", 1.0: "Obese"},
    "diabetes": {0.0: "No", 1.0: "Yes"},
    "older": {0.0: "Under 60", 1.0: "60 and over"},
    "female": {0.0: "Male", 1.0: "Female"},
}

KEEP = list(MEASURE)


def build() -> pd.DataFrame:
    paths = nhanes.fetch_all(DATA)
    demo, _ = nhanes.load(paths["DEMO_J"])
    bmx, _ = nhanes.load(paths["BMX_J"])
    bpx, _ = nhanes.load(paths["BPX_J"])
    diq, _ = nhanes.load(paths["DIQ_J"])

    df = demo[["SEQN", "SDMVSTRA", "SDMVPSU", "WTMEC2YR", "WTINT2YR",
               "RIDAGEYR", "RIAGENDR", "RIDRETH3", "INDFMPIR"]].copy()
    df = df.merge(bmx[["SEQN", "BMXBMI", "BMXWT", "BMXHT"]], on="SEQN", how="left")
    df = df.merge(bpx[["SEQN", "BPXSY1"]], on="SEQN", how="left")
    df = df.merge(diq[["SEQN", "DIQ010"]], on="SEQN", how="left")

    # DIQ010: 1 yes, 2 no, 3 borderline, 7 refused, 9 don't know.
    # Refusals and don't-knows become missing, NOT "no" -- coding a refusal as
    # a negative diagnosis moves prevalence in a known direction.
    diab = pd.Series(np.nan, index=df.index)
    diab[df["DIQ010"] == 1] = 1.0
    diab[df["DIQ010"] == 2] = 0.0
    diab[df["DIQ010"] == 3] = 0.0          # borderline counted as not diagnosed
    df["diabetes"] = diab

    df["obese"] = np.where(df["BMXBMI"].isna(), np.nan,
                           (df["BMXBMI"] >= 30).astype(float))
    df["older"] = (df["RIDAGEYR"] >= 60).astype(float)
    df["female"] = (df["RIAGENDR"] == 2).astype(float)

    df = df[KEEP]

    # The examination weight is zero for anyone who did not attend the MEC.
    # They contribute nothing to an examination estimate, and keeping them with
    # zero weight is correct -- they still belong to their PSU and stratum.
    log.info("rows %d, MEC-weighted rows %d", len(df), int((df.WTMEC2YR > 0).sum()))
    return df


def write_sav(df: pd.DataFrame, path: pathlib.Path):
    pyreadstat.write_sav(
        df, str(path),
        column_labels=[VARIABLE_LABELS.get(c, c) for c in df.columns],
        variable_value_labels={k: v for k, v in VALUE_LABELS.items()
                               if k in df.columns},
        variable_measure={k: v for k, v in MEASURE.items() if k in df.columns},
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s prepare %(message)s")
    DATA.mkdir(exist_ok=True)
    frame = build()
    out = DATA / "analysis.sav"
    write_sav(frame, out)
    log.info("wrote %s (%d rows, %d columns, %.1f KB)",
             out, len(frame), len(frame.columns), out.stat().st_size / 1024)
