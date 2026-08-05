"""Four ways to analyse the same survey, and what each mistake costs.

Every arm sees identical data. Only the treatment of the sampling design
changes, so any difference in the answer is attributable to that and nothing
else.

    1. UNWEIGHTED          ignore the weights -> the ESTIMATE is biased
    2. WEIGHTED, SRS SE    weights but no strata/PSU -> the INFERENCE is wrong
    3. FILTERED DOMAIN     subset the rows, then build a design -> wrong again,
                           by an amount that depends on how rare the domain is
    4. CORRECT             weights, strata, PSUs, domains as indicators
"""

import json
import logging
import pathlib

import numpy as np
import pyreadstat

from design import estimate as E
from design.spec import SurveyDesign, naive_design

log = logging.getLogger(__name__)
ROOT = pathlib.Path(__file__).parent.parent
DATA = ROOT / "data"
OUT = ROOT / "dashboard" / "data.json"

OUTCOMES = {
    "BMXBMI": "mean body mass index",
    "BPXSY1": "mean systolic blood pressure",
    "obese": "proportion obese",
    "diabetes": "proportion diagnosed diabetic",
}

ETHNICITY = {1: "Mexican American", 2: "Other Hispanic", 3: "NH White",
             4: "NH Black", 6: "NH Asian", 7: "Other/Multi"}


def _clean(df, col):
    y = df[col].values.astype(float)
    ok = ~np.isnan(y) & (df.WTMEC2YR.values > 0)
    return y, ok


def arms(df) -> list:
    """The three ways of being wrong, against the right one."""
    rows = []
    for col, label in OUTCOMES.items():
        y, ok = _clean(df, col)
        yy = y[ok]
        w = df.WTMEC2YR.values[ok]
        strata, psu = df.SDMVSTRA.values[ok], df.SDMVPSU.values[ok]

        correct = E.mean(SurveyDesign(strata, psu, w), yy)
        # What SPSS Base does with WEIGHT BY: a frequency weight.
        spss = E.frequency_weighted_mean(w, yy)
        # Probability weights understood, clustering ignored.
        srs_w = E.mean(naive_design(w, len(yy)), yy, deff=False)
        # Neither weights nor design.
        unw = E.mean(naive_design(None, len(yy)), yy, deff=False)

        rows.append({
            "outcome": col, "label": label, "n": int(ok.sum()),
            "unweighted": {"value": unw.value, "se": unw.se, "df": unw.df,
                           "ci_width": unw.ci_width},
            "spss_weight_by": {"value": spss.value, "se": spss.se, "df": spss.df,
                               "ci_width": spss.ci_width},
            "weighted_srs": {"value": srs_w.value, "se": srs_w.se, "df": srs_w.df,
                             "ci_width": srs_w.ci_width},
            "correct": {"value": correct.value, "se": correct.se, "df": correct.df,
                        "ci_width": correct.ci_width, "deff": correct.deff,
                        "n_effective": correct.n_effective},
            "estimate_bias": unw.value - correct.value,
            "estimate_bias_pct": 100 * (unw.value - correct.value) / correct.value,
            "se_understated_by_spss": correct.se / spss.se if spss.se else None,
            "se_understated_by": correct.se / srs_w.se if srs_w.se else None,
            "ci_understated_by": correct.ci_width / srs_w.ci_width
                                 if srs_w.ci_width else None,
        })
    return rows


def significance_flips(df) -> dict:
    """How many findings do not survive being analysed correctly.

    Every pairwise contrast between ethnicity groups, for every outcome. Each
    is tested twice -- once treating the sample as simple random, once with the
    design -- and the flips are counted.

    This is the number a researcher feels. A design effect of 7 is abstract; a
    p-value of 0.01 becoming 0.21 is a paper.
    """
    tests = []
    codes = sorted(ETHNICITY)
    for col, label in OUTCOMES.items():
        y, ok = _clean(df, col)
        yy, w = y[ok], df.WTMEC2YR.values[ok]
        strata, psu = df.SDMVSTRA.values[ok], df.SDMVPSU.values[ok]
        eth = df.RIDRETH3.values[ok]
        design = SurveyDesign(strata, psu, w)
        naive = naive_design(w, len(yy))

        for i, a in enumerate(codes):
            for b in codes[i + 1:]:
                ga = (eth == a).astype(float)
                gb = (eth == b).astype(float)
                if ga.sum() < 30 or gb.sum() < 30:
                    continue
                d_ok = E.difference(design, yy, ga, gb)
                d_bad = E.difference(naive, yy, ga, gb)
                # The SPSS path: frequency weights on each group separately.
                sa = E.frequency_weighted_mean(w * ga, yy) if ga.sum() else None
                sb = E.frequency_weighted_mean(w * gb, yy) if gb.sum() else None
                d_spss_se = float(np.sqrt(sa.se ** 2 + sb.se ** 2))
                d_spss = E.Estimate(sa.value - sb.value, d_spss_se,
                                    min(sa.df, sb.df), int(ga.sum() + gb.sum()))
                tests.append({
                    "outcome": col, "label": label,
                    "contrast": f"{ETHNICITY[a]} - {ETHNICITY[b]}",
                    "value": d_ok.value,
                    "se_correct": d_ok.se, "se_naive": d_bad.se,
                    "p_correct": d_ok.p_value(), "p_naive": d_bad.p_value(),
                    "se_spss": d_spss.se, "p_spss": d_spss.p_value(),
                    "sig_spss": d_spss.significant(),
                    "sig_correct": d_ok.significant(),
                    "sig_naive": d_bad.significant(),
                    "se_ratio": d_ok.se / d_bad.se if d_bad.se else None,
                })

    false_positives = [t for t in tests if t["sig_spss"] and not t["sig_correct"]]
    false_negatives = [t for t in tests if t["sig_correct"] and not t["sig_spss"]]
    return {
        "tests": len(tests),
        "significant_spss_weight_by": sum(1 for t in tests if t["sig_spss"]),
        "significant_naive": sum(1 for t in tests if t["sig_naive"]),
        "significant_correct": sum(1 for t in tests if t["sig_correct"]),
        "lost_when_done_correctly": len(false_positives),
        "gained_when_done_correctly": len(false_negatives),
        "flip_rate_pct": 100 * (len(false_positives) + len(false_negatives)) / len(tests)
                         if tests else 0.0,
        "median_se_ratio": float(np.median([t["se_ratio"] for t in tests
                                            if t["se_ratio"]])),
        "median_se_ratio_spss": float(np.median([t["se_correct"] / t["se_spss"]
                                                 for t in tests if t["se_spss"]])),
        "examples_lost": sorted(false_positives, key=lambda t: t["p_naive"])[:8],
        "all_tests": tests,
    }


def subsetting_gradient(df) -> list:
    """The cost of filtering before building the design, against domain rarity.

    A single number would be misleading: for a large domain the two approaches
    agree exactly, because no PSU is lost. The damage appears only when the
    domain is sparse enough that whole PSUs contain nobody -- so what is
    reported is the RELATIONSHIP, measured across domains from common to rare.
    """
    y_all = df.BMXBMI.values.astype(float)
    base_ok = ~np.isnan(y_all) & (df.WTMEC2YR.values > 0)
    age = df.RIDAGEYR.values
    eth = df.RIDRETH3.values
    diab = df.diabetes.values

    domains = {
        "aged 60+": age >= 60,
        "aged 80+": age >= 80,
        "NH Asian": eth == 6,
        "diabetic and 80+": (diab == 1) & (age >= 80),
        "NH Asian and 80+": (eth == 6) & (age >= 80),
        "Other/Multi and 80+": (eth == 7) & (age >= 80),
    }

    rows = []
    for name, mask in domains.items():
        ok = base_ok & mask
        n = int(ok.sum())
        if n < 5:
            continue
        # Correct: full design, domain as an indicator.
        full = SurveyDesign(df.SDMVSTRA.values[base_ok], df.SDMVPSU.values[base_ok],
                            df.WTMEC2YR.values[base_ok])
        ind = mask[base_ok].astype(bool)
        right = E.mean(full.subset(ind), y_all[base_ok])

        # Wrong: filter first, then build a design from whatever survived.
        filtered = SurveyDesign(df.SDMVSTRA.values[ok], df.SDMVPSU.values[ok],
                                df.WTMEC2YR.values[ok], lonely_psu="certainty")
        wrong = E.mean(filtered, y_all[ok])

        rows.append({
            "domain": name, "n": n,
            "psus_kept": filtered.n_psu, "psus_total": full.n_psu,
            "strata_kept": filtered.n_strata, "strata_total": full.n_strata,
            "df_correct": right.df, "df_filtered": wrong.df,
            "value_correct": right.value, "value_filtered": wrong.value,
            "se_correct": right.se, "se_filtered": wrong.se,
            "se_ratio": wrong.se / right.se if right.se else None,
            "ci_width_correct": right.ci_width, "ci_width_filtered": wrong.ci_width,
            "ci_ratio": wrong.ci_width / right.ci_width if right.ci_width else None,
        })
    return rows


def run() -> dict:
    df, _ = pyreadstat.read_sav(str(DATA / "analysis.sav"))
    ok = df.WTMEC2YR.values > 0
    design = SurveyDesign(df.SDMVSTRA.values[ok], df.SDMVPSU.values[ok],
                          df.WTMEC2YR.values[ok])
    return {
        "design": design.summary(),
        "arms": arms(df),
        "flips": significance_flips(df),
        "subsetting": subsetting_gradient(df),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s survey %(message)s")
    r = run()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(r, indent=1, default=str))

    d = r["design"]
    log.info("DESIGN  n=%d, %d strata, %d PSUs, df=%d  (n-1 would be %d)",
             d["observations"], d["strata"], d["psus"], d["degrees_of_freedom"],
             d["observations"] - 1)

    log.info("ARMS")
    log.info("  %-28s %10s %10s %10s %8s %8s", "outcome", "unweighted",
             "correct", "bias %", "DEFF", "n_eff")
    for a in r["arms"]:
        log.info("  %-28s %10.4f %10.4f %+9.2f%% %8.2f %8.0f",
                 a["label"], a["unweighted"]["value"], a["correct"]["value"],
                 a["estimate_bias_pct"], a["correct"]["deff"],
                 a["correct"]["n_effective"])
    log.info("  standard errors, correct / SRS-with-weights:")
    for a in r["arms"]:
        log.info("    %-26s SPSS WEIGHT BY x%-8.0f  pweight+SRS x%.2f", a["label"],
                 a["se_understated_by_spss"], a["se_understated_by"])

    f = r["flips"]
    log.info("SIGNIFICANCE  %d contrasts", f["tests"])
    log.info("  significant under SPSS WEIGHT BY         : %d", f["significant_spss_weight_by"])
    log.info("  significant treating it as simple random : %d", f["significant_naive"])
    log.info("  significant analysed correctly           : %d", f["significant_correct"])
    log.info("  findings LOST when done correctly        : %d", f["lost_when_done_correctly"])
    log.info("  findings GAINED                          : %d", f["gained_when_done_correctly"])
    log.info("  median SE ratio (correct/naive)          : %.2f", f["median_se_ratio"])
    log.info("  median SE ratio (correct/SPSS WEIGHT BY)  : %.0fx", f["median_se_ratio_spss"])

    log.info("SUBSETTING  filter-first vs subset-the-design")
    log.info("  %-22s %6s %8s %6s %8s %8s", "domain", "n", "PSUs", "df", "SE ratio",
             "CI ratio")
    for s in r["subsetting"]:
        log.info("  %-22s %6d %5d/%2d %6d %8.3f %8.3f", s["domain"], s["n"],
                 s["psus_kept"], s["psus_total"], s["df_filtered"],
                 s["se_ratio"], s["ci_ratio"])
    log.info("wrote %s", OUT)
