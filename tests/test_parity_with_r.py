"""Parity against R's `survey` package.

Skipped, loudly, when R or the prepared data is absent -- never quietly passed.

The direction of authority is fixed and stated: `survey` is the reference. If
these fail, `design/estimate.py` is wrong. The test must never be re-pointed at
whichever implementation is more convenient.
"""

import json
import os
import pathlib
import subprocess

import pytest

np = pytest.importorskip("numpy")
pyreadstat = pytest.importorskip("pyreadstat")

from design import estimate as E  # noqa: E402
from design.spec import SurveyDesign  # noqa: E402

ROOT = pathlib.Path(__file__).parent.parent
SAV = ROOT / "data" / "analysis.sav"
REF = ROOT / "data" / "r_reference.json"
RSCRIPT = os.environ.get("RSCRIPT", "/home/cody/renv/bin/Rscript")

TOLERANCE = 1e-12          # twelve significant figures


@pytest.fixture(scope="module")
def reference():
    if not SAV.exists():
        pytest.skip(f"{SAV} missing -- run scripts/prepare.py first")
    if not REF.exists():
        if not pathlib.Path(RSCRIPT).exists():
            pytest.skip(f"no Rscript at {RSCRIPT} -- set RSCRIPT to point at one")
        subprocess.run([RSCRIPT, str(ROOT / "R" / "analysis.R"),
                        str(SAV), str(REF)], check=True, cwd=ROOT)
    return json.loads(REF.read_text())


@pytest.fixture(scope="module")
def frame():
    df, _ = pyreadstat.read_sav(str(SAV))
    return df


def _design_for(df, col):
    y = df[col].values.astype(float)
    ok = ~np.isnan(y)
    return SurveyDesign(df.SDMVSTRA.values[ok], df.SDMVPSU.values[ok],
                        df.WTMEC2YR.values[ok]), y[ok]


class TestParity:
    def test_the_design_is_read_the_same_way(self, frame, reference):
        d, _ = _design_for(frame, "BMXBMI")
        assert d.df == reference["design"]["df"]

    @pytest.mark.parametrize("col,key,fn", [
        ("BMXBMI", "bmi_mean", E.mean),
        ("BPXSY1", "bp_mean", E.mean),
        ("obese", "obese_prop", E.proportion),
        ("diabetes", "diabetes_prop", E.proportion),
    ])
    def test_point_estimates(self, frame, reference, col, key, fn):
        d, y = _design_for(frame, col)
        assert fn(d, y).value == pytest.approx(reference[key]["value"], rel=TOLERANCE)

    @pytest.mark.parametrize("col,key,fn", [
        ("BMXBMI", "bmi_mean", E.mean),
        ("BPXSY1", "bp_mean", E.mean),
        ("obese", "obese_prop", E.proportion),
        ("diabetes", "diabetes_prop", E.proportion),
    ])
    def test_standard_errors(self, frame, reference, col, key, fn):
        """The whole point. An SE that matches to twelve figures is not a
        coincidence of two similar formulas."""
        d, y = _design_for(frame, col)
        assert fn(d, y).se == pytest.approx(reference[key]["se"], rel=TOLERANCE)

    @pytest.mark.parametrize("col,key", [
        ("BMXBMI", "bmi_mean"), ("obese", "obese_prop"),
        ("diabetes", "diabetes_prop"),
    ])
    def test_design_effects(self, frame, reference, col, key):
        """DEFF depends on a convention `survey` does not document prominently:
        the SRS variance uses a weighted mean of squared deviations corrected by
        the COUNT of positive weights, and the default applies a finite
        population correction."""
        d, y = _design_for(frame, col)
        assert E.mean(d, y).deff == pytest.approx(reference[key]["deff"],
                                                  rel=TOLERANCE)

    def test_totals(self, frame, reference):
        d, y = _design_for(frame, "BMXBMI")
        est = E.total(d, y)
        assert est.value == pytest.approx(reference["bmi_total"]["value"], rel=TOLERANCE)
        assert est.se == pytest.approx(reference["bmi_total"]["se"], rel=TOLERANCE)

    def test_ratios(self, frame, reference):
        wt = frame.BMXWT.values.astype(float)
        ht = frame.BMXHT.values.astype(float)
        ok = ~np.isnan(wt) & ~np.isnan(ht)
        d = SurveyDesign(frame.SDMVSTRA.values[ok], frame.SDMVPSU.values[ok],
                         frame.WTMEC2YR.values[ok])
        est = E.ratio(d, wt[ok], ht[ok])
        assert est.value == pytest.approx(reference["wt_ht_ratio"]["value"], rel=TOLERANCE)
        assert est.se == pytest.approx(reference["wt_ht_ratio"]["se"], rel=TOLERANCE)

    def test_confidence_intervals(self, frame, reference):
        d, y = _design_for(frame, "BMXBMI")
        lo, hi = E.mean(d, y).ci()
        assert lo == pytest.approx(reference["bmi_mean"]["ci_low"], rel=1e-9)
        assert hi == pytest.approx(reference["bmi_mean"]["ci_high"], rel=1e-9)

    def test_subpopulation_via_indicator_matches_r_subset(self, frame, reference):
        """R's subset() on the design, against keeping every row with an
        indicator. Both preserve the full design; both must agree."""
        y = frame.BMXBMI.values.astype(float)
        ok = ~np.isnan(y)
        d = SurveyDesign(frame.SDMVSTRA.values[ok], frame.SDMVPSU.values[ok],
                         frame.WTMEC2YR.values[ok])
        older = (frame.older.values[ok] == 1)
        est = E.mean(d.subset(older), y[ok])
        assert est.value == pytest.approx(
            reference["bmi_older_correct"]["value"], rel=TOLERANCE)
        assert est.se == pytest.approx(
            reference["bmi_older_correct"]["se"], rel=TOLERANCE)
