"""Taylor linearization, written out rather than called.

WHY IMPLEMENT THIS AT ALL when R's `survey` package exists and is correct. Two
reasons, and neither is that the library is inadequate.

First, the estimator is the subject of the project. A repository whose claim is
"the standard error is wrong when the design is ignored" should be able to show
where the standard error comes from, and calling `svymean()` demonstrates that a
function was located rather than that the mechanism is understood.

Second, having two independent implementations makes the correctness CHECKABLE.
`R/analysis.R` computes the same quantities through `survey`, and the parity
test asserts agreement to twelve significant figures. If they disagree, THIS
implementation is the one that is wrong -- `survey` is Thomas Lumley's, it has
been used in published work for twenty years, and it is the reference. That
asymmetry is stated here so the test can never be quietly re-pointed at
whichever answer is more convenient.

THE ESTIMATOR. A weighted mean is a RATIO of two estimated totals,

    ybar = sum(w_i y_i) / sum(w_i)

and a ratio of random quantities has no exact variance formula. Linearization
replaces it with its first-order Taylor expansion about the true ratio, which
turns the problem into the variance of a TOTAL -- something a stratified cluster
design does have an exact formula for. The linearized variable is

    u_i = w_i (y_i - ybar) / sum(w_j)

and the variance of the mean is the variance of the total of u, namely

    V = SUM over strata h    n_h / (n_h - 1)  *  SUM over PSUs a in h  (u_ha - ubar_h)^2

where u_ha is the SUM of u over PSU a, and ubar_h the mean of those PSU sums
within stratum h.

Read what that formula does: it never looks at individual observations, only at
PSU totals. Two people in the same PSU contribute one number between them. That
is precisely why clustering costs precision, and why n = 9,254 is not the sample
size that matters.

WHY THE VARIANCE IS COMPUTED FROM PSU TOTALS AND NOT FROM ROWS -- the single
most common way a hand-rolled implementation goes wrong. Summing squared
deviations over observations gives a number that looks reasonable, is much
smaller, and is the simple-random-sample answer wearing survey notation.
"""

from dataclasses import dataclass

import numpy as np

from design.spec import DesignError, SubDesign, SurveyDesign

try:                                    # only needed for confidence intervals
    from scipy import stats as _stats
except ImportError:                     # pragma: no cover
    _stats = None


@dataclass(frozen=True)
class Estimate:
    """A point estimate with everything needed to judge it."""
    value: float
    se: float
    df: int
    n_obs: int
    n_effective: float | None = None
    deff: float | None = None
    label: str = ""

    def ci(self, level: float = 0.95) -> tuple:
        """Confidence interval on t(df), not on the normal.

        With df = 15 the difference is not cosmetic: t(15, .975) = 2.131
        against 1.960, so the interval is 8.7% wider before any variance is
        computed. Using the normal quantile is a second, independent way to
        report a false precision.
        """
        t = _t_quantile(1 - (1 - level) / 2, self.df)
        return (self.value - t * self.se, self.value + t * self.se)

    @property
    def ci_width(self) -> float:
        lo, hi = self.ci()
        return hi - lo

    @property
    def cv(self) -> float:
        """Relative standard error. NCHS suppresses estimates above ~30%."""
        return abs(self.se / self.value) if self.value else float("inf")

    def z(self, null: float = 0.0) -> float:
        return (self.value - null) / self.se if self.se else float("inf")

    def p_value(self, null: float = 0.0) -> float:
        t = abs(self.z(null))
        if _stats is not None:
            return float(2 * _stats.t.sf(t, self.df))
        return float(2 * (1 - _normal_cdf(t)))

    def significant(self, null: float = 0.0, alpha: float = 0.05) -> bool:
        return self.p_value(null) < alpha


def _normal_cdf(x: float) -> float:
    import math
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _t_quantile(p: float, df: int) -> float:
    if _stats is not None:
        return float(_stats.t.ppf(p, df))
    # Cornish-Fisher expansion; adequate when scipy is absent, and the tests
    # that check interval widths require scipy so this is never load-bearing.
    z = _normal_quantile(p)
    g1 = (z ** 3 + z) / 4
    g2 = (5 * z ** 5 + 16 * z ** 3 + 3 * z) / 96
    return z + g1 / df + g2 / df ** 2


def _normal_quantile(p: float) -> float:
    import math
    # Acklam's inverse normal approximation.
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
           (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


# --------------------------------------------------------------------------
# the variance estimator
# --------------------------------------------------------------------------

def _psu_totals(design: SurveyDesign, u: np.ndarray) -> dict:
    """Sum the linearized variable within each (stratum, PSU).

    The whole design lives in this aggregation. Everything after it is a
    variance of PSU-level numbers.
    """
    totals: dict = {}
    for s, p, val in zip(design.strata, design.psu, u):
        key = (s, p)
        totals[key] = totals.get(key, 0.0) + val
    return totals


def linearized_variance(design: SurveyDesign, u: np.ndarray,
                        lonely_psu: str | None = None) -> float:
    """Variance of the total of `u` under a stratified cluster design."""
    mode = lonely_psu or design.lonely_psu
    totals = _psu_totals(design, u)

    by_stratum: dict = {}
    for (s, _p), val in totals.items():
        by_stratum.setdefault(s, []).append(val)

    contributions = []
    lonely = []
    for s, vals in by_stratum.items():
        n_h = len(vals)
        if n_h < 2:
            lonely.append(s)
            continue
        arr = np.asarray(vals, dtype=float)
        # n_h/(n_h - 1) * sum (u_ha - ubar_h)^2
        contributions.append(n_h / (n_h - 1) * np.sum((arr - arr.mean()) ** 2))

    if lonely:
        if mode == "fail":
            raise DesignError(
                f"{len(lonely)} stratum/strata have a single PSU and contribute "
                f"no variance. Set lonely_psu explicitly.")
        if mode == "average" and contributions:
            # Impute the mean contribution per stratum for each lonely one.
            avg = float(np.mean(contributions))
            contributions.extend([avg] * len(lonely))
        # "certainty": contribute zero, which is correct when the unit really
        # was selected with probability 1.

    return float(np.sum(contributions)) if contributions else 0.0


def _domain_parts(design, y, x=None):
    """Normalise a design-or-subdesign into (base design, y, indicator)."""
    if isinstance(design, SubDesign):
        base = design.parent
        keep = design.keep.astype(float)
    else:
        base = design
        keep = np.ones(base.n_obs)
    y = np.asarray(y, dtype=float)
    if len(y) != base.n_obs:
        raise DesignError(
            f"variable has {len(y)} values for a design of {base.n_obs} rows. "
            f"A domain must keep every row and use an indicator -- filtering "
            f"the data is the error this library exists to prevent.")
    return base, y, keep


def total(design, y) -> Estimate:
    """Estimated population total."""
    base, y, keep = _domain_parts(design, y)
    w = base.weights
    u = w * y * keep
    value = float(u.sum())
    var = linearized_variance(base, u)
    return Estimate(value=value, se=float(np.sqrt(var)), df=base.df,
                    n_obs=int(keep.sum()), label="total")


def mean(design, y, deff: bool = True) -> Estimate:
    """Weighted mean, with a linearized standard error.

    The linearized variable subtracts the estimated mean before aggregating,
    which is what makes this a ratio estimator rather than a total.
    """
    base, y, keep = _domain_parts(design, y)
    w = base.weights * keep
    sw = w.sum()
    if sw <= 0:
        raise DesignError("the domain has no weight; nothing to estimate")
    value = float((w * y).sum() / sw)

    u = w * (y - value) / sw
    var = linearized_variance(base, u)
    se = float(np.sqrt(var))

    d = neff = None
    if deff:
        d = design_effect(w, y, value, var)
        neff = float(keep.sum() / d) if d and d > 0 else None
    return Estimate(value=value, se=se, df=base.df, n_obs=int(keep.sum()),
                    n_effective=neff, deff=d, label="mean")


def proportion(design, indicator, deff: bool = True) -> Estimate:
    """A proportion is the mean of a 0/1 variable, and nothing else.

    Kept as its own function only so the label is right; the estimator is
    identical. Treating proportions as a special case with a binomial standard
    error -- sqrt(p(1-p)/n) -- is a common shortcut and ignores the design
    entirely, which is the error under study.
    """
    est = mean(design, np.asarray(indicator, dtype=float), deff=deff)
    return Estimate(est.value, est.se, est.df, est.n_obs, est.n_effective,
                    est.deff, "proportion")


def ratio(design, numerator, denominator) -> Estimate:
    """Ratio of two weighted totals, linearized about the estimate."""
    base, num, keep = _domain_parts(design, numerator)
    den = np.asarray(denominator, dtype=float)
    w = base.weights * keep
    tn, td = float((w * num).sum()), float((w * den).sum())
    if td == 0:
        raise DesignError("denominator total is zero")
    value = tn / td
    u = w * (num - value * den) / td
    var = linearized_variance(base, u)
    return Estimate(value=value, se=float(np.sqrt(var)), df=base.df,
                    n_obs=int(keep.sum()), label="ratio")


def survey_variance(w: np.ndarray, y: np.ndarray, ybar: float) -> float:
    """Population variance estimate, in `survey`'s convention.

    This is NOT the obvious weighted sample variance. The natural guess,

        sum(w (y - ybar)^2) / (sum(w) - 1)

    treats the weight sum as a sample size and applies the Bessel correction to
    it. `survey` instead takes the weighted MEAN of squared deviations and
    corrects by the COUNT of observations:

        sum(w (y - ybar)^2) / sum(w)  *  n / (n - 1)        n = count(w > 0)

    The two differ by roughly n/(n-1), which is small but not zero, and it
    propagates straight into the design effect. `n` is the number of units with
    POSITIVE weight, not the number of rows -- verified against `survey` on a
    variable where the two differ (NHANES respondents interviewed but not
    examined carry a zero examination weight), where the row-count version is
    wrong by 7e-6 and the positive-weight version matches exactly.
    """
    sw = float(w.sum())
    n = int((w > 0).sum())
    if n < 2 or sw <= 0:
        return float("nan")
    return float((w * (y - ybar) ** 2).sum() / sw * n / (n - 1))


def design_effect(w: np.ndarray, y: np.ndarray, ybar: float, var_design: float,
                  fpc: bool = True):
    """DEFF = design variance / simple-random-sample variance.

    How much precision the sampling design costs relative to drawing the same
    number of people at random. Above 1 means the design is less efficient than
    simple random sampling, which clustering reliably makes true.

    `fpc` reproduces `survey`'s DEFAULT, which multiplies the SRS variance by
    the finite population correction (1 - n/N) with N estimated by the sum of
    the weights. `survey`'s `deff="replace"` omits it. For a national survey
    the correction is negligible -- N is 300 million, so it moves the answer by
    0.003% -- but the two conventions are both in circulation and a DEFF that
    cannot be reconciled between two tools is usually this and nothing more.
    """
    sw = float(w.sum())
    n = int((w > 0).sum())
    if n < 2 or sw <= 0:
        return None
    var_srs = survey_variance(w, y, ybar) / n
    if fpc:
        correction = 1.0 - n / sw
        # With unit weights the estimated population size EQUALS the sample
        # size, so the correction is exactly zero and the SRS variance
        # collapses -- a division by zero rather than a large design effect.
        # That is not a degenerate input, it is a census: every unit was
        # observed, so there is no sampling variance to compare against. The
        # correction is skipped, which is `survey`'s deff="replace" behaviour.
        if correction > 0:
            var_srs *= correction
    return float(var_design / var_srs) if var_srs > 0 else None


def frequency_weighted_mean(w: np.ndarray, y: np.ndarray) -> Estimate:
    """What SPSS Base computes after `WEIGHT BY <a sampling weight>`.

    SPSS's `WEIGHT` command is a FREQUENCY weight -- a replication count. It
    says "this row stands for w cases", so the effective sample size becomes
    the SUM OF THE WEIGHTS. Every module except the separately-licensed Complex
    Samples add-on treats it this way, including DESCRIPTIVES, FREQUENCIES,
    T-TEST and REGRESSION. IBM's own support notes and UCLA's statistical
    consulting group both document it, and both note the consequence:
    underestimated standard errors and p-values.

    With a national survey weight that consequence is not subtle. NHANES
    weights sum to roughly 300 million -- they are designed to, since they
    estimate the US population -- so SPSS believes it has 300 million
    observations rather than 8,704, and

        SE = sqrt(s^2 / sum(w))    instead of    sqrt(s^2 / n)

    understates the standard error by a factor of sqrt(sum(w)/n), which here is
    about 185. Nothing warns the user; the output is a normal-looking table
    with impossibly tight confidence intervals.

    The point estimate is fine. Only the inference is destroyed.
    """
    w = np.asarray(w, dtype=float)
    y = np.asarray(y, dtype=float)
    sw = float(w.sum())
    ybar = float((w * y).sum() / sw)
    var = float((w * (y - ybar) ** 2).sum() / (sw - 1))
    se = float(np.sqrt(var / sw))
    return Estimate(value=ybar, se=se, df=int(min(sw - 1, 2**31 - 1)),
                    n_obs=int((w > 0).sum()), label="spss frequency weight")


def difference(design: SurveyDesign, y, group_a, group_b) -> Estimate:
    """Difference between two domain means, with a correct standard error.

    NOT the difference of two independently-computed standard errors combined
    in quadrature. Both domains are estimated from the same PSUs, so their
    errors are correlated, and treating them as independent gets the variance
    of the CONTRAST wrong -- usually too large for positively correlated
    domains, occasionally too small.

    Linearizing the contrast directly handles it: one linearized variable
    carries both domains, and the covariance falls out of the PSU aggregation
    automatically.
    """
    y = np.asarray(y, dtype=float)
    a = np.asarray(group_a, dtype=float)
    b = np.asarray(group_b, dtype=float)
    w = design.weights
    swa, swb = float((w * a).sum()), float((w * b).sum())
    if swa <= 0 or swb <= 0:
        raise DesignError("one of the groups carries no weight")
    ma, mb = float((w * a * y).sum() / swa), float((w * b * y).sum() / swb)
    u = w * (a * (y - ma) / swa - b * (y - mb) / swb)
    var = linearized_variance(design, u)
    return Estimate(value=ma - mb, se=float(np.sqrt(var)), df=design.df,
                    n_obs=int(a.sum() + b.sum()), label="difference")


def compare(a: Estimate, b: Estimate) -> dict:
    """Two estimates of the same quantity, and how far apart their inference is."""
    return {
        "value_a": a.value, "value_b": b.value,
        "value_diff": b.value - a.value,
        "value_pct_diff": 100 * (b.value - a.value) / a.value if a.value else None,
        "se_a": a.se, "se_b": b.se,
        "se_ratio": b.se / a.se if a.se else None,
        "ci_width_a": a.ci_width, "ci_width_b": b.ci_width,
        "ci_width_ratio": b.ci_width / a.ci_width if a.ci_width else None,
        "df_a": a.df, "df_b": b.df,
        "p_a": a.p_value(), "p_b": b.p_value(),
    }
