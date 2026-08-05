"""Estimator, design and syntax logic. No data files, no R."""

import numpy as np
import pytest

from design import estimate as E
from design.spec import DesignError, SurveyDesign, naive_design
from sav import syntax


def simple_design(n=12, strata=3, weights=None):
    s = np.repeat(np.arange(strata), n // strata)
    p = np.tile([1, 2], n // 2)
    w = np.ones(n) if weights is None else weights
    return SurveyDesign(s, p, w)


class TestDesignStructure:
    def test_psus_are_counted_within_stratum(self):
        """PSU codes are reused across strata -- NHANES numbers them 1 and 2 in
        every stratum, so counting distinct codes globally gives 2, not 30."""
        d = simple_design(n=12, strata=3)
        assert d.n_psu == 6
        assert len(np.unique(d.psu)) == 2

    def test_df_is_psus_minus_strata_not_n_minus_one(self):
        d = simple_design(n=12, strata=3)
        assert d.df == 3
        assert d.df != d.n_obs - 1

    def test_a_lonely_psu_is_refused_by_default(self):
        d = SurveyDesign([1, 1, 2], [1, 2, 1], [1.0, 1.0, 1.0])
        with pytest.raises(DesignError, match="single PSU"):
            d.check()

    def test_a_lonely_psu_can_be_allowed_deliberately(self):
        d = SurveyDesign([1, 1, 2], [1, 2, 1], [1.0, 1.0, 1.0],
                         lonely_psu="certainty")
        d.check()
        assert E.mean(d, np.array([1.0, 2.0, 3.0])).se >= 0

    def test_mismatched_lengths_are_rejected(self):
        with pytest.raises(DesignError, match="same rows"):
            SurveyDesign([1, 1], [1, 2], [1.0])

    def test_negative_weights_are_rejected(self):
        with pytest.raises(DesignError, match="negative"):
            SurveyDesign([1, 1], [1, 2], [1.0, -1.0])


class TestVarianceIsFromPsuTotals:
    def test_two_units_in_one_psu_contribute_one_number(self):
        """The defining property. Splitting a PSU's members across two PSUs
        changes the variance; moving them within it does not."""
        y = np.array([1.0, 3.0, 5.0, 7.0])
        same = SurveyDesign([1, 1, 1, 1], [1, 1, 2, 2], np.ones(4))
        split = SurveyDesign([1, 1, 1, 1], [1, 2, 3, 4], np.ones(4))
        v_same = E.mean(same, y, deff=False).se
        v_split = E.mean(split, y, deff=False).se
        assert v_same != v_split

    def test_perfectly_homogeneous_psus_give_zero_variance(self):
        """If every PSU total is identical there is no between-PSU contrast."""
        y = np.array([2.0, 2.0, 2.0, 2.0])
        d = SurveyDesign([1, 1, 2, 2], [1, 2, 1, 2], np.ones(4))
        assert E.mean(d, y, deff=False).se == pytest.approx(0.0)

    def test_stratification_reduces_variance(self):
        """Between-stratum variation never enters the estimate."""
        y = np.array([1.0, 1.1, 9.0, 9.1])
        stratified = SurveyDesign([1, 1, 2, 2], [1, 2, 1, 2], np.ones(4))
        unstratified = SurveyDesign([1, 1, 1, 1], [1, 2, 3, 4], np.ones(4))
        assert (E.mean(stratified, y, deff=False).se
                < E.mean(unstratified, y, deff=False).se)


class TestEstimators:
    def test_an_unweighted_mean_is_the_arithmetic_mean(self):
        y = np.array([1.0, 2.0, 3.0, 4.0])
        d = SurveyDesign([1, 1, 2, 2], [1, 2, 1, 2], np.ones(4))
        assert E.mean(d, y, deff=False).value == pytest.approx(2.5)

    def test_weights_move_the_estimate(self):
        y = np.array([0.0, 0.0, 10.0, 10.0])
        d = SurveyDesign([1, 1, 2, 2], [1, 2, 1, 2], np.array([1.0, 1, 9, 9]))
        assert E.mean(d, y, deff=False).value == pytest.approx(9.0)

    def test_a_total_scales_with_the_weights(self):
        y = np.ones(4)
        d = SurveyDesign([1, 1, 2, 2], [1, 2, 1, 2], np.array([10.0, 10, 10, 10]))
        assert E.total(d, y).value == pytest.approx(40.0)

    def test_a_proportion_is_the_mean_of_an_indicator(self):
        ind = np.array([1.0, 0.0, 1.0, 0.0])
        d = SurveyDesign([1, 1, 2, 2], [1, 2, 1, 2], np.ones(4))
        assert E.proportion(d, ind).value == pytest.approx(0.5)

    def test_a_ratio_is_not_the_mean_of_the_ratios(self):
        num = np.array([1.0, 3.0, 5.0, 7.0])
        den = np.array([1.0, 1.0, 5.0, 5.0])
        d = SurveyDesign([1, 1, 2, 2], [1, 2, 1, 2], np.ones(4))
        assert E.ratio(d, num, den).value == pytest.approx(16 / 12)

    def test_a_zero_denominator_is_an_error(self):
        d = SurveyDesign([1, 1, 2, 2], [1, 2, 1, 2], np.ones(4))
        with pytest.raises(DesignError):
            E.ratio(d, np.ones(4), np.zeros(4))


class TestConfidenceIntervals:
    def test_the_interval_uses_t_on_the_design_df(self):
        """t(15) = 2.131 against a normal 1.960 -- 8.7% wider before any
        variance is computed."""
        e = E.Estimate(value=10.0, se=1.0, df=15, n_obs=8704)
        lo, hi = e.ci()
        assert hi - lo == pytest.approx(2 * 2.1314495, rel=1e-5)

    def test_fewer_degrees_of_freedom_widen_the_interval(self):
        wide = E.Estimate(10.0, 1.0, df=1, n_obs=10).ci_width
        narrow = E.Estimate(10.0, 1.0, df=100, n_obs=10).ci_width
        assert wide > 5 * narrow

    def test_significance_uses_the_design_df(self):
        assert not E.Estimate(2.0, 1.0, df=1, n_obs=10).significant()
        assert E.Estimate(2.0, 1.0, df=100, n_obs=10).significant()


class TestSubpopulations:
    def test_a_domain_keeps_the_parent_degrees_of_freedom(self):
        d = simple_design(n=12, strata=3)
        sub = d.subset(np.array([True] * 6 + [False] * 6))
        assert sub.df == d.df

    def test_a_domain_indicator_must_cover_every_row(self):
        d = simple_design(n=12, strata=3)
        with pytest.raises(DesignError, match="12 rows"):
            d.subset(np.array([True, False]))

    def test_estimating_on_a_domain_uses_only_domain_members(self):
        y = np.array([1.0, 1.0, 9.0, 9.0])
        d = SurveyDesign([1, 1, 2, 2], [1, 2, 1, 2], np.ones(4))
        sub = d.subset(np.array([True, True, False, False]))
        assert E.mean(sub, y, deff=False).value == pytest.approx(1.0)

    def test_a_variable_of_the_wrong_length_is_refused(self):
        """Filtering the data instead of using an indicator is THE error this
        library exists to prevent, so it fails loudly rather than silently."""
        d = simple_design(n=12, strata=3)
        with pytest.raises(DesignError, match="filtering"):
            E.mean(d, np.ones(6))


class TestFrequencyWeightTrap:
    def test_spss_weight_by_understates_the_standard_error(self):
        """Its effective n is the SUM of the weights."""
        rng = np.random.default_rng(0)
        n = 500
        y = rng.normal(10, 2, n)
        w = np.full(n, 5000.0)          # sums to 2.5 million
        spss = E.frequency_weighted_mean(w, y)
        honest = E.mean(naive_design(w, n), y, deff=False)
        assert spss.value == pytest.approx(honest.value)
        assert spss.se < honest.se / 20

    def test_the_understatement_scales_as_sqrt_of_the_weight_sum(self):
        rng = np.random.default_rng(1)
        y = rng.normal(0, 1, 400)
        a = E.frequency_weighted_mean(np.full(400, 1.0), y)
        b = E.frequency_weighted_mean(np.full(400, 100.0), y)
        assert a.se / b.se == pytest.approx(10.0, rel=0.02)

    def test_the_point_estimate_is_unharmed(self):
        """Only the inference breaks, which is why nobody notices."""
        rng = np.random.default_rng(2)
        y = rng.normal(5, 1, 300)
        w = rng.uniform(1000, 9000, 300)
        assert E.frequency_weighted_mean(w, y).value == pytest.approx(
            float((w * y).sum() / w.sum()))


class TestDesignEffect:
    def test_deff_above_one_means_clustering_cost_precision(self):
        rng = np.random.default_rng(3)
        # Strong within-PSU correlation: each PSU shares an offset.
        strata, psu, y = [], [], []
        for s in range(10):
            for p in (1, 2):
                offset = rng.normal(0, 5)
                for _ in range(20):
                    strata.append(s)
                    psu.append(p)
                    y.append(offset + rng.normal(0, 0.5))
        d = SurveyDesign(np.array(strata), np.array(psu), np.ones(len(y)))
        assert E.mean(d, np.array(y)).deff > 1.5

    def test_effective_sample_size_is_below_the_row_count(self):
        rng = np.random.default_rng(4)
        strata, psu, y = [], [], []
        for s in range(8):
            for p in (1, 2):
                offset = rng.normal(0, 4)
                for _ in range(25):
                    strata.append(s)
                    psu.append(p)
                    y.append(offset + rng.normal(0, 0.5))
        d = SurveyDesign(np.array(strata), np.array(psu), np.ones(len(y)))
        e = E.mean(d, np.array(y))
        assert e.n_effective < e.n_obs


class TestSyntaxGeneration:
    def test_the_complex_samples_path_is_flagged_as_needing_the_addon(self):
        s = syntax.complex_samples("data/analysis.sav")
        assert syntax.check(s)["requires_complex_samples"] is True
        assert "CSPLAN" in s and "CSDESCRIPTIVES" in s

    def test_the_base_path_does_not_need_it(self):
        s = syntax.base_only("data/analysis.sav")
        assert syntax.check(s)["requires_complex_samples"] is False

    def test_the_base_path_carries_its_warning(self):
        s = syntax.base_only("data/analysis.sav")
        assert "FREQUENCY weight" in s
        assert "too small" in s

    def test_the_complex_samples_path_uses_subpop_not_select_if(self):
        s = syntax.complex_samples("data/analysis.sav", subpop="older")
        assert "SUBPOP TABLE=older" in s
        # SELECT IF appears only in the comment warning against it, never as a
        # command -- checked on the non-comment lines.
        commands = [ln for ln in s.splitlines() if not ln.strip().startswith("*")]
        assert not any("SELECT IF" in ln for ln in commands)

    def test_generated_syntax_is_structurally_sound(self):
        for s in (syntax.complex_samples("f.sav"), syntax.base_only("f.sav"),
                  syntax.unweighted("f.sav")):
            assert syntax.check(s)["ok"], syntax.check(s)["problems"]

    def test_quotes_in_a_path_are_escaped(self):
        s = syntax.base_only("/tmp/o'brien/data.sav")
        assert syntax.check(s)["ok"]
