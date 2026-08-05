"""The sample design, described as data rather than assumed away.

A complex survey is not a bag of independent observations, and three properties
make it not one:

    STRATIFICATION   the population is split into strata and each is sampled
                     separately. This REDUCES variance, because between-stratum
                     variation never enters the estimate.

    CLUSTERING       whole primary sampling units (counties, census blocks) are
                     drawn, then people within them. This INCREASES variance,
                     because people in the same PSU resemble each other, so the
                     second person from a PSU carries less new information than
                     a fresh draw would.

    UNEQUAL WEIGHTS  people are sampled with different probabilities on purpose.
                     This BIASES any unweighted estimate, and also inflates
                     variance through the variation in the weights themselves.

Clustering usually dominates, which is why the design effect in a national
household survey is typically well above 1 -- meaning the effective sample size
is a fraction of the row count. Treating 9,254 NHANES rows as 9,254 independent
observations claims precision that the sampling design never delivered.

DEGREES OF FREEDOM ARE NOT n-1. For a stratified multistage design they are

    df = (number of PSUs) - (number of strata)

which for NHANES 2017-2018 is 30 - 15 = **15**, not 9,253. That single number
is why the correct confidence interval uses t(15) rather than a normal quantile,
and it is a large difference: t(15, 0.975) = 2.131 against 1.960, an 8.7% wider
interval before any variance calculation happens at all.

THE PAIRED-PSU DESIGN. NHANES publishes exactly two PSUs per stratum, which is
the minimum that admits a variance estimate: with one PSU in a stratum there is
no between-PSU contrast and the stratum contributes nothing measurable. Those
"lonely PSUs" are handled explicitly here rather than producing a silent zero.
"""

from dataclasses import dataclass

import numpy as np


class DesignError(ValueError):
    """The design as described cannot support a variance estimate."""


@dataclass
class SurveyDesign:
    """A stratified, single-stage-cluster design with unequal weights.

    Single-stage on purpose: with the first-stage sampling fraction small --
    which it is for a national household survey -- the later stages contribute
    negligibly to the variance, and using only the first stage is both standard
    practice and what the published design variables support. Claiming a
    multistage variance from masked PSU codes would be false precision.
    """
    strata: np.ndarray
    psu: np.ndarray
    weights: np.ndarray
    lonely_psu: str = "fail"     # fail | certainty | average

    def __post_init__(self):
        self.strata = np.asarray(self.strata)
        self.psu = np.asarray(self.psu)
        self.weights = np.asarray(self.weights, dtype=float)
        n = len(self.weights)
        if not (len(self.strata) == len(self.psu) == n):
            raise DesignError(
                f"strata ({len(self.strata)}), psu ({len(self.psu)}) and weights "
                f"({n}) must describe the same rows")
        if n == 0:
            raise DesignError("empty design")
        if np.any(self.weights < 0):
            raise DesignError("negative sampling weights")

    # -- structure ---------------------------------------------------------

    @property
    def n_obs(self) -> int:
        return len(self.weights)

    @property
    def stratum_ids(self) -> np.ndarray:
        return np.unique(self.strata)

    @property
    def n_strata(self) -> int:
        return len(self.stratum_ids)

    @property
    def n_psu(self) -> int:
        """Total PSUs, counted WITHIN stratum.

        PSU codes in published survey data are usually reused across strata --
        NHANES numbers them 1 and 2 in every stratum -- so counting distinct PSU
        codes globally returns 2 instead of 30. The pairing with the stratum is
        what identifies a PSU.
        """
        return len({(s, p) for s, p in zip(self.strata, self.psu)})

    @property
    def df(self) -> int:
        """PSUs minus strata. Not n-1, and not close to it."""
        return self.n_psu - self.n_strata

    def psus_per_stratum(self) -> dict:
        out: dict = {}
        for s, p in zip(self.strata, self.psu):
            out.setdefault(s, set()).add(p)
        return {s: len(v) for s, v in out.items()}

    def lonely_strata(self) -> list:
        return [s for s, k in self.psus_per_stratum().items() if k < 2]

    def check(self):
        """Refuse to proceed when the design cannot support a variance estimate.

        A stratum with one PSU contributes no between-PSU contrast. Silently
        treating it as zero variance understates the standard error, which is
        the exact failure this whole project is about -- so the default is to
        raise, and the alternatives must be chosen deliberately.
        """
        lonely = self.lonely_strata()
        if lonely and self.lonely_psu == "fail":
            raise DesignError(
                f"{len(lonely)} stratum/strata contain a single PSU: {lonely[:5]}. "
                f"They contribute no variance contrast. Choose lonely_psu="
                f"'certainty' (treat as sampled with certainty, contributing "
                f"zero) or 'average' (impute the average stratum contribution) "
                f"-- but choose, rather than letting the standard error be "
                f"quietly too small.")
        return self

    def summary(self) -> dict:
        per = self.psus_per_stratum()
        return {
            "observations": self.n_obs,
            "strata": self.n_strata,
            "psus": self.n_psu,
            "degrees_of_freedom": self.df,
            "psus_per_stratum": sorted(set(per.values())),
            "lonely_strata": len(self.lonely_strata()),
            "weight_sum": float(self.weights.sum()),
            "weight_cv": float(self.weights.std(ddof=1) / self.weights.mean()),
        }

    # -- subpopulations ----------------------------------------------------

    def subset(self, keep: np.ndarray) -> "SubDesign":
        """A domain, kept as an INDICATOR over the full design.

        This is the correct way, and it is not the obvious way. Filtering the
        rows and building a fresh design drops the PSUs and strata that happen
        to contain no domain members, which changes the degrees of freedom and
        removes real between-PSU variation from the estimate. The standard
        error comes out too small, and nothing warns you.

        Keeping every row and zeroing the others preserves the design; only the
        linearized variable becomes zero outside the domain.
        """
        keep = np.asarray(keep).astype(bool)
        if len(keep) != self.n_obs:
            raise DesignError(
                f"subset indicator has {len(keep)} entries for {self.n_obs} rows")
        return SubDesign(self, keep)


@dataclass
class SubDesign:
    """A domain within a design. Retains the parent's strata, PSUs and df."""
    parent: SurveyDesign
    keep: np.ndarray

    @property
    def n_in_domain(self) -> int:
        return int(self.keep.sum())

    @property
    def df(self) -> int:
        """Inherited from the parent, deliberately.

        The domain does not have its own sampling design; it is a subset of one.
        Recomputing df from only the domain's PSUs is the same error as
        filtering before building the design.
        """
        return self.parent.df


def naive_design(weights: np.ndarray | None, n: int) -> SurveyDesign:
    """A design that pretends the sample is simple random.

    One stratum, one PSU per observation. This is what a tool without complex
    survey support computes, and it is here as a measurable arm rather than as
    a description -- the difference between this and the real design IS the
    finding.
    """
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    return SurveyDesign(strata=np.ones(n, dtype=int),
                        psu=np.arange(n),
                        weights=w,
                        lonely_psu="certainty")
