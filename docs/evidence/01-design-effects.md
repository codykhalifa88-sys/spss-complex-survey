# What ignoring the sample design costs, on real NHANES data

NHANES 2017-2018, downloaded from the CDC, examined subsample **n = 8,704**.
Design: **15 strata, 30 PSUs, df = 15** — not 8,703.

Both implementations run on the same `.sav`: the estimator in
`design/estimate.py` and, independently, R's `survey` package.

## Parity first

Before any finding, the estimator is checked against the reference:

| quantity | worst relative difference vs R `survey` |
|---|---:|
| point estimates | 0 – 2.6e-16 |
| standard errors | 0 – 1.2e-16 |
| design effects | 0 – 8.9e-16 |
| totals, ratios, differences | 0 – 1.4e-15 |

**Worst disagreement anywhere: 8.88e-16 — machine epsilon.** 49 tests, of which
16 are parity assertions at a tolerance of 1e-12.

The direction of authority is fixed in the test file: `survey` is the
reference, and a failure means the Python is wrong.

## 1. Ignoring the weights biases the estimate

NHANES oversamples some groups deliberately, so the sample is not a miniature
of the population.

| outcome | unweighted | correct | bias |
|---|---:|---:|---:|
| mean BMI | 26.578 | 27.671 | **−3.95%** |
| mean systolic BP | 121.331 | 120.251 | +0.90% |
| proportion obese | 0.3008 | 0.3444 | **−12.64%** |
| proportion diabetic | 0.1020 | 0.0886 | **+15.08%** |

This is bias, not imprecision — no sample size fixes it.

## 2. SPSS's `WEIGHT BY` understates standard errors by 284–523×

**SPSS Base's `WEIGHT` command is a frequency weight — a replication count.**
Every module except the separately-licensed Complex Samples add-on treats it
that way. Applying a sampling weight through it tells SPSS the sample size is
the *sum of the weights*, which for NHANES is the US population.

| outcome | SE understated by | design effect | effective n |
|---|---:|---:|---:|
| mean BMI | **×520** | 7.00 | 1,143 |
| mean systolic BP | ×331 | 2.66 | 2,372 |
| proportion obese | **×523** | 7.09 | 1,128 |
| proportion diabetic | ×284 | 2.13 | 3,923 |

The point estimates are fine. Only the inference is destroyed, which is exactly
why it goes unnoticed — the output is a normal-looking table with impossibly
tight intervals.

For contrast, a tool that understands probability weights but ignores
clustering is wrong by a much smaller factor (×1.20 to ×1.85). The catastrophic
number is specific to the frequency-weight interpretation.

**The effective sample size is 1,128 to 3,923, not 8,704.** Clustering means two
people from the same PSU carry less information than two independent draws.

## 3. Half the findings do not survive

60 pairwise contrasts — every ethnicity pair × four outcomes:

| | |
|---|---:|
| significant under SPSS `WEIGHT BY` | **60 of 60** |
| significant treating it as simple random | 31 |
| significant analysed correctly | 31 |
| **findings lost when done correctly** | **29 (48%)** |
| findings gained | 0 |
| median SE ratio, correct ÷ SPSS | **×186** |

**Every single contrast is "significant" under the frequency-weight path.** That
is the tell: a method that never fails to reject is not testing anything.

## 4. Filtering a subpopulation, and why the damage is not one number

The common error is `SELECT IF` — filter the rows, then analyse. Strata and PSUs
containing no domain members disappear, taking their variance contribution *and*
their degrees of freedom.

For a large domain this does no harm at all, so a single example would have
proved nothing. Measured across a rarity gradient:

| domain | n | PSUs kept | df | SE ratio | CI ratio |
|---|---:|---:|---:|---:|---:|
| aged 60+ | 1,963 | 30/30 | 15 | 1.000 | 1.000 |
| aged 80+ | 353 | 30/30 | 15 | 1.000 | 1.000 |
| NH Asian | 1,055 | 30/30 | 15 | 1.000 | 1.000 |
| diabetic and 80+ | 93 | 28/30 | 13 | 0.984 | 0.998 |
| NH Asian and 80+ | 16 | 11/30 | **3** | **0.542** | 0.810 |
| Other/Multi and 80+ | 10 | 7/30 | **1** | **0.322** | **1.918** |

Two things worth reading carefully.

**The damage scales with rarity.** Filtering is harmless until the domain is
sparse enough to empty whole PSUs, then it degrades fast — 46% of the standard
error gone at n=16, 68% at n=10.

**The last row moves in both directions at once.** The standard error is 3×
too small, but the confidence interval is **1.9× too wide** — because df
collapses to 1, and t(1, 0.975) = 12.7 against t(15) = 2.13. The lost variance
and the lost degrees of freedom fight, and the net can land either way. Any
account of this error as "it makes your intervals too narrow" is wrong for
exactly the domains where it bites hardest.

## Two things found by writing it

**The obvious weighted variance is not `survey`'s.** The natural formula,
`sum(w·d²)/(sum(w)−1)`, treats the weight sum as a sample size. `survey` uses
`sum(w·d²)/sum(w) × n/(n−1)` where **n is the count of positive weights, not the
row count**. The two differ by ~1e-4 in DEFF. NHANES discriminates between them:
respondents interviewed but not examined carry a zero examination weight, so
row-count and positive-weight versions differ, and only the latter matches
(exactly, rel = 0). `survey`'s default DEFF additionally applies a finite
population correction that `deff="replace"` omits.

**Unit weights break the design effect.** A synthetic test with all weights = 1
divided by zero: `sum(w) == n`, so the finite population correction `(1 − n/N)`
is exactly zero. That is not a degenerate input — it is a census, where every
unit was observed and there is no sampling variance to compare against. Now
detected and the correction skipped.

## The download trap

```
https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/DEMO_J.XPT
  -> HTTP 200, 20,905 bytes, body = "Page Not Found | CDC"
```

**The CDC serves its 404 with HTTP 200**, identically for every file. A
downloader that trusts the status code writes HTML into a `.XPT` and the failure
appears much later as an unintelligible parse error. `ingest/nhanes.py` validates
the XPORT magic bytes before writing anything, and a regression test pins it.
