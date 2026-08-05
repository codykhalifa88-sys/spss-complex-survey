# spss-complex-survey

IBM SPSS Statistics ships complex-survey estimation as **Complex Samples**, a
separately-licensed add-on. Without it, SPSS Base analyses a stratified,
clustered, weighted national survey using `WEIGHT BY` — which is a **frequency
weight**, a replication count, not a sampling weight.

This measures what that costs, on real NHANES data, with every number verified
against R's `survey` package.

## The findings

NHANES 2017-2018, examined subsample **n = 8,704**, 15 strata, 30 PSUs, **df = 15**.

**Ignoring the weights biases the estimate.** NHANES oversamples some groups
deliberately, so the sample is not a miniature of the population:

| outcome | unweighted | correct | bias |
|---|---:|---:|---:|
| proportion obese | 0.3008 | 0.3444 | **−12.64%** |
| proportion diabetic | 0.1020 | 0.0886 | **+15.08%** |
| mean BMI | 26.578 | 27.671 | −3.95% |

**`WEIGHT BY` understates standard errors by 284–523×.** The weights sum to the
US population, so SPSS believes it has 300 million observations rather than
8,704:

| outcome | SE understated by | design effect | effective n |
|---|---:|---:|---:|
| mean BMI | **×520** | 7.00 | 1,143 |
| proportion obese | **×523** | 7.09 | 1,128 |
| mean systolic BP | ×331 | 2.66 | 2,372 |
| proportion diabetic | ×284 | 2.13 | 3,923 |

The point estimates are unharmed. Only the inference is destroyed, which is why
it goes unnoticed — the output is an ordinary-looking table with impossibly
tight confidence intervals.

**Half the findings do not survive.** Across 60 pairwise contrasts:

| | |
|---|---:|
| significant under `WEIGHT BY` | **60 of 60** |
| significant analysed correctly | 31 |
| **lost when done correctly** | **29 (48%)** |

Every single contrast is "significant" under the frequency-weight path. A method
that never fails to reject is not testing anything.

Full run: [`docs/evidence/01-design-effects.md`](docs/evidence/01-design-effects.md).

## Verified against R, to machine precision

The estimator here is written out — Taylor linearization, by hand — and then
checked against Thomas Lumley's `survey` package:

| quantity | worst relative difference |
|---|---:|
| point estimates | 2.6e-16 |
| standard errors | 1.2e-16 |
| design effects | 8.9e-16 |
| totals, ratios, contrasts | 1.4e-15 |

**Worst disagreement anywhere: 8.88e-16.** The direction of authority is fixed
in the test file — `survey` is the reference, and a failure means this code is
wrong.

Implementing it rather than calling it is the point: a repository claiming "the
standard error is wrong when the design is ignored" should be able to show where
the standard error comes from.

## Why n = 8,704 is not the sample size

The variance formula never looks at individual observations, only at PSU totals:

```
V = SUM over strata h   n_h/(n_h - 1) * SUM over PSUs a in h  (u_ha - ubar_h)^2
```

Two people in the same PSU contribute one number between them. That is what
clustering costs, and it is why the effective sample size here is 1,128–3,923.

Degrees of freedom are **PSUs − strata = 15**, not n−1. With df=15, t = 2.131
against a normal 1.960 — intervals are 8.7% wider before any variance is
computed.

## Subpopulations, and why the damage is not one number

The common error is `SELECT IF`: filter the rows, then analyse. Strata and PSUs
holding no domain members vanish, taking their variance contribution *and* their
degrees of freedom.

For a large domain this is completely harmless, so one example would prove
nothing. Across a rarity gradient:

| domain | n | PSUs kept | df | SE ratio | CI ratio |
|---|---:|---:|---:|---:|---:|
| aged 60+ | 1,963 | 30/30 | 15 | 1.000 | 1.000 |
| diabetic and 80+ | 93 | 28/30 | 13 | 0.984 | 0.998 |
| NH Asian and 80+ | 16 | 11/30 | **3** | **0.542** | 0.810 |
| Other/Multi and 80+ | 10 | 7/30 | **1** | **0.322** | **1.918** |

The last row moves in **both directions at once** — the standard error is 3×
too small while the confidence interval is 1.9× too *wide*, because df collapses
to 1 and t(1) = 12.7. Describing this error as "your intervals get too narrow"
is wrong for exactly the domains where it bites hardest.

## SPSS is a first-class output

- **`.sav` with full metadata** — variable labels, value labels, measure levels
  — round-tripped and asserted field by field. A file that keeps the numbers and
  loses the dictionary is a downgrade delivered as an interchange.
- **Generated syntax for both paths**, side by side in
  [`docs/examples/`](docs/examples/): the `CSPLAN`/`CSDESCRIPTIVES` commands that
  need the add-on, and the `WEIGHT BY`/`DESCRIPTIVES` fallback that does not,
  each carrying what it does to the standard errors.

**The syntax is generated, not executed.** Running it needs an SPSS licence,
which this project does not have and does not need — every numerical claim here
is produced in Python and verified against R.

## Running it

```bash
pip install -r requirements-dev.txt
python3 -m pytest tests/ -v          # 33 tests; parity tests skip without R
```

Full pipeline:

```bash
python3 scripts/prepare.py           # downloads NHANES, writes analysis.sav
Rscript R/analysis.R data/analysis.sav data/r_reference.json
python3 scripts/run_all.py
python3 -m pytest tests/ -v          # 49 tests, 16 of them parity assertions
```

R is only needed for the parity check. Installing it without root:

```bash
micromamba create -p ./renv -c conda-forge r-base r-survey r-haven r-jsonlite
```

## A trap in the data source

```
https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/DEMO_J.XPT
  -> HTTP 200, 20,905 bytes, body = "Page Not Found | CDC"
```

**The CDC serves its 404 page with HTTP 200**, identically for every file. A
downloader that trusts the status code saves HTML into a `.XPT` and the failure
surfaces much later as an unintelligible parse error. The ingest validates the
XPORT magic bytes before writing anything, and a regression test pins it.

## Layout

```
ingest/nhanes.py     download + XPORT parse, content-validated
design/spec.py       strata, PSUs, weights, degrees of freedom, domains
design/estimate.py   Taylor linearization by hand: mean, total, ratio,
                     proportion, contrasts, design effects
sav/io.py            .sav read/write with metadata round-trip assertions
sav/syntax.py        .sps generator for both licence paths
R/analysis.R         the reference, via survey
scripts/prepare.py   build the analysis file
scripts/run_all.py   all arms, all findings
tests/               49 tests (33 need neither R nor data)
```

## Limitations

- **Single-stage variance.** NHANES publishes masked PSU codes supporting a
  first-stage estimate; with a negligible first-stage sampling fraction the
  later stages contribute little. Claiming a full multistage variance from
  masked codes would be false precision.
- **Taylor linearization only.** No BRR, jackknife or bootstrap replicate
  weights. For designs published with replicate weights those are preferable
  and are not implemented here.
- **No SPSS was run.** The frequency-weight behaviour is modelled from IBM's and
  UCLA's documentation of `WEIGHT`, not observed in SPSS. The generated syntax
  is structurally checked, not executed.
- No multiple imputation, no post-stratification or raking, no regression
  models — the scope is descriptive estimation and contrasts.
- One survey cycle. Pooling cycles requires re-derived weights and is not done.

## Sources

- [NHANES 2017-2018 data files](https://wwwn.cdc.gov/nchs/nhanes/search/datapage.aspx?Component=Demographics&Cycle=2017-2018)
- [What types of weights do SAS, Stata and SPSS support? — UCLA OARC](https://stats.oarc.ucla.edu/other/mult-pkg/faq/what-types-of-weights-do-sas-stata-and-spss-support/)
- [IBM: WEIGHT is a frequency weight](https://www.ibm.com/support/pages/node/422553)
- [`survey` package](https://cran.r-project.org/package=survey) — Lumley, T.

## Licence

MIT
