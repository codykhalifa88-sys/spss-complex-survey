* Base SPSS analysis (no Complex Samples licence).
* Generated 2026-08-06.
*
* WARNING. WEIGHT BY is a FREQUENCY weight -- a replication count.
* Applying a sampling weight through it tells SPSS the sample size is
* the sum of the weights, which for a national survey is the population.
* Point estimates are correct. Every standard error, confidence interval
* and p-value below is far too small, and nothing in the output says so.

GET FILE='data/analysis.sav'.

WEIGHT BY WTMEC2YR.

DESCRIPTIVES VARIABLES=BMXBMI BPXSY1
  /STATISTICS=MEAN STDDEV SEMEAN.

FREQUENCIES VARIABLES=obese /ORDER=ANALYSIS.

FREQUENCIES VARIABLES=diabetes /ORDER=ANALYSIS.

* The N reported by these procedures is the sum of the
* weights, not the number of people examined. That is the whole problem.
WEIGHT OFF.
