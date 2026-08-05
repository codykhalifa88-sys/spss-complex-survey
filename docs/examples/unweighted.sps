* Unweighted analysis.
* Generated 2026-08-06.
*
* No weights. NHANES oversamples some groups by design, so these point
* estimates describe the SAMPLE and not the population.

GET FILE='data/analysis.sav'.

DESCRIPTIVES VARIABLES=BMXBMI BPXSY1
  /STATISTICS=MEAN STDDEV SEMEAN.
