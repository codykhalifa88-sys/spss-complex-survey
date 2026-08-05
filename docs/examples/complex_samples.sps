* Complex Samples analysis (requires IBM SPSS Complex Samples).
* Generated 2026-08-06.
*
* This is the CORRECT path. Every command below is part of the Complex Samples
* add-on, which is licensed separately from SPSS Statistics Base.

GET FILE='data/analysis.sav'.

CSPLAN ANALYSIS
  /PLAN FILE='nhanes.csplan'
  /PLANVARS ANALYSISWEIGHT=WTMEC2YR
  /SRSESTIMATOR TYPE=WR
  /PRINT PLAN
  /DESIGN STRATA=SDMVSTRA CLUSTER=SDMVPSU
  /ESTIMATOR TYPE=WR.

CSDESCRIPTIVES
  /PLAN FILE='nhanes.csplan'
  /SUMMARY VARIABLES=BMXBMI BPXSY1
  /MEAN
  /STATISTICS SE CIN(95) DEFF
  /MISSING SCOPE=ANALYSIS CLASSMISSING=EXCLUDE.

CSTABULATE
  /PLAN FILE='nhanes.csplan'
  /TABLES VARIABLES=obese
  /CELLS POPSIZE ROWPCT
  /STATISTICS SE CIN(95) DEFF
  /MISSING SCOPE=TABLE CLASSMISSING=EXCLUDE.

CSTABULATE
  /PLAN FILE='nhanes.csplan'
  /TABLES VARIABLES=diabetes
  /CELLS POPSIZE ROWPCT
  /STATISTICS SE CIN(95) DEFF
  /MISSING SCOPE=TABLE CLASSMISSING=EXCLUDE.

* Subpopulation. SUBPOP keeps the full design in the
* variance calculation -- it is NOT the same as SELECT IF, which discards
* strata and clusters and understates the standard error.
CSDESCRIPTIVES
  /PLAN FILE='nhanes.csplan'
  /SUMMARY VARIABLES=BMXBMI BPXSY1
  /SUBPOP TABLE=older DISPLAY=LAYERED
  /MEAN
  /STATISTICS SE CIN(95) DEFF
  /MISSING SCOPE=ANALYSIS CLASSMISSING=EXCLUDE.
