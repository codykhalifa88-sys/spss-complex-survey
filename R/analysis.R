# The reference implementation.
#
# Everything here goes through Thomas Lumley's `survey` package, which has been
# the standard tool for design-based inference for twenty years. Its results are
# the reference against which design/estimate.py is checked -- if the two
# disagree, the Python is wrong.
#
# Emits JSON so the comparison is a test rather than a reading exercise.

suppressPackageStartupMessages({
  library(survey); library(haven); library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
infile  <- if (length(args) >= 1) args[1] else "data/analysis.sav"
outfile <- if (length(args) >= 2) args[2] else "data/r_reference.json"

d <- haven::read_sav(infile)
d <- as.data.frame(lapply(d, function(x) { attributes(x) <- NULL; x }))

# Lonely PSUs would be an error; NHANES has two per stratum so this never
# triggers, but leaving it at the default would fail silently on other data.
options(survey.lonely.psu = "fail")

des <- svydesign(ids = ~SDMVPSU, strata = ~SDMVSTRA, weights = ~WTMEC2YR,
                 data = d, nest = TRUE)

out <- list(
  design = list(
    n_obs = nrow(d),
    df = degf(des),
    strata = length(unique(d$SDMVSTRA)),
    psus = nrow(unique(d[, c("SDMVSTRA", "SDMVPSU")]))
  )
)

est <- function(formula, design, label) {
  m <- svymean(formula, design, na.rm = TRUE, deff = TRUE)
  ci <- confint(m, df = degf(design))
  list(label = label,
       value = as.numeric(coef(m))[1],
       se    = as.numeric(SE(m))[1],
       deff  = as.numeric(deff(m))[1],
       df    = degf(design),
       ci_low = as.numeric(ci[1, 1]), ci_high = as.numeric(ci[1, 2]))
}

tot <- function(formula, design, label) {
  m <- svytotal(formula, design, na.rm = TRUE)
  list(label = label, value = as.numeric(coef(m))[1], se = as.numeric(SE(m))[1])
}

# -- full population -------------------------------------------------------
out$bmi_mean      <- est(~BMXBMI, des, "mean BMI")
out$bp_mean       <- est(~BPXSY1, des, "mean systolic BP")
out$obese_prop    <- est(~obese, des, "proportion obese")
out$diabetes_prop <- est(~diabetes, des, "proportion diabetic")
out$bmi_total     <- tot(~BMXBMI, des, "total BMI")

# -- ratio -----------------------------------------------------------------
r <- svyratio(~BMXWT, ~BMXHT, des, na.rm = TRUE)
out$wt_ht_ratio <- list(label = "weight/height ratio",
                        value = as.numeric(coef(r))[1],
                        se = as.numeric(SE(r))[1])

# -- subpopulation, done correctly -----------------------------------------
# subset() on the DESIGN, which keeps every stratum and PSU in the variance
# calculation. This is the arm the Python is checked against.
sub <- subset(des, older == 1)
out$bmi_older_correct <- est(~BMXBMI, sub, "mean BMI, 60+, subset on design")

# -- subpopulation, done the common wrong way ------------------------------
# Filter the data first, then build a design from the survivors. Strata and
# PSUs with no domain members vanish, taking their variance contribution and
# their degrees of freedom with them.
d2 <- d[d$older == 1, ]
des2 <- svydesign(ids = ~SDMVPSU, strata = ~SDMVSTRA, weights = ~WTMEC2YR,
                  data = d2, nest = TRUE)
out$bmi_older_filtered <- est(~BMXBMI, des2, "mean BMI, 60+, filtered first")

write(toJSON(out, auto_unbox = TRUE, digits = 15), outfile)
cat("wrote", outfile, "\n")
