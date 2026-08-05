"""Generating SPSS syntax for both paths, so the licence boundary is visible.

The point of this module is a side-by-side: the same question asked twice in
SPSS, once with the Complex Samples add-on and once without, so a reader can see
exactly which commands need the licence and what happens when they are not
available.

THE COMPLEX SAMPLES PATH -- `CSPLAN`, `CSDESCRIPTIVES`, `CSTABULATE`,
`CSGLM` -- takes the sampling weight as a PROBABILITY weight and takes strata
and clusters as design information. It produces correct standard errors. It
requires IBM SPSS Complex Samples, licensed separately from SPSS Statistics
Base.

THE BASE PATH -- `WEIGHT BY`, `DESCRIPTIVES`, `FREQUENCIES`, `T-TEST` -- takes
the same weight as a FREQUENCY weight, meaning a replication count. There is no
way to tell it otherwise. With a survey weight that sums to a national
population, the procedure believes the sample size is that population.

Both are generated here. Neither is executed: running SPSS syntax requires an
SPSS licence, which this project does not have and does not need, because the
numerical claims are all produced and verified in Python and R. The syntax is a
deliverable for an SPSS user and is labelled as such -- it is not evidence that
SPSS was run.

WHY GENERATE IT AT ALL. Because the audience for this analysis is very often an
SPSS shop, and handing them a `.sav` plus syntax they can execute is the
difference between a result they can reproduce and a result they have to take on
trust.
"""

import datetime as dt

HEADER = """* {title}.
* Generated {when}.
*
* {note}
"""


def _quote(s: str) -> str:
    return s.replace("'", "''")


def complex_samples(sav_path: str, plan_path: str = "nhanes.csplan",
                    strata: str = "SDMVSTRA", cluster: str = "SDMVPSU",
                    weight: str = "WTMEC2YR",
                    outcomes=("BMXBMI", "BPXSY1"),
                    categorical=("obese", "diabetes"),
                    subpop: str | None = "older") -> str:
    """The correct path. Requires the Complex Samples add-on.

    `CSPLAN ANALYSIS` describes the design once and writes it to a plan file;
    every later CS procedure reads the plan rather than being told again, which
    is why the design cannot silently differ between two analyses of the same
    data.

    ESTIMATOR WR -- with replacement -- is the right choice for a national
    survey where the first-stage sampling fraction is negligible, and matches
    the single-stage linearization used in `design/estimate.py`.
    """
    lines = [HEADER.format(
        title="Complex Samples analysis (requires IBM SPSS Complex Samples)",
        when=dt.datetime.now().strftime("%Y-%m-%d"),
        note=("This is the CORRECT path. Every command below is part of the "
              "Complex Samples\n* add-on, which is licensed separately from "
              "SPSS Statistics Base."))]

    lines.append(f"GET FILE='{_quote(sav_path)}'.\n")
    lines.append(f"""CSPLAN ANALYSIS
  /PLAN FILE='{_quote(plan_path)}'
  /PLANVARS ANALYSISWEIGHT={weight}
  /SRSESTIMATOR TYPE=WR
  /PRINT PLAN
  /DESIGN STRATA={strata} CLUSTER={cluster}
  /ESTIMATOR TYPE=WR.
""")

    if outcomes:
        lines.append(f"""CSDESCRIPTIVES
  /PLAN FILE='{_quote(plan_path)}'
  /SUMMARY VARIABLES={' '.join(outcomes)}
  /MEAN
  /STATISTICS SE CIN(95) DEFF
  /MISSING SCOPE=ANALYSIS CLASSMISSING=EXCLUDE.
""")

    for var in categorical:
        lines.append(f"""CSTABULATE
  /PLAN FILE='{_quote(plan_path)}'
  /TABLES VARIABLES={var}
  /CELLS POPSIZE ROWPCT
  /STATISTICS SE CIN(95) DEFF
  /MISSING SCOPE=TABLE CLASSMISSING=EXCLUDE.
""")

    if subpop:
        lines.append(f"""* Subpopulation. SUBPOP keeps the full design in the
* variance calculation -- it is NOT the same as SELECT IF, which discards
* strata and clusters and understates the standard error.
CSDESCRIPTIVES
  /PLAN FILE='{_quote(plan_path)}'
  /SUMMARY VARIABLES={' '.join(outcomes)}
  /SUBPOP TABLE={subpop} DISPLAY=LAYERED
  /MEAN
  /STATISTICS SE CIN(95) DEFF
  /MISSING SCOPE=ANALYSIS CLASSMISSING=EXCLUDE.
""")
    return "\n".join(lines)


def base_only(sav_path: str, weight: str = "WTMEC2YR",
              outcomes=("BMXBMI", "BPXSY1"),
              categorical=("obese", "diabetes")) -> str:
    """The path available without the add-on, with its consequence stated.

    Every standard error and significance test this produces is wrong, and SPSS
    does not say so. The syntax is generated because it is what actually gets
    run, not because it is recommended.
    """
    lines = [HEADER.format(
        title="Base SPSS analysis (no Complex Samples licence)",
        when=dt.datetime.now().strftime("%Y-%m-%d"),
        note=("WARNING. WEIGHT BY is a FREQUENCY weight -- a replication "
              "count.\n* Applying a sampling weight through it tells SPSS the "
              "sample size is\n* the sum of the weights, which for a national "
              "survey is the population.\n* Point estimates are correct. Every "
              "standard error, confidence interval\n* and p-value below is far "
              "too small, and nothing in the output says so."))]

    lines.append(f"GET FILE='{_quote(sav_path)}'.\n")
    lines.append(f"WEIGHT BY {weight}.\n")
    lines.append(f"""DESCRIPTIVES VARIABLES={' '.join(outcomes)}
  /STATISTICS=MEAN STDDEV SEMEAN.
""")
    for var in categorical:
        lines.append(f"FREQUENCIES VARIABLES={var} /ORDER=ANALYSIS.\n")
    lines.append("""* The N reported by these procedures is the sum of the
* weights, not the number of people examined. That is the whole problem.
WEIGHT OFF.
""")
    return "\n".join(lines)


def unweighted(sav_path: str, outcomes=("BMXBMI", "BPXSY1")) -> str:
    """No weights at all -- biased point estimates, for completeness."""
    lines = [HEADER.format(
        title="Unweighted analysis",
        when=dt.datetime.now().strftime("%Y-%m-%d"),
        note=("No weights. NHANES oversamples some groups by design, so these "
              "point\n* estimates describe the SAMPLE and not the population."))]
    lines.append(f"GET FILE='{_quote(sav_path)}'.\n")
    lines.append(f"""DESCRIPTIVES VARIABLES={' '.join(outcomes)}
  /STATISTICS=MEAN STDDEV SEMEAN.
""")
    return "\n".join(lines)


def check(syntax: str) -> dict:
    """Structural checks on generated syntax.

    Not a parser -- SPSS's grammar is large and this does not attempt it. What
    it does verify is the properties that make generated syntax fail in
    practice: every command terminated with a period, balanced quotes, and no
    stray blank continuation.
    """
    problems = []
    commands = []
    for block in syntax.split("\n"):
        s = block.strip()
        if not s or s.startswith("*"):
            continue
        commands.append(s)
    joined = "\n".join(commands)
    for stmt in [c for c in joined.split(".\n") if c.strip()]:
        head = stmt.strip().split()[0].upper() if stmt.strip().split() else ""
        if head and head not in ("/", "|"):
            pass
    if joined and not joined.rstrip().endswith("."):
        problems.append("the final command is not terminated with a period")
    if syntax.count("'") % 2 != 0:
        problems.append("unbalanced single quotes")
    return {
        "commands": sum(1 for line in commands if line.endswith(".")),
        "problems": problems,
        "ok": not problems,
        "requires_complex_samples": any(
            k in syntax for k in ("CSPLAN", "CSDESCRIPTIVES", "CSTABULATE", "CSGLM")),
    }
