"""Reading and writing SPSS .sav, keeping the metadata that makes it SPSS.

A `.sav` is not a CSV with a different extension. It carries a dictionary --
variable labels, value labels, measure levels, missing-value definitions,
display widths -- and that dictionary is most of what an SPSS user is working
with. A file that round-trips the numbers and loses the dictionary is a
downgrade delivered as an interchange.

THE FAILURE THIS MODULE EXISTS TO PREVENT. Writing a `.sav` from a dataframe
without passing metadata produces a valid file that opens cleanly, has the right
values, and has lost:

    variable labels   the variable is now called RIDRETH3 and nothing else
    value labels      race is now 1, 2, 3, 4, 6, 7 with no meaning attached
    measure levels    SPSS no longer knows RIAGENDR is nominal, so it will
                      happily compute its mean

None of that raises an error at any point. It surfaces as an analyst asking
what 6 means.

MEASURE LEVEL IS NOT DECORATION. SPSS uses it to decide which procedures a
variable may enter and which charts it offers. A nominal variable typed as
scale is exactly how a mean gets computed over an ID column, and value 6 --
"Non-Hispanic Asian" -- becomes a number that can be averaged.
"""

import pathlib
from dataclasses import dataclass, field

import pyreadstat


@dataclass
class SavMetadata:
    """The dictionary, extracted so it can be compared rather than trusted."""
    column_labels: dict = field(default_factory=dict)
    value_labels: dict = field(default_factory=dict)
    measure: dict = field(default_factory=dict)
    n_rows: int = 0
    columns: tuple = ()

    def diff(self, other: "SavMetadata") -> dict:
        """Every way two dictionaries disagree. Empty means a clean round-trip."""
        out: dict = {}
        if self.columns != other.columns:
            out["columns"] = {"before": self.columns, "after": other.columns}
        if self.n_rows != other.n_rows:
            out["n_rows"] = {"before": self.n_rows, "after": other.n_rows}
        for name, mine in (("column_labels", self.column_labels),
                           ("value_labels", self.value_labels),
                           ("measure", self.measure)):
            theirs = getattr(other, name)
            bad = {k: {"before": v, "after": theirs.get(k)}
                   for k, v in mine.items() if theirs.get(k) != v}
            missing = {k: {"before": None, "after": v}
                       for k, v in theirs.items() if k not in mine}
            if bad or missing:
                out[name] = {**bad, **missing}
        return out


def read(path) -> tuple:
    df, meta = pyreadstat.read_sav(str(path))
    return df, SavMetadata(
        column_labels=dict(zip(meta.column_names, meta.column_labels)),
        value_labels=dict(meta.variable_value_labels),
        measure=dict(getattr(meta, "variable_measure", {}) or {}),
        n_rows=len(df),
        columns=tuple(meta.column_names),
    )


def write(df, path, column_labels=None, value_labels=None, measure=None):
    pyreadstat.write_sav(
        df, str(path),
        column_labels=[(column_labels or {}).get(c, c) for c in df.columns]
                      if column_labels else None,
        variable_value_labels=value_labels or {},
        variable_measure=measure or {},
    )


def round_trip(df, path, column_labels=None, value_labels=None, measure=None) -> dict:
    """Write, read back, and report every difference.

    Returned rather than asserted so a caller can decide what matters; the test
    suite asserts it is empty.
    """
    write(df, path, column_labels, value_labels, measure)
    _, after = read(path)
    before = SavMetadata(
        column_labels={c: (column_labels or {}).get(c, c) for c in df.columns},
        value_labels=value_labels or {},
        measure=measure or {},
        n_rows=len(df), columns=tuple(df.columns))
    return before.diff(after)


def describe(path) -> dict:
    _, meta = read(path)
    return {
        "path": str(path),
        "rows": meta.n_rows,
        "columns": len(meta.columns),
        "labelled_variables": sum(1 for c, v in meta.column_labels.items() if v and v != c),
        "variables_with_value_labels": len(meta.value_labels),
        "measure_levels": {lvl: sum(1 for v in meta.measure.values() if v == lvl)
                           for lvl in sorted(set(meta.measure.values()))},
        "size_kb": round(pathlib.Path(path).stat().st_size / 1024, 1),
    }
