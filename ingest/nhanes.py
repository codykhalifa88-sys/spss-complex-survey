"""Fetching NHANES, and refusing to trust an HTTP status code.

THE TRAP THAT MOTIVATES THIS MODULE. The CDC serves its "Page Not Found" page
with **HTTP 200**:

    GET https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/DEMO_J.XPT
    -> 200 OK, content-length 20905, body: "<!DOCTYPE html> ... Page Not Found"

Every file under that path returns an identical 20,905 bytes. A downloader that
checks `response.status == 200` and writes the body saves HTML into a file named
`.XPT`, and the failure surfaces much later as an unintelligible parse error in
a completely different module. The path moved; nothing announced it.

So a status code is not evidence that a download worked. What is evidence is the
CONTENT: a SAS transport file begins with a fixed 80-byte record,

    HEADER RECORD*******LIBRARY HEADER RECORD!!!!!!!000...

and that is what is checked here, before anything is written to disk. The same
principle as verifying a GTIN check digit or an HMAC rather than trusting that
the sender got it right -- validate the artefact, not the envelope.

WHY NHANES. It is the canonical complex-survey dataset: a real stratified,
clustered, unequal-probability national sample, published with its design
variables, free, and requiring no registration. Those design variables are the
entire subject of this project:

    SDMVSTRA    masked variance stratum
    SDMVPSU     masked variance primary sampling unit
    WTMEC2YR    examination sample weight, 2-year
    WTINT2YR    interview sample weight, 2-year

NHANES deliberately OVERSAMPLES certain groups, so the unweighted sample is not
a miniature of the population and an unweighted mean is biased -- not
imprecise, biased. That is arm 1 of the comparison.

THE TWO WEIGHTS ARE NOT INTERCHANGEABLE. `WTINT2YR` covers everyone interviewed;
`WTMEC2YR` covers the subset who attended the mobile examination centre. Using
the interview weight for an examination measurement (blood pressure, BMI) weights
respondents who were never examined, and it is a silent error because both
columns exist and both are plausible-looking numbers.
"""

import hashlib
import pathlib
import urllib.request

# The current path. The 2017-2018 style URL under /Nchs/Nhanes/ is the one that
# returns the 200-with-a-404-page.
BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles"

# First bytes of every SAS XPORT v5 file.
XPORT_MAGIC = b"HEADER RECORD*******LIBRARY HEADER RECORD"

# The files this project uses, and why each one is here.
FILES = {
    "DEMO_J": "demographics, and the design variables the whole project is about",
    "BMX_J": "body measurements -- BMI, an examination variable",
    "BPX_J": "blood pressure -- examination, needs WTMEC2YR not WTINT2YR",
    "DIQ_J": "diabetes questionnaire -- a binary outcome for prevalence",
    "SMQ_J": "smoking questionnaire -- a subpopulation definition",
}

# Design columns, named here rather than scattered through the analysis.
STRATUM = "SDMVSTRA"
PSU = "SDMVPSU"
WEIGHT_MEC = "WTMEC2YR"
WEIGHT_INT = "WTINT2YR"


class DownloadError(RuntimeError):
    """The bytes that arrived are not the file that was asked for."""


def url_for(name: str) -> str:
    return f"{BASE}/{name}.xpt"


def looks_like_xport(blob: bytes) -> bool:
    return blob[:len(XPORT_MAGIC)] == XPORT_MAGIC


def _describe(blob: bytes) -> str:
    head = blob[:200].decode("utf-8", errors="replace").strip()
    if "<!DOCTYPE html" in head or "<html" in head.lower():
        return ("the server returned an HTML page. The CDC serves its "
                "'Page Not Found' with HTTP 200, so the status code did not "
                "reveal this -- the path has almost certainly moved again")
    return f"unrecognised content beginning {head[:80]!r}"


def fetch(name: str, dest_dir: pathlib.Path, force: bool = False) -> pathlib.Path:
    """Download one XPORT file, validating the content before writing it.

    Nothing is written until the magic bytes check passes, so a failed fetch
    cannot leave a plausible-looking corrupt file behind for a later run to
    pick up and trust.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / f"{name}.xpt"
    if target.exists() and not force:
        blob = target.read_bytes()
        if looks_like_xport(blob):
            return target
        # A corrupt cached file from an earlier run: re-fetch rather than fail.
        target.unlink()

    url = url_for(name)
    req = urllib.request.Request(url, headers={"User-Agent": "survey-analysis/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        blob = resp.read()

    if not looks_like_xport(blob):
        raise DownloadError(
            f"{url} did not return a SAS XPORT file ({len(blob)} bytes): "
            f"{_describe(blob)}")

    target.write_bytes(blob)
    return target


def fetch_all(dest_dir: pathlib.Path, names=None) -> dict:
    return {n: fetch(n, dest_dir) for n in (names or FILES)}


def digest(path: pathlib.Path) -> str:
    """Content hash, recorded in evidence so a rerun is provably the same data."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def load(path: pathlib.Path):
    """Read an XPORT file into a DataFrame plus its metadata.

    Imported lazily so the module can be imported -- and its URL logic tested --
    without pyreadstat present.
    """
    import pyreadstat
    df, meta = pyreadstat.read_xport(str(path))
    return df, meta
