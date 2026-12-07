"""UCI Adult as the tabular instance of E1 (design §7.1, experiments §5 E1).

Data.  ``adult.data`` (32 561 rows) + ``adult.test`` (16 281 rows) from
https://archive.ics.uci.edu/dataset/2/adult, concatenated; rows with a missing
value ("?") in workclass, occupation or native-country are dropped, giving the
usual 45 222 rows.  The prior of each sensitive column is its empirical
frequency on these rows, so (V, π, L) are known exactly and every posterior in
E1 is computed exactly, not estimated.

Sensitive columns and hierarchies (value → group(s) → root; cost = level):

* occupation (14): ISCO-08 major groups, paired by ISCO skill level, because 7
  of the 10 major groups hold a single Adult category (a one-child node hides
  nothing).  Predicate "manual labour" = ISCO 6–9, which spans two group
  nodes, so a deterministic group-level release leaks it with posterior 1.
* education (16): primary / secondary / post-secondary.  Predicate "no
  high-school diploma" = Preschool … 12th; it cuts across the secondary node.
* marital-status (7): single / partnered / formerly partnered.  Predicate
  "formerly partnered" coincides with a group node.
* native-country (41): country → UN M49 sub-region → M49 region → root.
  Predicate "non-US".  Two judgement calls: "South" is read as South Korea (the
  common reading in the Adult literature) and "Outlying-US(Guam-USVI-etc)" is
  placed in Northern America with the United States.

Quasi-identifiers seen by the attacker: age bucket (5), sex, workclass (7),
hours-per-week bucket (4).
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np

from ..lattice import Lattice
from ..tabular import Table

RAW_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
    "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
    "hours-per-week", "native-country", "income",
]
SENSITIVE = ("occupation", "education", "marital-status", "native-country")
QUASI = ("age_bucket", "sex", "workclass", "hours_bucket")
_REQUIRED = ("workclass", "occupation", "native-country")

_TREES = {
    "occupation": {
        "an occupation": {
            "a manager or professional": ["Exec-managerial", "Prof-specialty"],
            "a technician or clerical worker": ["Tech-support", "Adm-clerical"],
            "a service or sales worker": ["Sales", "Protective-serv", "Other-service"],
            "a skilled trades or farm worker": ["Craft-repair", "Farming-fishing"],
            "an operator or elementary worker": ["Machine-op-inspct", "Transport-moving",
                                                 "Handlers-cleaners", "Priv-house-serv"],
            "a member of the armed forces": ["Armed-Forces"],
        }
    },
    "education": {
        "an education level": {
            "a primary education": ["Preschool", "1st-4th", "5th-6th"],
            "a secondary education": ["7th-8th", "9th", "10th", "11th", "12th", "HS-grad"],
            "a post-secondary education": ["Some-college", "Assoc-voc", "Assoc-acdm", "Bachelors",
                                           "Masters", "Prof-school", "Doctorate"],
        }
    },
    "marital-status": {
        "a marital status": {
            "single": ["Never-married"],
            "partnered": ["Married-civ-spouse", "Married-AF-spouse", "Married-spouse-absent"],
            "formerly partnered": ["Divorced", "Separated", "Widowed"],
        }
    },
    "native-country": {
        "a country": {
            "the Americas": {
                "Northern America": ["United-States", "Canada", "Outlying-US(Guam-USVI-etc)"],
                "the Caribbean": ["Puerto-Rico", "Cuba", "Jamaica", "Dominican-Republic", "Haiti",
                                  "Trinadad&Tobago"],
                "Central America": ["Mexico", "Honduras", "Guatemala", "Nicaragua", "El-Salvador"],
                "South America": ["Ecuador", "Columbia", "Peru"],
            },
            "Europe": {
                "Northern Europe": ["England", "Ireland", "Scotland"],
                "Western Europe": ["Germany", "France", "Holand-Netherlands"],
                "Southern Europe": ["Greece", "Italy", "Portugal", "Yugoslavia"],
                "Eastern Europe": ["Poland", "Hungary"],
            },
            "Asia": {
                "Eastern Asia": ["Japan", "China", "Taiwan", "Hong", "South"],
                "South-eastern Asia": ["Cambodia", "Philippines", "Vietnam", "Laos", "Thailand"],
                "Southern Asia": ["India", "Iran"],
            },
        }
    },
}

_PREDICATES = {
    "occupation": ("manual labour", {"Craft-repair", "Farming-fishing", "Machine-op-inspct",
                                     "Transport-moving", "Handlers-cleaners", "Priv-house-serv"}),
    "education": ("no high-school diploma", {"Preschool", "1st-4th", "5th-6th", "7th-8th", "9th",
                                             "10th", "11th", "12th"}),
    "marital-status": ("formerly partnered", {"Divorced", "Separated", "Widowed"}),
    "native-country": ("non-US", None),  # complement of {"United-States"}
}


def load_adult(raw_dir: str) -> Dict[str, np.ndarray]:
    """Columns of adult.data ∪ adult.test (stripped strings), rows with "?" in
    workclass / occupation / native-country dropped, plus the bucketed QIs."""
    rows: List[List[str]] = []
    for fname in ("adult.data", "adult.test"):
        with open(os.path.join(raw_dir, fname)) as f:
            for line in f:
                if line.startswith("|") or not line.strip():
                    continue
                parts = [p.strip() for p in line.strip().rstrip(".").split(",")]
                if len(parts) != len(RAW_COLUMNS):
                    continue
                rows.append(parts)
    arr = np.array(rows, dtype=object)
    data = {c: arr[:, i] for i, c in enumerate(RAW_COLUMNS)}
    keep = np.ones(len(arr), dtype=bool)
    for c in _REQUIRED:
        keep &= data[c] != "?"
    data = {c: v[keep] for c, v in data.items()}
    data["age_bucket"] = np.array([_age_bucket(int(a)) for a in data["age"]], dtype=object)
    data["hours_bucket"] = np.array([_hours_bucket(int(h)) for h in data["hours-per-week"]], dtype=object)
    return data


def _age_bucket(a: int) -> str:
    for hi, lab in ((24, "17-24"), (34, "25-34"), (44, "35-44"), (54, "45-54")):
        if a <= hi:
            return lab
    return "55+"


def _hours_bucket(h: int) -> str:
    if h < 35:
        return "<35"
    if h <= 40:
        return "35-40"
    if h <= 50:
        return "41-50"
    return ">50"


def adult_lattice(column: str) -> Lattice:
    return Lattice.from_tree(_TREES[column])


def adult_predicate(column: str) -> Tuple[str, Dict[str, int]]:
    """(name, s) with s[v] ∈ {0, 1} over every value of the column's lattice."""
    name, pos = _PREDICATES[column]
    values = adult_lattice(column).values
    if pos is None:
        return name, {v: int(v != "United-States") for v in values}
    return name, {v: int(v in pos) for v in values}


def empirical_prior(column_values: np.ndarray, lattice: Lattice) -> Dict[str, float]:
    """Frequencies of the column over the lattice's values (all must occur)."""
    vals, counts = np.unique(column_values.astype(str), return_counts=True)
    freq = dict(zip(vals, counts))
    unknown = set(freq) - set(lattice.values)
    if unknown:
        raise ValueError(f"values outside the lattice: {sorted(unknown)}")
    n = float(sum(counts))
    return {v: freq.get(v, 0) / n for v in lattice.values}


def adult_table(data: Dict[str, np.ndarray], column: str) -> Table:
    """QI columns + the sensitive column, in the layout of ``tabular.Table``."""
    cols = list(QUASI) + [column]
    return Table(cols, np.stack([data[c] for c in cols], axis=1), column)
