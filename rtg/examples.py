"""Two example lattices used by the tests and the demo (design §3.2, §7).

1. ``occupation_lattice``: a 3-level occupation hierarchy (text + tabular).
2. ``orientation_lattice``: a GDPR Art. 9 family (sexual orientation) with a
   sensitive predicate s(v) = 1 for the non-heterosexual values.  This is the
   canonical homogeneity example of design §3.1.
"""

from __future__ import annotations

from typing import Dict

from .lattice import Lattice


def occupation_lattice() -> Lattice:
    tree = {
        "a person": {
            "a healthcare worker": {
                "a nurse": ["ICU nurse", "ER nurse", "school nurse"],
                "a physician": ["cardiologist", "oncologist"],
            },
            "a public-sector employee": {
                "a local official": ["deputy mayor", "city clerk"],
                "a teacher": ["primary-school teacher", "high-school teacher"],
            },
            "a technology worker": {
                "a software engineer": ["backend engineer", "ML engineer"],
            },
        }
    }
    return Lattice.from_tree(tree)


def occupation_prior() -> Dict[str, float]:
    """A deliberately skewed prior (population statistics are never uniform)."""
    p = {
        "ICU nurse": 0.06,
        "ER nurse": 0.05,
        "school nurse": 0.04,
        "cardiologist": 0.02,
        "oncologist": 0.02,
        "deputy mayor": 0.01,
        "city clerk": 0.05,
        "primary-school teacher": 0.15,
        "high-school teacher": 0.12,
        "backend engineer": 0.30,
        "ML engineer": 0.18,
    }
    s = sum(p.values())
    return {k: v / s for k, v in p.items()}


def orientation_lattice() -> Lattice:
    """Sexual-orientation family.

    Nodes: identity values, "a non-heterosexual orientation" (covers the three
    minority values), and the root "a sexual orientation".
    """
    paths = {
        "heterosexual": ["a sexual orientation"],
        "homosexual": ["a non-heterosexual orientation", "a sexual orientation"],
        "bisexual": ["a non-heterosexual orientation", "a sexual orientation"],
        "asexual": ["a non-heterosexual orientation", "a sexual orientation"],
    }
    return Lattice.from_value_paths(paths)


def orientation_prior() -> Dict[str, float]:
    return {"heterosexual": 0.90, "homosexual": 0.04, "bisexual": 0.045, "asexual": 0.015}


def orientation_predicates() -> Dict[str, Dict[str, int]]:
    """Sensitive predicates s: value → {0,1}.  Here a single predicate."""
    return {
        "non_heterosexual": {
            "heterosexual": 0,
            "homosexual": 1,
            "bisexual": 1,
            "asexual": 1,
        }
    }


def health_lattice() -> Lattice:
    paths = {
        "Crohn's disease": ["an autoimmune disease", "a chronic condition", "a health condition"],
        "rheumatoid arthritis": ["an autoimmune disease", "a chronic condition", "a health condition"],
        "type 2 diabetes": ["a metabolic disease", "a chronic condition", "a health condition"],
        "seasonal allergy": ["a minor condition", "a health condition"],
        "sprained ankle": ["a minor condition", "a health condition"],
    }
    return Lattice.from_value_paths(paths)


def health_prior() -> Dict[str, float]:
    return {
        "Crohn's disease": 0.03,
        "rheumatoid arthritis": 0.05,
        "type 2 diabetes": 0.22,
        "seasonal allergy": 0.45,
        "sprained ankle": 0.25,
    }


def health_predicates() -> Dict[str, Dict[str, int]]:
    return {
        "chronic": {
            "Crohn's disease": 1,
            "rheumatoid arthritis": 1,
            "type 2 diabetes": 1,
            "seasonal allergy": 0,
            "sprained ankle": 0,
        }
    }
