"""Text pipeline of docs/experiments.md §4 (lister, normalizer, render, adversaries, scorer).

lister   base lister: prompt v6 + six headings for the R1 target families; runs and confidence (§4.1)
spans    locate a lister's expressions in the document, tolerating the rewrites an 8B model makes (§4.1)
"""
