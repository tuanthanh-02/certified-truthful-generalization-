"""Parse a lister's answer: ``expression => replacement`` lines under ``[Heading]`` lines.

A repeated or truncated list is harmless: duplicates collapse and an incomplete last line is dropped.
"""

import re

MAX_PAIRS = 200
_LINE = re.compile(r"^\s*(?:[-*•]\s*|\d+[.)]\s*)?(.+?)\s*=>\s*(.*?)\s*$")
_HEADING = re.compile(r"^\s*\[([^\]]{1,60})\]\s*$")


def _clean(s):
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'`":
        s = s[1:-1].strip()
    return s


def parse_inventory(response, default_replacement=None, max_pairs=MAX_PAIRS):
    """-> (pairs [(original, replacement, heading)], closed).  Works on truncated output and without the
    closing tag.

    A line without "=>" is dropped, unless default_replacement is given: then the expression is kept and
    masked with that placeholder (the model found it but did not say how to rewrite it).
    """
    if not response:
        return [], False
    response = re.sub(r"<think>.*?</think>", "", response, flags=re.S)
    start = response.rfind("<inventory>")
    body = response[start + len("<inventory>"):] if start != -1 else response
    end = body.find("</inventory>")
    closed = end != -1
    lines = (body[:end] if closed else body).split("\n")
    if not closed and lines:
        lines = lines[:-1]  # the last line of a truncated list may be cut in the middle
    pairs, seen, heading = [], set(), None
    for line in lines:
        h = _HEADING.match(line)
        if h:
            heading = h.group(1).strip()
            continue
        m = _LINE.match(line)
        if m:
            original, replacement = _clean(m.group(1)), _clean(m.group(2))
        elif default_replacement is not None:
            original, replacement = _clean(line.strip(" \t-*•")), default_replacement
            if original.startswith("<") or len(original) > 120:
                continue
        else:
            continue
        if not original or original == replacement or original in seen:
            continue
        seen.add(original)
        pairs.append((original, replacement, heading))
        if len(pairs) >= max_pairs:
            break
    return pairs, closed
