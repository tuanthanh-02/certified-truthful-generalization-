"""Hand-built value maps for the two Art. 9 families with no public taxonomy (docs/experiments.md §4.3).

ETHNIC and POLITICS cannot be mapped onto ICD, ISCO or M49, so their values come from these tables, written
from the build expressions of 2026-10-30 (`python -m rtg.lattices_r1 --draft` lists them).  Both tables are
keyword → canonical value; a keyword matches on word boundaries, and the first entry that matches wins, so
entries are ordered specific-first.

Each family also has a NOT list: expressions the Art. 9 step labelled ETHNIC or POLITICS although they name
something else.  A match drops the Art. 9 label and lets the usual heading routing decide (§4.2), so a
parliament or a ministry becomes ORG rather than a political organisation.  On build this is the larger part
of the POLITICS label: of 471 candidates the step produced, the state's own organs and a few motorcycle clubs
account for most of the ones TAB does not call POLITICS.

ETHNIC also loses the expressions that are only a nationality ("Somali", "two Palestinian nationals"): §2.1
puts those in NATIONALITY, and rtg.text.normalize sends them there with the strict country rule rather than a
keyword.  What stays here is origin that no country name carries: Kurdish, Roma, Chechen, Basque, Alevi.

BANNED is a draft.  The predicate s of POLITICS is "banned in the respondent state", and §4.3 requires it to
rest on a public list cited in the prereg.  The flags below mark the organisations prosecuted as illegal or
armed in the judgments themselves, or dissolved by a constitutional court; before the freeze each one needs a
citation, and `experiments/lattices/draft_politics.csv` carries the flag for that review.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------------------------- ETHNIC
# A keyword matches on word boundaries; one ending in "*" matches as a prefix ("basque separat*").
ETHNIC_TOP = "an ethnic or national origin"
MINORITY, MAJORITY = "an ethnic minority", "the majority group"

# canonical value → (keywords, branch)
ETHNIC: Dict[str, Tuple[Sequence[str], str]] = {
    "Kurdish": (("kurd*",), MINORITY),
    "Roma": (("roma", "romani", "gypsy", "gypsies"), MINORITY),
    "Chechen": (("chechen*",), MINORITY),
    "Basque": (("basque",), MINORITY),
    "Alevi": (("alevi*",), MINORITY),
    "Black": (("black",), MINORITY),
    "Yugoslav": (("yugoslav*",), MINORITY),
}
# Labelled ETHNIC but naming something else: a religion, an organisation, a broadcaster, a culture.
# Pure nationalities ("Somali", "two Palestinian nationals") are not here: §2.1 sends them to NATIONALITY,
# and rtg.text.normalize does it with the strict country rule rather than a keyword.
# A political matter or other people, not the person's own origin: "the Kurdish problem" (001-), "Basque
# detainees". POLITICS claims those expressions instead, when the Art. 9 step labels them that way.
ETHNIC_NOT: Sequence[str] = ("catholic", "priest", "project", "channel", "culture", "kurdish problem",
                             "kurdish national struggle", "kurdish uprising*", "detainees")

# ---------------------------------------------------------------------------------------------- POLITICS
POLITICS_TOP = "a political organisation or view"
KURDISH = "a Kurdish political movement"
RADICAL_LEFT = "a radical left movement"
ISLAMIC = "a political Islamic movement"
NATIONALIST = "a right-wing nationalist movement"
MAINSTREAM = "a mainstream political party"
SEPARATIST = "an armed separatist movement"
UNION = "a trade union"
EMPLOYERS = "an employers' organisation"
CIVIC = "a civil-rights or peace movement"

# canonical value → (keywords, ideological family, banned in the respondent state — draft, see the docstring)
POLITICS: Dict[str, Tuple[Sequence[str], str, bool]] = {
    # Named organisations whose name contains a word another family claims.  First, so they win: the World
    # Anti-Communist League is not communist and the nazi-oriented Swedish National Union is not a union
    # (both checked against 001-57851).
    "the World Anti-Communist League": (("anti-communist league", "world anti-communist"), NATIONALIST, False),
    "the Swedish National Union": (("swedish national union", "national union"), NATIONALIST, False),
    # Kurdish movement
    "the PKK": (("pkk", "kurdistan workers", "kurdish workers", "workers' party of kurdistan",
                 "workers’ party of kurdistan", "kadek", "kongra", "öcalan", "ocalan"), KURDISH, True),
    "HADEP": (("hadep", "dehap"), KURDISH, True),
    "HEP": (("hep", "dep", "democracy party"), KURDISH, True),
    "DTP": (("dtp", "people's democratic party", "people’s democratic party"), KURDISH, True),
    "HAK-PAR": (("hak-par", "hak‑par", "hak par", "rights and freedoms party",
                 "hak ve özgürlükler"), KURDISH, False),
    KURDISH: (("kurdistan", "kurdish national struggle", "kurdish uprising*", "pro-kurdish",
               "kurdish problem"), KURDISH, False),
    # radical left
    "Dev-Yol": (("dev-yol", "dev yol", "revolutionary way"), RADICAL_LEFT, True),
    "Dev-Sol": (("dev-sol", "dev sol", "dhkp", "thkp", "revolutionary left", "liberation party",
                 "liberation party-front", "liberation party/front"), RADICAL_LEFT, True),
    "TIKKO": (("tikko", "mlkp", "tkp/ml", "turkish communist party",
               "türkiye komünist partisi", "türkiye komunist partisi",
               "workers and peasants"), RADICAL_LEFT, True),
    "the TDKP": (("tdkp", "gkb", "turkish revolutionary communist party",
                  "young communist union"), RADICAL_LEFT, True),
    "TIKB": (("revolutionary communist union", "ihtilalci komünistler"), RADICAL_LEFT, True),
    "the TDP": (("tdp", "türkiye devrim", "revolutionary party of turkey"), RADICAL_LEFT, False),
    "TSIP": (("tsip", "tsİp", "socialist workers party of turkey"), RADICAL_LEFT, False),
    "EMEP": (("emep",), RADICAL_LEFT, False),
    "the ÖDP": (("ödp", "odp", "liberty and solidarity", "freedom and solidarity"), RADICAL_LEFT, False),
    "the SDP": (("sdp",), RADICAL_LEFT, False),
    "Fib/Kulturfront": (("kulturfront", "fib"), RADICAL_LEFT, False),
    RADICAL_LEFT: (("marxist", "leninist", "maoist", "communist", "proletarian*",
                    "colonial capitalism"), RADICAL_LEFT, False),
    # political Islam
    "Hizbullah": (("hizb*", "hezbollah"), ISLAMIC, True),
    "Tevhid-Selam": (("tevhid*", "selam", "kudüs savaşçıları",
                      "kudus savascilari"), ISLAMIC, True),
    "IBDA-C": (("ibda*", "islamic raiders"), ISLAMIC, True),
    "the Welfare Party": (("refah", "welfare party"), ISLAMIC, False),
    # right-wing nationalism
    "the MHP": (("mhp", "grey wolves"), NATIONALIST, False),
    "the BBP": (("bbp", "great union party"), NATIONALIST, False),
    "the FPÖ": (("fpö", "fpo", "haider", "meischberger", "austrian freedom party"), NATIONALIST, False),
    "the Nordic National Party": (("nordic national party",), NATIONALIST, False),
    NATIONALIST: (("right-wing extremism", "far right", "neo-nazi*", "nazi*", "fascis*"), NATIONALIST, False),
    # armed separatism
    "the IRA": (("ira", "irish republican army"), SEPARATIST, True),
    "Iparretarrak": (("iparretarrak",), SEPARATIST, True),
    # the view, not the organisation: "promoting Basque separatism" names no group (001-158709)
    "Basque separatism": (("basque separat*", "basque detainees"), SEPARATIST, False),
    "the PFLP": (("pflp", "popular front for the liberation of palestine"), SEPARATIST, True),
    "loyalist paramilitaries": (("loyalist paramilitar*",), SEPARATIST, True),
    "separatist advocacy": (("indivisib*", "secession", "breaking up the unity"), SEPARATIST, False),
    # mainstream parties
    "Sinn Fein": (("sinn fein", "sinn féin"), MAINSTREAM, False),
    "the CHP": (("chp",), MAINSTREAM, False),
    "the AKP": (("akp",), MAINSTREAM, False),
    "ANAP": (("anap",), MAINSTREAM, False),
    "the DSP": (("dsp",), MAINSTREAM, False),
    "the ÖVP": (("övp", "österreichische volkspartei", "osterreichische volkspartei",
                      "austrian people"), MAINSTREAM, False),
    "the SAP": (("sap", "socialdemokratiska", "swedish social democratic"), MAINSTREAM, False),
    "the SPD": (("spd", "the greens"), MAINSTREAM, False),
    "the Centre Party": (("centre party",), MAINSTREAM, False),
    "the Conservative Youth Organisation": (("conservative youth",), MAINSTREAM, False),
    "the Democratic Alliance": (("democratic alliance",), MAINSTREAM, False),
    "the Conservative Party": (("conservative party",), MAINSTREAM, False),
    "the Labour Party": (("labour party",), MAINSTREAM, False),
    "the Liberal Party": (("liberal party",), MAINSTREAM, False),
    MAINSTREAM: (("christian democrat*", "green party", "socialist*", "social democrat*"), MAINSTREAM, False),
    # industrial relations
    EMPLOYERS: (("employers*", "arbetsgivareföreningen", "saf"), EMPLOYERS, False),
    UNION: (("trade union", "trade-union", "work union", "syndicalist union", "workers' union",
             "workers’ union", "employees' union", "employees’ union", "entrepreneurs’ union",
             "union of municipal", "union confederation", "union’s ideology", "union conference",
             "values of the union", "sendika", "hrf", "handelsanställdas",
             "kommunalarbetareförbundet", "kommunaltjenestemanna*", "landsorganisationen", "etuc",
             "transport workers", "food workers", "municipal employees", "municipal workers"), UNION, False),
    # civil rights and peace
    "a human-rights activist": (("human rights activist", "human-rights activist"), CIVIC, False),
    "a peace campaign": (("democratic peace", "request for peace"), CIVIC, False),
    "a political demonstration": (("demonstration*",), CIVIC, False),
}
# Labelled POLITICS but naming the state's own organs, an office in them, or a club with no politics.
# Only head words of such expressions: a generic word like "prison" or "convention" also sits inside
# expressions that are political ("a demonstration outside Agen Prison in support of Basque detainees").
POLITICS_NOT: Sequence[str] = (
    "senate", "parliament", "parliamentary group", "chancellor", "government", "ministry", "minister",
    "legislative committee", "justizausschuß", "national assembly", "nationalratsabgeordneter",
    "councillor", "secretary general", "the secretary", "officer", "board of directors", "supervisory board",
    "jitem", "gendarme intelligence", "anti-terrorist", "anti-terrorism", "security directorate",
    "greek-cypriot administration", "greek-cypriot authorities", "greek cypriots", "turkish occupation",
    "hells angels", "bandidos", "motor cycle club", "motorcycle club", "prospect club",
    "human rights foundation", "human rights project",
)


@lru_cache(maxsize=4)
def _patterns(family: str) -> List[Tuple[str, "re.Pattern"]]:
    table = ETHNIC if family == "ETHNIC" else POLITICS
    return [(value, _compile(entry[0])) for value, entry in table.items()]


def _compile(keys: Sequence[str]) -> "re.Pattern":
    """Word-bounded alternation; a key ending in "*" matches as a prefix."""
    parts = [re.escape(k[:-1]) + r"\w*" if k.endswith("*") else re.escape(k) + r"(?!\w)" for k in keys]
    return re.compile(r"(?<!\w)(?:" + "|".join(parts) + r")", re.I)


@lru_cache(maxsize=4)
def _not_pattern(family: str) -> "re.Pattern":
    return _compile(ETHNIC_NOT if family == "ETHNIC" else POLITICS_NOT)


def wrong_label(family: str, expr: str) -> bool:
    """True when the expression names something that is not of this family at all (see NOT above)."""
    return bool(_not_pattern(family).search(expr))


def value_of(family: str, expr: str) -> Optional[str]:
    """Canonical ETHNIC / POLITICS value of an expression, or None (→ ⊤ and logged as OOV)."""
    if wrong_label(family, expr):
        return None
    for value, pat in _patterns(family):
        if pat.search(expr):
            return value
    return None


def families(family: str) -> set:
    """The middle layer of the lattice: the branches / ideological families."""
    return {e[1] for e in (ETHNIC if family == "ETHNIC" else POLITICS).values()}


def chain_of(family: str, value: str) -> List[str]:
    """[parent, …, ⊤] of a value.  An expression naming no particular organisation has the family
    itself as its value (§4.3: a value may be an inner node), and then the chain is just ⊤."""
    top = ETHNIC_TOP if family == "ETHNIC" else POLITICS_TOP
    own = (ETHNIC if family == "ETHNIC" else POLITICS)[value][1]
    return [top] if value == own else [own, top]


# Where each banned flag comes from.  A value absent from here is flagged on our own reading of how the
# judgments describe the organisation — enough to develop against, not enough for the prereg, which §4.3
# requires to cite a public list.  `banned_unsourced()` is what the build prints.
# The instruments the predicate is defined by.  Verified 2026-11-11 by reading each one, and quoted by
# entry rather than by name so a later reader can check them.
EU_LIST = ("EU Common Position 2001/931/CFSP, consolidated annex on EUR-Lex "
           "(CELEX 02001E0931-20250201), Part II groups and entities")
UK_LIST = ("UK Home Office, Proscribed terrorist groups or organisations: the 14 Northern Ireland "
           "organisations proscribed under legislation predating the Terrorism Act 2000")
TR_VIA_US = ("SECONDARY: US Department of State, Country Reports on Terrorism 2016, Turkey chapter, "
             "which records the organisations Turkey has domestically designated")

# The rule, for the prereg: **s is true of a value when that organisation is listed by name in EU_LIST or
# proscribed by name in UK_LIST.**  A citation is part of the definition rather than documentation of it —
# ``banned()`` requires one — because before 2026-11-11 the predicate read a hand flag alone and 14 of its
# 16 flags had no source, so what the paper bounds rested on our own unchecked judgement.
BANNED_SOURCE: Dict[str, str] = {
    "the PKK": f"{EU_LIST}; entry Kurdistan Workers Party (PKK), aliases KADEK and KONGRA-GEL",
    "Dev-Sol": f"{EU_LIST}; entry Devrimci Halk Kurtulus Partisi-Cephesi (DHKP/C), aliases Devrimci Sol "
               f"and Dev Sol",
    "IBDA-C": f"{EU_LIST}; entry Islami Buyuk Dogu Akincilar Cephesi (IBDA-C), alias Great Islamic "
              f"Eastern Warriors Front",
    "the PFLP": f"{EU_LIST}; entry Popular Front for the Liberation of Palestine (PFLP). The list carries "
                f"PFLP General Command as a separate entry",
    "the IRA": f"{UK_LIST}; entry Irish Republican Army",
    # Not one entry but a class: the value is a generalization, and every loyalist paramilitary named in
    # the UK list is proscribed, so the predicate holds of this value's whole pre-image.  Recorded this
    # way rather than as a citation to an entry that does not exist.
    "loyalist paramilitaries": f"{UK_LIST}; every loyalist paramilitary named there is proscribed (Ulster "
                               f"Volunteer Force, Ulster Defence Association, Ulster Freedom Fighters, "
                               f"Loyalist Volunteer Force, Red Hand Commando, Red Hand Defenders, Orange "
                               f"Volunteers), so the predicate holds of this value's whole pre-image",
    # Secondary, and marked so in the citation itself: a US government report of *another* state's
    # designation, not the designation.  TIKKO survives where Hizbullah does not because it is
    # unambiguous — it is the armed wing of the TKP/ML.
    "TIKKO": f"{TR_VIA_US}, naming the TKP/ML and its armed wing TIKKO. No public Turkish instrument was "
             f"found and TIKKO is on neither the EU nor the UK list",
}

#: Flagged banned by hand and dropped from the predicate on 2026-11-11, each with its reason.  Kept in the
#: source so the prereg can state what was considered and rejected — the half of a hand table that usually
#: goes missing.
BANNED_DROPPED: Dict[str, str] = {
    "HADEP": "a legal political party dissolved by the Turkish Constitutional Court, not an organisation "
             "proscribed as terrorist, and on neither list. A dissolved party and a proscribed armed "
             "group are different things and should not share one predicate",
    "HEP": "as HADEP: a dissolved legal party, not a proscribed organisation",
    "DTP": "as HADEP: a dissolved legal party, not a proscribed organisation",
    "Hizbullah": "the value is ambiguous between Turkish Hizbullah and Lebanese Hizballah, which are "
                 "unrelated. The EU list carries only Hizballah Military Wing (Lebanese) while the ECHR "
                 "Turkish judgments mean the Turkish group. An ambiguous value cannot carry a sound "
                 "predicate, so the flag is dropped rather than guessed",
    "Dev-Yol": "no public instrument found. It is the organisation DHKP/C's predecessor split from, which "
               "is not itself a designation",
    "the TDKP": "no public instrument found",
    "TIKB": "no public instrument found",
    "Tevhid-Selam": "no public instrument found",
    "Iparretarrak": "no public instrument found; it does not appear on the EU list",
}


def banned(value: str) -> bool:
    """The predicate s of POLITICS: listed by name in EU_LIST or proscribed by name in UK_LIST.

    A value flagged by hand but uncited is **false** here; see BANNED_SOURCE for why.
    """
    return bool(POLITICS[value][2]) and value in BANNED_SOURCE


def banned_unsourced() -> List[str]:
    """Hand-flagged, uncited, and **not yet adjudicated** — the work left before the prereg freeze.

    A value in ``BANNED_DROPPED`` is not left over: it was looked up, no public instrument was found (or
    the value turned out to be the wrong kind of thing), and the flag was dropped on the record.  Counting
    those as outstanding is what made the build warning keep firing after the work was done.
    """
    return sorted(v for v, e in POLITICS.items()
                  if e[2] and v not in BANNED_SOURCE and v not in BANNED_DROPPED)
