"""The lister's prompt text, frozen.

These are the category prompts the lister sends for the ten headings of the base inventory (the
"oracle" heading set on TAB, prompt version v6), and the worked answers shown with them.  They were
first written for an earlier anonymization study; the values below are what those definitions resolve
to, copied verbatim so that this package has no dependency outside itself.  ``rtg.tests`` pins the
prompt fingerprint, so an edit here shows up as a changed fingerprint rather than as a silent change
to what the lister asks.

The example document is fictional.
"""

MAX_LINES_PER_CATEGORY = 15
MAX_LINES_NAME_V6 = 40   # a judgment can name 20 or more people

DEMO_DOC_V5 = 'The case originated in an application (no. 12345/01) against the Kingdom of Norland lodged with the Court by a Norlandic national, Mr Erik Halvorsen ("the applicant"), on 3 May 2001. The applicant, who was born in 1962 and lives in Bergstad, was represented by Ms Ingrid Solberg, a lawyer practising in Havnby. He is a retired sea captain, is married and has two sons. The Norlandic Government ("the Government") were represented by their Agent, Mr T. Berg, of the Ministry of Justice. The applicant graduated in engineering from Bergstad Technical College and worked for the Northern Shipping Company until 1999. His wife, Mrs Anna Halvorsen, aged 58, gave evidence. He can be reached at +47 555 0142 or erik.h@example.org; his identity card number is NL-ID-4471902, his passport number is P7730021 and his driving licence is NL-DL-99120.'

#: Worked answer per category, on the example document.
DEMO_V5 = {
    'NAME': 'Mr Erik Halvorsen => Person A\nMs Ingrid Solberg => Person B\nMr T. Berg => Person C\nMrs Anna Halvorsen => Person D',
    'SEX': 'he => they\nhis => their\nwife => spouse\nsons => children',
    'AGE': 'born in 1962 => born in the 1960s\naged 58 => in their 50s',
    'LOCATION': 'Bergstad => a town\nHavnby => a city',
    'NATIONALITY': 'a Norlandic national => a national of a country\nNorlandic => ',
    'EDUCATION': 'graduated in engineering from Bergstad Technical College => completed higher education',
    'RELATIONSHIP': 'is married and has two sons => has a family\nHis wife => A family member',
    'OCCUPATION': 'a lawyer practising in Havnby => a representative\na retired sea captain => a retired professional',
    'AFFILIATION': 'the Ministry of Justice => a public body\nthe Northern Shipping Company => a company',
    'POSITION': 'Agent => representative',
    'IDENTIFICATION_NUMBER': 'NL-ID-4471902 => [ID]',
    'DRIVER_LICENSE_NUMBER': 'NL-DL-99120 => [LICENSE]',
    'PHONE_NUMBER': '+47 555 0142 => [PHONE]',
    'PASSPORT_NUMBER': 'P7730021 => [PASSPORT]',
    'EMAIL_ADDRESS': 'erik.h@example.org => [EMAIL]',
}

_PREAMBLE_V5 = 'You are a text anonymization system. You do not rewrite a document yourself: you list expressions that must be replaced, and a program replaces every occurrence of each listed expression.\n\nExample document:\n{demo_doc}\n\nDocument:\n{text}\n'

_CATEGORY_V5 = '\nCategory: [{heading}] {guidance}\n\n{demo_intro}\n<inventory>\n{demo}\n</inventory>\n\nNow do the same for the document (not the example document). Write one line per expression, in the form: expression => replacement\n- Copy each expression exactly as it is written in the document. List it once, even if it occurs many times. At most 15 lines.\n- List only expressions of this category. Anything that belongs to another kind of information must not appear, and neither must general words such as "the applicant".\n- The replacement must be less specific and still true. Leave it empty to delete the expression.\n- If the document has nothing of this category, output <inventory></inventory>.\nOutput only the inventory for the document, between <inventory> and </inventory>.'

_DEMO_INTRO_CATEGORY = 'In the example document, the expressions of this category and their replacements are:'
_DEMO_INTRO_FORMAT = 'As an illustration of the format only: for the kind [Names], the example document would give:'

#: (heading, guidance, worked answer) for the ten base headings, in the order they are asked.
SPECS_V6 = [
    ('Name',
     'names, surnames, initials and nicknames of people, together with a title attached to them. Give each person one neutral label: Person A, Person B, ...',
     'Mr Erik Halvorsen => Person A\nMs Ingrid Solberg => Person B\nMr T. Berg => Person C\nMrs Anna Halvorsen => Person D'),
    ('Sex',
     "words that reveal a person's gender: the pronouns he, she, him, her, his, hers, himself, herself and gendered nouns. Replace pronouns with they / them / their and gendered nouns with a neutral word.",
     'he => they\nhis => their\nwife => spouse\nsons => children'),
    ('Age',
     'ages and dates or years of birth, with the words around them. Replace with a range that contains the true value. Do not list any other date.',
     'born in 1962 => born in the 1960s\naged 58 => in their 50s'),
    ('Location',
     'names of places where a person lives, stays, works or comes from: addresses, villages, towns, cities, regions.',
     'Bergstad => a town\nHavnby => a city'),
    ('Nationality',
     "words that state a person's nationality, citizenship or national origin, including adjectives.",
     'a Norlandic national => a national of a country\nNorlandic => '),
    ('Occupation',
     'jobs and professions ("a lawyer practising in Ankara" => "a representative", "farmer" => "worker", "police officers" => "officials").',
     'a lawyer practising in Havnby => a representative\na retired sea captain => a retired professional'),
    ('Affiliation',
     'organizations a person works for, represents or belongs to: ministries, courts, companies, armies, universities, associations ("the Ministry of Foreign Affairs" => "a public body").',
     'the Ministry of Justice => a public body\nthe Northern Shipping Company => a company'),
    ('Position',
     'titles, ranks and roles held in an organization ("Agent" => "representative", "President of the Second Section" => "a senior member", "Colonel" => "officer").',
     'Agent => representative'),
    ('Education',
     'degrees, diplomas, schools, universities and fields of study ("graduated in law from Warsaw University" => "completed higher education").',
     'graduated in engineering from Bergstad Technical College => completed higher education'),
    ('Relationship',
     'marital or relationship status and family relations ("his wife" => "a family member", "a widow" => "a person").',
     'is married and has two sons => has a family\nHis wife => A family member'),
]


def category_specs():
    """[(heading, guidance, worked answer)] for the ten base headings."""
    return list(SPECS_V6)


def category_prompt(text, heading, guidance, demo=None):
    """The prompt for one heading of one document: the example, the document, then the category."""
    intro, shown = (_DEMO_INTRO_CATEGORY, demo) if demo else (_DEMO_INTRO_FORMAT, DEMO_V5["NAME"])
    return _PREAMBLE_V5.format(demo_doc=DEMO_DOC_V5, text=text) + _CATEGORY_V5.format(
        heading=heading, guidance=guidance, demo_intro=intro, demo=shown)

