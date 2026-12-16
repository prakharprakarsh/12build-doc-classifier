"""Domain lexicon (NL + EN construction terms per class).

Used two ways: as a stand-alone keyword baseline (training/baselines.py) and as *features*
for the ML model (hits per class, in body and in file name). The model learns how much to trust
each signal; the lexicon injects domain knowledge that generalises to unseen document styles
better than n-grams learned from a few template families. Matching runs on normalised text
(lowercase, accents stripped, digits -> 0).
"""

from __future__ import annotations

KEYWORDS: dict[str, list[str]] = {
    "quote": ["offerte", "quotation", "prijsopgave", "aanbieding", "geldig tot", "valid until", "vrijblijvend",
              "inschrijving", "voor akkoord", "tender", "levertijd", "delivery time"],
    "drawing": ["tekening", "schaal 0:", "drawing no", "plattegrond", "gevel", "doorsnede", "detail d", "getekend",
                "rev.", "legenda", "maten in mm", "scale 0:", "elevation", "do not scale"],
    "specification": ["bestek", "specificatie", "specification", "technische omschrijving", "nen ", "de aannemer dient",
                      "shall", "lambda", "brandklasse", "prestatie-eisen", "conform", "eisen", "kwaliteit"],
    "bill_of_quantities": ["staat van hoeveelheden", "bill of quantities", "begroting", "hoeveelheid", "eenheidsprijs",
                           "uittrekstaat", "qty", "quantity", "bouwsom", "eenheid", "unit rate", "cost estimate"],
    "contract": ["overeenkomst", "agreement", "artikel", "ondergetekenden", "aanneemsom", "uav", "partijen",
                 "in witness whereof", "opdrachtnemer", "opdrachtgever", "ondertekend", "governing law"],
    "other": ["factuur", "invoice", "notulen", "minutes", "vergunning", "planning", "bijgaand", "rfi", "oplevering",
              "vervaldatum", "actiepunten", "please find attached"],
}
CLASSES = sorted(KEYWORDS)


def lexicon_hits(normalized_text: str, normalized_filename: str) -> list[float]:
    body = [float(sum(normalized_text.count(k) for k in KEYWORDS[c])) for c in CLASSES]
    name = [float(sum(k.strip() in normalized_filename for k in KEYWORDS[c])) for c in CLASSES]
    return body + name
