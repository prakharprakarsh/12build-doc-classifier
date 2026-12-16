"""Synthetic corpus of Dutch/English construction documents.

Why synthetic: there is no labelled data in the case, and real 12Build documents are private.
The generator is deliberately *not* easy:

* every class has several **template families** (different authors / layouts / vocabularies);
  evaluation holds out whole families, so the model is tested on a style it never saw
* **hard negatives**: invoices vs quotes, priced cost estimates (begroting) vs quotes, drawings
  with spec-like notes, contracts quoting an amount, cover e-mails that *mention* a quote, ...
* file names are informative only ~50% of the time; ~38% neutral ("scan_0042.pdf") and
  ~12% **misleading** (name of another class)
* OCR noise, truncation, shared boilerplate (KvK / BTW / IBAN footers) and image-only scans
  with no extractable text at all
* NL ~70% / EN ~30%

Output: data/corpus.jsonl (one document per line, with label + template family).
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

# ----------------------------------------------------------------------------- vocab
COMPANIES = [
    "Bouwbedrijf De Vries B.V.", "Jansen Aannemers", "Van den Berg Bouw", "Bakker Kozijnen B.V.",
    "Visser Installatietechniek", "Smit Dakwerken", "Meijer Staalbouw", "De Boer Bouwmaterialen",
    "Mulder Elektro", "Bos & Zn Timmerwerken", "Hendriks Grondwerken", "Dekker Metselwerken",
    "Brouwer Architecten", "Peters Constructies", "Koster Ingenieursbureau", "Vermeulen Vastgoed",
    "Woonstichting Groenhof", "Gemeente Utrecht", "Kuipers Vloeren", "Willems Schilderwerken",
    "Northbridge Construction Ltd", "BuildRight Supplies", "Atlas Steel Europe", "Delta MEP Services",
]
CITIES = ["Amsterdam", "Utrecht", "Rotterdam", "Eindhoven", "Zwolle", "Amersfoort", "Den Haag",
          "Breda", "Arnhem", "Groningen", "Haarlem", "Leiden", "Nijmegen", "Almere"]
STREETS = ["Industrieweg", "Stationsstraat", "Kerkstraat", "Dorpsstraat", "Havenweg", "Molenweg",
           "Nieuwe Gracht", "Parallelweg", "Ambachtsweg", "Energieweg"]
PROJECTS = ["Nieuwbouw 24 woningen Groenhof", "Renovatie Schoolgebouw De Linde", "Kantoor Zuidas fase 2",
            "Appartementen Havenkwartier", "Uitbreiding Bedrijfshal Visser", "Zorgcentrum Het Anker",
            "Transformatie Pakhuis Noord", "Rijwoningen Molenbuurt", "Brede School Oost",
            "Woontoren Parkzicht", "Verduurzaming 80 portiekwoningen", "Sporthal De Sprong"]
PERSONS = ["J. de Vries", "M. Jansen", "P. van Dijk", "S. Bakker", "R. Visser", "L. Smit", "K. Meijer",
           "A. de Boer", "T. Mulder", "E. Bos", "N. Hendriks", "D. Peters"]

# (nl, en, unit, (min price, max price))
WORK = [
    ("Grondwerk ontgraven bouwput", "Excavation of building pit", "m3", (8, 25)),
    ("Funderingsstroken beton C20/25", "Concrete strip foundations C20/25", "m3", (140, 260)),
    ("Heipalen prefab beton 290x290", "Precast concrete piles 290x290", "st", (350, 900)),
    ("Metselwerk gevelsteen waalformaat", "Facing brickwork", "m2", (85, 160)),
    ("Kalkzandsteen binnenspouwblad", "Sand-lime brick inner leaf", "m2", (35, 70)),
    ("Kunststof kozijnen leveren en monteren", "Supply and install uPVC window frames", "st", (450, 1400)),
    ("Houten kozijnen hardhout", "Hardwood window frames", "st", (600, 1800)),
    ("HR++ beglazing", "HR++ double glazing", "m2", (60, 140)),
    ("Dakbedekking bitumineus 2-laags", "Two-layer bituminous roofing", "m2", (35, 75)),
    ("Dakisolatie PIR 140 mm", "PIR roof insulation 140 mm", "m2", (25, 55)),
    ("Staalconstructie HEA-profielen", "Steel structure HEA sections", "kg", (2.5, 5.0)),
    ("Kanaalplaatvloer 200 mm", "Hollow-core slab floor 200 mm", "m2", (45, 90)),
    ("Stucwerk wanden en plafonds", "Plastering walls and ceilings", "m2", (12, 28)),
    ("Tegelwerk badkamer", "Bathroom tiling", "m2", (45, 95)),
    ("Elektrotechnische installatie", "Electrical installation", "post", (4000, 25000)),
    ("Warmtepomp lucht/water 8 kW", "Air-to-water heat pump 8 kW", "st", (6000, 12000)),
    ("Vloerverwarming", "Underfloor heating", "m2", (30, 60)),
    ("Schilderwerk buiten", "External painting", "m2", (18, 40)),
    ("Steigerwerk", "Scaffolding", "m2", (6, 14)),
    ("Riolering PVC 125 mm", "PVC sewer pipe 125 mm", "m1", (25, 60)),
    ("Bestrating betonklinkers", "Concrete block paving", "m2", (30, 55)),
    ("Gipsplaatwanden metal stud", "Metal stud plasterboard partitions", "m2", (40, 80)),
    ("Binnendeuren stomp incl. kozijn", "Internal doors incl. frame", "st", (250, 600)),
    ("Trap vurenhout", "Softwood staircase", "st", (1500, 3500)),
    ("Zonnepanelen 400 Wp", "Solar panels 400 Wp", "st", (180, 350)),
    ("Asbestsanering", "Asbestos removal", "post", (3000, 15000)),
    ("Sloopwerk", "Demolition works", "post", (2000, 20000)),
]
STABU = [("00", "ALGEMEEN", "GENERAL"), ("05", "BOUWPLAATSVOORZIENINGEN", "SITE FACILITIES"),
         ("12", "GRONDWERK", "EARTHWORKS"), ("20", "FUNDERINGSPALEN", "PILING"),
         ("21", "BETONWERK", "CONCRETE WORK"), ("22", "METSELWERK", "MASONRY"),
         ("23", "PREFAB BETON", "PRECAST CONCRETE"), ("24", "RUWBOUWTIMMERWERK", "CARPENTRY"),
         ("30", "KOZIJNEN, RAMEN EN DEUREN", "WINDOWS AND DOORS"), ("33", "DAKBEDEKKINGEN", "ROOFING"),
         ("34", "BEGLAZING", "GLAZING"), ("40", "STUKADOORWERK", "PLASTERING"),
         ("41", "TEGELWERK", "TILING"), ("46", "SCHILDERWERK", "PAINTING"),
         ("52", "RIOLERING", "DRAINAGE"), ("70", "ELEKTROTECHNISCHE INSTALLATIES", "ELECTRICAL")]
NEN = ["NEN-EN 771-1", "NEN 2574", "NEN-EN 1992-1-1", "NEN 3569", "NEN-EN 13501-1", "NEN 1010",
       "NEN 5077", "NEN-EN 14351-1", "NPR 3218", "NEN 6068"]
ROOMS_NL = ["Woonkamer", "Keuken", "Slpk 1", "Slpk 2", "Badk.", "Berging", "Hal", "Toilet", "Overloop",
            "Techn. ruimte", "Entree", "Kantoor", "Vergaderruimte", "Pantry", "Trappenhuis"]
ROOMS_EN = ["Living", "Kitchen", "Bed 1", "Bed 2", "Bath", "Storage", "Hall", "WC", "Landing",
            "Plant room", "Lobby", "Office", "Meeting room", "Pantry", "Stair core"]


# ----------------------------------------------------------------------------- helpers
def money(r: random.Random, lo: float, hi: float, lang: str) -> str:
    v = r.uniform(lo, hi)
    s = f"{v:,.2f}"
    return ("€ " + s.replace(",", "X").replace(".", ",").replace("X", ".")) if lang == "nl" else f"EUR {s}"


def num(r: random.Random, lo: float, hi: float, dec: int = 1) -> str:
    return f"{r.uniform(lo, hi):.{dec}f}"


def date(r: random.Random) -> str:
    return f"{r.randint(1, 28):02d}-{r.randint(1, 12):02d}-20{r.randint(23, 26)}"


def company_block(r: random.Random, lang: str) -> str:
    c = r.choice(COMPANIES)
    lines = [c, f"{r.choice(STREETS)} {r.randint(1, 200)}", f"{r.randint(1000, 9999)} {chr(r.randint(65, 90))}{chr(r.randint(65, 90))} {r.choice(CITIES)}"]
    if r.random() < 0.7:
        lines.append(f"Tel. 0{r.randint(10, 99)}-{r.randint(1000000, 9999999)}")
    return "\n".join(lines)


def footer(r: random.Random) -> str:
    return (f"KvK {r.randint(10000000, 99999999)} | BTW NL{r.randint(100000000, 999999999)}B01 | "
            f"IBAN NL{r.randint(10, 99)}BANK0{r.randint(100000000, 999999999)}")


def items(r: random.Random, k: int) -> list:
    return r.sample(WORK, k)


def wname(w, lang):
    return w[0] if lang == "nl" else w[1]


# ============================================================================ QUOTE
def quote_letter(r, lang):
    its = items(r, r.randint(2, 7))
    if lang == "nl":
        out = [company_block(r, lang), "", "OFFERTE", f"Offertenummer: OF-{r.randint(2023, 2026)}-{r.randint(100, 999)}",
               f"Datum: {date(r)}", f"Betreft: {r.choice(PROJECTS)}", "", "Geachte heer/mevrouw,", "",
               "Naar aanleiding van uw aanvraag bieden wij u hierbij vrijblijvend het volgende aan:", ""]
        for w in its:
            out.append(f"- {wname(w, lang)}: {money(r, *w[3], lang)}")
        out += ["", f"Totaal excl. BTW: {money(r, 5000, 90000, lang)}", "BTW 21%", f"Totaal incl. BTW: {money(r, 6000, 110000, lang)}",
                "", f"Deze offerte is {r.choice([14, 30, 60])} dagen geldig.",
                "Op al onze offertes en overeenkomsten zijn onze algemene voorwaarden van toepassing.",
                "Wij vertrouwen erop u hiermee een passende aanbieding te hebben gedaan.", "",
                "Met vriendelijke groet,", r.choice(PERSONS), "", "Voor akkoord opdrachtgever: ____________"]
    else:
        out = [company_block(r, lang), "", "QUOTATION", f"Quote no. Q{r.randint(10000, 99999)}", f"Date: {date(r)}",
               f"Project: {r.choice(PROJECTS)}", "", "Dear Sir/Madam,", "",
               "Further to your enquiry, we are pleased to offer the following:", ""]
        for w in its:
            out.append(f"- {wname(w, lang)}: {money(r, *w[3], lang)}")
        out += ["", f"Total excl. VAT: {money(r, 5000, 90000, lang)}", f"This quotation is valid for {r.choice([14, 30, 60])} days.",
                "Our general terms and conditions apply.", "", "Kind regards,", r.choice(PERSONS),
                "", "Signed for acceptance: ____________"]
    return "\n".join(out)


def quote_supplier_table(r, lang):
    its = items(r, r.randint(3, 9))
    head = ("Offerte bouwmaterialen" if lang == "nl" else "Price quotation")
    cols = ("Art.nr. | Omschrijving | Aantal | Prijs/st | Korting | Netto" if lang == "nl"
            else "Item no. | Description | Qty | Unit price | Discount | Net")
    out = [r.choice(COMPANIES), head, f"{'Geldig tot' if lang == 'nl' else 'Valid until'}: {date(r)}",
           f"{'Klantnr.' if lang == 'nl' else 'Customer no.'} {r.randint(10000, 99999)}", "", cols]
    for w in its:
        out.append(f"{r.randint(100000, 999999)} | {wname(w, lang)} | {r.randint(1, 400)} {w[2]} | "
                   f"{money(r, *w[3], lang)} | {r.randint(0, 25)}% | {money(r, 100, 20000, lang)}")
    if lang == "nl":
        out += ["", "Levertijd: 3-5 werkdagen na orderbevestiging", "Prijzen excl. BTW, franco werk bij afname > € 750",
                "Prijswijzigingen voorbehouden. Wij zien uw bestelling graag tegemoet."]
    else:
        out += ["", "Delivery time: 4-6 weeks after order confirmation", "Prices exclude VAT, delivered on site.",
                "We look forward to receiving your order."]
    return "\n".join(out)


def quote_subcontractor_email(r, lang):
    w = r.choice(WORK)
    if lang == "nl":
        out = [f"Beste {r.choice(PERSONS)},", "",
               f"Hierbij onze prijsopgave voor het onderdeel {wname(w, lang).lower()} t.b.v. {r.choice(PROJECTS)}.",
               f"Wij kunnen het werk uitvoeren voor een totaalbedrag van {money(r, 3000, 60000, lang)} excl. BTW.", "",
               "Inbegrepen:", f"- {wname(r.choice(WORK), lang)}", "- Aan- en afvoer materieel", "- Afvoer bouwafval",
               "", "Niet inbegrepen:", "- Steigerwerk", "- Leges en vergunningen",
               f"Stelpost onvoorzien: {money(r, 500, 5000, lang)}", "",
               f"Uitvoering mogelijk vanaf week {r.randint(1, 52)}. Prijsopgave geldig tot {date(r)}.",
               "Mocht u vragen hebben dan hoor ik het graag.", "", "Groet,", r.choice(PERSONS), r.choice(COMPANIES)]
    else:
        out = [f"Hi {r.choice(PERSONS)},", "", f"Please find our price for the {wname(w, lang).lower()} package for {r.choice(PROJECTS)}.",
               f"We can carry out the works for a lump sum of {money(r, 3000, 60000, lang)} excluding VAT.", "",
               "Included: labour, materials, waste removal.", "Excluded: scaffolding, permits.",
               f"Provisional sum for unforeseen works: {money(r, 500, 5000, lang)}.", "",
               f"We can start in week {r.randint(1, 52)}. Price valid until {date(r)}.", "", "Best regards,", r.choice(PERSONS)]
    return "\n".join(out)


def quote_tender(r, lang):
    if lang == "nl":
        out = ["INSCHRIJVINGSBILJET", f"Werk: {r.choice(PROJECTS)}", f"Bestek nr. {r.randint(1000, 9999)}", "",
               "Ondergetekende,", company_block(r, lang), "",
               "verklaart hierbij in te schrijven op het bovengenoemde werk en dit uit te voeren volgens het bestek, de tekeningen en de nota van inlichtingen, voor de som van:",
               f"{money(r, 100000, 4000000, lang)} excl. BTW", "(zegge: ............................ euro)", "",
               "Gespecificeerd:", f"Ruwbouw: {money(r, 50000, 900000, lang)}", f"Afbouw: {money(r, 30000, 600000, lang)}",
               f"Installaties: {money(r, 30000, 500000, lang)}", "", f"Gestanddoeningstermijn: {r.choice([60, 90])} kalenderdagen",
               f"Plaats en datum: {r.choice(CITIES)}, {date(r)}", "Handtekening inschrijver: ____________"]
    else:
        out = ["FORM OF TENDER", f"Works: {r.choice(PROJECTS)}", "",
               "We, the undersigned, offer to execute and complete the Works in accordance with the drawings and specification for the sum of",
               f"{money(r, 100000, 4000000, lang)} excluding VAT.", "",
               f"This tender remains open for acceptance for {r.choice([60, 90])} days.", f"Date: {date(r)}",
               "Signature of tenderer: ____________"]
    return "\n".join(out)


def quote_installer(r, lang):
    if lang == "nl":
        out = [r.choice(COMPANIES), f"Aanbieding {r.choice(['zonnepanelen', 'warmtepomp', 'laadpaal', 'ventilatie WTW'])}",
               f"Aanbiedingsnr. {r.randint(1000, 9999)} | {date(r)}", "", "Uw situatie:",
               f"Dakoppervlak ca. {r.randint(20, 120)} m2, ligging {r.choice(['zuid', 'oost-west', 'zuidwest'])}", "",
               "Ons voorstel:"]
        for w in items(r, r.randint(2, 4)):
            out.append(f"{r.randint(1, 30)} x {wname(w, lang)} a {money(r, *w[3], lang)}")
        out += [f"Investering: {money(r, 3000, 25000, lang)} incl. montage", f"Terugverdientijd ca. {r.randint(5, 12)} jaar",
                "Garantie: 10 jaar product, 5 jaar installatie", "Wilt u akkoord geven? Teken dan hieronder."]
    else:
        out = [r.choice(COMPANIES), "Proposal: heat pump installation", f"Ref. {r.randint(1000, 9999)}", "",
               "Our offer:"]
        for w in items(r, r.randint(2, 4)):
            out.append(f"{r.randint(1, 30)} x {wname(w, lang)} at {money(r, *w[3], lang)}")
        out += [f"Total investment: {money(r, 3000, 25000, lang)} including installation", "Warranty: 10 years",
                "To accept this offer please sign below."]
    return "\n".join(out)


# ============================================================================ BOQ
def boq_stabu(r, lang):
    out = ["STAAT VAN HOEVEELHEDEN" if lang == "nl" else "SCHEDULE OF QUANTITIES", f"Project: {r.choice(PROJECTS)}",
           f"Datum: {date(r)}" if lang == "nl" else f"Date: {date(r)}", "",
           "Code | Omschrijving | Hoeveelheid | Eenheid" if lang == "nl" else "Code | Description | Quantity | Unit"]
    for ch in r.sample(STABU, r.randint(4, 9)):
        out.append(f"{ch[0]} {ch[1] if lang == 'nl' else ch[2]}")
        for _ in range(r.randint(2, 5)):
            w = r.choice(WORK)
            out.append(f"{ch[0]}.{r.randint(10, 99)}.{r.randint(10, 99)} | {wname(w, lang)} | {num(r, 1, 900)} | {w[2]}")
    out.append("Hoeveelheden zijn indicatief; inschrijver dient deze te controleren." if lang == "nl"
               else "Quantities are approximate and to be verified by the tenderer.")
    return "\n".join(out)


def boq_begroting(r, lang):
    if lang == "nl":
        out = ["BEGROTING", f"Project: {r.choice(PROJECTS)}", f"Fase: {r.choice(['SO', 'VO', 'DO', 'Bestek'])}",
               "Element | Omschrijving | Hoeveelheid | Eenheid | Eenheidsprijs | Totaal"]
        for el in r.sample(["21 Buitenwanden", "22 Binnenwanden", "23 Vloeren", "27 Daken", "31 Buitenwandopeningen",
                            "16 Funderingen", "42 Binnenwandafwerkingen", "52 Afvoeren", "61 Elektrisch"], r.randint(3, 7)):
            out.append(el)
            for _ in range(r.randint(1, 4)):
                w = r.choice(WORK)
                out.append(f"  {wname(w, lang)} | {num(r, 1, 800)} | {w[2]} | {money(r, *w[3], lang)} | {money(r, 500, 90000, lang)}")
        out += [f"Subtotaal directe kosten {money(r, 200000, 3000000, lang)}",
                f"Algemene bouwplaatskosten {r.randint(5, 9)}%", f"Algemene kosten {r.randint(4, 8)}%",
                f"Winst en risico {r.randint(2, 5)}%", f"Totaal bouwsom excl. BTW {money(r, 250000, 3500000, lang)}",
                "Prijspeil: " + date(r)]
    else:
        out = ["COST ESTIMATE", f"Project: {r.choice(PROJECTS)}", "Element | Description | Qty | Unit | Rate | Amount"]
        for _ in range(r.randint(5, 12)):
            w = r.choice(WORK)
            out.append(f"{wname(w, lang)} | {num(r, 1, 800)} | {w[2]} | {money(r, *w[3], lang)} | {money(r, 500, 90000, lang)}")
        out += ["Preliminaries 8%", "Overheads and profit 6%", f"Total construction cost {money(r, 250000, 3500000, lang)}"]
    return "\n".join(out)


def boq_english(r, lang):
    out = ["BILL OF QUANTITIES", f"{r.choice(PROJECTS)}", "Item | Description | Qty | Unit | Rate | Amount", "",
           "BILL No. 1 PRELIMINARIES"]
    for b, title in enumerate(r.sample(["SUBSTRUCTURE", "FRAME", "EXTERNAL WALLS", "ROOF", "WINDOWS AND DOORS", "FINISHES", "SERVICES"], r.randint(3, 5)), start=2):
        out.append(f"BILL No. {b} {title}")
        for i in range(r.randint(2, 6)):
            w = r.choice(WORK)
            out.append(f"{chr(65 + i)} | {w[1]} | {num(r, 1, 900)} | {w[2]} | ____ | ____")
        out.append("Carried to collection")
    out += ["Provisional sums", f"Contingency {r.randint(3, 10)}%", "GRAND SUMMARY"]
    if lang == "nl":  # Dutch firms often use English BoQ headings with Dutch descriptions
        out = [ln.replace("Description", "Omschrijving") for ln in out]
    return "\n".join(out)


def boq_bim_export(r, lang):
    out = ["Hoeveelhedenstaat export" if lang == "nl" else "Quantity takeoff export", f"Model: {r.choice(PROJECTS)}.rvt",
           f"Gegenereerd: {date(r)}" if lang == "nl" else f"Generated: {date(r)}",
           "Familie | Type | Aantal | Oppervlakte (m2) | Volume (m3)" if lang == "nl" else "Family | Type | Count | Area (m2) | Volume (m3)"]
    fams = ["Basic Wall | Spouwmuur 300", "Basic Wall | Binnenwand KZS 100", "Floor | Kanaalplaat 200", "Window | Draaikiepraam 1200x1400",
            "Door | Binnendeur 930x2315", "Roof | Plat dak PIR 140", "Structural Column | HEA 200", "Structural Framing | IPE 300",
            "Curtain Wall | Vliesgevel", "Stair | Betontrap"]
    for _ in range(r.randint(8, 20)):
        out.append(f"{r.choice(fams)} | {r.randint(1, 120)} | {num(r, 0, 900, 2)} | {num(r, 0, 120, 2)}")
    out.append(f"Totaal: {r.randint(50, 900)} elementen" if lang == "nl" else f"Total: {r.randint(50, 900)} elements")
    return "\n".join(out)


def boq_uittrekstaat(r, lang):
    out = ["UITTREKSTAAT" if lang == "nl" else "MEASUREMENT SHEET", f"Werk: {r.choice(PROJECTS)}",
           "Pos. | Omschrijving | Lengte | Breedte | Hoogte | Aantal | Totaal" if lang == "nl" else "Ref | Description | Length | Width | Height | No. | Total"]
    for p in range(1, r.randint(8, 18)):
        w = r.choice(WORK)
        out.append(f"{p:03d} | {wname(w, lang)} | {num(r, 0.5, 30, 2)} | {num(r, 0.1, 12, 2)} | {num(r, 0.1, 4, 2)} | {r.randint(1, 40)} | {num(r, 1, 900, 2)} {w[2]}")
    out.append("Opgemeten door: " + r.choice(PERSONS) if lang == "nl" else "Measured by: " + r.choice(PERSONS))
    return "\n".join(out)


# ============================================================================ SPECIFICATION
def spec_stabu(r, lang):
    out = ["BESTEK" if lang == "nl" else "SPECIFICATION", f"{r.choice(PROJECTS)}", f"Bestek nr. {r.randint(1000, 9999)}" if lang == "nl" else f"Spec ref. {r.randint(1000, 9999)}", ""]
    for ch in r.sample(STABU, r.randint(3, 6)):
        out.append(f"HOOFDSTUK {ch[0]} {ch[1]}" if lang == "nl" else f"SECTION {ch[0]} {ch[2]}")
        for _ in range(r.randint(1, 3)):
            w = r.choice(WORK)
            code = f"{ch[0]}.{r.randint(10, 99)}.{r.randint(10, 99)}-{r.choice('abc')}"
            if lang == "nl":
                out += [f"{code} {wname(w, lang).upper()}", f"01 {wname(w, lang)}",
                        f"- Kwaliteit: conform {r.choice(NEN)}", f"- Kleur: {r.choice(['RAL 9010', 'RAL 7016', 'rood/bruin', 'naturel'])}",
                        f"- Toepassing: {r.choice(['buitenspouwblad', 'begane grondvloer', 'dakvlak', 'gevelopeningen', 'binnenwanden'])}",
                        "De aannemer dient de werkzaamheden uit te voeren volgens de voorschriften van de fabrikant.",
                        f"Uitvoering conform {r.choice(NEN)} en het Bouwbesluit 2012.", "Verwerking: volgens STABU-standaard."]
            else:
                out += [f"{code} {w[1].upper()}", f"Quality: in accordance with {r.choice(NEN)}",
                        "The Contractor shall execute the works in accordance with the manufacturer's instructions.",
                        "Materials shall be new and free from defects."]
    return "\n".join(out)


def spec_technische_omschrijving(r, lang):
    if lang == "nl":
        parts = [("Fundering", "De fundering wordt uitgevoerd op prefab betonnen heipalen met funderingsbalken, conform berekening constructeur."),
                 ("Vloeren", "De begane grondvloer wordt uitgevoerd als geïsoleerde kanaalplaatvloer met een Rc-waarde van minimaal 3,7 m2K/W."),
                 ("Gevels", "De gevels worden uitgevoerd in metselwerk van gevelsteen, kleur roodbruin, met een geïsoleerde spouw (Rc 4,7)."),
                 ("Daken", "Het platte dak wordt voorzien van PIR-isolatie en een tweelaagse bitumineuze dakbedekking."),
                 ("Kozijnen", "De buitenkozijnen zijn van kunststof, kleur wit, voorzien van HR++ beglazing en inbraakwerend hang- en sluitwerk (SKG**)."),
                 ("Installaties", "De woning wordt verwarmd met een lucht/water warmtepomp en vloerverwarming. Ventilatie via systeem D met WTW."),
                 ("Elektra", "De elektrische installatie wordt aangelegd conform NEN 1010 met voldoende groepen en aardlekschakelaars."),
                 ("Afwerking", "Wanden worden behangklaar opgeleverd; plafonds voorzien van spuitwerk. Badkamer betegeld tot plafond.")]
        out = ["TECHNISCHE OMSCHRIJVING", r.choice(PROJECTS), "", "Algemeen",
               "Deze technische omschrijving maakt deel uit van de koop-/aannemingsovereenkomst. Wijzigingen voorbehouden."]
    else:
        parts = [("Foundations", "Foundations shall be precast concrete piles with ground beams to the structural engineer's design."),
                 ("Floors", "Ground floor: insulated hollow-core slab, minimum Rc 3.7 m2K/W."),
                 ("External walls", "Cavity walls with facing brick outer leaf and insulated cavity, Rc 4.7."),
                 ("Roof", "Flat roof with PIR insulation and two-layer bituminous membrane."),
                 ("Windows", "uPVC frames, white, HR++ glazing, security hardware class SKG**."),
                 ("Services", "Heating by air-to-water heat pump with underfloor heating; mechanical ventilation with heat recovery.")]
        out = ["OUTLINE SPECIFICATION", r.choice(PROJECTS), "", "General", "This outline specification describes the minimum performance requirements."]
    for title, body in r.sample(parts, r.randint(4, len(parts))):
        out += ["", title, body]
    return "\n".join(out)


def spec_csi(r, lang):
    sec = r.choice([("04 20 00", "UNIT MASONRY"), ("08 51 13", "ALUMINUM WINDOWS"), ("07 52 00", "MODIFIED BITUMINOUS MEMBRANE ROOFING"),
                    ("09 29 00", "GYPSUM BOARD"), ("03 30 00", "CAST-IN-PLACE CONCRETE")])
    out = [f"SECTION {sec[0]}", sec[1], "", "PART 1 GENERAL", "1.1 SUMMARY", "A. Section includes the following:",
           f"1. {r.choice(WORK)[1]}", "1.2 SUBMITTALS", "A. Product data for each type of product.", "B. Samples for verification.",
           "1.3 QUALITY ASSURANCE", f"A. Comply with {r.choice(NEN)}.", "", "PART 2 PRODUCTS", "2.1 MATERIALS",
           f"A. Thermal transmittance: maximum {num(r, 0.8, 1.6, 2)} W/m2K.", f"B. Fire classification: {r.choice(['A2-s1,d0', 'B-s1,d0'])}.",
           "", "PART 3 EXECUTION", "3.1 INSTALLATION", "A. The Contractor shall install products in accordance with manufacturer's written instructions.",
           "B. Tolerances: maximum deviation 3 mm in 2 m.", "END OF SECTION"]
    if lang == "nl":
        out = [ln.replace("The Contractor shall", "De aannemer dient").replace("Comply with", "Voldoen aan") for ln in out]
    return "\n".join(out)


def spec_datasheet(r, lang):
    prod = r.choice(["PIR isolatieplaat", "Gevelsteen Waalformaat", "Dakbaan SBS", "Kunststof kozijnprofiel", "Gipsplaat 12,5 mm", "Mortel M10"])
    if lang == "nl":
        out = ["PRODUCTSPECIFICATIE", prod, "", "Technische gegevens",
               f"Lambda-waarde: {num(r, 0.020, 0.040, 3)} W/mK", f"Brandklasse: {r.choice(['A1', 'A2-s1,d0', 'B-s1,d0', 'E'])}",
               f"Afmetingen: {r.randint(200, 2400)} x {r.randint(50, 1200)} x {r.randint(10, 200)} mm",
               f"Druksterkte: {r.randint(100, 300)} kPa", f"Waterabsorptie: < {num(r, 1, 8)}%", f"CE-markering conform {r.choice(NEN)}",
               "", "Toepassing", "Geschikt voor toepassing in daken, vloeren en spouwmuren.", "",
               "Verwerkingsvoorschriften", "Platen droog opslaan. Verwerken bij temperaturen boven 5 °C."]
    else:
        out = ["TECHNICAL DATA SHEET", prod, "", f"Thermal conductivity: {num(r, 0.020, 0.040, 3)} W/mK",
               f"Reaction to fire: {r.choice(['A1', 'A2-s1,d0', 'B-s1,d0'])}", f"Dimensions: {r.randint(200, 2400)} x {r.randint(50, 1200)} mm",
               f"Compressive strength: {r.randint(100, 300)} kPa", "Application: roofs, floors and cavity walls.",
               "Installation: store dry; install above 5 °C."]
    return "\n".join(out)


def spec_installaties(r, lang):
    if lang == "nl":
        out = ["PRESTATIE-EISEN INSTALLATIES", r.choice(PROJECTS), "", "1 Uitgangspunten",
               "Het ontwerp en de uitvoering van de installaties dienen te voldoen aan het Bouwbesluit en de ISSO-publicaties.",
               "2 Verwarming", f"Ontwerp binnentemperatuur verblijfsruimten {r.randint(20, 22)} °C bij buitentemperatuur -10 °C.",
               "3 Ventilatie", "Systeem D met warmteterugwinning, rendement minimaal 90%.",
               f"Geluidsniveau installaties in verblijfsruimten maximaal {r.randint(25, 35)} dB(A).",
               "4 Elektrotechniek", "Installatie volgens NEN 1010; verlichting in algemene ruimten met aanwezigheidsdetectie.",
               "5 Eisen aan opdrachtnemer", "De opdrachtnemer levert revisietekeningen en onderhoudsinstructies bij oplevering."]
    else:
        out = ["MEP PERFORMANCE REQUIREMENTS", r.choice(PROJECTS), "1 Design criteria",
               f"Internal design temperature {r.randint(20, 22)} °C at -10 °C outside.",
               "2 Ventilation: balanced ventilation with heat recovery, efficiency at least 90%.",
               f"3 Acoustics: services noise max {r.randint(25, 35)} dB(A) in habitable rooms.",
               "4 The contractor shall provide as-built drawings and O&M manuals at handover."]
    return "\n".join(out)


# ============================================================================ CONTRACT
def contract_uav(r, lang):
    if lang == "nl":
        out = ["AANNEMINGSOVEREENKOMST", "", "De ondergetekenden:", f"1. {r.choice(COMPANIES)}, hierna te noemen 'opdrachtgever',",
               f"2. {r.choice(COMPANIES)}, hierna te noemen 'opdrachtnemer',", "", "komen overeen als volgt:", "",
               "Artikel 1 Het werk", f"Opdrachtnemer neemt aan het werk {r.choice(PROJECTS)} overeenkomstig het bestek nr. {r.randint(1000, 9999)} en de daarbij behorende tekeningen.",
               "Artikel 2 Aanneemsom", f"De aanneemsom bedraagt {money(r, 100000, 5000000, lang)} exclusief BTW.",
               "Artikel 3 Termijnen", f"De aanneemsom wordt in {r.randint(4, 12)} termijnen betaald naar gelang de voortgang van het werk.",
               "Artikel 4 Uitvoeringsduur", f"Het werk wordt opgeleverd binnen {r.randint(80, 300)} werkbare werkdagen.",
               "Artikel 5 Toepasselijke voorwaarden", "Op deze overeenkomst is de UAV 2012 van toepassing.",
               "Artikel 6 Geschillen", "Geschillen worden beslecht door de Raad van Arbitrage voor de Bouw.", "",
               f"Aldus overeengekomen en in tweevoud ondertekend te {r.choice(CITIES)} op {date(r)}.", "",
               "Opdrachtgever: ____________          Opdrachtnemer: ____________"]
    else:
        out = ["CONSTRUCTION CONTRACT", "", f"Between {r.choice(COMPANIES)} (the 'Employer') and {r.choice(COMPANIES)} (the 'Contractor').", "",
               "Article 1 The Works", f"The Contractor shall carry out the works for {r.choice(PROJECTS)}.",
               "Article 2 Contract Sum", f"The contract sum is {money(r, 100000, 5000000, lang)} excluding VAT.",
               "Article 3 Completion", f"Completion within {r.randint(80, 300)} working days.",
               "Article 4 Conditions", "The UAV 2012 general conditions apply.", "", "Signed in duplicate on " + date(r)]
    return "\n".join(out)


def contract_onderaanneming(r, lang):
    if lang == "nl":
        out = ["OVEREENKOMST VAN ONDERAANNEMING", f"Hoofdaannemer: {r.choice(COMPANIES)}", f"Onderaannemer: {r.choice(COMPANIES)}", "",
               "Overwegende dat:", f"- hoofdaannemer is opgedragen het werk {r.choice(PROJECTS)} uit te voeren;",
               f"- hoofdaannemer een deel daarvan, te weten {wname(r.choice(WORK), lang).lower()}, wil uitbesteden;", "",
               "1. De onderaannemer verplicht zich het werk uit te voeren conform de hoofdaannemingsovereenkomst.",
               f"2. De prijs bedraagt {money(r, 10000, 400000, lang)} excl. BTW (BTW verlegd).",
               "3. Wet ketenaansprakelijkheid: 25% van de factuurbedragen wordt gestort op de G-rekening van onderaannemer.",
               f"4. Bij overschrijding van de opleverdatum verbeurt onderaannemer een boete van {money(r, 250, 2500, lang)} per kalenderdag.",
               "5. Op deze overeenkomst zijn de Algemene Voorwaarden voor Onderaanneming (AVA 2013) van toepassing.",
               "6. Onderaannemer is verplicht een CAR-verzekering af te sluiten.", "", "Getekend:", f"{r.choice(CITIES)}, {date(r)}"]
    else:
        out = ["SUBCONTRACT AGREEMENT", f"Main contractor: {r.choice(COMPANIES)}", f"Subcontractor: {r.choice(COMPANIES)}",
               "1. The Subcontractor shall execute the subcontract works in accordance with the main contract.",
               f"2. Subcontract sum: {money(r, 10000, 400000, lang)} excl. VAT (reverse charge).",
               "3. Liquidated damages per day of delay apply.", "4. Subcontractor shall maintain CAR insurance.", "Signed: ________"]
    return "\n".join(out)


def contract_english(r, lang):
    out = ["AGREEMENT", f"This Agreement is made on {date(r)}", "BETWEEN", f"(1) {r.choice(COMPANIES)} (the 'Client'); and",
           f"(2) {r.choice(COMPANIES)} (the 'Consultant').", "", "WHEREAS", f"(A) The Client wishes to develop {r.choice(PROJECTS)}.",
           "(B) The Consultant has agreed to provide the Services on the terms of this Agreement.", "",
           "NOW IT IS HEREBY AGREED as follows:", "1. DEFINITIONS AND INTERPRETATION", "2. SCOPE OF SERVICES",
           f"3. FEES: The Client shall pay the Consultant {money(r, 20000, 500000, lang)}.", "4. LIABILITY: The Consultant's aggregate liability shall not exceed the fee.",
           "5. TERMINATION: Either party may terminate this Agreement by written notice.", "6. CONFIDENTIALITY",
           "7. GOVERNING LAW: This Agreement is governed by the laws of the Netherlands.", "",
           "IN WITNESS WHEREOF the parties have executed this Agreement on the date first written above."]
    if lang == "nl":
        out.insert(0, "(Engelstalige overeenkomst)")
    return "\n".join(out)


def contract_raam(r, lang):
    if lang == "nl":
        out = ["RAAMOVEREENKOMST LEVERING BOUWMATERIALEN", f"Partijen: {r.choice(COMPANIES)} en {r.choice(COMPANIES)}", "",
               "Artikel 1 Definities", "Artikel 2 Looptijd", f"Deze raamovereenkomst wordt aangegaan voor de duur van {r.randint(1, 4)} jaar.",
               "Artikel 3 Prijzen en indexering", "Prijzen worden jaarlijks geïndexeerd op basis van de CBS-index.",
               "Artikel 4 Aansprakelijkheid", "De aansprakelijkheid van leverancier is beperkt tot het factuurbedrag.",
               "Artikel 5 Geheimhouding", "Artikel 6 Opzegging", "Opzegging geschiedt schriftelijk met inachtneming van een termijn van drie maanden.",
               "Artikel 7 Toepasselijk recht", "Op deze overeenkomst is Nederlands recht van toepassing.", "", "Ondertekening partijen"]
    else:
        out = ["FRAMEWORK AGREEMENT FOR THE SUPPLY OF MATERIALS", "Article 1 Term", f"This framework agreement has a term of {r.randint(1, 4)} years.",
               "Article 2 Prices and indexation", "Article 3 Liability", "Article 4 Termination with three months notice",
               "Article 5 Governing law: Dutch law", "Signatures"]
    return "\n".join(out)


def contract_architect(r, lang):
    if lang == "nl":
        out = ["OVEREENKOMST VAN OPDRACHT ARCHITECT", f"Opdrachtgever: {r.choice(COMPANIES)}", f"Adviseur: {r.choice(COMPANIES)}", "",
               f"Project: {r.choice(PROJECTS)}", "Op deze overeenkomst is De Nieuwe Regeling DNR 2011 van toepassing.",
               "Taakomschrijving: fasen SO, VO, DO, TO en begeleiding uitvoering.",
               f"Honorarium: {r.randint(6, 12)}% van de bouwkosten, geraamd op {money(r, 500000, 8000000, lang)}.",
               f"Declaratie per fase. Uurtarief meerwerk: {money(r, 80, 140, lang)}.",
               "Het auteursrecht op het ontwerp blijft bij de adviseur.", "Aldus overeengekomen en getekend:"]
    else:
        out = ["APPOINTMENT OF ARCHITECT", f"Client: {r.choice(COMPANIES)}", "Conditions: DNR 2011",
               f"Fee: {r.randint(6, 12)}% of construction cost.", "Copyright in the design remains with the architect.", "Signed by both parties"]
    return "\n".join(out)


# ============================================================================ DRAWING
def title_block(r, lang, kind):
    if lang == "nl":
        return [f"Project: {r.choice(PROJECTS)}", f"Opdrachtgever: {r.choice(COMPANIES)}", f"Onderdeel: {kind}",
                f"Tekening nr. {r.choice('ACEWB')}-{r.randint(100, 499)}", f"Schaal 1:{r.choice([20, 50, 100, 200, 500])}",
                f"Formaat {r.choice(['A0', 'A1', 'A2', 'A3'])}", f"Datum {date(r)}", f"Getekend: {r.choice(['JdV', 'MK', 'PvD', 'SB'])}",
                f"Gecontr.: {r.choice(['RV', 'LS', 'KM'])}", f"Rev. {r.choice('ABCDEF')}",
                f"Status: {r.choice(['Voorlopig Ontwerp', 'Definitief Ontwerp', 'Bestek', 'Werktekening', 'Vergunning'])}",
                "Alle maten in mm, maten controleren op de bouw"]
    return [f"Project: {r.choice(PROJECTS)}", f"Client: {r.choice(COMPANIES)}", f"Title: {kind}",
            f"Drawing No. {r.choice('ACEMS')}-{r.randint(100, 499)}", f"Scale 1:{r.choice([20, 50, 100, 200])} @ {r.choice(['A1', 'A3'])}",
            f"Drawn {r.choice(['JdV', 'MK'])}  Checked {r.choice(['RV', 'LS'])}", f"Revision {r.choice('ABCDE')}",
            "Do not scale. All dimensions in mm."]


def dims(r, k):
    return " ".join(str(r.choice([300, 600, 900, 1200, 2400, 2700, 3000, 3600, 4800, 5400, 7200])) for _ in range(k))


def drawing_plattegrond(r, lang):
    rooms = ROOMS_NL if lang == "nl" else ROOMS_EN
    out = [dims(r, r.randint(4, 10))]
    for room in r.sample(rooms, r.randint(4, 9)):
        out.append(f"{room} {num(r, 3, 35)} m2")
    out.append(dims(r, r.randint(3, 8)))
    out.append(("Plattegrond " + r.choice(["begane grond", "1e verdieping", "2e verdieping", "kelder"])) if lang == "nl" else
               ("Floor plan " + r.choice(["ground floor", "first floor", "basement"])))
    out += title_block(r, lang, "Plattegronden" if lang == "nl" else "Floor plans")
    return "\n".join(out)


def drawing_gevel(r, lang):
    out = []
    for g in r.sample(["Noord", "Oost", "Zuid", "West"], r.randint(2, 4)):
        out.append(f"Gevel {g}" if lang == "nl" else f"Elevation {g}")
        out.append(f"+{num(r, 0, 12, 3)} P" if lang == "nl" else f"+{num(r, 0, 12, 3)} FFL")
    callouts_nl = ["gevelsteen roodbruin", "kozijn kunststof RAL 9010", "boeideel RAL 7016", "zinken HWA", "lateien staal verzinkt", "dakrand aluminium"]
    callouts_en = ["facing brick red-brown", "uPVC frame RAL 9010", "fascia RAL 7016", "zinc downpipe", "galvanised lintel"]
    out += r.sample(callouts_nl if lang == "nl" else callouts_en, 3)
    out.append(dims(r, r.randint(2, 6)))
    out += title_block(r, lang, "Gevelaanzichten" if lang == "nl" else "Elevations")
    return "\n".join(out)


def drawing_detail(r, lang):
    if lang == "nl":
        out = [f"Doorsnede {r.choice('ABC')}-{r.choice('ABC')}", f"Detail D{r.randint(1, 30):02d} aansluiting {r.choice(['kozijn-spouwmuur', 'dakrand', 'fundering-gevel', 'vloer-gevel'])}",
               "isolatie PIR 140 mm", "spouwanker RVS", "waterkering EPDM", "kimblok", "ventilatieopening", f"+{num(r, 0, 9, 3)} P", dims(r, 3)]
    else:
        out = [f"Section {r.choice('ABC')}-{r.choice('ABC')}", f"Detail D{r.randint(1, 30):02d} window head", "PIR insulation 140 mm",
               "stainless steel wall tie", "EPDM DPC", "cavity tray", dims(r, 3)]
    out += title_block(r, lang, "Details" if lang == "nl" else "Details")
    return "\n".join(out)


def drawing_installatie(r, lang):
    if lang == "nl":
        legend = ["LEGENDA", "WCD enkel", "WCD dubbel", "Lichtpunt plafond", "Schakelaar enkelpolig", "Rookmelder", "Groepenkast",
                  "Ventilatieventiel toevoer", "Ventilatieventiel afvoer", "Vloerverwarmingsverdeler", "CAI aansluiting"]
        out = r.sample(legend[1:], r.randint(4, 8))
        out.insert(0, "LEGENDA")
        out.append(f"Groep {r.randint(1, 12)}  Groep {r.randint(1, 12)}")
        out += title_block(r, lang, r.choice(["Installatietekening E", "Installatietekening W", "Ventilatie"]))
    else:
        out = ["LEGEND", "Socket outlet", "Ceiling light", "Switch", "Smoke detector", "Distribution board", "Supply air valve"]
        out += title_block(r, lang, "Electrical layout")
    return "\n".join(out)


def drawing_constructie(r, lang):
    if lang == "nl":
        out = ["Palenplan", f"Paal P1 prefab 290x290 lengte {r.randint(12, 22)} m  {r.randint(10, 80)} st",
               f"Funderingsbalk FB{r.randint(1, 9)} {r.choice([400, 500, 600])}x{r.choice([500, 600, 800])}",
               f"Betonkwaliteit C{r.choice([20, 25, 30])}/{r.choice([25, 30, 37])}", "Wapening B500B", f"Dekking {r.choice([25, 35, 50])} mm",
               "Peil = +0.000 = bovenkant afgewerkte vloer", dims(r, 6)]
        out += title_block(r, lang, r.choice(["Constructietekening", "Situatietekening", "Funderingsplan"]))
    else:
        out = ["Piling plan", f"Pile P1 precast 290x290 length {r.randint(12, 22)} m", "Ground beam GB1 500x600",
               f"Concrete grade C{r.choice([25, 30])}/{r.choice([30, 37])}", "Reinforcement B500B", dims(r, 5)]
        out += title_block(r, lang, "Foundation plan")
    return "\n".join(out)


# ============================================================================ OTHER
def other_invoice(r, lang):
    its = items(r, r.randint(1, 5))
    if lang == "nl":
        out = [company_block(r, lang), "", "FACTUUR", f"Factuurnummer: {r.randint(2023000, 2026999)}", f"Factuurdatum: {date(r)}",
               f"Vervaldatum: {date(r)}", f"Uw referentie: {r.choice(PROJECTS)}", "", "Omschrijving | Aantal | Bedrag"]
        for w in its:
            out.append(f"{wname(w, lang)} | {r.randint(1, 200)} {w[2]} | {money(r, *w[3], lang)}")
        out += [f"Termijn {r.randint(1, 8)} volgens overeenkomst" if r.random() < 0.5 else "", f"Subtotaal {money(r, 1000, 80000, lang)}",
                "BTW 21%", f"Te betalen {money(r, 1200, 95000, lang)}", "Gelieve het bedrag binnen 30 dagen over te maken o.v.v. het factuurnummer."]
    else:
        out = [company_block(r, lang), "INVOICE", f"Invoice no. INV-{r.randint(1000, 9999)}", f"Due date: {date(r)}"]
        for w in its:
            out.append(f"{w[1]} | {money(r, *w[3], lang)}")
        out += ["VAT 21%", f"Amount due {money(r, 1000, 90000, lang)}", "Please pay within 30 days."]
    return "\n".join(out)


def other_minutes(r, lang):
    if lang == "nl":
        out = [f"NOTULEN BOUWVERGADERING nr. {r.randint(1, 30)}", f"Project: {r.choice(PROJECTS)}", f"Datum: {date(r)}",
               "Aanwezig: " + ", ".join(r.sample(PERSONS, 4)), "", "1. Opening en vaststellen notulen vorige vergadering",
               "2. Voortgang", f"De ruwbouw ligt {r.randint(1, 3)} weken achter op planning.",
               f"3. Offerte {wname(r.choice(WORK), lang).lower()} nog niet ontvangen; actie {r.choice(PERSONS)}.",
               f"4. Tekeningen rev. {r.choice('BCD')} worden deze week verstuurd.", "5. Meer- en minderwerk", "6. Rondvraag",
               "Actiepunten:", f"- {r.choice(PERSONS)}: bestek hoofdstuk {r.choice(STABU)[0]} aanpassen", "Volgende vergadering: " + date(r)]
    else:
        out = [f"SITE MEETING MINUTES No. {r.randint(1, 30)}", f"Present: {', '.join(r.sample(PERSONS, 3))}",
               "1. Progress: superstructure two weeks behind programme.", "2. Window quotation still outstanding.",
               "3. Revised drawings to be issued.", "Actions:", f"- {r.choice(PERSONS)} to chase supplier"]
    return "\n".join(out)


def other_cover_email(r, lang):
    what = r.choice(["de offerte", "de tekeningen", "het bestek", "de begroting", "het contract", "de planning"])
    if lang == "nl":
        out = [f"Van: {r.choice(PERSONS)}", f"Aan: {r.choice(PERSONS)}", f"Onderwerp: RE: {r.choice(PROJECTS)}", "",
               f"Beste {r.choice(PERSONS)},", "", f"Bijgaand stuur ik je {what} zoals besproken.",
               "Laat maar weten als er nog vragen zijn.", "", "Met vriendelijke groet,", r.choice(PERSONS)]
    else:
        out = [f"From: {r.choice(PERSONS)}", f"Subject: {r.choice(PROJECTS)}", "", "Hi,", "",
               f"Please find attached {r.choice(['the quotation', 'the drawings', 'the specification', 'the contract'])} as discussed.",
               "Let me know if you have any questions.", "", "Kind regards"]
    return "\n".join(out)


def other_permit(r, lang):
    if lang == "nl":
        out = ["BESLUIT OMGEVINGSVERGUNNING", f"Gemeente {r.choice(CITIES)}", f"Zaaknummer: Z-{r.randint(2023, 2026)}-{r.randint(1000, 99999)}", "",
               "Burgemeester en wethouders hebben besloten de omgevingsvergunning te verlenen voor het bouwen van:",
               r.choice(PROJECTS), "", "Bezwaar", "Binnen zes weken na verzending van dit besluit kunt u bezwaar maken.",
               "Leges: " + money(r, 500, 40000, lang)]
    else:
        out = ["BUILDING PERMIT DECISION", f"Municipality of {r.choice(CITIES)}", "The permit is granted subject to conditions.",
               "Objections may be lodged within six weeks."]
    return "\n".join(out)


def other_planning(r, lang):
    acts_nl = ["Bouwrijp maken", "Heiwerk", "Fundering", "Ruwbouw begane grond", "Ruwbouw verdiepingen", "Dak dicht", "Gevels",
               "Installaties", "Afbouw", "Oplevering"]
    acts_en = ["Site setup", "Piling", "Foundations", "Superstructure", "Roof", "Facade", "MEP", "Fit-out", "Handover"]
    out = ["BOUWPLANNING" if lang == "nl" else "CONSTRUCTION PROGRAMME", r.choice(PROJECTS),
           "Activiteit | Start | Eind | Duur" if lang == "nl" else "Activity | Start | Finish | Duration"]
    wk = r.randint(1, 20)
    for a in (acts_nl if lang == "nl" else acts_en):
        d = r.randint(1, 8)
        out.append(f"{a} | wk {wk} | wk {wk + d} | {d * 5} {'werkdagen' if lang == 'nl' else 'days'}")
        wk += r.randint(0, d)
    return "\n".join(out)


def other_vg_plan(r, lang):
    if lang == "nl":
        out = ["VEILIGHEIDS- EN GEZONDHEIDSPLAN", "Ontwerpfase", r.choice(PROJECTS), "1 Inleiding", "Dit V&G-plan is opgesteld conform het Arbobesluit.",
               "2 Risico-inventarisatie", "- Valgevaar bij werken op hoogte > 2,5 m", "- Asbest in bestaande bebouwing", "- Hijswerkzaamheden",
               "3 Maatregelen", "Collectieve valbeveiliging; PBM verplicht op de bouwplaats.", "4 Calamiteitenplan"]
    else:
        out = ["HEALTH AND SAFETY PLAN", "1 Hazards: working at height, lifting operations, asbestos.", "2 Controls: edge protection, PPE.",
               "3 Emergency procedures"]
    return "\n".join(out)


def other_oplevering(r, lang):
    if lang == "nl":
        out = ["PROCES-VERBAAL VAN OPLEVERING", r.choice(PROJECTS), f"Datum: {date(r)}", "Opleverpunten:"]
        for i in range(r.randint(3, 10)):
            out.append(f"{i + 1}. {r.choice(ROOMS_NL)}: {r.choice(['kras in kozijn', 'kitvoeg ontbreekt', 'tegel gebroken', 'deur sluit niet', 'schilderwerk bijwerken'])}")
        out.append("Het werk wordt goedgekeurd onder voorbehoud van herstel van bovenstaande punten.")
    else:
        out = ["SNAGGING LIST", r.choice(PROJECTS), "1. Scratch on window frame", "2. Missing sealant", "3. Door does not close"]
    return "\n".join(out)


def other_rfi(r, lang):
    out = [f"REQUEST FOR INFORMATION RFI-{r.randint(1, 200):03d}", f"Project: {r.choice(PROJECTS)}", f"Raised by: {r.choice(PERSONS)}",
           f"Question: Drawing A-{r.randint(100, 499)} conflicts with specification clause {r.choice(STABU)[0]}.{r.randint(10, 99)}. Please clarify.",
           "Response required by: " + date(r)]
    if lang == "nl":
        out = [ln.replace("Question", "Vraag").replace("Please clarify", "Graag verduidelijking") for ln in out]
    return "\n".join(out)


TEMPLATES = {
    "quote": [quote_letter, quote_supplier_table, quote_subcontractor_email, quote_tender, quote_installer],
    "bill_of_quantities": [boq_stabu, boq_begroting, boq_english, boq_bim_export, boq_uittrekstaat],
    "specification": [spec_stabu, spec_technische_omschrijving, spec_csi, spec_datasheet, spec_installaties],
    "contract": [contract_uav, contract_onderaanneming, contract_english, contract_raam, contract_architect],
    "drawing": [drawing_plattegrond, drawing_gevel, drawing_detail, drawing_installatie, drawing_constructie],
    "other": [other_invoice, other_minutes, other_cover_email, other_permit, other_planning, other_vg_plan,
              other_oplevering, other_rfi],
}
CLASS_COUNTS = {"quote": 700, "drawing": 600, "other": 650, "specification": 400, "bill_of_quantities": 400, "contract": 250}
SCAN_RATE = {"drawing": 0.18, "contract": 0.06, "other": 0.06, "quote": 0.05, "bill_of_quantities": 0.03, "specification": 0.02}

FILENAMES = {
    "quote": ["Offerte_{t}_{p}", "offerte-{n}", "Quotation_{n}", "prijsopgave_{t}", "Aanbieding_{c}", "OF{n}_{t}"],
    "bill_of_quantities": ["Staat_van_hoeveelheden_{p}", "Begroting_v{v}", "BoQ_{p}", "hoeveelheden_export_{n}", "uittrekstaat_{t}", "Kostenraming_{p}"],
    "specification": ["Bestek_{p}", "Technische_omschrijving_{p}", "spec_section_{n}", "productblad_{t}", "Prestatie_eisen_{t}"],
    "contract": ["Aannemingsovereenkomst_{p}", "Overeenkomst_onderaanneming_{c}", "Subcontract_agreement_{n}", "Raamovereenkomst_{c}", "Contract_getekend_{n}"],
    "drawing": ["{p}_A-{n}_plattegrond", "Tekening_{n}_rev{v}", "DO_gevels_{p}", "W-{n}_installatie", "detail_D{v}", "{n}-BT-{v}", "Constructie_{n}"],
    "other": ["Factuur_{n}", "Notulen_BV{v}", "Planning_rev{v}", "Vergunning_{n}", "VG-plan_{p}", "RFI-{n}", "PV_oplevering_{p}", "mail_{n}"],
}
NEUTRAL = ["scan_{n}", "document({v})", "{h}", "IMG_{n}", "Bijlage {v}", "Attachment_{v}", "{p}_docs_{n}", "upload_{h}", "Nieuw document {v}"]


def make_filename(r: random.Random, label: str) -> tuple[str, str]:
    roll = r.random()
    if roll < 0.50:
        kind, pattern = "informative", r.choice(FILENAMES[label])
    elif roll < 0.88:
        kind, pattern = "neutral", r.choice(NEUTRAL)
    else:
        kind, pattern = "misleading", r.choice(FILENAMES[r.choice([c for c in FILENAMES if c != label])])
    name = pattern.format(
        t=r.choice(["kozijnen", "dakwerk", "elektra", "metselwerk", "staal", "fase2", "installaties", "ruwbouw"]),
        p=r.choice(["Groenhof", "DeLinde", "Zuidas", "Havenkwartier", "Molenbuurt", "Parkzicht", "P2391"]),
        c=r.choice(["Jansen", "DeVries", "Bakker", "Visser", "Smit"]),
        n=r.randint(1, 9999), v=r.randint(1, 9), h=f"{r.getrandbits(32):08x}",
    )
    ext = ".pdf" if r.random() < 0.85 else r.choice([".docx", ".pdf"])
    return name + ext, kind


OCR_SUBS = [("m", "rn"), ("l", "1"), ("O", "0"), ("e", "c"), ("i", "l"), ("a", "o"), ("s", "5"), ("n", "h")]


def ocr_noise(r: random.Random, text: str, rate: float) -> str:
    chars = list(text)
    for i in range(len(chars)):
        if r.random() < rate:
            op = r.random()
            if op < 0.5:
                for a, b in OCR_SUBS:
                    if chars[i] == a:
                        chars[i] = b
                        break
            elif op < 0.75:
                chars[i] = ""
            else:
                chars[i] = chars[i] + " "
    return "".join(chars)


def make_document(r: random.Random, label: str, template_idx: int) -> dict:
    lang = "nl" if r.random() < 0.7 else "en"
    fn = TEMPLATES[label][template_idx]
    text = fn(r, lang)
    if label not in ("drawing",) and r.random() < 0.5:
        text = text + "\n" + footer(r)
    noisy = r.random() < 0.3
    if noisy:
        text = ocr_noise(r, text, r.uniform(0.01, 0.06))
    truncated = r.random() < 0.2
    if truncated:
        text = text[: max(40, int(len(text) * r.uniform(0.3, 1.0)))]

    scanned = r.random() < SCAN_RATE[label]
    if label == "drawing":
        page_count = r.randint(1, 4)
    else:
        page_count = max(1, math.ceil(len(text) / 1800) + (r.randint(0, 3) if r.random() < 0.3 else 0))
    detected_type = "pdf"
    if scanned:
        text = "" if r.random() < 0.8 else ocr_noise(r, text[: r.randint(10, 60)], 0.3)
        detected_type = r.choice(["pdf", "pdf", "pdf", "png", "jpeg", "tiff"])
    file_name, fn_kind = make_filename(r, label)
    if detected_type in ("png", "jpeg", "tiff"):
        file_name = file_name.rsplit(".", 1)[0] + "." + ("jpg" if detected_type == "jpeg" else detected_type)
    elif file_name.endswith(".docx") and not scanned:
        detected_type = "docx"
    return {
        "label": label, "template_id": f"{label}/{fn.__name__}", "lang": lang, "text": text,
        "file_name": file_name, "filename_kind": fn_kind, "page_count": page_count,
        "detected_type": detected_type, "scanned": scanned, "ocr_noise": noisy, "truncated": truncated,
    }


def generate(seed: int = 42) -> list[dict]:
    r = random.Random(seed)
    docs = []
    for label, n in CLASS_COUNTS.items():
        k = len(TEMPLATES[label])
        for i in range(n):
            docs.append(make_document(r, label, i % k))
    r.shuffle(docs)
    for i, d in enumerate(docs):
        d["id"] = f"doc-{i:05d}"
    return docs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/corpus.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    docs = generate(args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"wrote {len(docs)} documents to {args.out}")


if __name__ == "__main__":
    main()
