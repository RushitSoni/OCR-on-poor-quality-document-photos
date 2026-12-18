"""
Receipt field extraction, approach A: RULES + LAYOUT on OCR lines.

Input : OCR lines  [{"text": str, "confidence": 0-100 | None, "bbox": [x, y, w, h] | None}, ...]
        in reading order (top -> bottom), exactly what result.json["regions"] holds.
Output: {"company"|"date"|"address"|"total": {"value", "confidence" 0-1, "evidence", "notes"}}

A value that cannot be found is returned as value=None, confidence=0.0 (never guessed).
Confidence = OCR confidence of the lines used  x  how strong the rule match was
             x  cross-checks (repeated value, subtotal <= total, cash - change = total, ...).

v2 changes: total arithmetic + percentage rejection, broader address block search,
            OCR digit normalisation, document-level day/month order for dates.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from statistics import median

FIELDS = ("company", "date", "address", "total")


# ------------------------------------------------------------------ lines
@dataclass
class Line:
    text: str
    conf: float            # 0-100
    y: float | None
    h: float | None

    @classmethod
    def from_record(cls, rec: dict) -> "Line":
        bb = rec.get("bbox")
        c = rec.get("confidence")
        # an engine that gives no confidence (keras-ocr) is not trusted: 60 -> its fields get flagged
        return cls((rec.get("text") or "").strip(), 60.0 if c is None else float(c),
                   bb[1] if bb else None, bb[3] if bb else None)


def _empty() -> dict:
    return {"value": None, "confidence": 0.0, "evidence": [], "notes": ["not found"]}


def _res(value, conf, evidence, notes=None) -> dict:
    return {"value": value, "confidence": round(max(0.0, min(0.99, conf)), 3),
            "evidence": evidence, "notes": notes or []}


# ------------------------------------------------------------------ OCR digit repair
_NUMLIKE = re.compile(r"^[0-9OolI|.,:/\-$\u20ac]+$")
_DIGIT_MAP = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "|": "1"})


def fix_digits(text: str) -> str:
    """Repair classic OCR letter/digit swaps, but ONLY inside tokens that are otherwise numeric
    ("2O23-1O-25" -> "2023-10-25", "l0/25/2023" -> "10/25/2023"). Words are never touched."""
    def tok(m: re.Match) -> str:
        t = m.group(0)
        if len(t) >= 3 and any(c.isdigit() for c in t) and _NUMLIKE.match(t):
            return t.translate(_DIGIT_MAP)
        return t
    return re.sub(r"\S+", tok, text)


# ------------------------------------------------------------------ TOTAL
# (?!\d|\s*%): "13,00%" is a tax rate, never an amount
_AMT = re.compile(r"(?<![\d.,])(?:\d{1,3}(?:[.,]\d{3})+[.,]\d{2}|\d+[.,]\d{1,2}|(?<=\$)\d+)(?!\d|\s*%)")
_T3 = re.compile(r"grand\s*total|total\s*due|amount\s*due|balance\s*due|rechnungsbetrag|"
                 r"gesamtbetrag|endbetrag|zu\s*zahlen|[總总]\s*金\s*[額额]|[總总]\s*[計计]|"
                 r"πληρωτ[έε]ο", re.I)
_T2 = re.compile(r"total(?:e|al)?|summe|合計|合计|συνολο|σύνολο", re.I)
_T1 = re.compile(r"betrag|amount", re.I)
_NOT_TOTAL = re.compile(r"sub\s*-?\s*total|zwischensumme|net\s*sales|netto|mwst|ust\b|tax|steuer|vat|"
                        r"φπα|φ\.π\.α|税|稅|"
                        r"items?|artikel|anzahl|discount|saving|saved|rabatt|tip\b|trinkgeld", re.I)
# payment lines: cash handed over / change given back
_CASH = re.compile(r"cash|tender|bezahlt|gegeben|received|[現现]\s*金|付款|μετρητ", re.I)
_CHANGE = re.compile(r"change|r[üu]ckgeld|zur[üu]ck|找[回零]|ρ[έε]στα|υπολοιπο", re.I)


def parse_amount(s: str) -> float | None:
    s = s.strip().lstrip("$")
    m = re.search(r"[.,](\d{1,2})$", s)
    if not m:
        return None
    whole = re.sub(r"[.,]", "", s[:m.start()])
    if not whole.isdigit():
        return None
    return float(f"{whole}.{m.group(1)}")


def amounts_in(text: str) -> list[float]:
    out = []
    for m in _AMT.finditer(fix_digits(text)):
        v = parse_amount(m.group(0))
        if v is not None:
            out.append(v)
    return out


def _amts_after(lines: list[Line], i: int, rx: re.Pattern | None) -> tuple[list[float], float]:
    """amounts printed after the keyword on line i, else on line i, else on the next (short) line."""
    t = lines[i].text
    m = rx.search(t) if rx else None
    amts = amounts_in(t[m.end():]) if m else []
    amts = amts or amounts_in(t)
    conf = lines[i].conf
    if not amts and i + 1 < len(lines):
        nxt = lines[i + 1]
        if len(nxt.text.split()) <= 2 and not _NOT_TOTAL.search(nxt.text):
            amts = amounts_in(nxt.text)
            conf = (lines[i].conf + nxt.conf) / 2 * 0.95
    return amts, conf


def payment_arithmetic(lines: list[Line]) -> dict | None:
    """cash handed over - change = total.
    -> {value, tender, change, conf, idx:set(line idx), tender_amounts, trivial} or None.
    trivial=True: change is 0.00, so total = tender (can confirm a total but never overrides one)."""
    tender = change = None
    for i, ln in enumerate(lines):
        if _NOT_TOTAL.search(ln.text):
            continue
        if _CHANGE.search(ln.text):
            amts, c = _amts_after(lines, i, _CHANGE)
            if amts and change is None:
                change = (amts[0], i, c)
        elif _CASH.search(ln.text):
            amts, c = _amts_after(lines, i, _CASH)
            if amts and tender is None:
                tender = (max(amts), i, c, amts)
    if tender and change and change[0] == 0:
        return {"value": tender[0], "tender": tender[0], "change": 0.0, "trivial": True,
                "conf": min(tender[2], change[2]) * 0.8, "idx": {tender[1], change[1]},
                "tender_amounts": tender[3]}
    if tender and change and 0 < change[0] < tender[0]:
        return {"value": round(tender[0] - change[0], 2), "tender": tender[0], "change": change[0],
                "trivial": False, "conf": (tender[2] + change[2]) / 2, "idx": {tender[1], change[1]},
                "tender_amounts": tender[3]}
    # no usable keywords (OCR could not read "Cash"/"Change", e.g. Chinese): look for the pattern
    #   "<handed over> <paid>"  followed within 2 lines by  "<change>"   with handed - paid = change
    for i, ln in enumerate(lines):
        a = amounts_in(ln.text)
        if len(a) != 2 or a[0] <= a[1]:
            continue
        for j in (i + 1, i + 2):
            if j < len(lines):
                b = amounts_in(lines[j].text)
                if len(b) == 1 and abs((a[0] - a[1]) - b[0]) < 0.011 and b[0] > 0:
                    return {"value": a[1], "tender": a[0], "change": b[0], "trivial": False,
                            "conf": (ln.conf + lines[j].conf) / 2 * 0.8, "idx": {i, j},
                            "tender_amounts": a, "keywordless": True}
    return None


def find_total(lines: list[Line]) -> dict:
    cands = []          # (tier, idx, value, conf)
    subtotal = None
    for i, ln in enumerate(lines):
        t = ln.text
        if re.search(r"sub\s*-?\s*total|zwischensumme", t, re.I):
            a = amounts_in(t)
            if a:
                subtotal = a[-1]
        if _NOT_TOTAL.search(t):
            continue
        tier = 3 if _T3.search(t) else 2 if _T2.search(t) else 1 if _T1.search(t) else 0
        if not tier:
            continue
        rx = _T3 if tier == 3 else _T2 if tier == 2 else _T1
        amts, conf = _amts_after(lines, i, rx)
        if amts:
            cands.append((tier, i, amts[-1], conf))

    arith = payment_arithmetic(lines)
    pay_idx = arith["idx"] if arith else {i for i, l in enumerate(lines)
                                          if _CASH.search(l.text) or _CHANGE.search(l.text)}
    # amounts anywhere EXCEPT on the cash/change lines (used to check that cash - change is printed)
    printed = {round(v, 2) for i, l in enumerate(lines) if i not in pay_idx for v in amounts_in(l.text)}
    printed |= {round(v, 2) for v in (arith or {}).get("tender_amounts", []) if v != (arith or {}).get("tender")}

    if not cands:
        if arith:
            c = arith["conf"] / 100 * 0.85
            if arith["value"] in printed:
                c += 0.05
            return _res(arith["value"], c, [lines[i].text for i in sorted(arith["idx"])],
                        ["no 'total' keyword: " + ("handed over - change used (change 0.00)" if arith.get("trivial")
                         else "tender / paid / change pattern used" if arith.get("keywordless")
                         else "cash - change used")])
        # last resort: biggest amount in the lower part of the page -> low confidence
        pool = [(v, ln.conf) for i, ln in enumerate(lines) if i >= len(lines) // 3
                for v in amounts_in(ln.text)]
        if not pool:
            return _empty()
        v, c = max(pool)
        return _res(round(v, 2), 0.35 * c / 100, [], ["no 'total' keyword: largest amount used"])

    top = max(c[0] for c in cands)
    best = [c for c in cands if c[0] == top]
    votes: dict[float, list] = {}
    for c in best:
        votes.setdefault(round(c[2], 2), []).append(c)
    value = max(votes, key=lambda v: (len(votes[v]), -votes[v][0][1]))     # most votes, then earliest
    hits = votes[value]
    conf = {3: 0.95, 2: 0.88, 1: 0.70}[top] * (sum(h[3] for h in hits) / len(hits)) / 100
    notes = []
    evidence = [lines[h[1]].text for h in hits]
    if len(hits) >= 2:
        conf += 0.04
        notes.append("value printed more than once")
    if len(votes) > 1:
        conf *= 0.7
        notes.append(f"conflicting totals: {sorted(votes)}")
    if subtotal is not None:
        if value + 0.005 < subtotal:
            conf *= 0.5
            notes.append("total smaller than subtotal")
        elif value > subtotal * 1.5:
            conf *= 0.8
            notes.append("total much larger than subtotal")
    if arith:                                                  # cross-check with the payment lines
        if abs(arith["value"] - value) < 0.005:
            conf = min(0.99, conf + 0.06)
            notes.append("confirmed by cash - change")
        elif arith.get("trivial"):
            conf *= 0.8
            notes.append("cash handed over differs from the total (change 0.00)")
        elif arith["value"] in printed:
            notes.append(f"keyword total {value} disagrees with cash - change = {arith['value']}; "
                         f"the latter is printed on the receipt and was used")
            value = arith["value"]
            conf = arith["conf"] / 100 * 0.8
            evidence = [lines[i].text for i in sorted(arith["idx"])]
        else:
            conf *= 0.7
            notes.append(f"cash - change = {arith['value']} differs from total {value}")
    elif any(abs(value - a) < 0.005 for i in pay_idx for a in amounts_in(lines[i].text)[1:]):
        conf = min(0.99, conf + 0.03)                          # repeated on the paid line
        notes.append("value repeated on the payment line")
    return _res(value, conf, evidence, notes)


# ------------------------------------------------------------------ DATE
_MONTHS = {m: i for i, m in enumerate(
    "jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}
_D_NUM = re.compile(r"(?<!\d)(\d{1,2})([./-])(\d{1,2})\2(?:(20\d{2})|(\d{2})(?!\d))")
_D_ISO = re.compile(r"(?<!\d)(20\d{2})[./-](\d{1,2})[./-](\d{1,2})(?!\d)")
_D_TXT1 = re.compile(r"(?<!\d)(\d{1,2})\s*(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?,?\s*(20\d{2})", re.I)
_D_TXT2 = re.compile(r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s*(\d{1,2}),?\s*(20\d{2})", re.I)
_DATE_KW = re.compile(r"date|datum|rechnungsdatum|zeit|time|fecha|data|ημερομην", re.I)
_DATE_SKIP = re.compile(r"valid|g[üu]ltig|expir|exp\.|until|\bbis\b|ablauf|best before|starting|effective|promotion", re.I)
_EURO = re.compile(r"\u20ac|\beur\b|\beuro\b", re.I)
_DMY_HINT = re.compile(r"\u20ac|\beur(?:o)?\b|gmbh|stra(?:ss|\u00df)e|mwst|\bust\b|[\u0370-\u03ff]{4,}|\bltd\b|\bvat\b", re.I)
DATE_LOWCONF_LIMIT = 90.0       # a date line read below this confidence is a digit-misread risk
DATE_LOWCONF_FACTOR = 1.0       # 1.0 = off: tested 0.85-0.9, it flagged correct dates but caught no extra wrong ones


def _valid(y: int, m: int, d: int) -> str | None:
    try:
        if 1995 <= y <= date.today().year:          # a receipt cannot be from the future
            return date(y, m, d).isoformat()
    except ValueError:
        pass
    return None


def date_candidates(text: str, us_hint: bool, order_known: bool = False) -> list[tuple[str, str | None]]:
    """-> [(iso, alternative_iso_if_day/month_order_is_ambiguous)].
    us_hint=True reads an ambiguous 01/02/2023 month-first. order_known=True: the order was
    taken from an unambiguous date on the same receipt, so no alternative is reported."""
    text = fix_digits(text)
    out = []
    for m in _D_ISO.finditer(text):
        iso = _valid(int(m[1]), int(m[2]), int(m[3]))
        if iso:
            out.append((iso, None))
    for m in _D_NUM.finditer(text):
        a, sep, b = int(m[1]), m[2], int(m[3])
        y = int(m[4]) if m[4] else 2000 + int(m[5])
        if a > 12:
            dm = (a, b)
        elif b > 12:
            dm = (b, a)
        elif sep == "." or not us_hint:
            dm = (a, b)                      # day first
        else:
            dm = (b, a)                      # US: month first
        iso = _valid(y, dm[1], dm[0])
        alt = None
        if iso and a <= 12 and b <= 12 and a != b and sep != "." and not order_known:
            alt = _valid(y, dm[0], dm[1])    # the other reading
        if iso:
            out.append((iso, alt))
    for m in _D_TXT1.finditer(text):
        iso = _valid(int(m[3]), _MONTHS[m[2][:3].lower()], int(m[1]))
        if iso:
            out.append((iso, None))
    for m in _D_TXT2.finditer(text):
        iso = _valid(int(m[3]), _MONTHS[m[1][:3].lower()], int(m[2]))
        if iso:
            out.append((iso, None))
    return out


def month_first(lines: list[Line]) -> tuple[bool, bool]:
    """-> (month_first, order_known).
    1) an unambiguous numeric date on the receipt (13/05/2023 or 05/13/2023) decides the order
       for every other date on it;  2) otherwise currency / zip / language hints;  3) day first."""
    dmy = mdy = 0
    for ln in lines:
        for m in _D_NUM.finditer(fix_digits(ln.text)):
            a, sep, b = int(m[1]), m[2], int(m[3])
            if sep == "." or (a > 12 and b <= 12):
                dmy += 1 if (a > 12 or sep == ".") and b <= 12 else 0
            elif b > 12 and a <= 12:
                mdy += 1
    if dmy != mdy:
        return mdy > dmy, True
    blob = " ".join(l.text for l in lines)
    if _US_ZIP.search(blob):
        return True, False
    if _DMY_HINT.search(blob):
        return False, False
    return ("$" in blob), False


def has_us_hint(lines: list[Line]) -> bool:        # kept for older callers
    return month_first(lines)[0]


def find_date(lines: list[Line]) -> dict:
    us, known = month_first(lines)
    cands = []       # (iso, alt, idx, conf, has_kw, skipped)
    for i, ln in enumerate(lines):
        for iso, alt in date_candidates(ln.text, us, known):
            cands.append((iso, alt, i, ln.conf, bool(_DATE_KW.search(ln.text)),
                          bool(_DATE_SKIP.search(ln.text))))
    cands = [c for c in cands if not c[5]] or cands
    if not cands:
        return _empty()
    kw = [c for c in cands if c[4]]
    pool = kw or cands
    groups: dict[str, list] = {}
    for c in pool:
        groups.setdefault(c[0], []).append(c)
    iso = max(groups, key=lambda k: (len(groups[k]), -groups[k][0][2]))
    hits = groups[iso]
    mean_conf = sum(h[3] for h in hits) / len(hits)
    conf = mean_conf / 100 * (0.97 if (kw or len(hits) >= 2) else 0.9)
    notes = []
    if known:
        notes.append("day/month order taken from an unambiguous date on this receipt")
    if len(hits) >= 2:
        notes.append("date printed more than once")
    elif mean_conf < DATE_LOWCONF_LIMIT:              # one wrong digit is invisible in a line score
        conf *= DATE_LOWCONF_FACTOR
        notes.append("digit misread risk: low OCR confidence on the date line")
    if len(groups) > 1:
        conf *= 0.8
        notes.append(f"several different dates: {sorted(groups)}")
    if any(h[1] for h in hits):
        conf *= 0.85
        notes.append(f"day/month order ambiguous (other reading: {hits[0][1]})")
    return _res(iso, conf, [lines[h[2]].text for h in hits], notes)


# ------------------------------------------------------------------ ADDRESS
_STREET_SUFFIX = (r"(?:\b(?:st|ave|rd|dr|ln|way|ct|pl|str)\b\.?|"
                  r"(?:blvd|street|avenue|boulevard|road|drive|lane|strasse|stra\u00dfe|allee|platz|weg|gasse|hwy))")
_STREET_NUM_FIRST = re.compile(r"(?<![\d])\d{1,5}\s*[A-Za-z][\w.' -]{0,30}?" + _STREET_SUFFIX, re.I)
_STREET_NUM_LAST = re.compile(r"[A-Za-z\u00c4\u00d6\u00dc\u00e4\u00f6\u00fc\u00df.-]*"
                              r"(?:strasse|stra\u00dfe|str\.|weg|platz|allee|gasse|ring|damm|markt)\s*"
                              r"\d{1,4}(?:\s*-\s*\d{1,4})?[a-z]?", re.I)
_POST_EU = re.compile(r"(?<![\d-])\d{5}(?=\s*[A-Z\u00c4\u00d6\u00dc][a-z\u00e4\u00f6\u00fc\u00df]{2,})")
_US_STATES = ("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH "
              "NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC").split()
_POST_US = re.compile(r"\b(?:" + "|".join(_US_STATES) + r")\s*\d{5}(?:-\d{4})?\b")
_US_ZIP = re.compile(r"\b(?:" + "|".join(_US_STATES) + r")\s*\d{5}\b")
_ST = "(?:" + "|".join(_US_STATES) + ")"
# "Las Vegas, NV" / "Las Vegas,NV" ; without a comma only when a zip or the line end follows
_CITY_ST = re.compile(r"\b[A-Za-z][A-Za-z.' -]{2,24}(?:,\s*" + _ST + r"\b|\s+" + _ST + r"(?=\s*\d{5}|\s*$))")
# street NAME without a house number: "Jordan Road", "Main St", "Nathan Rd."
_ROAD_NAME = re.compile(r"\b[A-Za-z]{3,}(?:\s+[A-Za-z]{2,}){0,2}\s+"
                        r"(?:road|rd|street|st|avenue|ave|boulevard|blvd|drive|dr|lane|ln|way|highway|hwy|"
                        r"square|sq|plaza|parkway|pkwy)\b\.?", re.I)
_CJK_ADDR = re.compile(r"[\u4e00-\u9fff]{1,}[\u8def\u8857\u9053\u5340\u533a\u865f\u53f7\u6a13\u697c\u5e02\u7e23\u53bf]")
_GREEK_ADDR = re.compile(r"\b(?:οδ[όο]ς|οδ\.|λεωφ(?:όρος|\.)?|πλατεία|τ\.?κ\.?)\b", re.I)
_GREEK_STREET_NUM = re.compile(r"[\u0370-\u03ff]{4,}[^\n\d]{0,25}?\s*\d{1,4}\b")     # ΒΡΥΟΥΛΩΝ 125
_CITIES = """new york|los angeles|chicago|houston|phoenix|philadelphia|san antonio|san diego|dallas|san jose|
austin|jacksonville|fort worth|columbus|charlotte|san francisco|indianapolis|seattle|denver|washington|boston|
el paso|nashville|detroit|oklahoma city|portland|las vegas|memphis|louisville|baltimore|milwaukee|albuquerque|
tucson|fresno|sacramento|kansas city|atlanta|miami|omaha|raleigh|minneapolis|tulsa|cleveland|new orleans|
tampa|honolulu|orlando|london|manchester|birmingham|glasgow|edinburgh|paris|lyon|marseille|berlin|hamburg|
munich|m\u00fcnchen|cologne|k\u00f6ln|frankfurt|stuttgart|d\u00fcsseldorf|dortmund|essen|leipzig|bremen|
dresden|hannover|n\u00fcrnberg|duisburg|bochum|wuppertal|bielefeld|bonn|m\u00fcnster|karlsruhe|mannheim|
augsburg|wiesbaden|madrid|barcelona|rome|milan|athens|thessaloniki|vienna|zurich|geneva|amsterdam|
rotterdam|brussels|hong kong|kowloon|singapore|tokyo|osaka|seoul|beijing|shanghai|shenzhen|toronto|
vancouver|montreal|sydney|melbourne|dubai|mumbai|delhi|bangalore|vadodara|ahmedabad|athina|piraeus""".replace("\n", "").split("|")

try:
    from rapidfuzz import fuzz as _fuzz
except ImportError:          # fuzzy city matching is optional
    _fuzz = None


def tidy_address(t: str) -> str:
    """OCR often glues words together: "SanFrancisco,CA94109" -> "San Francisco, CA 94109"."""
    t = re.sub(r"(?<=[a-z]{3})(?=[A-Z][a-z]{2})", " ", t)       # SanFrancisco
    t = re.sub(r"(?<=\d)(?=[A-Z][a-z]{2})", " ", t)             # 1765California
    t = re.sub(r"(?<=[A-Z]{2})(?=\d{5}\b)", " ", t)            # CA94109
    t = re.sub(r"(?<=\d{5})(?=[A-Z][a-z]{2})", " ", t)          # 04109Leipzig
    t = re.sub(r"\s+,", ",", re.sub(r",(?=\S)", ", ", t))
    return re.sub(r"\s{2,}", " ", t).strip()


def _street(t: str) -> bool:
    return bool(_STREET_NUM_FIRST.search(t) or _STREET_NUM_LAST.search(t))


def _post(t: str) -> bool:
    return bool(_POST_US.search(t) or _POST_EU.search(t))


def _fuzzy_city(t: str) -> bool:
    """a word (or word pair) of the line is within a typo or two of a known city name."""
    if _fuzz is None:
        return False
    words = re.findall(r"[^\W\d_]{4,}", t.lower())
    grams = words + [f"{a} {b}" for a, b in zip(words, words[1:])]
    return any(_fuzz.ratio(g, c) >= 88 for g in grams for c in _CITIES)


def address_signals(t: str) -> dict:
    """what kind of address evidence does this line hold?"""
    greek_street = bool(_GREEK_STREET_NUM.search(t)) and not amounts_in(t) and not date_candidates(t, False)
    return {"street": _street(t) or greek_street, "post": _post(t),
            "city_st": bool(_CITY_ST.search(t)) and bool(re.search(r"[A-Za-z]{3}", t)),
            "road": bool(_ROAD_NAME.search(t)),
            "cjk_greek": bool(_CJK_ADDR.search(t) or _GREEK_ADDR.search(t)),
            "city": _fuzzy_city(t)}


def _addr_strength(sig: dict) -> float:
    if sig["street"] or sig["post"] or sig["city_st"]:
        return 1.0
    return 0.5 if (sig["road"] or sig["cjk_greek"] or sig["city"]) else 0.0


def find_address(lines: list[Line], company_idx: list[int] | None = None) -> dict:
    skip = set(company_idx or [])
    # the header block ends at the first price line (items start there)
    end = min(len(lines), 22)
    for i in range(1, end):
        t = lines[i].text
        if amounts_in(t) and not (_street(t) or _post(t)):
            end = i
            break
    sig = {}
    for i in range(end):
        t = lines[i].text
        if i in skip and not (_street(t) or _post(t)):
            continue                                       # the company name line is not the address
        if _PHONE.search(t) and not (_street(t) or _post(t)):
            continue
        s = address_signals(t)
        if _addr_strength(s) and not (_GENERIC.search(t) and not (s["street"] or s["post"])):
            sig[i] = s
    if not sig:
        return _empty()

    strong = [i for i, s in sig.items() if _addr_strength(s) == 1.0]
    seed = strong[0] if strong else min(sig)
    street = [i for i in sig if sig[i]["street"]]
    post = [i for i in sig if sig[i]["post"] or sig[i]["city_st"]]
    if street and post:                                    # street + postcode / "City, ST" close together
        s = street[0]
        after = [p for p in post if p >= s]
        p = after[0] if after else post[0]
        if abs(p - s) <= 3:
            idx = list(range(min(s, p), max(s, p) + 1))
            kind, completeness, note = "street+post", 1.0, []
        else:
            idx, kind, completeness, note = [s], "street", 0.65, ["street found, no postcode next to it"]
    elif street:
        idx, kind, completeness, note = [street[0]], "street", 0.65, ["street found, no postcode"]
    elif post:
        idx, kind, completeness, note = [post[0]], "post", 0.55, ["postcode/city only, no street"]
    else:
        idx, kind, completeness, note = [seed], "weak", 0.5, ["street name / city only, no number or postcode"]

    # neighbours that also look like address lines extend the block (max 4 lines)
    block = set(idx)
    for step in (1, -1):
        j = max(idx) + 1 if step == 1 else min(idx) - 1
        while 0 <= j < end and j in sig and len(block) < 4:
            block.add(j)
            j += step
    if block - set(idx):
        note.append("neighbouring address lines added")
        if kind == "street" and any(sig[j]["post"] or sig[j]["city_st"] or sig[j]["city"] for j in block):
            completeness = 0.85
    idx = sorted(block)
    if kind == "weak" and any(sig[i]["road"] and sig[i]["city"] for i in idx):
        completeness = 0.6
    conf = sum(lines[i].conf for i in idx) / len(idx) / 100 * completeness * 0.95
    return _res(tidy_address(", ".join(lines[i].text for i in idx)), conf, [lines[i].text for i in idx], note)


# ------------------------------------------------------------------ COMPANY
_GENERIC = re.compile(
    r"receipt|rechnung|invoice|kassenbon|beleg|quittung|welcome|willkommen|thank|danke|"
    r"\btel\b|telefon|\bfax\b|\bust|st\.?\s*nr|\btax\b|datum|\bdate\b|\btable\b|tisch|purchase|"
    r"\bsale\b|customer|duplicate|\bcopy\b|\border\b|server|cashier|kellner|"
    r"\u03b1\u03c0\u03bf\u03b4\u03b5\u03b9\u03be\u03b7|\u03c6\u03bf\u03c1\u03bf\u03bb\u03bf\u03b3\u03b9\u03ba\u03b7|"
    r"restaurant\s*&|\*{2,}|www\.|@|^\W+$", re.I)
_PHONE = re.compile(r"\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}|\d{3,}[\s-]\d{2,}")
_LEGAL = re.compile(r"\b(gmbh|kg|ag|inc|llc|ltd|co\.?|corp|s\.?a\.?|e\.?k\.?)\b", re.I)
_STREET_WORD = re.compile(r"\b(road|rd|street|st|ave|avenue|blvd|strasse|stra\u00dfe|platz)\b", re.I)


def _name_ok(t: str) -> bool:
    letters = sum(ch.isalpha() for ch in t)
    nonspace = len(re.sub(r"\s", "", t))
    if len(t) < 3 or nonspace == 0 or letters / nonspace < 0.6:
        return False
    if _GENERIC.search(t) or _PHONE.search(t) or amounts_in(t) or date_candidates(t, False):
        return False
    return not (_street(t) or _post(t))


def find_company(lines: list[Line]) -> dict:
    head = lines[:8]
    heights = [l.h for l in lines if l.h]
    med_h = median(heights) if heights else None
    cands = []
    for i, ln in enumerate(head):
        if not _name_ok(ln.text):
            continue
        score = 1.0 - 0.12 * i
        if med_h and ln.h and ln.h >= 1.2 * med_h:
            score += 0.15
        if _LEGAL.search(ln.text):
            score += 0.1
        cands.append((score, i))
    if not cands:
        return _empty()
    cands.sort(reverse=True)
    _, j = cands[0]
    idx = [j]
    if j + 1 < len(head):                         # two-line brand: "WHOLE FOODS" / "MARKET"
        a, b = head[j], head[j + 1]
        if (_name_ok(b.text) and a.text.isupper() and b.text.isupper()
                and not _STREET_WORD.search(b.text) and len(b.text.split()) <= 2
                and not any(ch.isdigit() for ch in b.text)
                and (not (a.h and b.h) or 0.7 <= b.h / a.h <= 1.4)):
            idx.append(j + 1)
    text = " ".join(head[i].text for i in idx)
    pos_factor = {0: 1.0, 1: 0.9, 2: 0.8}.get(j, 0.65)
    alpha = sum(ch.isalpha() for ch in text) / max(1, len(re.sub(r"\s", "", text)))
    conf = sum(head[i].conf for i in idx) / len(idx) / 100 * pos_factor * (1.0 if alpha >= 0.85 else 0.8) * 0.92
    notes = []
    if len(cands) > 1 and cands[0][0] - cands[1][0] < 0.15:
        conf *= 0.85
        notes.append("another line could also be the name")
    return _res(text, conf, [head[i].text for i in idx], notes)


# ------------------------------------------------------------------ public
def extract_fields(records: list[dict] | list[Line]) -> dict:
    lines = [r if isinstance(r, Line) else Line.from_record(r) for r in records]
    lines = [l for l in lines if l.text]
    company = find_company(lines)
    cidx = [i for i, l in enumerate(lines[:8]) if l.text in company.get("evidence", [])]
    return {"company": company, "date": find_date(lines),
            "address": find_address(lines, cidx), "total": find_total(lines)}
