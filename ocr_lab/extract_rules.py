"""
Receipt field extraction, approach A: RULES + LAYOUT on OCR lines.

Input : OCR lines  [{"text": str, "confidence": 0-100 | None, "bbox": [x, y, w, h] | None}, ...]
        in reading order (top -> bottom), exactly what result.json["regions"] holds.
Output: {"company"|"date"|"address"|"total": {"value", "confidence" 0-1, "evidence", "notes"}}

A value that cannot be found is returned as value=None, confidence=0.0 (never guessed).
Confidence = OCR confidence of the lines used  x  how strong the rule match was
             x  cross-checks (repeated value, subtotal <= total, conflicting candidates ...).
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


# ------------------------------------------------------------------ TOTAL
_AMT = re.compile(r"(?<![\d.,])(?:\d{1,3}(?:[.,]\d{3})+[.,]\d{2}|\d+[.,]\d{1,2}|(?<=\$)\d+)(?!\d)")
_T3 = re.compile(r"grand\s*total|total\s*due|amount\s*due|balance\s*due|rechnungsbetrag|"
                 r"gesamtbetrag|endbetrag|zu\s*zahlen|總金額|总金额|總計|总计", re.I)
_T2 = re.compile(r"total(?:e|al)?|summe|合計|合计|συνολο|σύνολο", re.I)
_T1 = re.compile(r"betrag|amount", re.I)
_NOT_TOTAL = re.compile(r"sub\s*-?\s*total|zwischensumme|net\s*sales|netto|mwst|ust\b|tax|steuer|"
                        r"items?|artikel|anzahl|discount|saving|saved|rabatt|tip\b|trinkgeld", re.I)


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
    for m in _AMT.finditer(text):
        v = parse_amount(m.group(0))
        if v is not None:
            out.append(v)
    return out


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
        m = (_T3 if tier == 3 else _T2 if tier == 2 else _T1).search(t)
        amts = amounts_in(t[m.end():]) or amounts_in(t)
        conf = ln.conf
        if not amts and i + 1 < len(lines):                 # amount printed on the next line
            nxt = lines[i + 1]
            if len(nxt.text.split()) <= 2 and not _NOT_TOTAL.search(nxt.text):
                amts = amounts_in(nxt.text)
                conf = (ln.conf + nxt.conf) / 2 * 0.95
        if amts:
            cands.append((tier, i, amts[-1], conf))
    if not cands:
        # last resort: biggest amount in the lower part of the page -> low confidence
        pool = [(v, ln.conf) for ln in lines[len(lines) // 3:] for v in amounts_in(ln.text)]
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
    return _res(value, conf, [lines[h[1]].text for h in hits], notes)


# ------------------------------------------------------------------ DATE
_MONTHS = {m: i for i, m in enumerate(
    "jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}
_D_NUM = re.compile(r"(?<!\d)(\d{1,2})([./-])(\d{1,2})\2(?:(20\d{2})|(\d{2})(?!\d))")
_D_ISO = re.compile(r"(?<!\d)(20\d{2})[./-](\d{1,2})[./-](\d{1,2})(?!\d)")
_D_TXT1 = re.compile(r"(?<!\d)(\d{1,2})\s*(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?,?\s*(20\d{2})", re.I)
_D_TXT2 = re.compile(r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s*(\d{1,2}),?\s*(20\d{2})", re.I)
_DATE_KW = re.compile(r"date|datum|rechnungsdatum|zeit|time|fecha|data", re.I)
_DATE_SKIP = re.compile(r"valid|g[üu]ltig|expir|exp\.|until|\bbis\b|ablauf|best before", re.I)
_US_ZIP = re.compile(r"\b[A-Z]{2}\s*\d{5}\b")
_EURO = re.compile(r"\u20ac|\beur\b|\beuro\b", re.I)


def _valid(y: int, m: int, d: int) -> str | None:
    try:
        if 1995 <= y <= date.today().year:          # a receipt cannot be from the future
            return date(y, m, d).isoformat()
    except ValueError:
        pass
    return None


def date_candidates(text: str, us_hint: bool) -> list[tuple[str, str | None]]:
    """-> [(iso, alternative_iso_if_day/month_order_is_ambiguous)]"""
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
        if iso and a <= 12 and b <= 12 and a != b and sep != ".":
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


def has_us_hint(lines: list[Line]) -> bool:
    blob = " ".join(l.text for l in lines)
    if _US_ZIP.search(blob):
        return True
    return "$" in blob and not _EURO.search(blob)       # a stray "$" on a euro receipt is not a US hint


def find_date(lines: list[Line]) -> dict:
    us = has_us_hint(lines)
    cands = []       # (iso, alt, idx, conf, has_kw, skipped)
    for i, ln in enumerate(lines):
        for iso, alt in date_candidates(ln.text, us):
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
    conf = (sum(h[3] for h in hits) / len(hits)) / 100 * (0.97 if (kw or len(hits) >= 2) else 0.9)
    notes = []
    if len(hits) >= 2:
        notes.append("date printed more than once")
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
_POST_US = re.compile(r"\b[A-Z]{2}\s*\d{5}(?:-\d{4})?\b")
_POST_EU = re.compile(r"(?<![\d-])\d{5}(?=\s*[A-Z\u00c4\u00d6\u00dc][a-z\u00e4\u00f6\u00fc\u00df]{2,})")


def _street(t: str) -> bool:
    return bool(_STREET_NUM_FIRST.search(t) or _STREET_NUM_LAST.search(t))


def _post(t: str) -> bool:
    return bool(_POST_US.search(t) or _POST_EU.search(t))


def find_address(lines: list[Line]) -> dict:
    head = lines[:18]
    st = [i for i, l in enumerate(head) if _street(l.text)]
    po = [i for i, l in enumerate(head) if _post(l.text)]
    if not st and not po:
        return _empty()
    if st and po:
        s = st[0]
        after = [p for p in po if p >= s]
        p = after[0] if after else po[0]
        if abs(p - s) > 3:                       # unrelated lines -> take the street alone
            idx, completeness, note = [s], 0.65, ["street found, no postcode next to it"]
        else:
            idx, completeness, note = list(range(min(s, p), max(s, p) + 1)), 1.0, []
    elif st:
        idx, completeness, note = [st[0]], 0.65, ["street found, no postcode"]
    else:
        idx, completeness, note = [po[0]], 0.55, ["postcode/city only, no street"]
    conf = sum(head[i].conf for i in idx) / len(idx) / 100 * completeness * 0.95
    return _res(", ".join(head[i].text for i in idx), conf, [head[i].text for i in idx], note)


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
    return {"company": find_company(lines), "date": find_date(lines),
            "address": find_address(lines), "total": find_total(lines)}
