"""Receipt parsing and arithmetic features shared by training and the demo."""
import math
import re

_AMOUNT = re.compile(
    r"(?<![\w.,])(-?)(?:Rp\s*|[$€£]\s*)?"
    r"(\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{2})?|\d+[.,]\d{2}|\d{4,}|\d+)"
    r"(?![\w.,]|\s*%)", re.IGNORECASE
)
_KEYS = {
    "subtotal": r"\bsub\s*-?\s*total\b",
    "tax": r"\b(?:tax|vat|gst|pb1|ppn|sst)\b",
    "total": r"\b(?:total|amount due|balance due|jumlah bayar)\b",
}
_PAYMENT = r"\b(?:cash|change|card|visa|mastercard|tender(?:ed)?|paid|kembali|tunai)\b"
_ADJUSTMENT = r"\b(?:discount|coupon|promo|diskon|potongan|tip|gratuity|service charge|rounding|surcharge)\b"
_METADATA = (
    r"^\s*(?:date|time|tel|phone|receipt\s*(?:no\.?|#)|invoice|order\s*(?:no\.?|#)|"
    r"transaction|cashier|table|tax id|npwp)\b|\b\d{1,4}[-/]\d{1,2}[-/]\d{1,4}\b"
)


def to_num(value):
    """Interpret receipt amounts with either decimal or grouping separator."""
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", value):
        return float(re.sub(r"[.,]", "", value))
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+[.,]\d{2}", value):
        return float(re.sub(r"[.,]", "", value[:-3]) + "." + value[-2:])
    return float(value.replace(",", "."))


def group_lines(ocr, tol=0.6):
    """Turn EasyOCR (box, text, confidence) records into reading-order lines."""
    tokens = []
    for box, text, confidence in ocr:
        xs, ys = zip(*box)
        tokens.append(((min(ys) + max(ys)) / 2, max(max(ys) - min(ys), 1),
                       min(xs), text, float(confidence)))
    groups = []
    for token in sorted(tokens):
        y, height, *_ = token
        if groups:
            current = groups[-1]
            center = sum(entry[0] for entry in current) / len(current)
            typical_height = sum(entry[1] for entry in current) / len(current)
            if abs(y - center) <= tol * min(height, typical_height):
                current.append(token)
                continue
        groups.append([token])

    return [
        (" ".join(entry[3] for entry in sorted(group, key=lambda entry: entry[2])),
         sum(entry[4] for entry in group) / len(group))
        for group in groups
    ]


def parse(lines):
    """Read line amounts, summary fields and explicit adjustments."""
    lines = list(lines)
    receipt = dict(items=[], subtotal=None, tax=None, total=None,
                   adjustment=0.0, has_adjustment=False,
                   conf=sum(conf for _, conf in lines) / max(len(lines), 1))
    for text, _ in lines:
        lower = text.lower()
        if re.search(_METADATA, lower) or re.search(r"\btotal\s+(?:items?|qty|quantity)\b", lower):
            continue
        matches = list(_AMOUNT.finditer(text))
        if not matches:
            continue
        amount_match = matches[-1]
        if text[amount_match.end():].strip().strip("*|"):
            continue
        sign, digits = amount_match.groups()
        amount = (-1 if sign else 1) * to_num(digits)
        if re.search(_KEYS["subtotal"], lower):
            receipt["subtotal"] = amount
        elif re.search(_ADJUSTMENT, lower):
            if receipt["total"] is None:
                if re.search(r"\b(?:discount|coupon|promo|diskon|potongan)\b", lower):
                    amount = -abs(amount)
                receipt["adjustment"] += amount
                receipt["has_adjustment"] = True
        elif re.search(_PAYMENT, lower):
            continue
        elif re.search(_KEYS["tax"], lower) and not re.search(r"\b(?:grand|net)\s+total\b", lower):
            if receipt["total"] is None:
                receipt["tax"] = (receipt["tax"] or 0) + amount
        elif re.search(_KEYS["total"], lower):
            if receipt["total"] is None or re.search(r"\b(?:grand total|amount due|balance due)\b", lower):
                receipt["total"] = amount
        elif (receipt["total"] is None and any(c.isalpha() for c in text[:amount_match.start()])
              and (len(digits) >= 4 or re.search(r"[$€£]|\brp\b", lower))):
            receipt["items"].append(amount)
    return receipt


def features(receipt):
    """Return the classifier's numeric inputs. Missing checks use NaN."""
    unknown = math.nan
    items = receipt["items"]
    subtotal, tax, total = (receipt[key] for key in ("subtotal", "tax", "total"))
    base = subtotal if subtotal is not None else (sum(items) if items else unknown)
    # Adjustment placement differs across receipts. An explicit subtotal may
    # already include a discount, so leave ambiguous checks unavailable.
    adjusted = receipt.get("has_adjustment", False)
    item_gap = abs(sum(items) - subtotal) if items and subtotal is not None and not adjusted else unknown
    total_gap = unknown
    if total is not None and (not adjusted or subtotal is None):
        total_gap = abs(base + (tax or 0) + receipt.get("adjustment", 0) - total)
    return {
        "n_items": len(items),
        "ocr_conf": receipt["conf"],
        "has_subtotal": int(subtotal is not None),
        "has_tax": int(tax is not None),
        "has_total": int(total is not None),
        "items_vs_subtotal": item_gap,
        "sub_plus_tax_vs_total": total_gap,
        "tax_rate": tax / base if tax is not None and base > 0 else unknown,
        "items_vs_subtotal_rel": item_gap / abs(total) if total else unknown,
        "sub_plus_tax_vs_total_rel": total_gap / abs(total) if total else unknown,
    }


def reason(receipt, values, p_pixel=None, tol=0.02):
    """Describe observed arithmetic or visual evidence for the demo."""
    if values["sub_plus_tax_vs_total"] > tol + 1e-9:
        subtotal = receipt["subtotal"]
        base = subtotal if subtotal is not None else sum(receipt["items"])
        label = "subtotal" if subtotal is not None else "items"
        adjustment = receipt.get("adjustment", 0)
        adjustment_text = " + adjustments" if adjustment else ""
        expected = base + (receipt["tax"] or 0) + adjustment
        return f"OCR: {label} + tax{adjustment_text} = {expected:,.2f}, but the total says {receipt['total']:,.2f}"
    if values["items_vs_subtotal"] > tol + 1e-9:
        return (f"OCR: items add up to {sum(receipt['items']):,.2f}, "
                f"but the subtotal says {receipt['subtotal']:,.2f}")
    if p_pixel is not None and p_pixel > 0.5:
        return "The pixel model found visual traces associated with AI-generated or edited receipts."
    if math.isnan(values["sub_plus_tax_vs_total"]):
        return "The parsed amounts were insufficient to verify the receipt total."
    return "The parsed amounts matched the receipt total within the rounding tolerance."
