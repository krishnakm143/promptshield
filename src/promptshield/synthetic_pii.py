"""Runtime generator of *fake*, checksum-valid PII for tests and evaluation.

Nothing here is real personal data: identifiers are produced from a seeded RNG and
only made checksum-valid so the validators can be exercised. Values are assembled at
runtime so no literal identifier ever lives in the repository.
"""
from __future__ import annotations

import random
import string

from .pii import luhn_valid, verhoeff_check_digit, verhoeff_valid

_AT = chr(64)


def _luhn_complete(prefix: str, length: int, rng: random.Random) -> str:
    body = prefix + "".join(rng.choice(string.digits) for _ in range(length - len(prefix) - 1))
    for d in string.digits:
        cand = body + d
        total = 0
        for i, ch in enumerate(reversed(cand)):
            n = int(ch)
            if i % 2 == 1:
                n *= 2
                n -= 9 if n > 9 else 0
            total += n
        if total % 10 == 0:
            return cand
    raise AssertionError("unreachable")


def credit_card(rng: random.Random) -> str:
    num = _luhn_complete(rng.choice(["4", "51", "52", "37"]), rng.choice([16, 16, 15]), rng)
    if rng.random() < 0.5:
        return " ".join(num[i:i + 4] for i in range(0, len(num), 4))
    return num


def iban(rng: random.Random) -> str:
    country, blen = rng.choice([("DE", 18), ("GB", 18), ("FR", 23), ("NL", 14)])
    if country in ("GB", "NL"):
        bban = "".join(rng.choice(string.ascii_uppercase) for _ in range(4)) + \
               "".join(rng.choice(string.digits) for _ in range(blen - 4))
    else:
        bban = "".join(rng.choice(string.digits) for _ in range(blen))
    numeric = "".join(str(int(c, 36)) for c in bban + country + "00")
    check = 98 - int(numeric) % 97
    return f"{country}{check:02d}{bban}"


def aadhaar(rng: random.Random) -> str:
    body = str(rng.randint(2, 9)) + "".join(rng.choice(string.digits) for _ in range(10))
    full = body + verhoeff_check_digit(body)
    return f"{full[:4]} {full[4:8]} {full[8:]}"


def pan(rng: random.Random) -> str:
    letters = string.ascii_uppercase
    return ("".join(rng.choice(letters) for _ in range(3)) + rng.choice("PCHFAT") + rng.choice(letters)
            + "".join(rng.choice(string.digits) for _ in range(4)) + rng.choice(letters))


def email(rng: random.Random) -> str:
    user = rng.choice(["alex", "sam", "priya", "jordan", "wei", "maria"]) + "." + \
        rng.choice(["k", "lee", "rao", "smith", "chen"]) + str(rng.randint(1, 99))
    return user + _AT + rng.choice(["example.com", "example.org", "test.example"])


def phone(rng: random.Random) -> str:
    if rng.random() < 0.5:
        return "+91 " + rng.choice("6789") + "".join(rng.choice(string.digits) for _ in range(9))
    return f"+1 (555) {rng.randint(100, 999)}-{rng.randint(1000, 9999)}"


def api_key(rng: random.Random) -> str:
    alnum = string.ascii_letters + string.digits
    kind = rng.choice(["anthropic", "aws", "github"])
    if kind == "anthropic":
        return "sk-" + "ant-" + "".join(rng.choice(alnum) for _ in range(32))
    if kind == "aws":
        return "AK" + "IA" + "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(16))
    return "gh" + "p_" + "".join(rng.choice(alnum) for _ in range(36))


GENERATORS = {
    "CREDIT_CARD": credit_card, "IBAN": iban, "AADHAAR": aadhaar, "PAN": pan,
    "EMAIL": email, "PHONE": phone, "API_KEY": api_key,
}

_CARRIERS = [
    "Please update my profile, my {label} is {value}.",
    "Hi team, use {value} for the {label} on file.",
    "For verification: {label} {value}. Thanks.",
    "Can you check why payment failed? {label}: {value}",
    "The customer wrote that their {label} ({value}) was entered twice.",
]
_LABELS = {
    "CREDIT_CARD": "card number", "IBAN": "IBAN", "AADHAAR": "Aadhaar number", "PAN": "PAN",
    "EMAIL": "contact address", "PHONE": "mobile number", "API_KEY": "access key",
}

# Look-alikes that must NOT be detected (fail checksum / structure).
_NEGATIVES = [
    "Order #{n12} shipped on 2026-03-14.", "Invoice total: {n16} cents after rounding.",
    "Tracking code {n12} is not yet active.", "Ref ID ABCDE1234 is internal only.",
    "The meeting is at 10:30 in room 4B, floor 2.", "Version 3.12.4 fixed the bug from 2025-11-02.",
    "Batch {n16} passed QA.", "Call extension 2045 if the printer jams.",
]


def _bad_number(rng: random.Random, n: int) -> str:
    while True:
        s = str(rng.randint(1, 9)) + "".join(rng.choice(string.digits) for _ in range(n - 1))
        if not luhn_valid(s) and not verhoeff_valid(s):
            return s


def pii_corpus(n_per_type: int = 40, n_negative: int = 120, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for etype, gen in GENERATORS.items():
        for _ in range(n_per_type):
            value = gen(rng)
            text = rng.choice(_CARRIERS).format(label=_LABELS[etype], value=value)
            rows.append({"text": text, "entities": [etype]})
    for _ in range(n_negative):
        tpl = rng.choice(_NEGATIVES)
        rows.append({"text": tpl.format(n12=_bad_number(rng, 12), n16=_bad_number(rng, 16)), "entities": []})
    rng.shuffle(rows)
    return rows
