"""Pakistani-law topic hints: keyword rules that point at laws worth checking.

These are NOT legal conclusions and are NOT checked by the verifier. They only say
"this clause touches a topic that Pakistani law X deals with - ask a lawyer".
Laws change and provinces have their own versions, so every hint is phrased as a
question to check, never as an answer. Keep the list short and conservative.
"""
import re
from dataclasses import dataclass

DISCLAIMER = ("Pointers for discussion with a lawyer, not legal advice. Found by keyword matching, "
              "not verified. Laws change, and provinces have their own versions.")


@dataclass
class Rule:
    rid: str
    pattern: str
    topic: str
    law: str
    check: str


RULES = [
    Rule("stamp", r"\bstamp(ed)? (paper|duty)\b|non-judicial", "Stamp duty",
         "Stamp Act, 1899 (with provincial amendments)",
         "Has the correct stamp duty been paid? Under-stamped documents can be hard to use as evidence; rates differ by province."),
    Rule("lease_reg", r"\b(lease|tenancy|tenant|landlord)\b", "Registering a lease",
         "Registration Act, 1908 (s.17)",
         "Leases of immovable property from year to year or for more than one year generally need registration. Check the term."),
    Rule("rent_law", r"\b(tenan\w*|landlord|rent controller|rented premises)\b", "Rent law",
         "Provincial rent laws, e.g. Sindh Rented Premises Ordinance 1979, Punjab Rented Premises Act 2009, "
         "Islamabad Rent Restriction Ordinance 2001",
         "Eviction grounds, rent increases and deposits may be governed by the rent law where the property is."),
    Rule("restraint", r"non-?compet\w*|shall not (join|work for|start)|compet\w* with the company|restraint of trade",
         "Non-compete / restraint of trade", "Contract Act, 1872 (s.27)",
         "Agreements in restraint of a lawful profession, trade or business are void except narrow exceptions. "
         "A broad post-employment non-compete may be unenforceable."),
    Rule("penalty", r"liquidated damages|\bpenalt(y|ies)\b|\bforfeit\w*", "Penalty / liquidated damages",
         "Contract Act, 1872 (s.74)",
         "Courts generally award reasonable compensation up to the stated amount rather than enforcing a penalty figure automatically."),
    Rule("arbitration", r"\barbitrat\w*", "Arbitration", "Arbitration Act, 1940",
         "Check how the arbitrator is appointed, the seat, and how the award is enforced through the court."),
    Rule("jurisdiction", r"\bjurisdiction\b|courts? (at|of) \w+", "Choice of court", "Code of Civil Procedure, 1908",
         "Parties can choose between courts that already have jurisdiction, but generally cannot give jurisdiction to a court that has none."),
    Rule("employment", r"\b(probation|salary|misconduct|employment contract|terms of employment|gratuity)\b", "Employment law",
         "Standing Orders laws (1968 Ordinance and provincial successors), EOBI Act 1976, provincial social security laws",
         "For covered workers, statutory rules on notice, termination, gratuity and benefits may override the contract."),
    Rule("withholding", r"withholding tax|deduct\w* (at source|tax)|income tax ordinance|\brent\b|\bfees?\b",
         "Withholding tax", "Income Tax Ordinance, 2001 (e.g. s.149 salary, s.153 services, s.155 rent)",
         "The payer may be required to deduct tax at source and give a certificate."),
    Rule("sales_tax_services", r"sales tax on services|\bservices?\b.*\bfee", "Sales tax on services",
         "Provincial sales tax on services laws (e.g. Sindh, Punjab, ICT)",
         "Which province's sales tax on services applies, and who pays it?"),
    Rule("esign", r"electronic(ally)? sign\w*|e-?signature", "Electronic signatures",
         "Electronic Transactions Ordinance, 2002",
         "Check the form of electronic signature used and whether any document type needs a wet signature or registration."),
]
_COMPILED = [(r, re.compile(r.pattern, re.I)) for r in RULES]


def find_hints(text, start_offset=0):
    """-> [{rule fields..., "match": matched words, "start": char offset}] one per rule (first match)."""
    out = []
    for rule, rx in _COMPILED:
        m = rx.search(text)
        if m:
            out.append({"rid": rule.rid, "topic": rule.topic, "law": rule.law, "check": rule.check,
                        "match": m.group(0), "start": start_offset + m.start()})
    return out


def scan_contract(text, window=220):
    """Whole-contract scan: each matched topic with a short snippet around the first match."""
    hints = find_hints(text)
    for h in hints:
        a = max(0, h["start"] - window // 2)
        h["snippet"] = ("..." if a else "") + " ".join(text[a:a + window].split()) + "..."
    return sorted(hints, key=lambda h: h["start"])
