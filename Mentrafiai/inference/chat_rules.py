"""Deterministic rules serve.py applies before (and after) Network 3.

Pure functions with no model or database, so they can be tested on their own.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

_SMALL_TALK = re.compile(
    r"^\s*(hi+|hello|hey|namaste|namaskar|good (?:morning|afternoon|evening)|thank you|thanks|dhanyavad)\b", re.I)
_FILLER = re.compile(r"\b(there|mentrafi|ai|ji|so much|a lot|very much|sir|madam)\b|[^a-z]+", re.I)


def small_talk_reply(query: str, name: Optional[str] = None) -> Optional[str]:
    """Fixed reply for a greeting or thanks. Network 3 has nothing verified to say to these."""
    match = _SMALL_TALK.match(query)
    if not match:
        return None
    rest = query[match.end():].lower()
    who = f", {name}" if name else ""
    if re.search(r"\bsip\b", rest) and re.search(r"\b(shuru|start)\b", rest) and not re.search(r"\d", rest):
        return (f"Namaste{who}! To start a SIP, tell me the monthly amount, how many years you want to invest, "
                "and your risk appetite (low, moderate or high).")
    if _FILLER.sub("", rest):
        return None  # a real question that merely opens with a greeting
    if match.group(1).lower().startswith(("thank", "dhanyavad")):
        return f"You're welcome{who}! Ask me any time about SIPs, funds or tax on your investments."
    return (f"Hello{who}! I am MentraFi's mutual fund assistant. I can calculate a SIP or lump sum, "
            "look up a fund's NAV, explain mutual fund terms, or suggest a portfolio for your budget and horizon.")


_RISK_PATTERNS = (
    ("conservative", r"\b(low[- ]risk|conservative|risk[- ]averse|no risk|safe(?:ty)?|capital protection)\b"),
    ("aggressive", r"\b(high[- ]risk|aggressive)\b"),
    ("moderate", r"\b(moderate|medium[- ]risk)\b"),
)


def stated_risk(query: str, history: Optional[List[Dict[str, Any]]] = None) -> Optional[str]:
    """Risk level the user typed, newest message first. It overrides the saved profile."""
    said = [query] + [t.get("content", "") for t in reversed(history or []) if t.get("role") == "user"]
    for text in said:
        for risk, pattern in _RISK_PATTERNS:
            if re.search(pattern, text, re.I):
                return risk
    return None


def nav_lookup_name(query: str) -> Optional[str]:
    """Scheme name asked about in "what is the NAV of X?", else None."""
    match = re.search(r"\bnav (?:of|for) (.+?)\s*[?.!]*\s*$", query, re.I)
    if not match:
        return None
    name = re.sub(r"^(?:the|a|an)\s+", "", match.group(1).strip(), flags=re.I)
    # "NAV of a mutual fund" asks what NAV is, not for one scheme's price.
    if re.fullmatch(r"(?:mutual )?funds?|(?:mutual )?fund scheme|scheme|etf", name, re.I):
        return None
    return name


def is_tax_question(query: str) -> bool:
    """A general "how are gains taxed?" question (one with amounts goes to the calculator)."""
    low = query.lower()
    return (bool(re.search(r"\b(tax|taxed|taxation|ltcg|stcg)\b", low))
            and bool(re.search(r"\b(gains?|taxed|taxation|redeem\w*|redemption|ltcg|stcg|calculated|charged|levied)\b"
                               r"|\btax on (?:my )?(?:equity|debt|hybrid|mutual)", low))
            and not re.search(r"\b(elss|80c)\b|\d{3,}|\blakh|\bcrore", low))


def asks_about_total(query: str) -> bool:
    """True when the message's amount is a lump sum or target, not a monthly instalment."""
    return bool(re.search(r"\b(lump ?sum|one[- ]time|reach|target|corpus|accumulate|how much (?:monthly )?sip)\b",
                          query, re.I))


_YEARS = re.compile(r"\b(\d+)\s*-?\s*(?:years?|yrs?)\b", re.I)


def follow_up_query(query: str, history: Optional[List[Dict[str, Any]]]) -> Optional[str]:
    """Rewrite "what about for 20 years?" into the previous question with the new horizon."""
    years = _YEARS.search(query)
    if not (years and re.match(r"\s*(?:and\b|what about|how about|what if|same\b|for\b)", query, re.I)):
        return None
    if re.search(r"\d", query[:years.start()] + query[years.end():]):
        return None  # it carries its own numbers, so it stands alone
    for turn in reversed(history or []):
        previous = turn.get("content", "")
        if turn.get("role") == "user" and _YEARS.search(previous):
            return _YEARS.sub(f"{years.group(1)} years", previous)
    return None


def trim_unfinished(text: str) -> str:
    """Drop a last sentence the token limit cut off, without splitting "Rs 1.25" or "Rs. 500"."""
    ends = [m.end() for m in re.finditer(r"(?<!\bRs)[.!?](?=\s)|(?<!\d)[.!?]$", text)]
    return text[:ends[-1]] if ends else text
