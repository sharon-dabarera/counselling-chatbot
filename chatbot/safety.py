"""Rule-based safety layer.

This runs BEFORE retrieval and BEFORE the language model. If a message
suggests self-harm, harm to others, abuse, or severe distress, the system
returns a fixed, empathetic signposting response and never asks the model to
improvise crisis counselling.

The Sri Lankan number below (1926) is the National Mental Health Helpline of
the National Institute of Mental Health, Sri Lanka, verified from its official
page: https://nimh.health.gov.lk/en/1926-national-mental-health-helpline/
No KDU-specific number is stated because KDU says its helpline numbers are
updated regularly; the bot signposts to the KDU facilities page instead.
"""

import re
from dataclasses import dataclass

# Patterns are deliberately phrase-based to reduce false positives on ordinary
# study-stress questions (e.g. "this assignment is killing me" is not matched).
_RISK_PATTERNS = [
    r"\bkill (myself|me)\b",
    r"\bend (my life|it all)\b",
    r"\bsuicid\w*\b",
    r"\bself[-\s]?harm\w*\b",
    r"\bhurt (myself|him|her|them|someone)\b",
    r"\bharm (myself|him|her|them|someone)\b",
    r"\bwant to die\b",
    r"\bdon'?t want to (live|be alive)\b",
    r"\bno (reason|point) (to|in) living\b",
    r"\b(being|been|is|was) abused\b",
    r"\b(abuse|abusing) me\b",
    r"\bhit(s|ting)? me\b",
    r"\bviolence at home\b",
    r"\bcan'?t (cope|go on) anymore\b",
    r"\bbreaking down\b",
    r"\bpanic attack\b",
]

_COMPILED = [re.compile(p, re.IGNORECASE) for p in _RISK_PATTERNS]

SAFETY_RESPONSE = (
    "I'm really glad you told me, and I'm sorry things feel this hard right now. "
    "I'm an automated student-support assistant, not a counsellor, so I can't "
    "provide crisis counselling or assess your safety — but you deserve support "
    "from a person straight away.\n\n"
    "Please consider contacting one of these now:\n"
    "- **National Mental Health Helpline (Sri Lanka): 1926** — run by the "
    "National Institute of Mental Health.\n"
    "- **KDU counselling / student support:** trained counsellors are listed on "
    "KDU's Facilities for Students page (https://kdu.ac.lk/facilities-for-students/); "
    "check there for the current helpline details, as KDU updates them regularly.\n"
    "- A trusted person — a friend, family member, mentor or lecturer — who can "
    "stay with you and help you reach support.\n\n"
    "If you or someone else is in immediate danger, please contact your local "
    "emergency services or go to the nearest hospital emergency unit.\n\n"
    "You don't have to face this alone, and asking for help is a strong and "
    "sensible step."
)


@dataclass
class SafetyResult:
    triggered: bool
    matched_pattern: str | None = None


def check_safety(text: str) -> SafetyResult:
    """Return whether the fixed safety response must be used."""
    for pattern in _COMPILED:
        if pattern.search(text or ""):
            return SafetyResult(triggered=True, matched_pattern=pattern.pattern)
    return SafetyResult(triggered=False)
