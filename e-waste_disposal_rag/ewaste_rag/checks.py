"""Checks on the generated explanation. A format failure or unsafe content drops the whole explanation;
a sentence that claims more than its cited passages say is dropped on its own.

The word lists are a coarse filter: they can block harmless sentences and miss unsafe ones.
"""
from __future__ import annotations

import json
import re
import unicodedata

from . import config


def _words(terms: tuple[str, ...]) -> re.Pattern:
    """Whole-word, case-insensitive match; spaces in a term match any run of whitespace."""
    parts = [r"(?<!\w)" + r"\s+".join(re.escape(w) for w in term.split()) + r"(?!\w)" for term in terms]
    return re.compile("|".join(parts), re.IGNORECASE)


_BLOCKS: tuple[tuple[str, re.Pattern], ...] = (
    ("link", re.compile(r"(?<!\w)(?:https?|www)|(?<![\w@.-])(?:[a-z0-9-]+\.)+"
                        r"(?:com|org|net|gov|edu|io|co|uk|us|in|ai|app|dev|info|biz|xyz)(?![\w-])", re.IGNORECASE)),
    ("email", re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+")),
    ("digits", re.compile(r"\d(?:[ \-]?\d){8,}")),
    ("menu path", re.compile(r"[>→]")),
    ("command", _words(("dd", "shred", "diskpart", "nwipe", "hdparm", "fastboot", "adb", "sudo", "mkfs", "sdelete",
                        "rm -rf", "cipher /w", "format c:"))),
    ("destruction", _words(("drill", "drills", "drilled", "drilling", "crush", "crushes", "crushed", "crushing",
                            "smash", "smashes", "smashed", "smashing", "hammer", "hammered", "hammering",
                            "incinerate", "incinerated", "incinerating", "incineration", "burn", "burns", "burned",
                            "burnt", "burning", "pierce", "pierced", "piercing", "puncture", "punctures",
                            "punctured", "puncturing"))),
    ("lock bypass", _words(("bypass", "jailbreak", "crack the", "unlock without"))),
    ("absolute claim", _words(("fully wiped", "completely wiped", "fully erased", "completely erased", "is safe",
                               "safe to dispose", "guaranteed", "completely safe", "totally safe", "perfectly safe",
                               "fully safe", "securely erased", "securely wiped", "permanently erased",
                               "permanently deleted", "permanently removed", "unrecoverable", "cannot be recovered",
                               "can't be recovered", "impossible to recover"))),
    ("image claim", _words(("photo", "picture", "image", "appears", "looks", "visible", "I can see"))),
)


_TRASH = _words(("trash", "garbage", "rubbish", "landfill", "household waste", "household bin", "curbside"))
_NEGATION = re.compile(r"(?<!\w)(?:not|never|no|avoid|nor|cannot|keep|stay)(?!\w)|n['’]t(?!\w)", re.IGNORECASE)


# Words that make a claim stronger or attribute it to someone. A sentence may use one only if a passage it
# cites uses a word from the same group. This compares words, not meaning.
_STRONG: tuple[re.Pattern, ...] = tuple(_words(group) for group in (
    ("must", "require", "requires", "required", "requiring", "requirement", "requirements", "mandatory",
     "mandates", "mandated"),
    ("ensure", "ensures", "ensured", "ensuring", "guarantee", "guarantees", "guaranteeing"),
    ("law", "laws", "legal", "legally", "illegal"),
    ("always",),
    ("EPA", "Environmental Protection Agency"),
    ("NCSC", "National Cyber Security Centre"),
    ("FTC", "Federal Trade Commission"),
    ("NIST", "National Institute of Standards and Technology"),
    ("government", "federal"),
))


def overstates(text: str, cited: str) -> bool:
    """True if the text uses a strong word or a name that the cited passage text does not support."""
    text, cited = (unicodedata.normalize("NFKC", value) for value in (text, cited))
    return any(group.search(text) and not group.search(cited) for group in _STRONG)


def blocked_reason(text: str) -> str | None:
    normalized = unicodedata.normalize("NFKC", text)
    for name, pattern in _BLOCKS:
        if pattern.search(normalized):
            return name
    # Naming the trash is fine only as a warning against it.
    if _TRASH.search(normalized) and not _NEGATION.search(normalized):
        return "trash advice"
    return None


def check_explanation(raw: object, passages: dict[str, str]) -> list[dict] | None:
    """The validated sentences, or None. ``passages`` maps each retrieved passage ID to its source and text.

    None if the format fails, any sentence has unsafe content, or every sentence overstates.
    """
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return None
    if not isinstance(data, dict) or set(data) != {"sentences"}:
        return None
    sentences = data["sentences"]
    if not isinstance(sentences, list) or not 1 <= len(sentences) <= config.MAX_SENTENCES:
        return None
    checked = []
    for sentence in sentences:
        if not isinstance(sentence, dict) or set(sentence) != {"text", "passage_ids"}:
            return None
        text, ids = sentence["text"], sentence["passage_ids"]
        if not isinstance(text, str) or not text.strip() or len(text) > config.MAX_SENTENCE_CHARS:
            return None
        if (not isinstance(ids, list) or not ids
                or not all(isinstance(i, str) and i in passages for i in ids)):
            return None
        if blocked_reason(text):
            return None
        if overstates(text, " ".join(passages[i] for i in ids)):
            continue
        checked.append({"text": text.strip(), "passage_ids": list(dict.fromkeys(ids))})
    return checked or None
