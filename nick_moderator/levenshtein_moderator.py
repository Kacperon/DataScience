"""Levenshtein distance <= 1 moderator for vulgar nickname detection.

Loads banlists and whitelists from the data/ folder to stay in sync with
training sources and README expectations.

Pipeline:
1. Load language-specific banlists from data/ and manual admin banlist.
2. Normalize nicknames by:
   - lowercasing,
   - removing Polish diacritics,
   - normalizing leet characters from data-driven map,
   - compressing repeated characters,
   - optionally removing separators for aggressive matching.
3. Tokenize the nickname on non-alphanumeric separators to avoid cross-token false positives.
4. Reject exact matches from clean whitelists before applying vulgar matching.
5. Match using:
   - exact whole-nick or near-whole-nick edit distance <= 1,
   - token-level substring matches for short vulgar words only when token length matches,
   - token-level sliding-window edit distance <= 1.
6. If an admin manual ban exists, mark the nick as vulgar immediately.
7. Return structured `ModerationResult` with score, severity, matched words, and note.
"""

from __future__ import annotations

import json
import re
import unicodedata
from enum import Enum
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .config import DATA_DIR, HAMMING_MIN_WORD_LEN, NICK_MAX_LEN
from .data import load_pl_banlist, load_pl_clean_whitelist
from .augment import POPULAR_CHANGES


class FlagSeverity(Enum):
    """Severity levels for admin review."""
    CLEAN = 0
    VULGAR_CERTAIN = 1
    VULGAR_LIKELY = 2
    AMBIGUOUS = 3
    NEEDS_REVIEW = 4


class ModerationResult(NamedTuple):
    """Result of moderation."""
    nick: str
    is_vulgar: int  # 0 = clean, 1 = vulgar
    severity: FlagSeverity
    score: float  # 0.0-1.0
    matched_words: list[str]
    admin_note: str = ""


# ─────────────────────────────────────────────────────────────────────────
# DATA LOADERS
# ─────────────────────────────────────────────────────────────────────────

def _read_wordlist(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_en_banlist() -> list[str]:
    """Load English profanity lists from data/ if present."""
    sources: list[str] = []

    # LDNOOBW EN
    fp = DATA_DIR / "LDNOOBW" / "en"
    sources.extend(_read_wordlist(fp))

    # google-profanity-words (data/en.txt)
    fp = DATA_DIR / "google-profanity-words" / "data" / "en.txt"
    sources.extend(_read_wordlist(fp))

    # Optional: generic profanity lists
    fp = DATA_DIR / "surgeai_profanity" / "profanity.txt"
    sources.extend(_read_wordlist(fp))

    return sorted({w.lower() for w in sources if 3 <= len(w) <= NICK_MAX_LEN})


def load_clean_whitelist() -> set[str]:
    """Load clean words whitelist from data/ if present."""
    clean = set(load_pl_clean_whitelist())
    clean.update(_read_wordlist(DATA_DIR / "whitelist_pl.txt"))
    clean.update(_read_wordlist(DATA_DIR / "whitelist_en.txt"))
    return {w.lower() for w in clean if w}


def load_manual_banlist() -> set[str]:
    """Load admin-maintained manual banlist from data/."""
    fp = DATA_DIR / "manual_banlist.json"
    if not fp.exists():
        return set()
    try:
        data = json.loads(fp.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return set()
    if isinstance(data, list):
        return {str(x).strip().lower() for x in data if str(x).strip()}
    return set()


def save_manual_banlist(words: set[str]) -> None:
    """Persist admin-maintained manual banlist to data/."""
    fp = DATA_DIR / "manual_banlist.json"
    fp.write_text(json.dumps(sorted(words), ensure_ascii=False, indent=2), encoding="utf-8")


def load_leet_map() -> dict[str, str]:
    """Load leet mapping from data/ if present; fallback to BAN-PL mapping."""
    default_map = {
        "0": "o",
        "1": "i",
        "3": "e",
        "4": "a",
        "5": "s",
        "7": "t",
        "8": "b",
        "9": "g",
        "@": "a",
        "$": "s",
    }
    data_map = _load_leet_from_banpl_resources()
    fp = DATA_DIR / "leet_map.json"
    if fp.exists():
        raw = fp.read_text(encoding="utf-8").strip()
        if raw:
            data = json.loads(raw)
            loaded = {k.lower(): v.lower() for k, v in data.items() if k and v}
            merged = {**default_map, **data_map, **loaded}
            return _filter_leet_map(merged)

    # Invert BAN-PL mapping from augment.py
    leet_map: dict[str, str] = {}
    for plain, leet_variants in POPULAR_CHANGES.items():
        for leet in leet_variants:
            leet_map[str(leet).lower()] = plain.lower()
    return _filter_leet_map({**default_map, **data_map, **leet_map})


def _filter_leet_map(leet_map: dict[str, str]) -> dict[str, str]:
    """Remove separator-like characters from leet mapping."""
    banned = {"-", "_", ".", " ", "\t", "\n"}
    out: dict[str, str] = {}
    for k, v in leet_map.items():
        if not k or k in banned or k.isspace():
            continue
        out[k] = v
    return out


def _load_leet_from_banpl_resources() -> dict[str, str]:
    """Try to infer leet mapping from BAN-PL resources if present."""
    res_dir = DATA_DIR / "BAN-PL" / "resources"
    if not res_dir.exists():
        return {}

    out: dict[str, str] = {}
    for fp in res_dir.glob("*leet*"):
        if fp.suffix.lower() == ".json":
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                for plain, variants in data.items():
                    if not plain:
                        continue
                    if isinstance(variants, str):
                        variants = [variants]
                    if isinstance(variants, list):
                        for v in variants:
                            if v:
                                out[str(v).lower()] = str(plain).lower()
        else:
            for line in fp.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                # Accept formats like: a: 4,@  or  a -> 4,@  or  a=4,@
                parts = re.split(r"\s*[:=\-]>?\s*", line, maxsplit=1)
                if len(parts) != 2:
                    continue
                plain, variants = parts[0].strip(), parts[1].strip()
                if not plain:
                    continue
                for v in re.split(r"[\s,]+", variants):
                    if v:
                        out[v.lower()] = plain.lower()
    return out


# ─────────────────────────────────────────────────────────────────────────
# LEVENSHTEIN DISTANCE UTILITIES (<=1)
# ─────────────────────────────────────────────────────────────────────────

def is_edit_distance_leq1(a: str, b: str) -> bool:
    """Return True if Levenshtein distance between a and b is <= 1."""
    a = a.lower()
    b = b.lower()
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        mismatches = sum(c1 != c2 for c1, c2 in zip(a, b))
        return mismatches <= 1
    if len(a) < len(b):
        a, b = b, a
    # len(a) = len(b) + 1
    i = j = 0
    edits = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            edits += 1
            if edits > 1:
                return False
            i += 1
    return True


# ─────────────────────────────────────────────────────────────────────────
# TEXT NORMALIZATION
# ─────────────────────────────────────────────────────────────────────────

def remove_diacritics(text: str) -> str:
    """Remove Polish diacritics."""
    nfd = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in nfd if unicodedata.category(c) != "Mn")


def remove_separators(text: str) -> str:
    """Remove separators: dots, dashes, underscores, spaces, etc."""
    # Keep only alphanumeric
    return re.sub(r"[^a-z0-9ąćęłńóśźż]", "", text.lower())


def compress_repeated_chars(text: str) -> str:
    """Compress repeated characters: 'kuuuuurwaaaaa' -> 'kurwa'."""
    return re.sub(r"(.)\1{2,}", r"\1", text.lower())


_LEET_MAP = load_leet_map()


def normalize_leet(text: str) -> str:
    """Normalize leet speak replacements using data-driven mapping."""
    result = text.lower()
    for leet, normal in _LEET_MAP.items():
        result = result.replace(leet, normal)
    return result


def normalize_nick(nick: str) -> str:
    """Full normalization pipeline."""
    # 1. Handle diacritics
    nick = remove_diacritics(nick)
    # 2. Handle leet
    nick = normalize_leet(nick)
    # 3. Compress repeated chars
    nick = compress_repeated_chars(nick)
    # 4. Remove separators (keep for secondary check)
    return nick


def normalize_nick_aggressive(nick: str) -> str:
    """Aggressive normalization - remove all separators."""
    nick = normalize_nick(nick)
    return remove_separators(nick)


def tokenize_nick(nick: str) -> list[str]:
    """Split nick into tokens using non-alnum as separators."""
    cleaned = normalize_leet(remove_diacritics(nick.lower()))
    tokens = re.split(r"[^a-z0-9ąćęłńóśźż]+", cleaned)
    return [t for t in tokens if t]


# ─────────────────────────────────────────────────────────────────────────
# LEVENSHTEIN MODERATOR
# ─────────────────────────────────────────────────────────────────────────

class LevenshteinModerator:
    """Production-ready vulgar nickname detector using Levenshtein distance 1."""

    def __init__(self, min_word_len: int = HAMMING_MIN_WORD_LEN):
        self.min_word_len = min_word_len
        self.pl_vulgar = load_pl_banlist()
        self.en_vulgar = load_en_banlist()
        self.manual_banlist = load_manual_banlist()
        extra_vulgar: set[str] = set()
        extra_clean: set[str] = set()
        self.all_vulgar = sorted({*self.pl_vulgar, *self.en_vulgar, *self.manual_banlist})

        self.clean_whitelist = load_clean_whitelist().union(extra_clean)
        self.all_vulgar = sorted({*self.all_vulgar, *extra_vulgar})
        self.clean_whitelist_norm = {normalize_nick_aggressive(w) for w in self.clean_whitelist}

        # Normalize banlist for matching
        self._normalized_words = []  # list[(orig, norm)]
        for word in self.all_vulgar:
            if len(word) < self.min_word_len:
                continue
            norm = normalize_nick_aggressive(word)
            if norm and len(norm) >= self.min_word_len:
                self._normalized_words.append((word, norm))

    def add_manual_ban(self, nick: str) -> None:
        """Add a nick to the admin banlist and reload match cache."""
        nick_norm = nick.strip().lower()
        if not nick_norm:
            return
        self.manual_banlist.add(nick_norm)
        save_manual_banlist(self.manual_banlist)
        self._rebuild_cache()

    def remove_manual_ban(self, nick: str) -> None:
        """Remove a nick from the admin banlist and reload match cache."""
        nick_norm = nick.strip().lower()
        if nick_norm in self.manual_banlist:
            self.manual_banlist.remove(nick_norm)
            save_manual_banlist(self.manual_banlist)
            self._rebuild_cache()

    def _rebuild_cache(self) -> None:
        self.all_vulgar = sorted({*self.pl_vulgar, *self.en_vulgar, *self.manual_banlist})
        self._normalized_words = []
        for word in self.all_vulgar:
            if len(word) < self.min_word_len:
                continue
            norm = normalize_nick_aggressive(word)
            if norm and len(norm) >= self.min_word_len:
                self._normalized_words.append((word, norm))

    def _check_false_positives(self, nick: str) -> bool:
        """Skip if nick is in clean whitelist (exact match)."""
        nick_norm = normalize_nick_aggressive(nick)
        return nick_norm in self.clean_whitelist_norm

    @staticmethod
    def _token_match_ok(vlen: int, token_len: int, exact: bool) -> bool:
        """Avoid matching short vulgar substrings inside long clean words."""
        if vlen <= 4:
            return exact and token_len == vlen
        return token_len <= vlen + 2

    def _find_matched_vulgarisms(self, nick: str) -> list[tuple[str, str]]:
        """
        Find all matched vulgarisms in the nick.
        
        Returns: list of (matched_vulgar_word, normalization_used)
        """
        matches = []
        
        # Try multiple normalization levels
        norm_simple = normalize_nick(nick)
        norm_aggressive = normalize_nick_aggressive(nick)
        tokens = tokenize_nick(nick)
        
        if self._check_false_positives(nick):
            return []

        for orig, vulgar in self._normalized_words:
            vlen = len(vulgar)

            # Whole-nick match only (handles separators/leet without substring FP)
            if is_edit_distance_leq1(norm_aggressive, vulgar) and abs(len(norm_aggressive) - vlen) <= 1:
                matches.append((orig, "whole_nick"))
                continue

            # Token-level matching to avoid cross-word false positives
            for token in tokens:
                if token in self.clean_whitelist_norm:
                    continue
                if vulgar in token and self._token_match_ok(vlen, len(token), exact=True):
                    matches.append((orig, "token_substring"))
                    break

                # Sliding window with edit distance <= 1 (per token)
                min_len = max(self.min_word_len, vlen - 1)
                max_len = vlen + 1
                for win_len in (min_len, vlen, max_len):
                    if win_len <= 0 or win_len > len(token):
                        continue
                    for i in range(len(token) - win_len + 1):
                        substr = token[i : i + win_len]
                        if substr in self.clean_whitelist_norm:
                            continue
                        if not self._token_match_ok(vlen, len(token), exact=False):
                            continue
                        if is_edit_distance_leq1(substr, vulgar):
                            matches.append((orig, "lev1_token"))
                            break
                    if matches:
                        break
                if matches:
                    break
        
        # Deduplicate and return
        return list(set(matches))

    def predict_one(self, nick: str) -> ModerationResult:
        """Moderate a single nickname."""
        if not nick or len(nick) < 3:
            return ModerationResult(
                nick=nick,
                is_vulgar=0,
                severity=FlagSeverity.CLEAN,
                score=0.0,
                matched_words=[],
                admin_note="Too short"
            )
        
        # Manual banlist exact match
        if nick.strip().lower() in self.manual_banlist:
            return ModerationResult(
                nick=nick,
                is_vulgar=1,
                severity=FlagSeverity.VULGAR_CERTAIN,
                score=1.0,
                matched_words=[nick.strip().lower()],
                admin_note="Manual banlist"
            )

        # Quick false positive check
        if self._check_false_positives(nick):
            return ModerationResult(
                nick=nick,
                is_vulgar=0,
                severity=FlagSeverity.CLEAN,
                score=0.0,
                matched_words=[],
                admin_note="False positive pattern/surname"
            )
        
        # Find matches
        matched = self._find_matched_vulgarisms(nick)
        
        if not matched:
            return ModerationResult(
                nick=nick,
                is_vulgar=0,
                severity=FlagSeverity.CLEAN,
                score=0.0,
                matched_words=[]
            )
        
        severity = FlagSeverity.VULGAR_CERTAIN
        is_vulgar = 1
        score = 0.95
        admin_note = f"Certain vulgarism(s): {', '.join(sorted({m[0] for m in matched}))}"
        
        return ModerationResult(
            nick=nick,
            is_vulgar=is_vulgar,
            severity=severity,
            score=score,
            matched_words=list(set([m[0] for m in matched])),
            admin_note=admin_note
        )

    def predict(self, nicks: list[str]) -> np.ndarray:
        """Batch predict (binary classification)."""
        return np.array([self.predict_one(n).is_vulgar for n in nicks], dtype=np.int8)

    def predict_with_results(self, nicks: list[str]) -> list[ModerationResult]:
        """Batch predict with full results."""
        return [self.predict_one(n) for n in nicks]

    def predict_proba(self, nicks: list[str]) -> np.ndarray:
        """Return probability scores."""
        return np.array([self.predict_one(n).score for n in nicks], dtype=np.float32)

    def get_banlist(self) -> list[str]:
        """Return full list of vulgar words for export."""
        return self.all_vulgar


if __name__ == "__main__":
    # Quick test
    mod = LevenshteinModerator()
    
    test_nicks = [
        "kurwa_master",
        "kura_lover",      # safe word
        "scunthorpe_uk",   # false positive
        "kuuuuurwaaaaa",   # repeated chars
        "k.u.r.w.a",        # separators
        "kurpiewski",       # surname
        "chuj_pl",
        "pieczarka",        # mushroom, not vulgar
        "marek_kowalski",   # clean
    ]
    
    for nick in test_nicks:
        result = mod.predict_one(nick)
        print(f"{nick:20} -> {result.is_vulgar} | severity={result.severity.name:20} | score={result.score:.2f}")
        if result.admin_note:
            print(f"  -> {result.admin_note}")
