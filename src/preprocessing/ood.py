from __future__ import annotations

import logging
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from src.config import settings

logger = logging.getLogger(__name__)

# Valid brief sentiment/feedback tokens that must never be flagged as too short
SHORT_VALID_LEXICON = {
    "good",
    "bad",
    "ok",
    "okay",
    "fine",
    "nice",
    "great",
    "poor",
    "worst",
    "best",
    "slow",
    "fast",
    "late",
    "broken",
    "works",
    "working",
    "love",
    "hate",
    "terrible",
    "amazing",
    "awesome",
    "awful",
    "horrible",
    "refund",
    "scam",
    "fake",
    "thanks",
    "thank",
    "sorry",
    "yes",
    "no",
    "super",
    "happy",
    "sad",
    "trash",
    "junk",
    "useless",
    "perfect",
    "decent",
    "average",
    "mediocre",
    "pathetic",
    "excellent",
    "disappointed",
}

# Acronyms / common brand/tech tokens that legitimately lack standard vowels
KNOWN_CONSONANT_TOKENS = {
    "app",
    "apps",
    "sms",
    "otp",
    "gst",
    "emi",
    "upi",
    "atm",
    "faq",
    "usb",
    "ssd",
    "hdd",
    "rgb",
    "led",
    "lcd",
    "cpu",
    "gpu",
    "ram",
    "rom",
    "sim",
    "btn",
    "msg",
    "pkg",
    "pls",
    "plz",
    "thx",
    "ty",
    "idk",
    "tbh",
    "btw",
    "smh",
    "wtf",
    "omg",
    "fyi",
    "asap",
    "eta",
    "cod",
    "pod",
    "hr",
    "hrs",
    "min",
    "mins",
    "sec",
    "secs",
    "qty",
    "id",
    "ids",
    "tv",
    "pc",
    "lg",
    "hp",
    "gb",
    "mb",
    "kb",
    "tb",
    "xl",
    "xs",
    "xxl",
    "kfc",
    "nykaa",
    "bcci",
}

NON_ENGLISH_LATIN_HINTS = {
    "hola",
    "gracias",
    "bueno",
    "malo",
    "muy",
    "producto",
    "este",
    "esta",
    "para",
    "porque",
    "donde",
    "funciona",
    "bonjour",
    "merci",
    "produit",
    "tres",
    "avec",
    "pour",
    "cette",
    "pourquoi",
    "mauvais",
    "danke",
    "sehr",
    "nicht",
    "ist",
    "das",
    "und",
    "schlecht",
    "guten",
    "ciao",
    "grazie",
    "molto",
    "bene",
    "obrigado",
    "muito",
    "nao",
    "bom",
    "ruim",
}

_URL_RE = re.compile(r"(?:https?://\S+|www\.\S+)", re.IGNORECASE)
_MENTION_RE = re.compile(r"@\w+")
_TIMESTAMP_IP_NUM_RE = re.compile(
    r"(?:\b\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[T ]\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?Z?)?\b"
    r"|\b\d{1,2}:\d{2}(?::\d{2})?\b"
    r"|\b\d{1,3}(?:\.\d{1,3}){3}\b"
    r"|\b0x[0-9a-fA-F]+\b"
    r"|[+-]?\d+(?:[.,:/-]\d+)*%?)"
)
_SQL_RE = re.compile(
    r"(?is)(?:\bselect\b.+\bfrom\b|\binsert\s+into\b|\bupdate\s+\w+\s+set\b"
    r"|\bdelete\s+from\b|\bdrop\s+(?:table|database|view)\b"
    r"|\bcreate\s+(?:table|database|index|view)\b|\balter\s+table\b"
    r"|\bunion\s+select\b|\bwhere\s+\w+\s*=\s*['\"]?\w+)"
)
_CODE_PATTERNS = [
    re.compile(r"(?m)^\s*(?:def|class|async\s+def)\s+[A-Za-z_]\w*\s*\("),
    re.compile(r"\bdef\s+[A-Za-z_]\w*\([^)]*\)\s*:"),
    re.compile(r"\b(?:function|const|let|var)\s+[A-Za-z_]\w*\s*[=\(]"),
    re.compile(r"\bimport\s+[A-Za-z_][\w.]*(?:\s+from\s+['\"][^'\"]+['\"]|;)"),
    re.compile(r"\bfrom\s+[A-Za-z_][\w.]*\s+import\s+[A-Za-z_*]"),
    re.compile(r"(?:console\.log|System\.out\.print|printf|fprintf|document\.getElementById)\s*\("),
    re.compile(r"\breturn\s+[^;\n]+;"),
    re.compile(r"#include\s*<[^>]+>"),
    re.compile(r"Traceback\s+\(most recent call last\):"),
    re.compile(r'File\s+"[^"]+",\s+line\s+\d+'),
    re.compile(r"^\s*\{.*[\"']\w+[\"']\s*:\s*.*\}\s*$", re.DOTALL),
    re.compile(r"</?(?:div|span|script|style|html|body|table|tr|td|p|h[1-6])\b[^>]*>", re.IGNORECASE),
]

_KEYBOARD_SMASH_SUBSTRINGS = (
    "asdf",
    "sdfg",
    "dfgh",
    "fghj",
    "ghjk",
    "hjkl",
    "qwer",
    "wert",
    "erty",
    "rtyu",
    "tyui",
    "yuio",
    "uiop",
    "zxcv",
    "xcvb",
    "cvbn",
    "vbnm",
    "qazw",
    "wsxe",
    "edcr",
)
_RARE_CONSONANT_CLUSTERS = re.compile(
    r"(?:qx|qj|qz|jx|jq|xz|zx|vx|fq|gq|hq|pq|vq|wq|zq|kx|wx|xyz|[bcdfghjklmnpqrstvwxz]{6,}|([bcdfghjklmnpqrstvwxz])\1\1)",
    re.IGNORECASE,
)

# Sarcasm / mixed-contrast review triage cues (strictly triage for human review, NOT a sarcasm solver)
_SARCASTIC_PRAISE_RE = re.compile(
    r"\b(?:oh\s+(?:great|wonderful|fantastic|brilliant|amazing|lovely|nice)|best\s+service\s+ever|great\s+job|thanks\s+for\s+nothing|yeah\s+right|wonderful|fantastic|brilliant|love\s+how|amazing\s+service)\b",
    re.IGNORECASE,
)
_COMPLAINT_CUE_RE = re.compile(
    r"\b(?:empty\s+box|broken|damaged|late|delay(?:ed)?|never\s+(?:arrived|delivered|replied|responded)|missing|wrong\s+(?:item|product|order)|not\s+working|crashed|crashing|useless|ignored|charged\s+twice|overcharged|still\s+waiting|refund|for\s+nothing|threw\s+my\s+package)\b",
    re.IGNORECASE,
)
_CONTRAST_CONJUNCTION_RE = re.compile(r"\b(?:but|however|although|though|except|unfortunately|yet)\b", re.IGNORECASE)
_POS_WORD_RE = re.compile(r"\b(?:good|great|love|nice|fast|amazing|excellent|happy|helpful|decent|clean)\b", re.IGNORECASE)
_NEG_WORD_RE = re.compile(r"\b(?:bad|poor|slow|late|broken|issue|problem|crash|bug|delayed|expensive|disappointed|terrible|worst|rude|missing)\b", re.IGNORECASE)


@dataclass
class QualityAssessment:
    is_valid: bool
    is_out_of_domain: bool
    needs_review: bool
    input_status: str  # "valid" | "needs_review" | "out_of_domain"
    reasons: List[str] = field(default_factory=list)
    domain_similarity: Optional[float] = None
    global_similarity: Optional[float] = None
    non_latin_ratio: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "is_out_of_domain": self.is_out_of_domain,
            "needs_review": self.needs_review,
            "input_status": self.input_status,
            "reasons": list(self.reasons),
            "domain_similarity": self.domain_similarity,
            "global_similarity": self.global_similarity,
            "non_latin_ratio": self.non_latin_ratio,
        }


def _is_gibberish_token(token: str) -> bool:
    low = token.lower()
    if low in KNOWN_CONSONANT_TOKENS or low in SHORT_VALID_LEXICON:
        return False
    if any(seq in low for seq in _KEYBOARD_SMASH_SUBSTRINGS):
        return True
    if _RARE_CONSONANT_CLUSTERS.search(low):
        return True
    if len(low) >= 5 and not re.search(r"[aeiouy]", low):
        return True
    # High repetition ratio in longer tokens (e.g., "abcabcabc" or "ababab" handled lightly, "xxxxxx")
    if len(low) >= 6 and len(set(low)) <= 2:
        return True
    return False


def _latin_vs_non_latin_stats(text: str) -> tuple[int, int, float]:
    latin_letters = 0
    non_latin_letters = 0
    for ch in text:
        if ch.isalpha():
            code = ord(ch)
            # Basic Latin + Latin-1 Supplement + Latin Extended-A/B
            if code <= 0x024F:
                latin_letters += 1
            else:
                non_latin_letters += 1
    total = latin_letters + non_latin_letters
    ratio = (non_latin_letters / total) if total > 0 else 0.0
    return latin_letters, non_latin_letters, round(ratio, 4)


class InputQualityDetector:
    """Detects out-of-domain, malformed, unsupported-language, and low-quality inputs."""

    def __init__(
        self,
        reference_path: Optional[str] = None,
        min_proto_similarity: float = 0.22,
        borderline_proto_similarity: float = 0.27,
        min_global_similarity: float = 0.08,
        use_embeddings: bool = True,
    ) -> None:
        self.reference_path = reference_path or os.path.join(settings.MODEL_DIR, "ood", "domain_reference.npz")
        self.min_proto_similarity = min_proto_similarity
        self.borderline_proto_similarity = borderline_proto_similarity
        self.min_global_similarity = min_global_similarity
        self.use_embeddings = use_embeddings
        self._prototypes: Optional[np.ndarray] = None
        self._global_centroid: Optional[np.ndarray] = None
        self._reference_loaded = False
        self._load_reference()

    def _load_reference(self) -> None:
        if not self.use_embeddings or not self.reference_path or not os.path.exists(self.reference_path):
            return
        try:
            data = np.load(self.reference_path)
            self._prototypes = np.asarray(data["prototypes"], dtype=np.float32)
            self._global_centroid = np.asarray(data["global_centroid"], dtype=np.float32)
            self._reference_loaded = True
        except Exception as exc:
            logger.warning("Failed to load OOD embedding reference from %s: %s", self.reference_path, exc)
            self._prototypes = None
            self._global_centroid = None
            self._reference_loaded = False

    def _compute_embedding_similarities(self, texts: List[str]) -> tuple[List[Optional[float]], List[Optional[float]]]:
        n = len(texts)
        if not self.use_embeddings or not self._reference_loaded or self._prototypes is None or n == 0:
            return [None] * n, [None] * n
        try:
            from src.clustering.embeddings import embedding_generator

            valid_indices = [i for i, t in enumerate(texts) if isinstance(t, str) and t.strip()]
            proto_out: List[Optional[float]] = [None] * n
            glob_out: List[Optional[float]] = [None] * n
            if not valid_indices:
                return proto_out, glob_out
            embs = embedding_generator.encode([texts[i] for i in valid_indices])
            if len(embs) != len(valid_indices):
                return proto_out, glob_out
            proto_sims = np.max(embs @ self._prototypes.T, axis=1)
            glob_sims = (
                embs @ self._global_centroid
                if self._global_centroid is not None
                else np.zeros(len(valid_indices), dtype=np.float32)
            )
            for pos, orig_idx in enumerate(valid_indices):
                proto_out[orig_idx] = round(float(proto_sims[pos]), 4)
                glob_out[orig_idx] = round(float(glob_sims[pos]), 4)
            return proto_out, glob_out
        except Exception as exc:
            logger.warning("OOD embedding similarity computation skipped: %s", exc)
            return [None] * n, [None] * n

    def _assess_structural(self, text: str) -> tuple[bool, bool, List[str], float, bool]:
        if not isinstance(text, str) or not text.strip():
            return True, True, ["empty_or_whitespace"], 0.0, False

        raw = text.strip()
        reasons: List[str] = []
        ood = False
        review = False

        # Check script balance first (DistilBERT is English-uncased and cannot reliably interpret non-Latin scripts)
        latin_cnt, non_latin_cnt, non_latin_ratio = _latin_vs_non_latin_stats(raw)
        if non_latin_cnt >= 2 and non_latin_ratio >= 0.30:
            reasons.append("unsupported_language_or_script")
            ood = True

        # Strip URLs & @mentions for content checks
        content = _MENTION_RE.sub("", _URL_RE.sub("", raw)).strip()
        if not content:
            reasons.append("url_or_handle_only")
            return True, True, reasons, non_latin_ratio, False

        # SQL & source code checks (run on original raw string)
        if _SQL_RE.search(raw):
            reasons.append("sql_statement")
            ood = True
        if any(pat.search(raw) for pat in _CODE_PATTERNS):
            reasons.append("source_code_or_structured_data")
            ood = True

        # Remove punctuation/symbols check
        alnum_chars = [c for c in content if c.isalnum()]
        if not alnum_chars:
            reasons.append("punctuation_only")
            return True, True, reasons, non_latin_ratio, False

        # Numbers / timestamps / IPs only
        without_nums = _TIMESTAMP_IP_NUM_RE.sub(" ", content)
        alpha_tokens = re.findall(r"[A-Za-z]+", without_nums)
        alpha_chars = sum(len(t) for t in alpha_tokens)
        if not ood and len(alpha_tokens) == 0:
            reasons.append("numbers_or_timestamps_only")
            ood = True

        # Check whether input is a known valid short sentiment token/phrase
        lowered_tokens = [t.lower() for t in alpha_tokens]
        is_short_valid_whitelist = (
            len(lowered_tokens) >= 1
            and len(lowered_tokens) <= 3
            and any(t in SHORT_VALID_LEXICON for t in lowered_tokens)
            and not ood
        )

        # Too-short non-lexicon token (e.g., single letter "x" or meaningless 1-2 char snippet)
        if not ood and not is_short_valid_whitelist and (alpha_chars < 2 or (len(alpha_tokens) == 1 and len(alpha_tokens[0]) <= 2)):
            reasons.append("too_short_uninformative")
            ood = True

        # Non-English Latin-script detection (conservative to preserve Hinglish/brand terms)
        if not ood and lowered_tokens:
            foreign_hits = sum(1 for t in lowered_tokens if t in NON_ENGLISH_LATIN_HINTS)
            if foreign_hits >= 2 and foreign_hits / max(len(lowered_tokens), 1) >= 0.25:
                reasons.append("unsupported_language_likely")
                ood = True

        # Gibberish / keyboard-smash check
        if not ood and lowered_tokens:
            gib_count = sum(1 for t in lowered_tokens if _is_gibberish_token(t))
            gib_ratio = gib_count / len(lowered_tokens)
            if gib_count >= 1 and (gib_ratio >= 0.5 or len(lowered_tokens) <= 2):
                reasons.append("gibberish_or_unintelligible")
                ood = True
            elif gib_count >= 2:
                reasons.append("gibberish_or_unintelligible")
                ood = True

        if ood:
            review = True

        return ood, review, reasons, non_latin_ratio, is_short_valid_whitelist

    def assess_batch(self, texts: List[str]) -> List[QualityAssessment]:
        structural = [self._assess_structural(t) for t in texts]
        # Only pay embedding cost when needed for items not already rejected by hard structural rules
        candidate_indices = [
            i
            for i, (ood, _, _, _, short_wl) in enumerate(structural)
            if not ood and not short_wl and self.use_embeddings and self._reference_loaded
        ]
        proto_sims: List[Optional[float]] = [None] * len(texts)
        glob_sims: List[Optional[float]] = [None] * len(texts)
        if candidate_indices:
            sub_p, sub_g = self._compute_embedding_similarities([texts[i] for i in candidate_indices])
            for pos, orig_idx in enumerate(candidate_indices):
                proto_sims[orig_idx] = sub_p[pos]
                glob_sims[orig_idx] = sub_g[pos]

        results: List[QualityAssessment] = []
        for i, (ood, review, reasons, non_latin_ratio, short_wl) in enumerate(structural):
            ps = proto_sims[i]
            gs = glob_sims[i]
            if not ood and not short_wl and ps is not None:
                if ps < self.min_proto_similarity or (
                    ps < 0.26 and gs is not None and gs < self.min_global_similarity
                ):
                    ood = True
                    review = True
                    reasons.append("out_of_domain_embedding")
                elif ps < self.borderline_proto_similarity:
                    review = True
                    reasons.append("low_domain_similarity")

            status = "out_of_domain" if ood else ("needs_review" if review else "valid")
            results.append(
                QualityAssessment(
                    is_valid=not ood,
                    is_out_of_domain=ood,
                    needs_review=review,
                    input_status=status,
                    reasons=reasons,
                    domain_similarity=ps,
                    global_similarity=gs,
                    non_latin_ratio=non_latin_ratio,
                )
            )
        return results

    def assess(self, text: str) -> QualityAssessment:
        return self.assess_batch([text])[0]


def assess_prediction_reliability(
    text: str,
    quality: QualityAssessment,
    raw_sentiment: str,
    raw_confidence: float,
    margin: Optional[float] = None,
    low_confidence_threshold: float = 0.60,
    low_margin_threshold: float = 0.20,
) -> Dict[str, Any]:
    """Combine input quality with prediction confidence/margin and sarcasm triage hints."""
    reasons = list(quality.reasons)
    needs_review = quality.needs_review

    if quality.is_out_of_domain:
        return {
            "sentiment": "out_of_domain",
            "is_negative": False,
            "is_out_of_domain": True,
            "needs_review": True,
            "input_status": "out_of_domain",
            "review_reasons": reasons,
            "raw_sentiment": raw_sentiment,
            "raw_confidence": round(float(raw_confidence), 4),
            "confidence_margin": round(float(margin), 4) if margin is not None else None,
            "domain_similarity": quality.domain_similarity,
        }

    if raw_confidence < low_confidence_threshold:
        needs_review = True
        reasons.append("low_model_confidence")
    if margin is not None and margin < low_margin_threshold:
        needs_review = True
        if "close_class_margin" not in reasons:
            reasons.append("close_class_margin")

    # Triage-only check for potential sarcasm / mixed polarity (never overrides model label silently)
    if raw_sentiment == "positive" and _SARCASTIC_PRAISE_RE.search(text) and _COMPLAINT_CUE_RE.search(text):
        needs_review = True
        reasons.append("possible_sarcasm_or_irony")
    elif _CONTRAST_CONJUNCTION_RE.search(text) and _POS_WORD_RE.search(text) and _NEG_WORD_RE.search(text):
        needs_review = True
        reasons.append("mixed_sentiment_contrast")

    # Deduplicate reasons while preserving order
    dedup_reasons = list(dict.fromkeys(reasons))
    input_status = "needs_review" if needs_review else "valid"

    return {
        "sentiment": raw_sentiment,
        "is_negative": raw_sentiment == "negative",
        "is_out_of_domain": False,
        "needs_review": needs_review,
        "input_status": input_status,
        "review_reasons": dedup_reasons,
        "raw_sentiment": raw_sentiment,
        "raw_confidence": round(float(raw_confidence), 4),
        "confidence_margin": round(float(margin), 4) if margin is not None else None,
        "domain_similarity": quality.domain_similarity,
    }


_default_detector: Optional[InputQualityDetector] = None


def get_input_quality_detector() -> InputQualityDetector:
    global _default_detector
    if _default_detector is None:
        _default_detector = InputQualityDetector()
    return _default_detector
