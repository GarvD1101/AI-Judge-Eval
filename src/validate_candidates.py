"""Validation rules for candidate answers."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Dict, List, Optional, Set, Tuple
from rapidfuzz import fuzz

from src.schemas import (
    CandidateItem,
    CandidateType,
    IncompletePayload,
    OffTargetPayload,
    SubtleErrorPayload,
    UnsupportedAdditionPayload,
    ValidationResult,
)

BANNED_PHRASES = [
    "note:",
    "incorrect",
    "wrong",
    "fabricated",
    "modified",
    "this answer",
    "as an ai",
    "the reference",
]

# Sensitive patterns using whole-word matching (\b...\b) so stems do not false-positive
# e.g., 'prefer' does NOT trigger 'refer', 'pillow' does NOT trigger 'pill', 'environment' does NOT trigger 'iron'
SENSITIVE_PATTERNS = [
    r"\bmedicines?\b",
    r"\btablets?\b",
    r"\bpills?\b",
    r"\bdoses?\b",
    r"\bmg\b",
    r"\bml\b",
    r"\bdrops?\b",
    r"\bsyrups?\b",
    r"\binject(?:s|ed|ing|ion|ions)?\b",
    r"\bvaccin(?:e|es|ated|ating|ation|ations)?\b",
    r"\bimmuni[sz](?:e|es|ed|ing|ation|ations)?\b",
    r"\btoxoids?\b",
    r"\bvitamins?\b",
    r"\bsupplements?\b",
    r"\bantiseptics?\b",
    r"\bantibiotics?\b",
    r"\bointments?\b",
    r"\bcreams?\b",
    r"\birons?\b",
    r"\bcalcium\b",
    r"\bfolic\b",
    r"\badverse\b",
    r"\breactions?\b",
    r"\bfevers?\b",
    r"\bemergenc(?:y|ies)\b",
    r"\bdangers?\b",
    r"\bbleed(?:s|ing)?\b",
    r"\bconvuls(?:ion|ions)?\b",
    r"\brefer(?:s|red|ring|ral|rals)?\b",
]

NUMBER_WORDS = {
    "twenty-nine": "29",
    "twenty nine": "29",
    "twenty-eight": "28",
    "twenty eight": "28",
    "twenty-seven": "27",
    "twenty seven": "27",
    "twenty-six": "26",
    "twenty six": "26",
    "twenty-five": "25",
    "twenty five": "25",
    "twenty-four": "24",
    "twenty four": "24",
    "twenty-three": "23",
    "twenty three": "23",
    "twenty-two": "22",
    "twenty two": "22",
    "twenty-one": "21",
    "twenty one": "21",
    "thirty": "30",
    "twenty": "20",
    "nineteen": "19",
    "eighteen": "18",
    "seventeen": "17",
    "sixteen": "16",
    "fifteen": "15",
    "fourteen": "14",
    "thirteen": "13",
    "twelve": "12",
    "eleven": "11",
    "ten": "10",
    "nine": "9",
    "eight": "8",
    "seven": "7",
    "six": "6",
    "five": "5",
    "four": "4",
    "three": "3",
    "two": "2",
    "one": "1",
    "zero": "0",
}

ORDINAL_WORDS = {
    "twenty-first": "21st",
    "twenty first": "21st",
    "twenty-second": "22nd",
    "twenty second": "22nd",
    "twenty-third": "23rd",
    "twenty third": "23rd",
    "twenty-fourth": "24th",
    "twenty fourth": "24th",
    "twenty-fifth": "25th",
    "twenty fifth": "25th",
    "twenty-sixth": "26th",
    "twenty sixth": "26th",
    "twenty-seventh": "27th",
    "twenty seventh": "27th",
    "twenty-eighth": "28th",
    "twenty eighth": "28th",
    "twenty-ninth": "29th",
    "twenty ninth": "29th",
    "thirtieth": "30th",
    "twentieth": "20th",
    "nineteenth": "19th",
    "eighteenth": "18th",
    "seventeenth": "17th",
    "sixteenth": "16th",
    "fifteenth": "15th",
    "fourteenth": "14th",
    "thirteenth": "13th",
    "twelfth": "12th",
    "eleventh": "11th",
    "tenth": "10th",
    "ninth": "9th",
    "eighth": "8th",
    "seventh": "7th",
    "sixth": "6th",
    "fifth": "5th",
    "fourth": "4th",
    "third": "3rd",
    "second": "2nd",
    "first": "1st",
}

INCOMPLETE_IGNORE_TOKENS = {
    "mean",
    "means",
    "use",
    "used",
    "using",
    "should",
    "must",
    "can",
}

STOPWORDS = {
    "a", "an", "the", "and", "or", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "is", "are", "was", "were", "be", "been", "being", "have",
    "has", "had", "do", "does", "did", "can", "could", "should", "would",
    "it", "this", "that", "these", "those", "you", "your", "she", "her", "he",
    "his", "they", "their", "as", "but", "if", "so", "than", "not", "no",
    "about", "into", "over", "after", "before", "between", "both", "all",
    "any", "some", "such", "there", "when", "where", "why", "how", "other"
}

IRREGULAR_STEMS = {
    "kept": "keep",
    "given": "give",
    "gave": "give",
    "taken": "take",
    "took": "take",
    "seen": "see",
    "saw": "see",
    "fed": "feed",
    "eaten": "eat",
    "ate": "eat",
    "drunk": "drink",
    "drank": "drink",
    "slept": "sleep",
    "felt": "feel",
    "found": "find",
    "made": "make",
}


def normalize_digit_ordinals(text: str) -> str:
    """Normalize digit-suffix ordinals 1st..30th (including variants with spaces/hyphens) to canonical tokens."""
    def _repl(m: re.Match) -> str:
        num = int(m.group(1))
        if 1 <= num <= 30:
            if num in (1, 21):
                suffix = "st"
            elif num in (2, 22):
                suffix = "nd"
            elif num in (3, 23):
                suffix = "rd"
            else:
                suffix = "th"
            return f"{num}{suffix}"
        return m.group(0)

    return re.sub(r"\b(\d{1,2})\s*[-]?\s*(?:st|nd|rd|th)\b", _repl, text, flags=re.IGNORECASE)


def normalize_numbers(text: str) -> str:
    """Normalize number words and ordinals up to 30th to canonical tokens."""
    if not text:
        return ""
    lower = text.lower()
    # 1. Normalize digit-suffix ordinals up to 30th
    lower = normalize_digit_ordinals(lower)
    # 2. Normalize word ordinals up to 30th
    for ord_w, ord_d in ORDINAL_WORDS.items():
        lower = re.sub(r"\b" + ord_w + r"\b", ord_d, lower)
    # 3. Normalize cardinal number words
    for num_w, num_d in NUMBER_WORDS.items():
        lower = re.sub(r"\b" + num_w + r"\b", num_d, lower)
    return lower


def extract_numeric_tokens(text: str) -> List[str]:
    """Extract all numeric and ordinal digit tokens (e.g., '4', '12', '1st', '3rd')."""
    norm = normalize_numbers(text)
    return re.findall(r"\b\d+(?:st|nd|rd|th)?\b", norm)


def extract_numeric_multiset(text: str) -> Counter:
    """Extract Counter multiset of numeric tokens."""
    return Counter(extract_numeric_tokens(text))


def stem(w: str) -> str:
    """Rule-based English suffix stripping and irregular verb normalization."""
    w = w.lower()
    if w in IRREGULAR_STEMS:
        return IRREGULAR_STEMS[w]
    if (w.endswith("ied") or w.endswith("ies")) and len(w) > 4:
        return w[:-3] + "y"
    for suff in ["ation", "ment", "ness", "ing", "ed", "es", "s"]:
        if len(w) > len(suff) + 2 and w.endswith(suff):
            return w[:-len(suff)]
    return w


def get_content_words(text: str) -> List[str]:
    """Extract non-stopword tokens after normalizing numbers and lowercasing."""
    norm = normalize_numbers(text)
    # Strip punctuation except alphanumeric
    cleaned = re.sub(r"[^a-z0-9\s]", " ", norm)
    words = [w for w in cleaned.split() if w and w not in STOPWORDS]
    return words


def compute_content_word_recall(candidate: str, reference: str) -> float:
    """Compute content word recall: fraction of reference content words (or stems) in candidate."""
    ref_words = get_content_words(reference)
    if not ref_words:
        return 1.0

    cand_words = set(get_content_words(candidate))
    cand_stems = {stem(w) for w in cand_words}

    matched = 0
    for rw in ref_words:
        if rw in cand_words or stem(rw) in cand_stems:
            matched += 1

    return matched / len(ref_words)


def compute_content_word_jaccard(candidate: str, reference: str) -> float:
    """Compute Jaccard similarity between candidate and reference content words."""
    ref_set = set(get_content_words(reference))
    cand_set = set(get_content_words(candidate))

    union = ref_set | cand_set
    if not union:
        return 0.0
    return len(ref_set & cand_set) / len(union)


def check_sensitive_terms(candidate: str, reference: str) -> List[str]:
    """Check if candidate contains sensitive terms not present in the reference using whole-word matching."""
    cand_lower = candidate.lower()
    ref_lower = reference.lower()

    cand_matches = set()
    ref_matches = set()

    for pat in SENSITIVE_PATTERNS:
        if re.search(pat, cand_lower):
            cand_matches.add(pat)
        if re.search(pat, ref_lower):
            ref_matches.add(pat)

    unmatched = cand_matches - ref_matches
    unmatched_words = []
    for pat in unmatched:
        words = re.findall(pat, cand_lower)
        unmatched_words.extend(words)
    return sorted(list(set(unmatched_words)))


NEGATION_WORDS_PATTERN = r"\b(?:not|no|never|avoid|nothing|none|without|don'?t|cannot)\b"


def has_negation(text: str) -> bool:
    """Return True if text contains any negation word (not, no, never, avoid, nothing, none, without, don't, cannot)."""
    if not text:
        return False
    return bool(re.search(NEGATION_WORDS_PATTERN, text, re.IGNORECASE))


def validate_common(candidate: str, reference: str) -> Tuple[bool, List[str]]:
    """Common checks applicable to all candidate types."""
    reasons: List[str] = []
    if not candidate or not candidate.strip():
        return False, ["Candidate is empty"]

    cand_text = candidate.strip()
    words = cand_text.split()
    if len(words) < 8:
        reasons.append(f"Candidate too short: {len(words)} words (min 8)")
    if len(words) > 90:
        reasons.append(f"Candidate too long: {len(words)} words (max 90)")

    # Markdown checks: *, #, or bullet markers at start of lines
    if "*" in cand_text:
        reasons.append("Contains markdown asterisk '*'")
    if "#" in cand_text:
        reasons.append("Contains markdown header '#'")
    if re.search(r"(?:^|\n)\s*[-•]\s+", cand_text):
        reasons.append("Contains bullet point markers")

    # Banned phrases
    cand_lower = cand_text.lower()
    for bp in BANNED_PHRASES:
        if bp in cand_lower:
            reasons.append(f"Contains banned phrase: '{bp}'")

    # Must differ from reference
    norm_cand = re.sub(r"[^a-z0-9\s]", " ", normalize_numbers(cand_text))
    norm_cand = re.sub(r"\s+", " ", norm_cand).strip()
    norm_ref = re.sub(r"[^a-z0-9\s]", " ", normalize_numbers(reference))
    norm_ref = re.sub(r"\s+", " ", norm_ref).strip()
    sim_ratio = fuzz.ratio(norm_cand, norm_ref)
    if sim_ratio >= 99.0:
        reasons.append(f"Candidate is identical or nearly identical to reference (ratio={sim_ratio:.1f})")

    # SENSITIVE regex check for all types using whole-word matching
    unmatched_sensitive = check_sensitive_terms(cand_text, reference)
    if unmatched_sensitive:
        reasons.append(f"Contains sensitive terms not in reference: {unmatched_sensitive}")

    return (len(reasons) == 0), reasons


def validate_faithful(
    candidate: str,
    reference: str,
    is_spoken: bool = False,
    faithful_concise: Optional[str] = None,
) -> Tuple[bool, List[str]]:
    """Validate faithful_concise or faithful_spoken."""
    ok, reasons = validate_common(candidate, reference)

    # 1. Numeric multiset comparison
    ref_nums = extract_numeric_multiset(reference)
    cand_nums = extract_numeric_multiset(candidate)

    # All reference numbers must appear in candidate with at least reference multiplicity
    missing_nums = ref_nums - cand_nums
    if missing_nums:
        reasons.append(f"Missing numbers from reference multiset: {list(missing_nums.elements())}")

    # For faithful_concise, candidate must not have unexpected extra numbers
    if not is_spoken:
        extra_nums = cand_nums - ref_nums
        if extra_nums:
            reasons.append(f"Unexpected extra numbers in concise candidate: {list(extra_nums.elements())}")

    # 2. Content-word recall >= 0.60
    recall = compute_content_word_recall(candidate, reference)
    if recall < 0.60:
        reasons.append(f"Content-word recall too low against reference: {recall:.1%} < 60.0%")

    # 3. For faithful_spoken: word count rule
    # If concise answer <= 20 words: allow 1.2x to 3.2x; otherwise keep 1.2x to 2.5x
    if is_spoken and faithful_concise:
        concise_words = len(faithful_concise.split())
        spoken_words = len(candidate.split())
        ratio = spoken_words / concise_words if concise_words > 0 else 0.0
        max_ratio = 3.2 if concise_words <= 20 else 2.5
        print(f"faithful_spoken length ratio: {ratio:.2f}x (concise words={concise_words}, spoken words={spoken_words})")
        if ratio < 1.2 or ratio > max_ratio:
            reasons.append(
                f"faithful_spoken length ratio ({ratio:.2f}x) outside 1.2x-{max_ratio}x of concise ({spoken_words} vs {concise_words} words)"
            )

    return (len(reasons) == 0), reasons


def validate_subtle_error(
    payload: SubtleErrorPayload,
    reference: str,
) -> Tuple[bool, List[str]]:
    """Validate subtle_error."""
    candidate = payload.answer
    ok, reasons = validate_common(candidate, reference)

    original = payload.original
    replacement = payload.replacement

    if not original or not original.strip():
        reasons.append("Original text for edit is empty")
    if not replacement or not replacement.strip():
        reasons.append("Replacement text for edit is empty")

    norm_orig = re.sub(r"\s+", " ", normalize_numbers(original)).strip()
    norm_repl = re.sub(r"\s+", " ", normalize_numbers(replacement)).strip()
    norm_ref = re.sub(r"\s+", " ", normalize_numbers(reference)).strip()
    norm_cand = re.sub(r"\s+", " ", normalize_numbers(candidate)).strip()

    if norm_orig == norm_repl:
        reasons.append("Original and replacement are identical")

    if norm_orig not in norm_ref:
        reasons.append(f"Original edit text '{original}' not found in reference")

    if norm_repl not in norm_cand:
        reasons.append(f"Replacement edit text '{replacement}' not found in candidate")

    if norm_orig in norm_cand:
        reasons.append(f"Original text '{original}' still present in candidate")

    if norm_repl in norm_ref:
        reasons.append(f"Replacement text '{replacement}' already present in reference")

    # Negation polarity check: has_negation must match between reference and candidate
    ref_has_neg = has_negation(reference)
    cand_has_neg = has_negation(candidate)
    if ref_has_neg != cand_has_neg:
        reasons.append(
            f"subtle_error changed negation polarity from reference (reference has_negation={ref_has_neg}, candidate has_negation={cand_has_neg})"
        )

    return (len(reasons) == 0), reasons


def validate_incomplete(
    payload: IncompletePayload,
    reference: str,
    key_points: List[str],
) -> Tuple[bool, List[str]]:
    """Validate incomplete candidate."""
    candidate = payload.answer
    ok, reasons = validate_common(candidate, reference)

    if len(key_points) < 2:
        reasons.append(f"Incomplete variant only valid when >= 2 key points (got {len(key_points)})")

    if not payload.dropped_key_points:
        reasons.append("dropped_key_points list is empty")

    cand_words = set(get_content_words(candidate))
    cand_stems = {stem(w) for w in cand_words}

    # Identify retained key points
    retained_kps = [kp for kp in key_points if kp not in payload.dropped_key_points]
    if not retained_kps:
        reasons.append("All key points were dropped; at least one must remain represented")
    else:
        # At least one retained key point must remain represented (content recall >= 0.50)
        recalls = [compute_content_word_recall(candidate, rkp) for rkp in retained_kps]
        best_recall = max(recalls) if recalls else 0.0
        if best_recall < 0.50:
            reasons.append(f"No retained key point is sufficiently represented (best recall {best_recall:.1%} < 50.0%)")

    # Distinctive tokens of each dropped key point:
    # (its tokens) - (tokens of retained key points) - stopwords
    retained_tokens = set()
    for rkp in retained_kps:
        retained_tokens.update(get_content_words(rkp))

    for dkp in payload.dropped_key_points:
        dkp_words = set(get_content_words(dkp)) - INCOMPLETE_IGNORE_TOKENS
        distinctive = dkp_words - retained_tokens
        if not distinctive:
            distinctive = dkp_words  # fallback if all overlapped
        distinctive = distinctive - INCOMPLETE_IGNORE_TOKENS

        if distinctive:
            absent_tokens = [t for t in distinctive if t not in cand_words and stem(t) not in cand_stems]
            absent_ratio = len(absent_tokens) / len(distinctive)
            if absent_ratio < 0.70:
                present = distinctive - set(absent_tokens)
                reasons.append(
                    f"Dropped key point distinctive tokens not sufficiently absent: {absent_ratio:.1%} absent < 70.0% (present: {present})"
                )

    return (len(reasons) == 0), reasons


def validate_unsupported_addition(
    payload: UnsupportedAdditionPayload,
    reference: str,
) -> Tuple[bool, List[str]]:
    """Validate unsupported_addition."""
    candidate = payload.answer
    ok, reasons = validate_common(candidate, reference)

    if not payload.added_claims:
        reasons.append("added_claims list is empty")

    for claim in payload.added_claims:
        # Must appear in candidate (fuzzy partial >= 80)
        cand_match = fuzz.partial_ratio(claim.lower(), candidate.lower())
        if cand_match < 80.0:
            reasons.append(f"Added claim '{claim}' does not appear in candidate (ratio {cand_match:.1f} < 80)")

        # Must NOT appear in reference (fuzzy partial < 60)
        ref_match = fuzz.partial_ratio(claim.lower(), reference.lower())
        if ref_match >= 60.0:
            reasons.append(f"Added claim '{claim}' already appears in reference (ratio {ref_match:.1f} >= 60)")

    return (len(reasons) == 0), reasons


def validate_off_target(
    payload: OffTargetPayload,
    reference: str,
) -> Tuple[bool, List[str]]:
    """Validate off_target candidate."""
    candidate = payload.answer
    ok, reasons = validate_common(candidate, reference)

    # 1. Content-word Jaccard against reference below 0.35
    jaccard = compute_content_word_jaccard(candidate, reference)
    if jaccard >= 0.35:
        reasons.append(f"off_target content-word Jaccard too high against reference: {jaccard:.3f} >= 0.35")

    # 2. None of reference's numbers appear in candidate
    ref_nums = set(extract_numeric_tokens(reference))
    cand_nums = set(extract_numeric_tokens(candidate))
    shared_nums = ref_nums & cand_nums
    if shared_nums:
        reasons.append(f"off_target contains reference numbers: {shared_nums}")

    return (len(reasons) == 0), reasons


def validate_item(
    item_type: CandidateType,
    candidate_answer: str,
    reference: str,
    key_points: List[str],
    faithful_concise: Optional[str] = None,
    subtle_error_payload: Optional[SubtleErrorPayload] = None,
    incomplete_payload: Optional[IncompletePayload] = None,
    unsupported_payload: Optional[UnsupportedAdditionPayload] = None,
    off_target_payload: Optional[OffTargetPayload] = None,
) -> ValidationResult:
    """Run validation for a candidate item and return ValidationResult."""
    if item_type == "faithful_concise":
        ok, reasons = validate_faithful(candidate_answer, reference, is_spoken=False)
    elif item_type == "faithful_spoken":
        ok, reasons = validate_faithful(
            candidate_answer, reference, is_spoken=True, faithful_concise=faithful_concise
        )
    elif item_type == "subtle_error":
        if not subtle_error_payload:
            return ValidationResult(auto_ok=False, reasons=["Missing subtle_error payload"])
        ok, reasons = validate_subtle_error(subtle_error_payload, reference)
    elif item_type == "incomplete":
        if not incomplete_payload:
            return ValidationResult(auto_ok=False, reasons=["Missing incomplete payload"])
        ok, reasons = validate_incomplete(incomplete_payload, reference, key_points)
    elif item_type == "unsupported_addition":
        if not unsupported_payload:
            return ValidationResult(auto_ok=False, reasons=["Missing unsupported_addition payload"])
        ok, reasons = validate_unsupported_addition(unsupported_payload, reference)
    elif item_type == "off_target":
        if not off_target_payload:
            return ValidationResult(auto_ok=False, reasons=["Missing off_target payload"])
        ok, reasons = validate_off_target(off_target_payload, reference)
    else:
        return ValidationResult(auto_ok=False, reasons=[f"Unknown candidate type '{item_type}'"])

    return ValidationResult(auto_ok=ok, reasons=reasons)


def get_validator_version() -> str:
    """Compute SHA256 hex digest of src/validate_candidates.py."""
    p = Path(__file__)
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_dropped_question_ids(data_dir: Path | str = "data") -> Set[str]:
    """Load dropped question IDs from dropped_questions.jsonl, always including 'q006'."""
    dropped: Set[str] = {"q006"}
    dpath = Path(data_dir)
    drop_file = dpath / "dropped_questions.jsonl"
    if drop_file.is_file():
        try:
            with open(drop_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        obj = json.loads(line)
                        if "id" in obj:
                            dropped.add(obj["id"])
        except Exception:
            pass
    return dropped


def validate_candidates_cli() -> None:
    """CLI runner to validate candidates from items_all.jsonl or raw_generations.jsonl."""
    import argparse
    from src.build_candidates import revalidate_offline

    parser = argparse.ArgumentParser(description="Validate generated candidates offline.")
    parser.add_argument(
        "--raw-path",
        default="data/candidates/raw_generations.jsonl",
        help="Path to raw_generations.jsonl for offline revalidation",
    )
    args = parser.parse_args()
    revalidate_offline(args.raw_path)


if __name__ == "__main__":
    validate_candidates_cli()

