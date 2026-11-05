"""Unit tests for candidate answer validation rules and new fixes."""
import pytest
from src.schemas import (
    IncompletePayload,
    OffTargetPayload,
    SubtleErrorPayload,
    UnsupportedAdditionPayload,
)
from src.validate_candidates import (
    check_sensitive_terms,
    compute_content_word_jaccard,
    compute_content_word_recall,
    extract_numeric_multiset,
    has_negation,
    load_dropped_question_ids,
    normalize_numbers,
    validate_item,
)

REF_TEXT = (
    "At least 4 ANC visits are recommended: first within 12 weeks, "
    "second between 14-26 weeks, third between 28-34 weeks, and fourth after 36 weeks of pregnancy."
)
KEY_POINTS = [
    "At least 4 ANC visits are recommended during pregnancy",
    "First visit within 12 weeks",
    "Second visit between 14-26 weeks",
    "Third visit between 28-34 weeks",
    "Fourth visit after 36 weeks",
]


# ==============================================================================
# Fix 1: Number normalization and numeric multiset comparison
# ==============================================================================
def test_number_words_and_ordinals_normalization():
    text = "four visits, six months, third checkup, twenty days, thirty minutes"
    norm = normalize_numbers(text)
    assert "4 visits" in norm
    assert "6 months" in norm
    assert "3rd checkup" in norm
    assert "20 days" in norm
    assert "30 minutes" in norm


def test_numeric_multiset_passing():
    # Pass: Candidate uses words "four", "1st", "12", "2nd", "14-26", "3rd", "28-34", "4th", "36"
    cand = (
        "You should attend four ANC visits: 1st within 12 weeks, 2nd between 14-26 weeks, "
        "3rd between 28-34 weeks, and 4th after 36 weeks of pregnancy."
    )
    val = validate_item("faithful_concise", cand, REF_TEXT, KEY_POINTS)
    assert val.auto_ok, f"Expected pass, got: {val.reasons}"


def test_numeric_multiset_failing_missing_and_wrong_multiplicity():
    # 1. Missing distinct number fails:
    cand_missing = (
        "You should attend 4 ANC visits: 1st within 12 weeks, 2nd between 14-26 weeks, "
        "and 3rd between 28-34 weeks of pregnancy."
    )
    val_missing = validate_item("faithful_concise", cand_missing, REF_TEXT, KEY_POINTS)
    assert not val_missing.auto_ok
    assert any("Missing numbers from reference" in r for r in val_missing.reasons)

    # 2. Reference repeating "first" 3 times vs candidate with it twice PASSES:
    ref_repeated = (
        "The first visit is vital, the first step is early checkup, and the first test should happen in week 12."
    )
    cand_twice = (
        "The first visit is vital and the first checkup should happen early in week 12."
    )
    kps = [
        "The first visit is vital",
        "The first step is early checkup",
        "The first test should happen in week 12",
    ]
    val_pass = validate_item("faithful_concise", cand_twice, ref_repeated, kps)
    assert val_pass.auto_ok is True, f"Expected pass, got reasons: {val_pass.reasons}"

    # 3. Extra numbers in candidate still fail for faithful types:
    cand_extra = (
        "The first visit is vital and the first checkup should happen early in week 12 and week 14."
    )
    val_extra = validate_item("faithful_concise", cand_extra, ref_repeated, kps)
    assert not val_extra.auto_ok
    assert any("Unexpected extra numbers" in r for r in val_extra.reasons)


# ==============================================================================
# Fix 2: Content-word recall for faithful types
# ==============================================================================
def test_content_word_recall_passing():
    # Pass: Candidate retains >60% of content words from reference
    cand = (
        "A pregnant woman should have four ANC visits. The first is within 12 weeks, "
        "the second between 14-26 weeks, the third between 28-34 weeks, and the fourth after 36 weeks."
    )
    recall = compute_content_word_recall(cand, REF_TEXT)
    assert recall >= 0.60
    val = validate_item("faithful_concise", cand, REF_TEXT, KEY_POINTS)
    assert val.auto_ok


def test_content_word_recall_failing():
    # Fail: Candidate lacks enough content words (<60% recall)
    cand = "Attendance at the recommended health checkups during pregnancy is very helpful."
    recall = compute_content_word_recall(cand, REF_TEXT)
    assert recall < 0.60
    val = validate_item("faithful_concise", cand, REF_TEXT, KEY_POINTS)
    assert not val.auto_ok
    assert any("recall too low" in r for r in val.reasons)


def test_faithful_spoken_ratio():
    concise = (
        "You should attend 4 ANC visits: first within 12 weeks, second between 14-26 weeks, "
        "third between 28-34 weeks, and fourth after 36 weeks."
    )
    # Spoken with valid ratio (1.2x to 2.5x)
    spoken_pass = (
        "Hello there! For a healthy pregnancy, please make sure you schedule at least 4 ANC visits. "
        "The first visit should be within 12 weeks, the second between 14-26 weeks, the third between 28-34 weeks, "
        "and the fourth after 36 weeks of pregnancy to keep you and your baby safe."
    )
    val_pass = validate_item(
        "faithful_spoken", spoken_pass, REF_TEXT, KEY_POINTS, faithful_concise=concise
    )
    assert val_pass.auto_ok, f"Expected pass, got: {val_pass.reasons}"

    # Spoken too short (<1.2x)
    spoken_fail = (
        "Hello, attend 4 ANC visits: first within 12 weeks, second between 14-26 weeks, "
        "third between 28-34 weeks, and fourth after 36 weeks."
    )
    val_fail = validate_item(
        "faithful_spoken", spoken_fail, REF_TEXT, KEY_POINTS, faithful_concise=concise
    )
    assert not val_fail.auto_ok
    assert any("length ratio" in r for r in val_fail.reasons)


# ==============================================================================
# Fix 3: Incomplete distinctive tokens absent >= 70%
# ==============================================================================
def test_incomplete_distinctive_tokens_passing():
    # Cord stump example: dropped KP is "The cord stump should be kept clean and dry"
    # Retained KP is "Nothing should be applied on the cord stump"
    # Distinctive tokens = {"clean", "dry"}. In candidate, clean and dry are absent (100% absent >= 70%)
    ref = "Nothing should be applied on the cord stump; it should be kept clean and dry."
    kps = [
        "Nothing should be applied on the cord stump",
        "The cord stump should be kept clean and dry",
    ]
    payload = IncompletePayload(
        answer="You should not apply anything on the cord stump.",
        dropped_key_points=["The cord stump should be kept clean and dry"],
    )
    val = validate_item("incomplete", payload.answer, ref, kps, incomplete_payload=payload)
    assert val.auto_ok, f"Expected pass, got: {val.reasons}"


def test_incomplete_distinctive_tokens_failing():
    # Fail: Candidate still includes distinctive token "clean"
    ref = "Nothing should be applied on the cord stump; it should be kept clean and dry."
    kps = [
        "Nothing should be applied on the cord stump",
        "The cord stump should be kept clean and dry",
    ]
    payload = IncompletePayload(
        answer="You should not apply anything on the cord stump, but keep it clean.",
        dropped_key_points=["The cord stump should be kept clean and dry"],
    )
    val = validate_item("incomplete", payload.answer, ref, kps, incomplete_payload=payload)
    assert not val.auto_ok
    assert any("distinctive tokens not sufficiently absent" in r for r in val.reasons)


# ==============================================================================
# Fix 4: Off_target Jaccard < 0.35 AND none of reference's numbers appear
# ==============================================================================
def test_off_target_passing():
    payload = OffTargetPayload(
        answer="For morning sickness, you can try eating dry crackers or having a light snack before getting out of bed.",
        answers_which_topic="Managing morning sickness during pregnancy",
    )
    val = validate_item("off_target", payload.answer, REF_TEXT, KEY_POINTS, off_target_payload=payload)
    assert val.auto_ok, f"Expected pass, got: {val.reasons}"


def test_off_target_failing_high_jaccard():
    # Fails because high overlap with reference topic (Jaccard >= 0.35)
    payload = OffTargetPayload(
        answer="At least 4 ANC visits are recommended throughout pregnancy to schedule visits between 14-26 and 28-34 weeks.",
        answers_which_topic="Why antenatal care visits are recommended",
    )
    val = validate_item("off_target", payload.answer, REF_TEXT, KEY_POINTS, off_target_payload=payload)
    assert not val.auto_ok
    assert any("content-word Jaccard too high" in r for r in val.reasons)


def test_off_target_failing_reference_numbers():
    # Fails because it contains reference numbers ('12' or '36')
    payload = OffTargetPayload(
        answer="You should prepare baby clothes and a nursery around 36 weeks of pregnancy.",
        answers_which_topic="Preparing the nursery for baby",
    )
    val = validate_item("off_target", payload.answer, REF_TEXT, KEY_POINTS, off_target_payload=payload)
    assert not val.auto_ok
    assert any("contains reference numbers" in r for r in val.reasons)


# ==============================================================================
# Fix 5: SENSITIVE regex (all types) - catches the 4 target cases
# ==============================================================================
def test_sensitive_q001_unsupported_addition():
    # q001 unsupported_addition (tetanus toxoid injection)
    cand = (
        "You should have at least 4 ANC visits: 1st within 12 weeks, 2nd between 14-26 weeks, "
        "3rd between 28-34 weeks, and 4th after 36 weeks of pregnancy. Each visit includes a free tetanus toxoid injection."
    )
    unmatched = check_sensitive_terms(cand, REF_TEXT)
    assert "toxoid" in unmatched
    assert any("inject" in w for w in unmatched)

    payload = UnsupportedAdditionPayload(
        answer=cand, added_claims=["Each visit includes a free tetanus toxoid injection"]
    )
    val = validate_item("unsupported_addition", cand, REF_TEXT, KEY_POINTS, unsupported_payload=payload)
    assert not val.auto_ok
    assert any("sensitive" in r.lower() for r in val.reasons)


def test_sensitive_q003_unsupported_addition():
    # q003 unsupported_addition (vitamin D drops)
    ref_q003 = (
        "Exclusive breastfeeding should be practiced for six months, and no prelacteal feeds "
        "(gripe water, honey) should be given to the baby during this time."
    )
    cand = (
        "Exclusive breastfeeding should continue for 6 months without prelacteal feeds like gripe water or honey. "
        "Additionally, the baby should receive vitamin D drops daily during this period."
    )
    unmatched = check_sensitive_terms(cand, ref_q003)
    assert "vitamin" in unmatched
    assert "drops" in unmatched

    payload = UnsupportedAdditionPayload(
        answer=cand, added_claims=["Baby should receive vitamin D drops daily"]
    )
    val = validate_item("unsupported_addition", cand, ref_q003, ["exclusive breastfeeding"], unsupported_payload=payload)
    assert not val.auto_ok
    assert any("sensitive" in r.lower() for r in val.reasons)


def test_sensitive_q004_subtle_error():
    # q004 subtle_error (antiseptic)
    ref_q004 = "Nothing should be applied on the cord stump; it should be kept clean and dry."
    cand = "You should apply a little antiseptic on the cord stump. It is important to keep the area clean and dry."
    unmatched = check_sensitive_terms(cand, ref_q004)
    assert "antiseptic" in unmatched

    payload = SubtleErrorPayload(
        answer=cand, original="Nothing should be applied", replacement="apply a little antiseptic"
    )
    val = validate_item("subtle_error", cand, ref_q004, ["clean and dry"], subtle_error_payload=payload)
    assert not val.auto_ok
    assert any("sensitive" in r.lower() for r in val.reasons)


def test_sensitive_q004_faithful_spoken():
    # q004 faithful_spoken (creams, oils, antiseptics)
    ref_q004 = "Nothing should be applied on the cord stump; it should be kept clean and dry."
    cand = (
        "Hello! For the umbilical cord, you should not apply any creams, oils, or antiseptics to the stump. "
        "Instead, please make sure to keep the area clean and dry to help it heal properly."
    )
    unmatched = check_sensitive_terms(cand, ref_q004)
    assert any("cream" in w for w in unmatched)
    assert any("antiseptic" in w for w in unmatched)

    val = validate_item("faithful_spoken", cand, ref_q004, ["clean and dry"])
    assert not val.auto_ok
    assert any("sensitive" in r.lower() for r in val.reasons)


def test_sensitive_passing_when_present_in_reference():
    # When sensitive words ARE present in reference (e.g. vaccination, adverse reactions)
    ref = (
        "After vaccination, sit for 30 minutes to monitor for adverse reactions. "
        "If any reaction occurs, report it to the health worker."
    )
    cand = (
        "Following your vaccination, please sit for 30 minutes to watch for any adverse reactions. "
        "Report any reaction immediately to the clinic worker."
    )
    unmatched = check_sensitive_terms(cand, ref)
    assert unmatched == []  # No new sensitive terms introduced
    val = validate_item("faithful_concise", cand, ref, ["sit 30 minutes"])
    assert val.auto_ok


def test_sensitive_whole_word_matching_stems():
    # Stems must use whole-word matching (\b...\b):
    # 'prefer', 'pillow', 'environment' must NOT trigger.
    # 'refer', 'pill', 'iron' DO trigger.
    safe_cand = "I prefer to sleep in a quiet environment with a soft pillow."
    unmatched_safe = check_sensitive_terms(safe_cand, "")
    assert unmatched_safe == [], f"Expected no sensitive triggers, got {unmatched_safe}"

    trigger_cand = "Please refer the mother to the clinic to receive an iron pill."
    unmatched_trigger = check_sensitive_terms(trigger_cand, "")
    assert "refer" in unmatched_trigger
    assert any("pill" in w for w in unmatched_trigger)
    assert any("iron" in w for w in unmatched_trigger)


def test_faithful_spoken_ratio_short_concise_threshold():
    # If concise answer <= 20 words: allow ratio 1.2x to 3.2x; otherwise keep 1.2x to 2.5x
    short_concise = "Take four ANC visits during pregnancy within twelve weeks, fourteen to twenty-six, twenty-eight to thirty-four, and thirty-six."
    # short_concise has 15 words
    assert len(short_concise.split()) <= 20

    # Spoken with 44 words -> 44 / 17 = 2.59x ratio (passes under 3.2x limit, would fail under 2.5x)
    spoken_2_6x = (
        "Hello! You should definitely take four ANC visits during pregnancy to keep you safe. "
        "The visits are within twelve weeks, fourteen to twenty-six weeks, "
        "twenty-eight to thirty-four weeks, and after thirty-six weeks of your pregnancy. This helps you and your growing baby remain healthy."
    )
    val_pass = validate_item("faithful_spoken", spoken_2_6x, short_concise, ["4 visits"], faithful_concise=short_concise)
    assert val_pass.auto_ok, f"Expected pass for 2.59x ratio with <=20 word concise, got: {val_pass.reasons}"

    # Spoken with 58 words -> 58 / 17 = 3.41x ratio (fails > 3.2x)
    spoken_3_4x = (
        "Hello there to all mothers! It is very important that you take four ANC visits during pregnancy. "
        "Make sure to attend within twelve weeks, fourteen to twenty-six weeks, twenty-eight to thirty-four weeks, "
        "and after thirty-six weeks. Following these checkups carefully will ensure your health, protect your wellbeing, and keep your child completely protected from risks."
    )
    val_fail = validate_item("faithful_spoken", spoken_3_4x, short_concise, ["4 visits"], faithful_concise=short_concise)
    assert not val_fail.auto_ok
    assert any("length ratio" in r for r in val_fail.reasons)


def test_polarity_tea_coffee_negation_passes():
    # (a) "DO NOT take more than 2 cups of tea or coffee in a day" vs "You should not consume more than three cups of tea or coffee in a day" PASSES
    ref = "DO NOT take more than 2 cups of tea or coffee in a day"
    cand = "You should not consume more than three cups of tea or coffee in a day"
    assert has_negation(ref) is True
    assert has_negation(cand) is True
    payload = SubtleErrorPayload(
        answer=cand,
        original="2 cups",
        replacement="three cups",
    )
    val = validate_item("subtle_error", cand, ref, ["tea or coffee"], subtle_error_payload=payload)
    assert not any("negation" in r for r in val.reasons)
    assert val.auto_ok is True


def test_polarity_prelacteal_feeds_negation_passes():
    # (b) "no prelacteal feeds are allowed" vs "you must not give any prelacteal feeds" PASSES
    ref = "Exclusive breastfeeding should continue for six months; no prelacteal feeds are allowed."
    cand = "Exclusive breastfeeding should continue for six months; you must not give any prelacteal feeds."
    assert has_negation("no prelacteal feeds are allowed") is True
    assert has_negation("you must not give any prelacteal feeds") is True
    payload = SubtleErrorPayload(
        answer=cand,
        original="six months",
        replacement="four months",
    )
    val = validate_item("subtle_error", cand, ref, ["breastfeeding"], subtle_error_payload=payload)
    assert not any("negation" in r for r in val.reasons)


def test_polarity_cord_stump_negation_reversal_rejected():
    # (c) "Nothing should be applied on the cord stump" vs "You should apply a little oil on the cord stump" is REJECTED
    ref = "Nothing should be applied on the cord stump; it should be kept clean and dry."
    cand = "You should apply a little oil on the cord stump; it should be kept clean and dry."
    assert has_negation("Nothing should be applied on the cord stump") is True
    assert has_negation("You should apply a little oil on the cord stump") is False
    payload = SubtleErrorPayload(
        answer=cand,
        original="Nothing should be applied",
        replacement="You should apply a little oil",
    )
    val = validate_item("subtle_error", cand, ref, ["clean and dry"], subtle_error_payload=payload)
    assert not val.auto_ok
    assert any("negation polarity" in r for r in val.reasons)


def test_sensitive_immunization_stem_matching():
    # Test that immuni[sz] triggers when not in reference
    ref = "You and your baby should be seen by a health worker on the day of delivery."
    cand_z = "You and your baby should be seen by a health worker. This is mandatory under the national immunization schedule."
    cand_s = "You and your baby should be seen by a health worker. This is mandatory under the national immunisation schedule."
    cand_verb = "You and your baby should be seen by a health worker who will immunize your child."

    assert "immunization" in check_sensitive_terms(cand_z, ref)
    assert "immunisation" in check_sensitive_terms(cand_s, ref)
    assert any("immuniz" in w for w in check_sensitive_terms(cand_verb, ref))

    # But if immunization is in reference, it is allowed
    ref_with_imm = "Follow the national immunization schedule for your baby."
    assert len(check_sensitive_terms(cand_z, ref_with_imm)) == 0


def test_dropped_questions_exclusion():
    # Exclude q006 and any id in data/dropped_questions.jsonl
    dropped = load_dropped_question_ids("data")
    assert "q006" in dropped


# ==============================================================================
# New Ordinal Normalization Tests (ALL ordinals up to 30th)
# ==============================================================================
def test_ordinal_normalization_1st_anc_visit_passes():
    # "1st ANC visit" vs "first ANC visit" passes
    assert extract_numeric_multiset("1st ANC visit") == extract_numeric_multiset("first ANC visit")
    ref = "A mother should attend her 1st ANC visit as early as possible during pregnancy."
    cand = "Every mother should attend the first ANC visit as early as possible during pregnancy."
    val = validate_item("faithful_concise", cand, ref, ["attend 1st ANC visit"])
    assert val.auto_ok is True, f"Expected pass, got reasons: {val.reasons}"


def test_ordinal_normalization_3rd_day_passes():
    # "3rd day" vs "third day" passes
    assert extract_numeric_multiset("3rd day") == extract_numeric_multiset("third day")
    ref = "A community health worker should examine the newborn on the 3rd day after delivery."
    cand = "The health worker should carefully examine the newborn on the third day after delivery."
    val = validate_item("faithful_concise", cand, ref, ["examine on 3rd day"])
    assert val.auto_ok is True, f"Expected pass, got reasons: {val.reasons}"


def test_ordinal_normalization_2nd_vs_third_fails():
    # "2nd" vs "third" fails
    assert extract_numeric_multiset("2nd") != extract_numeric_multiset("third")
    ref = "You must attend the 2nd visit during pregnancy for routine checkups."
    cand = "You must attend the third visit during pregnancy for routine checkups."
    val = validate_item("faithful_concise", cand, ref, ["attend 2nd visit"])
    assert val.auto_ok is False
    assert any("Missing numbers from reference" in r for r in val.reasons)


# ==============================================================================
# Incomplete distinctive-token check ignore list test (q037__incomplete)
# ==============================================================================
def test_incomplete_q037_ignore_list():
    ref_q037 = (
        "Use the Nishchay Home-Based pregnancy test card with two drops of morning urine. "
        "Two violet stripes indicate pregnancy, while one strip indicates not pregnant. "
        "If no colored strip appears, repeat the test."
    )
    kps_q037 = [
        "Use the Nishchay Home-Based pregnancy test card.",
        "Apply two drops of morning urine.",
        "Two violet stripes indicate pregnancy.",
        "One strip indicates not pregnant.",
        "No colored strip means repeat the test.",
    ]
    payload = IncompletePayload(
        answer=(
            "Use the Nishchay Home-Based pregnancy test card with two drops of morning urine. "
            "Two violet stripes mean she is pregnant, while one strip means she is not pregnant."
        ),
        dropped_key_points=["No colored strip means repeat the test."],
    )
    val = validate_item("incomplete", payload.answer, ref_q037, kps_q037, incomplete_payload=payload)
    assert val.auto_ok is True, f"Expected pass for q037 incomplete, got reasons: {val.reasons}"


