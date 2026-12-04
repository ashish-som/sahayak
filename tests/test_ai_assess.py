import ai_assess
from ai_assess import Assessment, Criterion, assess_one, mask_pii, score_assessment, verify_quote

NARRATIVE = ("I have lived in this area for many years. My father has a heart condition and we spend "
             "about 4000 a month on his medicines. We are staying with relatives since we could not pay rent.")


def make(**ratings):
    """Assessment with every criterion 'none' unless given as (rating, evidence)."""
    crits = {c: Criterion(rating="none", evidence="", reason="")
             for c in ["income_shock", "medical_burden", "caregiving_load", "housing_insecurity"]}
    for c, (rating, evidence) in ratings.items():
        crits[c] = Criterion(rating=rating, evidence=evidence, reason="test")
    return Assessment(**crits)


def test_exact_quote_verified():
    assert verify_quote("We are staying with relatives since we could not pay rent.", NARRATIVE)


def test_quote_with_case_and_spacing_differences_verified():
    assert verify_quote('  "my father has a heart   condition"  ', NARRATIVE)


def test_quote_with_different_punctuation_verified():
    narrative = "Since the flood, we owe 60,000 rupees and can't pay the single-parent school fees."
    assert verify_quote("we owe 60000 rupees and cant pay the single parent school fees", narrative)


def test_quote_with_one_changed_word_rejected():
    # the model added "I" to words from the middle of a sentence: not the applicant's exact words
    narrative = "He had surgery last year and still owe the hospital 60000 rupees."
    assert verify_quote("still owe the hospital 60000 rupees", narrative)
    assert not verify_quote("I still owe the hospital 60000 rupees.", narrative)


def test_quote_with_reversed_meaning_rejected():
    assert not verify_quote("We are staying with relatives since we could pay rent.", NARRATIVE)


def test_quote_must_match_whole_words():
    assert not verify_quote("my father has a heart condition and we sp", NARRATIVE)


def test_made_up_quote_rejected():
    assert not verify_quote("I lost my job at the garment factory in March.", NARRATIVE)


def test_too_short_quote_rejected():
    assert not verify_quote("my father", NARRATIVE)


def test_rating_without_evidence_scores_zero():
    out = score_assessment(make(medical_burden=("strong", "")), NARRATIVE)
    assert out["points"]["medical_burden"] == 0
    assert "EMPTY_EVIDENCE:medical_burden" in out["flags"]


def test_unverified_quote_scores_zero():
    out = score_assessment(make(income_shock=("strong", "I lost my job last month.")), NARRATIVE)
    assert out["points"]["income_shock"] == 0
    assert "UNVERIFIED_EVIDENCE:income_shock" in out["flags"]


def test_verified_quote_scores_points():
    quote = "We are staying with relatives since we could not pay rent."
    out = score_assessment(make(housing_insecurity=("strong", quote)), NARRATIVE)
    assert out["points"]["housing_insecurity"] == 5
    assert out["ai_score"] == 5


def test_ai_score_never_exceeds_20():
    q = "My father has a heart condition"
    out = score_assessment(make(income_shock=("strong", q), medical_burden=("strong", q),
                                caregiving_load=("strong", q), housing_insecurity=("strong", q)), NARRATIVE)
    assert out["ai_score"] <= 20


def test_mask_phone_numbers():
    text, n = mask_pii("Call me on 98450 12345 or +91 9845012345.")
    assert text == "Call me on [PHONE] or [PHONE]." and n == 2


def test_mask_ids_and_email():
    text, _ = mask_pii("Aadhaar 1234 5678 9012, PAN ABCDE1234F, mail lakshmi.g@example.com")
    assert text == "Aadhaar [ID], PAN [ID], mail [EMAIL]"


def test_mask_applicant_name():
    text, n = mask_pii("I am Lakshmi Gowda and lakshmi is my name.", "Lakshmi Gowda")
    assert text == "I am [NAME] [NAME] and [NAME] is my name." and n == 3


def test_amounts_are_not_masked():
    text = "We spend about 4000 a month and still owe the hospital 60000 rupees."
    assert mask_pii(text) == (text, 0)


def test_one_failure_does_not_raise(monkeypatch):
    def broken(app_id, narrative):
        raise KeyError("boom")
    monkeypatch.setattr(ai_assess, "use_mock", lambda: True)
    monkeypatch.setattr(ai_assess, "mock_response", broken)
    result = assess_one("APP-0001", NARRATIVE)
    assert result["status"] == "AI_UNAVAILABLE" and "KeyError" in result["error"]
