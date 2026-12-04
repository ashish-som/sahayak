"""A fake LLM for tests, so no test ever calls the API. It answers from the known labels and quotes the
matching sentence exactly; the applicants listed in `wrong` and `invented` get a planted mistake."""
from ai_assess import Assessment
from data_gen import SENTENCES

INVENTED_QUOTE = "My family has no other source of income at all."  # in no statement
FLIP = {"strong": "moderate", "moderate": "strong"}


def make_fake_llm(truth: dict, wrong=(), invented=()):
    """Stand-in for llm.call_llm. truth: {app_id: {criterion: rating}}.
    wrong: these get their first rated criterion one level off (moderate <-> strong).
    invented: these get a made-up quote for their first rated criterion."""
    def call_llm(app_id, narrative, schema):
        answer = {}
        for c, levels in SENTENCES.items():
            rating = truth[app_id][c]
            quote = next((s for lvl in ("strong", "moderate") for s in levels[lvl] if s in narrative), "")
            answer[c] = {"rating": rating, "evidence": quote if rating != "none" else "", "reason": "fake"}
        first = next((c for c in answer if answer[c]["rating"] != "none"), None)
        if first and app_id in wrong:
            answer[first]["rating"] = FLIP[answer[first]["rating"]]
        if first and app_id in invented:
            answer[first]["evidence"] = INVENTED_QUOTE
        return Assessment.model_validate(answer)
    return call_llm
