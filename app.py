"""Streamlit app: overview, shortlist, officer decision, fairness and quality."""
import pandas as pd
import streamlit as st

from ai_assess import CRITERIA, assess_one, load_cache, narrative_hash, save_cache
from config import AI_MAX, APPLICATIONS_PATH, POLICY, POLICY_VERSION, PROMPT_VERSION
from llm import model_name, use_mock
from scoring import inr, load_applications, score_applications

st.set_page_config(page_title="Sahayak · Benefit Application Prioritisation", layout="wide")

FLAG_TEXT = {
    "INVALID_VALUE": "Some values are outside the allowed range",
    "DUPLICATE": "The same app_id was submitted more than once",
    "NO_NARRATIVE": "No hardship statement, so no AI points",
    "AI_UNAVAILABLE": "AI assessment failed; read the statement manually",
    "INCONSISTENT_EMPLOYMENT": "Listed as employed, but the statement describes a strong loss of income",
    "UNVERIFIED_EVIDENCE": "AI quote for {} was not found in the statement, so it scored 0",
    "EMPTY_EVIDENCE": "AI rated {} without a quote, so it scored 0",
}


def explain(flag):
    kind, _, criterion = flag.partition(":")
    return FLAG_TEXT.get(kind, kind).format(criterion.replace("_", " "))


def sidebar():
    st.sidebar.title("Sahayak")
    st.sidebar.header("Data")
    uploaded = st.sidebar.file_uploader("Applications CSV", type="csv",
                                        help=f"Leave empty to use {APPLICATIONS_PATH.name}")

    # always say where the AI ratings came from, so a demo is never mistaken for the real thing
    if use_mock():
        st.sidebar.info("Demo mode: AI ratings are simulated from test data, not a live model.")
    else:
        st.sidebar.success(f"AI ratings: live model ({model_name()}).")

    # weights are policy: letting the person who picks the 50 also tune the ranking invites bias
    st.sidebar.header(f"Policy {POLICY_VERSION}")
    weights = ", ".join(f"{k} {v}" for k, v in POLICY["weights"].items())
    st.sidebar.markdown(f"- Income up to {inr(POLICY['max_income'])} a year\n"
                        f"- At least {POLICY['min_residency_years']} years' residency\n"
                        f"- Age {POLICY['min_age']} or over\n"
                        f"- Structured score /80: {weights}\n"
                        f"- AI evidence up to {AI_MAX} points, verified quotes only\n"
                        f"- Shortlist {POLICY['shortlist_size']}, fund {POLICY['final_size']}\n"
                        f"- Close call: within {POLICY['close_call_band']} points of the cutoff")
    st.sidebar.caption(f"Prompt {PROMPT_VERSION}. Policy is read only here; changes go through "
                       "the policy owner and a reviewed code change.")
    return uploaded


def matching_ai(apps, cache):
    # only use a cached result if it was made from this exact narrative
    hashes = dict(zip(apps["app_id"], apps["narrative"].map(narrative_hash)))
    return {k: v for k, v in cache.items() if hashes.get(k) == v.get("narrative_hash")}


def overview_tab(df, ai):
    valid = df[df["valid"]]
    eligible = valid[valid["eligible"]]
    assessed = eligible["app_id"].isin([k for k, v in ai.items() if v["status"] == "OK"])
    counts = {
        "Total": len(df), "Valid": len(valid), "Invalid": len(df) - len(valid),
        "Eligible": len(eligible), "Ineligible": len(valid) - len(eligible),
        "AI-assessed": int(assessed.sum()), "Flagged": int((eligible["flags"].str.len() > 0).sum()),
    }
    for col, (label, n) in zip(st.columns(len(counts)), counts.items()):
        col.metric(label, n)

    st.subheader("Needs manual review")
    needs = df[~df["valid"] | df["flags"].apply(lambda f: "AI_UNAVAILABLE" in f or "NO_NARRATIVE" in f)]
    review = pd.DataFrame({
        "app_id": needs["app_id"],
        "name": needs["name"],
        "reason": [issues or "; ".join(explain(f) for f in flags)
                   for issues, flags in zip(needs["issues"], needs["flags"])],
    })
    st.dataframe(review, hide_index=True, width="stretch")

    st.subheader("Ineligible")
    inel = valid[~valid["eligible"]]
    st.dataframe(inel[["app_id", "name", "household_income_annual", "residency_years", "age",
                       "eligibility_reasons"]].rename(columns={"eligibility_reasons": "reason"}),
                 hide_index=True, width="stretch")


def shortlist_tab(df, ai):
    size = POLICY["shortlist_size"]
    wider = st.toggle(f"Also show ranks {size + 1}-150", help="Look beyond the shortlist the scores produced")
    ranked = df[df["rank"].notna() & (df["rank"] <= (150 if wider else size))].copy()
    cutoff = ranked.loc[ranked["rank"] == min(size, ranked["rank"].max()), "final_score"].iloc[0]
    st.caption(f"Cutoff score at rank {size}: {cutoff:.2f}. Close call = within "
               f"{POLICY['close_call_band']} points of it.")

    ranked["flag_count"] = ranked["flags"].str.len()
    cols = ["rank", "app_id", "name", "final_score", "structured_score", "ai_score",
            "gap_to_cutoff", "flag_count", "close_call"]
    st.dataframe(ranked[cols], hide_index=True, width="stretch", height=380,
                 column_config={
                     "final_score": st.column_config.NumberColumn("final", format="%.2f"),
                     "structured_score": st.column_config.NumberColumn("structured /80", format="%.2f"),
                     "ai_score": st.column_config.NumberColumn("AI /20", format="%.1f"),
                     "gap_to_cutoff": st.column_config.NumberColumn("gap", format="%+.2f"),
                     "close_call": st.column_config.CheckboxColumn("close call"),
                 })

    labels = {r.app_id: f"#{r.rank}  {r.app_id}  {r.name}  ({r.final_score:.2f})"
              for r in ranked.itertuples()}
    app_id = st.selectbox("Applicant details", list(labels), format_func=labels.get)
    if app_id:
        detail_card(ranked[ranked["app_id"] == app_id].iloc[0], ai.get(app_id))


def detail_card(row, ai):
    rejected = st.session_state.rejected.get(row["app_id"], set())
    left, right = st.columns(2)

    with left:
        st.markdown(f"**Structured score: {row['structured_score']:.2f} / 80**")
        points = pd.DataFrame({"points": [row[f"pts_{k}"] for k in POLICY["weights"]]},
                              index=list(POLICY["weights"]))
        st.bar_chart(points, horizontal=True, height=220)
        st.caption("Eligible: " + row["eligibility_reasons"])

    with right:
        st.markdown(f"**AI score: {row['ai_score']:.1f} / {AI_MAX}**")
        if ai is None:
            st.write("Not assessed yet." if row["narrative"].strip() else "No statement to assess.")
        elif ai["status"] != "OK":
            st.warning(f"AI unavailable: {ai.get('error', '')}")
        else:
            for c in CRITERIA:
                rating, quote, ok = ai["ratings"][c], ai["evidence"][c], ai["verified"][c]
                pts = 0 if c in rejected else ai["points"][c]
                mark = "" if ok is None else (" ✓" if ok else " ✗")
                note = " (rejected by officer)" if c in rejected else ""
                st.markdown(f"**{c.replace('_', ' ')}**: {rating}{mark} · {pts} pts{note}")
                if quote:
                    st.caption(f"“{quote}”")
            masked = ai.get("masked", 0)
            st.caption(f"model {ai['model']}, prompt {ai['prompt_version']}"
                       + (f", {masked} personal detail(s) masked before sending" if masked else ""))

    if row["flags"]:
        st.markdown("**Flags**")
        for f in row["flags"]:
            st.write(f"- {explain(f)}")
    with st.expander("Full statement"):
        st.write(row["narrative"] or "_empty_")

    if row["narrative"].strip() and st.button("Re-run AI assessment", key=f"rerun_{row['app_id']}"):
        with st.spinner("Assessing..."):
            result = assess_one(row["app_id"], row["narrative"], row["name"])
        cache = load_cache()
        cache[row["app_id"]] = result
        save_cache(cache)
        st.session_state.ai[row["app_id"]] = result
        st.rerun()


uploaded = sidebar()
try:
    apps = load_applications(uploaded or APPLICATIONS_PATH)
except ValueError as e:
    st.error(f"Could not read the applications file: {e}")
    st.stop()

if "ai" not in st.session_state:
    st.session_state.ai = load_cache()
    st.session_state.rejected = {}
ai = matching_ai(apps, st.session_state.ai)
df = score_applications(apps, ai, rejected=st.session_state.rejected)

st.title("Sahayak")
st.caption("Benefit application prioritisation: rules decide, AI reads, officers choose")
tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Shortlist", "Officer decision", "Fairness and quality"])
with tab1:
    overview_tab(df, ai)
with tab2:
    shortlist_tab(df, ai)
with tab3:
    st.info("Officer decision: next build step.")
with tab4:
    st.info("Fairness and quality: next build step.")
