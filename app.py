"""Streamlit app: overview, shortlist, officer decision, fairness and monitoring."""
from datetime import datetime

import pandas as pd
import streamlit as st

from ai_assess import CRITERIA, assess_one, load_cache, narrative_hash, save_cache
from config import (AI_MAX, APPLICATIONS_PATH, AUDIT_LOG_PATH, FAIRNESS_GAP, POLICY,
                    POLICY_VERSION, PROMPT_VERSION)
from llm import has_key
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


CLOSE_CALL_COL = st.column_config.TextColumn(
    "close call", help=f"Within {POLICY['close_call_band']} points of the cutoff score at rank "
                       f"{POLICY['shortlist_size']}. Information only: worth a closer read.")


def close_call_marker(flags):
    return flags.map({True: "Yes", False: "No"})


def explain(flag):
    kind, _, criterion = flag.partition(":")
    return FLAG_TEXT.get(kind, kind).format(criterion.replace("_", " "))


def results_label(cache):
    """Which model and prompt made the saved AI ratings, e.g. 'gpt-4o-mini, prompt v3'."""
    if not cache:
        return "none saved yet"
    models = "+".join(sorted({r["model"] for r in cache.values()}))
    prompts = "+".join(sorted({r["prompt_version"] for r in cache.values()}))
    return f"{models}, prompt {prompts}"


def sidebar(cache):
    st.sidebar.title("Sahayak")
    st.sidebar.header("Data")
    uploaded = st.sidebar.file_uploader("Applications CSV", type="csv",
                                        help=f"Leave empty to use {APPLICATIONS_PATH.name}")

    # always say where the AI ratings came from and whether they can change
    if has_key():
        st.sidebar.success(f"AI ratings: {results_label(cache)}. Re-run calls the live model.")
    else:
        st.sidebar.info(f"AI ratings: saved results ({results_label(cache)}). Read-only: there is no "
                        "API key here, so the AI cannot be re-run.")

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
    ranked = df[df["rank"].notna() & (df["rank"] <= (150 if wider else size))].reset_index(drop=True)
    cutoff = ranked.loc[ranked["rank"] == min(size, ranked["rank"].max()), "final_score"].iloc[0]
    st.caption(f"Cutoff score at rank {size}: {cutoff:.2f}. Close call = within "
               f"{POLICY['close_call_band']} points of it.")

    ranked["flag_count"] = ranked["flags"].str.len()
    ranked["close_call"] = close_call_marker(ranked["close_call"])
    cols = ["rank", "app_id", "name", "final_score", "structured_score", "ai_score",
            "gap_to_cutoff", "flag_count", "close_call"]
    st.caption("Pick an applicant below the table, or tick the box at the far left of a row. "
               "Clicking a column header sorts; the search icon above the table finds a name.")
    event = st.dataframe(ranked[cols], hide_index=True, width="stretch", height=380,
                         key=f"shortlist_{wider}", on_select="rerun", selection_mode="single-row",
                         column_config={
                             "final_score": st.column_config.NumberColumn("final", format="%.2f"),
                             "structured_score": st.column_config.NumberColumn("structured /80", format="%.2f"),
                             "ai_score": st.column_config.NumberColumn("AI /20", format="%.1f"),
                             "gap_to_cutoff": st.column_config.NumberColumn("gap", format="%+.2f"),
                             "close_call": CLOSE_CALL_COL,
                         })

    # a newly ticked row moves the dropdown to that applicant; the dropdown stays the main control
    s = st.session_state
    picked = event.selection.rows
    clicked = ranked.at[picked[0], "app_id"] if picked and picked[0] < len(ranked) else None
    if clicked and clicked != s.get("last_clicked"):
        s.shortlist_pick = clicked
    s.last_clicked = clicked

    labels = {r.app_id: f"#{r.rank}  {r.app_id}  {r.name}  ({r.final_score:.2f})" for r in ranked.itertuples()}
    if s.get("shortlist_pick") not in labels:
        s.shortlist_pick = ranked.at[0, "app_id"]
    app_id = st.selectbox("Applicant details", list(labels), format_func=labels.get, key="shortlist_pick")
    detail_card(ranked[ranked["app_id"] == app_id].iloc[0], ai.get(app_id))


def ai_ratings(row, ai):
    """AI ratings with quote, verified mark and points; shows officer rejections."""
    rejected = rejected_map().get(row["app_id"], set())
    st.markdown(f"**AI score: {row['ai_score']:.1f} / {AI_MAX}**")
    if ai is None:
        st.write("Not assessed yet." if row["narrative"].strip() else "No statement to assess.")
        return
    if ai["status"] != "OK":
        st.warning(f"AI unavailable: {ai.get('error', '')}")
        return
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


def detail_card(row, ai):
    left, right = st.columns(2)
    with left:
        st.markdown(f"**Structured score: {row['structured_score']:.2f} / 80**")
        points = pd.DataFrame({"points": [row[f"pts_{k}"] for k in POLICY["weights"]]},
                              index=list(POLICY["weights"]))
        st.bar_chart(points, horizontal=True, height=220)
        st.caption("Eligible: " + row["eligibility_reasons"])
    with right:
        ai_ratings(row, ai)

    if row["flags"]:
        st.markdown("**Flags**")
        for f in row["flags"]:
            st.write(f"- {explain(f)}")
    with st.expander("Full statement"):
        st.write(row["narrative"] or "_empty_")

    if has_key() and row["narrative"].strip() and st.button("Re-run AI assessment", key=f"rerun_{row['app_id']}"):
        with st.spinner("Assessing..."):
            result = assess_one(row["app_id"], row["narrative"], row["name"])
        cache = load_cache()
        cache[row["app_id"]] = result
        save_cache(cache)
        st.session_state.ai[row["app_id"]] = result
        st.rerun()


def rejected_map():
    out = {}
    for app_id, criterion in st.session_state.rejections:
        out.setdefault(app_id, set()).add(criterion)
    return out


def needs_reason(df):
    """app_ids whose current choice needs a written reason that is still missing."""
    s, size, top = st.session_state, POLICY["shortlist_size"], POLICY["reason_required_top"]
    missing = []
    for r in df[df["rank"].notna()].itertuples():
        picked = r.app_id in s.selected
        if ((picked and r.rank > size) or (not picked and r.rank <= top)) and not s.reasons.get(r.app_id, "").strip():
            missing.append(r.app_id)
    return missing


def apply_edits(table, key):
    # copy the editor's changes into our own state by app_id, then remount the editor, so a
    # re-ranking (e.g. after an AI rating is rejected) can never apply edits to the wrong row
    s = st.session_state
    for i, change in s[key]["edited_rows"].items():
        app_id = table.at[int(i), "app_id"]
        if "select" in change:
            (s.selected.add if change["select"] else s.selected.discard)(app_id)
        if "reason" in change:
            s.reasons[app_id] = change["reason"] or ""
    s.editor_v += 1


def decision_table(df):
    s = st.session_state
    in_scope = df["rank"].notna() & ((df["rank"] <= POLICY["shortlist_size"]).fillna(False)
                                     | df["app_id"].isin(s.extras))
    rows = df[in_scope]
    table = pd.DataFrame({
        "select": rows["app_id"].isin(s.selected),
        "rank": rows["rank"], "app_id": rows["app_id"], "name": rows["name"],
        "final_score": rows["final_score"], "ai_score": rows["ai_score"], "close_call": close_call_marker(rows["close_call"]),
        "reason": rows["app_id"].map(lambda a: s.reasons.get(a, "")),
    }).reset_index(drop=True)
    key = f"editor_{s.editor_v}"
    st.data_editor(table, key=key, hide_index=True, width="stretch", height=420,
                   disabled=[c for c in table.columns if c not in ("select", "reason")],
                   on_change=apply_edits, args=(table, key),
                   column_config={
                       "select": st.column_config.CheckboxColumn("fund"),
                       "final_score": st.column_config.NumberColumn("final", format="%.2f"),
                       "ai_score": st.column_config.NumberColumn("AI /20", format="%.1f"),
                       "close_call": CLOSE_CALL_COL,
                       "reason": st.column_config.TextColumn("reason", width="large"),
                   })


def add_outside(df):
    s = st.session_state
    outside = df[(df["rank"] > POLICY["shortlist_size"]).fillna(False) & ~df["app_id"].isin(s.extras)]
    query = st.text_input(f"Find an eligible applicant outside the top {POLICY['shortlist_size']}",
                          placeholder="app_id or name")
    if not query:
        return
    hits = outside[outside["app_id"].str.contains(query, case=False, regex=False)
                   | outside["name"].str.contains(query, case=False, regex=False)].head(20)
    if hits.empty:
        st.caption("No eligible applicant outside the shortlist matches that.")
        return
    labels = {r.app_id: f"#{r.rank}  {r.app_id}  {r.name}  ({r.final_score:.2f})" for r in hits.itertuples()}
    pick = st.selectbox("Matches", list(labels), format_func=labels.get)
    if st.button("Add to the decision table"):
        s.extras.append(pick)
        s.editor_v += 1
        st.rerun()


def reject_rating(app_id, criterion):
    s = st.session_state
    s.rejections[(app_id, criterion)] = s.reject_reason.strip()
    s.reject_reason = ""


def review_section(df, ai):
    """Read one applicant's statement next to the AI's ratings, and reject a rating that does not hold up."""
    s = st.session_state
    st.subheader("Review an applicant")
    ranked = df[df["rank"].notna()]
    labels = {r.app_id: f"#{r.rank}  {r.app_id}  {r.name}  ({r.final_score:.2f})" for r in ranked.itertuples()}
    app_id = st.selectbox("Applicant", list(labels), format_func=labels.get, key="review_app")
    if not app_id:
        return
    row = ranked[ranked["app_id"] == app_id].iloc[0]

    left, right = st.columns(2)
    with left:
        st.markdown("**Statement**")
        st.info(row["narrative"] or "No statement.")
        for f in row["flags"]:
            st.caption(f"Flag: {explain(f)}")
    with right:
        ai_ratings(row, ai.get(app_id))

    result = ai.get(app_id, {})
    options = [c for c in CRITERIA if result.get("status") == "OK" and result["points"][c] > 0
               and (app_id, c) not in s.rejections]
    if not options:
        st.caption("No AI points left to reject for this applicant.")
    else:
        st.markdown("**Reject an AI rating** if it does not hold up when you read the statement. "
                    "Its points are removed and the ranking updates.")
        pick, why = st.columns([1, 2])
        criterion = pick.selectbox("Rating", options, key="reject_criterion",
                                   format_func=lambda c: f"{c.replace('_', ' ')}: {result['ratings'][c]} "
                                                         f"({result['points'][c]} pts)")
        why.text_input("Reason for rejecting", key="reject_reason")
        st.button("Reject rating", on_click=reject_rating, args=(app_id, criterion),
                  disabled=not s.get("reject_reason", "").strip())

    if s.rejections:
        st.markdown("**Rejected AI ratings**")
    for (a, c), why in list(s.rejections.items()):
        text, undo = st.columns([6, 1])
        text.write(f"{a} · {c.replace('_', ' ')}: {why}")
        if undo.button("Undo", key=f"undo_{a}_{c}"):
            del s.rejections[(a, c)]
            st.rerun()


def audit_rows(df, ai, officer):
    s, size, top = st.session_state, POLICY["shortlist_size"], POLICY["reason_required_top"]
    now = datetime.now().isoformat(timespec="seconds")
    ranked = df[df["rank"].notna()].set_index("app_id")
    rows = []

    def add(app_id, action, reason):
        # the model and prompt that actually rated this applicant (blank if there was no statement)
        result = ai.get(app_id, {})
        rows.append({"timestamp": now, "officer": officer, "app_id": app_id, "action": action,
                     "ai_rank": int(ranked.at[app_id, "rank"]), "final_score": ranked.at[app_id, "final_score"],
                     "reason": reason, "policy_version": POLICY_VERSION,
                     "prompt_version": result.get("prompt_version", ""), "model": result.get("model", "")})

    for app_id in sorted(s.selected, key=lambda a: ranked.at[a, "rank"]):
        outside = ranked.at[app_id, "rank"] > size
        add(app_id, "SELECTED_OUTSIDE_SHORTLIST" if outside else "SELECTED", s.reasons.get(app_id, ""))
    for app_id in ranked.index[ranked["rank"] <= top]:
        if app_id not in s.selected:
            add(app_id, "SKIPPED_TOP10", s.reasons.get(app_id, ""))
    for (app_id, c), why in s.rejections.items():
        add(app_id, "AI_RATING_REJECTED", f"{c}: {why}")
    return rows


def group_shares(df, col, final_ids):
    """Percentage share of each group in the eligible pool, the shortlist and (once submitted) the final pick."""
    pool = df[df["valid"] & df["eligible"]]
    stages = {"eligible pool": pool, f"top {POLICY['shortlist_size']}": pool[pool["shortlisted"]]}
    if final_ids:
        stages[f"final {POLICY['final_size']}"] = pool[pool["app_id"].isin(final_ids)]
    return pd.DataFrame({name: part[col].value_counts(normalize=True) * 100
                         for name, part in stages.items()}).fillna(0).sort_index()


def highlight_gaps(table):
    base = table["eligible pool"]

    def mark(col):
        return ["background-color: #ffe0b2" if abs(v - b) > FAIRNESS_GAP else "" for v, b in zip(col, base)]
    return table.style.apply(mark).format("{:.1f}%")


def fairness_tab(df, ai):
    st.subheader("Fairness: who gets through at each stage")
    st.caption("Gender, age and district are never used in scoring or sent to the AI. They are used only here, "
               f"to check the results. Highlighted: a share more than {FAIRNESS_GAP} points away from the "
               "eligible pool. This checks representation only; it is not a full fairness analysis.")
    final_ids = st.session_state.final
    if not final_ids:
        st.caption(f"The final {POLICY['final_size']} column appears once the officer submits a selection.")

    df = df.assign(age_band=pd.cut(df["age"], [0, 35, 59, 200], labels=["18-35", "36-59", "60+"]).astype(str))
    for col, title in [("gender", "Gender"), ("age_band", "Age band"), ("district", "District")]:
        table = group_shares(df, col, final_ids)
        st.markdown(f"**{title}**")
        st.dataframe(highlight_gaps(table), width="stretch")
        gaps = [f"{group} in {stage} ({table.at[group, stage]:.1f}% vs {table.at[group, 'eligible pool']:.1f}%)"
                for stage in table.columns[1:] for group in table.index
                if abs(table.at[group, stage] - table.at[group, "eligible pool"]) > FAIRNESS_GAP]
        if gaps:
            st.warning("Check: " + "; ".join(gaps))

    monitoring(df, ai)


def monitoring(df, ai):
    st.subheader("AI monitoring")
    st.caption("Signals that need no answer key, so they work on live applications. Accuracy is measured "
               "offline with eval_report.py before a release, not here.")
    pool = df[df["valid"] & df["eligible"] & df["narrative"].str.strip().ne("")]
    results = [ai[a] for a in pool["app_id"] if a in ai]
    ok = [r for r in results if r["status"] == "OK"]
    rejections = st.session_state.rejections
    failed = [f.split(":")[1] for r in ok for f in r["flags"]
              if f.split(":")[0] in ("UNVERIFIED_EVIDENCE", "EMPTY_EVIDENCE")]

    cols = st.columns(4)
    cols[0].metric("Assessed", f"{len(ok)} / {len(pool)}")
    cols[1].metric("AI unavailable", len(results) - len(ok))
    cols[2].metric("Quotes failing verification", len(failed))
    cols[3].metric("Ratings rejected by officer", len(rejections))
    if not ok:
        return

    rows = {}
    for c in CRITERIA:
        share = pd.Series([r["ratings"][c] for r in ok]).value_counts(normalize=True)
        rows[c.replace("_", " ")] = {"none": share.get("none", 0), "moderate": share.get("moderate", 0),
                                     "strong": share.get("strong", 0), "failed quotes": failed.count(c),
                                     "officer rejections": sum(cc == c for _, cc in rejections)}
    table = pd.DataFrame(rows).T
    st.dataframe(table.style.format("{:.0%}", subset=["none", "moderate", "strong"])
                 .format("{:.0f}", subset=["failed quotes", "officer rejections"]), width="stretch")
    st.caption(f"Ratings: {results_label(ai)}. "
               "Compare these between cycles: a jump in 'strong' ratings, failed quotes or officer rejections "
               "means the prompt, the model or the applications have changed, so re-run the evaluation.")


def decision_tab(df, ai):
    s, final = st.session_state, POLICY["final_size"]
    officer = st.text_input("Officer name")
    st.caption(f"Tick {final} applicants to fund. A reason is required to fund someone outside the top "
               f"{POLICY['shortlist_size']}, or to skip someone in the top {POLICY['reason_required_top']}.")

    # starts empty on purpose: pre-ticking the top 50 nudges officers to rubber-stamp the ranking
    left, right, _ = st.columns([1, 1, 4])
    if left.button(f"Pre-select top {final}"):
        s.selected = set(df.loc[(df["rank"] <= final).fillna(False), "app_id"])
        s.editor_v += 1
        st.rerun()
    if right.button("Clear selection"):
        s.selected = set()
        s.editor_v += 1
        st.rerun()

    decision_table(df)
    add_outside(df)

    missing = needs_reason(df)
    n = len(s.selected)
    st.metric("Selected", f"{n} / {final}")
    if missing:
        st.warning("Reason still needed for: " + ", ".join(missing))

    review_section(df, ai)

    st.divider()
    problems = [msg for bad, msg in [(not officer.strip(), "enter your name"),
                                     (n != final, f"select exactly {final}"),
                                     (bool(missing), "fill in the missing reasons")] if bad]
    if problems:
        st.caption("To submit: " + ", ".join(problems) + ".")
    if st.button("Submit final selection", type="primary", disabled=bool(problems)):
        rows = audit_rows(df, ai, officer.strip())
        pd.DataFrame(rows).to_csv(AUDIT_LOG_PATH, mode="a", header=not AUDIT_LOG_PATH.exists(), index=False)
        s.final = sorted(s.selected)
        st.success(f"Submitted {final} selections ({len(rows)} audit entries written).")
    if AUDIT_LOG_PATH.exists():
        st.download_button("Download audit log", AUDIT_LOG_PATH.read_bytes(),
                           file_name="audit_log.csv", mime="text/csv")


if "ai" not in st.session_state:
    st.session_state.update(ai=load_cache(), selected=set(), extras=[], reasons={}, rejections={},
                            editor_v=0, final=None)

uploaded = sidebar(st.session_state.ai)
try:
    apps = load_applications(uploaded or APPLICATIONS_PATH)
except ValueError as e:
    st.error(f"Could not read the applications file: {e}")
    st.stop()

ai = matching_ai(apps, st.session_state.ai)
df = score_applications(apps, ai, rejected=rejected_map())

st.title("Sahayak")
st.caption("Benefit application prioritisation: rules decide, AI reads, officers choose")
tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Shortlist", "Officer decision", "Fairness and monitoring"])
with tab1:
    overview_tab(df, ai)
with tab2:
    shortlist_tab(df, ai)
with tab3:
    decision_tab(df, ai)
with tab4:
    fairness_tab(df, ai)
