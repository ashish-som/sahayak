"""Offline evaluation: run the current prompt on the labelled evaluation set and write a report to
results/reports/.

  python eval_report.py              real LLM calls (needs OPENAI_API_KEY); already-done answers are reused
  python eval_report.py --dry-run    mock answers, free: checks the pipeline runs, the accuracy means nothing
  python eval_report.py --recheck    re-verify saved quotes after a checker change, no API calls

This is separate from production: its own dataset (data/eval/) and its own results (results/eval/), one file
per model and prompt version. A new prompt goes to production (ai_assess.py) only after its report passes the gate.
The officer app never shows these numbers, because real applications have no answer key.
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd

from ai_assess import CRITERIA, assess_one, evaluate, is_fresh, recheck
from config import (BATCH_WORKERS, EVAL_APPLICATIONS_PATH, EVAL_LABELS_PATH, EVAL_MIN_ACCURACY, EVAL_RESULTS_DIR,
                    LLM_MODEL, POLICY_VERSION, PROMPT_VERSION, REPORTS_DIR)
from llm import model_name, use_mock
from scoring import load_applications

LEVELS = ["none", "moderate", "strong"]


def run_eval(apps: pd.DataFrame, labels: pd.DataFrame, path: Path) -> dict:
    """Assess every labelled applicant that has a statement. Already-done ones are reused, not paid for twice."""
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    # unlike the production batch, eligibility does not matter here: the AI should read every statement well
    rows = apps[apps["app_id"].isin(labels["app_id"]) & apps["narrative"].str.strip().ne("")]
    todo = [r for r in rows.drop_duplicates("app_id").itertuples()
            if not is_fresh(cache.get(r.app_id), r.narrative)]
    print(f"{len(todo)} to assess ({model_name()}, prompt {PROMPT_VERSION}), {len(cache)} already in {path.name}")

    path.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(BATCH_WORKERS) as pool:
        results = pool.map(lambda r: assess_one(r.app_id, r.narrative, r.name), todo)
        for i, (row, result) in enumerate(zip(todo, results), 1):
            cache[row.app_id] = result
            if i % 20 == 0:
                path.write_text(json.dumps(cache, indent=1), encoding="utf-8")
                print(f"  {i}/{len(todo)}")
    path.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    return cache


def rating_pairs(cache: dict, labels: pd.DataFrame) -> pd.DataFrame:
    """One row per applicant and criterion: the known answer next to the AI's rating."""
    truth = labels.set_index("app_id")
    rows = [{"app_id": app_id, "criterion": c, "truth": truth.at[app_id, c], "ai": r["ratings"][c],
             "quote": r["evidence"][c]}
            for app_id, r in cache.items() if r["status"] == "OK" and app_id in truth.index
            for c in CRITERIA]
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame) -> str:
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in (idx, *row)) + " |" for idx, row in df.iterrows()]
    return "\n".join(lines)


def per_criterion(pairs: pd.DataFrame) -> pd.DataFrame:
    # "strong" is worth the most points: low precision over-awards, low recall misses real hardship
    rows = {}
    for c, g in pairs.groupby("criterion", sort=False):
        hit = ((g["ai"] == "strong") & (g["truth"] == "strong")).sum()
        called, actual = (g["ai"] == "strong").sum(), (g["truth"] == "strong").sum()
        rows[c.replace("_", " ")] = {
            "accuracy": f"{(g['ai'] == g['truth']).mean():.0%}",
            "strong: precision": f"{hit / called:.2f}" if called else "-",
            "strong: recall": f"{hit / actual:.2f}" if actual else "-",
        }
    table = pd.DataFrame(rows).T
    table.index.name = "criterion"
    return table


def build_report(cache: dict, labels: pd.DataFrame, eval_set: str) -> tuple[str, dict]:
    """Return (markdown, summary) for one cache of AI results."""
    summary = evaluate(cache, labels)
    pairs = rating_pairs(cache, labels)
    models = "+".join(sorted({r["model"] for r in cache.values()}))
    prompts = "+".join(sorted({r["prompt_version"] for r in cache.values()}))
    unavailable = sum(r["status"] != "OK" for r in cache.values())
    passed = summary["overall"] >= EVAL_MIN_ACCURACY

    confusion = pd.crosstab(pairs["truth"], pairs["ai"]).reindex(index=LEVELS, columns=LEVELS, fill_value=0)
    confusion.index.name = "answer key \\ AI"
    worst = pairs[((pairs["truth"] == "none") & (pairs["ai"] == "strong"))
                  | ((pairs["truth"] == "strong") & (pairs["ai"] == "none"))]

    lines = [
        "# AI evaluation report", "",
        "| | |", "|---|---|",
        f"| Date | {date.today()} |",
        f"| Model | {models} |",
        f"| Prompt version | {prompts} |",
        f"| Policy version | {POLICY_VERSION} |",
        f"| Evaluation set | {eval_set}, {summary['n']} applicants, "
        f"{len(pairs)} ratings |",
        f"| Release gate (>= {EVAL_MIN_ACCURACY:.0%} overall) | {'PASS' if passed else 'FAIL'} "
        f"({summary['overall']:.1%}) |", "",
        "## Overall",
        f"- Accuracy: {summary['overall']:.1%} ({(pairs['ai'] == pairs['truth']).sum()} / {len(pairs)} "
        "ratings match the answer key)",
        f"- Quotes failing verification: {summary['failed_quotes']}",
        f"- AI unavailable: {unavailable}", "",
        "## Per criterion", "", md_table(per_criterion(pairs)), "",
        "## Confusion matrix, all criteria (rows = answer key, columns = AI)", "",
        md_table(confusion), "",
        f"## Largest errors: none <-> strong, 5 points each ({len(worst)})", "",
    ]
    if len(worst):
        shown = worst.head(15).set_index("app_id")[["criterion", "truth", "ai", "quote"]]
        lines.append(md_table(shown.rename(columns={"truth": "answer key"})))
    else:
        lines.append("None.")
    strong_per_criterion = (pairs["truth"] == "strong").sum() / len(CRITERIA)
    lines += ["", "## Notes",
              "- Labels come from synthetic templates; real statements will be harder, so treat this as an "
              "upper bound.",
              f"- Small set: about {strong_per_criterion:.0f} 'strong' cases per criterion, so precision and "
              "recall on 'strong' are rough. A production evaluation set should be larger and officer-rated."]
    return "\n".join(lines) + "\n", {"model": models, "prompt": prompts, "passed": passed, **summary}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="use the mock instead of the real LLM (free; the accuracy is meaningless)")
    parser.add_argument("--csv", default=EVAL_APPLICATIONS_PATH, help="labelled applications to evaluate")
    parser.add_argument("--labels", default=EVAL_LABELS_PATH, help="answer key for those applications")
    parser.add_argument("--recheck", action="store_true",
                        help="re-verify saved quotes with the current checker and rewrite the report, no API calls")
    args = parser.parse_args()

    # this script decides the mode itself, whatever .env says for the app
    os.environ["USE_MOCK_LLM"] = "1" if args.dry_run else "0"
    if not args.dry_run and not args.recheck and use_mock():
        raise SystemExit("Real evaluation needs OPENAI_API_KEY in the environment or .env (or use --dry-run).")

    labels = pd.read_csv(args.labels)
    path = EVAL_RESULTS_DIR / f"eval_cache_{'mock' if args.dry_run else LLM_MODEL}_{PROMPT_VERSION}.json"
    if args.recheck:
        if not path.exists():
            raise SystemExit(f"Nothing to recheck: {path.name} does not exist yet.")
        cache = json.loads(path.read_text(encoding="utf-8"))
        changed = recheck(cache, load_applications(args.csv))
        path.write_text(json.dumps(cache, indent=1), encoding="utf-8")
        print(f"rechecked {path.name}: {changed} quote results changed, no API calls")
    else:
        cache = run_eval(load_applications(args.csv), labels, path)
    report, s = build_report(cache, labels, f"{Path(args.csv).name} + {Path(args.labels).name}")
    print(f"{s['model']} prompt {s['prompt']}: accuracy {s['overall']:.1%} on {s['n']} applicants, "
          f"{s['failed_quotes']} failed quotes, gate {'PASS' if s['passed'] else 'FAIL'}")

    if args.dry_run:
        print("dry run: pipeline works; no report written, since mock accuracy says nothing about the model")
        return
    out = REPORTS_DIR / f"eval_{s['model']}_{s['prompt']}_{Path(args.csv).stem}_{date.today()}.md"
    out.write_text(report, encoding="utf-8")
    print(f"report: {out}")


if __name__ == "__main__":
    main()
