"""Offline evaluation of AI ratings against the labelled set; writes a Markdown report to reports/.

Run before a release or after any prompt/model change. The officer app never shows these numbers:
live applications have no answer key, so the app shows label-free monitoring instead.
"""
import argparse
import json
from datetime import date

import pandas as pd

from ai_assess import CRITERIA, evaluate
from config import EVAL_MIN_ACCURACY, LABELS_PATH, LIVE_CACHE_PATH, MOCK_CACHE_PATH, POLICY_VERSION, REPORTS_DIR
from llm import use_mock

LEVELS = ["none", "moderate", "strong"]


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


def build_report(cache: dict, labels: pd.DataFrame) -> tuple[str, dict]:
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
        f"| Evaluation set | {LABELS_PATH.name} (synthetic templates), {summary['n']} applicants, "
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
    lines += ["", "## Notes",
              "- Labels come from synthetic templates; real statements will be harder, so treat this as an "
              "upper bound.",
              "- A report on mock results only tests this evaluation code: the mock is built from these labels."]
    return "\n".join(lines) + "\n", {"model": models, "prompt": prompts, "passed": passed, **summary}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["mock", "live"], default="mock" if use_mock() else "live",
                        help="which cached results to evaluate (default: the current mode)")
    args = parser.parse_args()

    path = MOCK_CACHE_PATH if args.source == "mock" else LIVE_CACHE_PATH
    if not path.exists():
        raise SystemExit(f"No results in {path.name}; run ai_assess.py first.")
    cache = json.loads(path.read_text(encoding="utf-8"))
    report, s = build_report(cache, pd.read_csv(LABELS_PATH))

    REPORTS_DIR.mkdir(exist_ok=True)
    out = REPORTS_DIR / f"eval_{s['model']}_{s['prompt']}_{date.today()}.md"
    out.write_text(report, encoding="utf-8")
    print(f"{s['model']} prompt {s['prompt']}: accuracy {s['overall']:.1%} on {s['n']} applicants, "
          f"{s['failed_quotes']} failed quotes, gate {'PASS' if s['passed'] else 'FAIL'}")
    print(f"report: {out}")


if __name__ == "__main__":
    main()
