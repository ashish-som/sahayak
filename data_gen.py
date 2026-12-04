"""Generate synthetic data: a messy production intake and a separate, clean labelled evaluation set."""
import random

import pandas as pd

from config import (APPLICATIONS_PATH, DATA_DIR, DEMO_KEY_PATH, EVAL_APPLICATIONS_PATH, EVAL_LABELS_PATH,
                    POLICY)

SEED = 42
N = 500
EVAL_SEED = 7
EVAL_N = 50

FEMALE_NAMES = ["Lakshmi", "Anitha", "Kavya", "Shobha", "Geetha", "Asha", "Savitha", "Pooja",
                "Meena", "Rekha", "Fathima", "Mary", "Sunitha", "Roopa"]
MALE_NAMES = ["Ramesh", "Suresh", "Manjunath", "Ravi", "Prakash", "Naveen", "Mahesh", "Basavaraj",
              "Kiran", "Santosh", "Imran", "Joseph", "Girish", "Venkatesh"]
LAST_NAMES = ["Gowda", "Shetty", "Naik", "Patil", "Reddy", "Rao", "Kumar", "Hegde", "Kulkarni",
              "Nayak", "Khan", "Desai", "Murthy", "Pai", "Fernandes"]
DISTRICTS = ["Bengaluru Urban", "Mysuru", "Tumakuru", "Kalaburagi", "Belagavi", "Ballari",
             "Mandya", "Raichur"]

CRITERIA = ["income_shock", "medical_burden", "caregiving_load", "housing_insecurity"]

# Each narrative is stitched from these, so we know the true rating for every applicant.
SENTENCES = {
    "income_shock": {
        "strong": [
            "I lost my job at the garment factory in March when it closed.",
            "The shop where I worked for eight years shut down and I have had no income since.",
            "Our only earning member passed away last year and we have no fixed income now.",
            "I was laid off from the construction site and have not found work for six months.",
            "Our small tea stall had to close after the road widening and we lost our only income.",
        ],
        "moderate": [
            "My working hours were cut last year and I earn less now.",
            "I get daily wage work only two or three days a week now.",
            "Our crop failed this season so we earned much less than usual.",
            "My salary was reduced when the company changed owners.",
        ],
    },
    "medical_burden": {
        "strong": [
            "My father has a heart condition and we spend about 4000 a month on his medicines.",
            "My daughter is on dialysis twice a week at the district hospital.",
            "I had a surgery last year and still owe the hospital 60000 rupees.",
            "My brother has cancer and the treatment takes most of what we earn.",
        ],
        "moderate": [
            "My son needs regular check-ups which cost us some money.",
            "I have diabetes and buy tablets every month.",
            "My mother's knee pain needs physiotherapy now and then.",
            "We often spend on doctor visits because my child falls sick easily.",
        ],
    },
    "caregiving_load": {
        "strong": [
            "I take care of my bedridden father all day.",
            "My son has cerebral palsy and needs someone with him at all times.",
            "I look after my grandmother who has dementia and cannot be left alone.",
            "Since her stroke my mother needs help with eating and bathing, which I do every day.",
        ],
        "moderate": [
            "My mother lives with us and needs some help.",
            "I help my elderly uncle with his shopping and hospital visits.",
            "My father is getting old and I check on him every evening.",
            "My younger sister has a mild disability and I help her with daily tasks.",
        ],
    },
    "housing_insecurity": {
        "strong": [
            "We are staying with relatives since we could not pay rent.",
            "We have received an eviction notice and must leave the house by next month.",
            "Our hut was damaged in the floods and we are living in a temporary shelter.",
            "We are four months behind on rent and the owner wants us out.",
        ],
        "moderate": [
            "Our landlord has said the rent will go up soon.",
            "The roof of our rented house leaks badly during the rains.",
            "We share one room with another family to save on rent.",
            "Our rental agreement ends in a few months and we do not know if it will be renewed.",
        ],
    },
}

FILLER = [
    "We have two children in school.",
    "I have lived in this area for many years.",
    "I hope to get some support.",
    "My children help at home after school.",
    "I am thankful for any help the department can give.",
    "We are a family of hard working people.",
]


def make_income(rng: random.Random) -> int:
    # most households are low income, with a tail well above the 1,20,000 cap
    if rng.random() < 0.9:
        income = rng.triangular(20000, 150000, 50000)
    else:
        income = rng.uniform(100000, 250000)
    return int(round(income, -3))


def make_applicant(rng: random.Random, i: int, prefix: str = "APP") -> tuple[dict, dict]:
    gender = rng.choices(["F", "M", "O"], weights=[49, 49, 2])[0]
    first = rng.choice(MALE_NAMES if gender == "M" else FEMALE_NAMES if gender == "F"
                       else FEMALE_NAMES + MALE_NAMES)
    employment = rng.choices(["employed", "informal", "unemployed"], weights=[35, 35, 30])[0]

    labels = {c: rng.choices(["none", "moderate", "strong"], weights=[50, 25, 25])[0] for c in CRITERIA}
    # employed + strong job loss should be rare; a few are planted on purpose in add_messy_cases
    if employment == "employed" and labels["income_shock"] == "strong":
        labels["income_shock"] = "moderate"

    row = {
        "app_id": f"{prefix}-{i:04d}",
        "name": f"{first} {rng.choice(LAST_NAMES)}",
        "age": rng.randint(76, 90) if rng.random() < 0.03 else rng.randint(18, 75),
        "gender": gender,
        "district": rng.choice(DISTRICTS),
        "household_income_annual": make_income(rng),
        "declared_dependents": rng.randint(0, 6),
        "employment_status": employment,
        "disability": rng.random() < 0.08,
        "months_on_waitlist": rng.randint(0, 36),
        "residency_years": rng.randint(3, 40) if rng.random() < 0.94 else rng.randint(0, 2),
    }
    return row, labels


def build_narrative(rng: random.Random, labels: dict) -> str:
    sentences = [rng.choice(SENTENCES[c][r]) for c, r in labels.items() if r != "none"]
    sentences += rng.sample(FILLER, rng.randint(1, 2))
    rng.shuffle(sentences)
    return " ".join(sentences)


def add_messy_cases(rng: random.Random, rows: list[dict], labels: list[dict]) -> set[int]:
    """Plant bad rows for validation to catch. Returns the rows that get an empty narrative."""
    # the last row is kept aside for the duplicate, see generate()
    pool = list(range(len(rows) - 2))
    rng.shuffle(pool)

    bad_values = [("age", 16), ("age", 15), ("household_income_annual", -12000),
                  ("employment_status", "retired"), ("declared_dependents", 18)]
    for i, (col, value) in zip(pool[:5], bad_values):
        rows[i][col] = value

    empty = set(pool[5:13])
    for i in empty:
        labels[i] = {c: "none" for c in CRITERIA}

    # employed but claims a strong job loss: should come out as INCONSISTENT_EMPLOYMENT
    candidates = [i for i in pool[13:] if rows[i]["employment_status"] == "employed"
                  and rows[i]["household_income_annual"] <= POLICY["max_income"]
                  and rows[i]["residency_years"] >= POLICY["min_residency_years"]]
    for i in candidates[:10]:
        labels[i]["income_shock"] = "strong"

    return empty


def generate(seed: int = SEED, n: int = N, messy: bool = True,
             prefix: str = "APP") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (applications, labels) as DataFrames."""
    rng = random.Random(seed)
    rows, labels = [], []
    for i in range(1, n + 1):
        row, lab = make_applicant(rng, i, prefix)
        rows.append(row)
        labels.append(lab)

    empty = add_messy_cases(rng, rows, labels) if messy else set()
    for i, (row, lab) in enumerate(zip(rows, labels)):
        row["narrative"] = "" if i in empty else build_narrative(rng, lab)

    if messy:
        # the same application submitted twice
        rows[-1] = dict(rows[-2])
        labels[-1] = labels[-2]

    apps = pd.DataFrame(rows)
    label_df = pd.DataFrame(labels)
    label_df.insert(0, "app_id", apps["app_id"])
    return apps, label_df.drop_duplicates("app_id")


def main():
    # production: messy, like a real intake. Its answer key exists only so mock mode can fake an LLM.
    apps, labels = generate()
    DATA_DIR.mkdir(exist_ok=True)
    apps.to_csv(APPLICATIONS_PATH, index=False)
    labels.to_csv(DEMO_KEY_PATH, index=False)

    # evaluation: a separate, clean, labelled set with its own seed and ids, never shown in the app
    eval_apps, eval_labels = generate(seed=EVAL_SEED, n=EVAL_N, messy=False, prefix="EVAL")
    EVAL_APPLICATIONS_PATH.parent.mkdir(exist_ok=True)
    eval_apps.to_csv(EVAL_APPLICATIONS_PATH, index=False)
    eval_labels.to_csv(EVAL_LABELS_PATH, index=False)
    print(f"evaluation set: {len(eval_apps)} rows, label distribution:")
    print(eval_labels[CRITERIA].apply(pd.Series.value_counts).fillna(0).astype(int))
    print("\nproduction set:")

    income = apps["household_income_annual"]
    invalid = ((apps["age"] < 18) | (income < 0) | (apps["declared_dependents"] > 15)
               | ~apps["employment_status"].isin(["employed", "informal", "unemployed"]))
    ineligible = (income > POLICY["max_income"]) | (apps["residency_years"] < POLICY["min_residency_years"])
    merged = apps.merge(labels, on="app_id")
    inconsistent = (merged["employment_status"] == "employed") & (merged["income_shock"] == "strong")

    print(f"rows: {len(apps)}, unique app_ids: {apps['app_id'].nunique()}")
    print(f"invalid values: {invalid.sum()}")
    print(f"ineligible: {ineligible.sum()} ({ineligible.mean():.0%})")
    print(f"empty narratives: {(apps['narrative'] == '').sum()}")
    print(f"employed + strong income_shock: {inconsistent.sum()}")
    print("\nlabel distribution:")
    print(labels[CRITERIA].apply(pd.Series.value_counts).fillna(0).astype(int))
    print("\nsample rows:")
    print(apps.sample(3, random_state=1).to_string())


if __name__ == "__main__":
    main()
