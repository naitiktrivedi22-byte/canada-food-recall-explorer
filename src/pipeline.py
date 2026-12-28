"""Food recall risk explorer: hazard labels and model v1.

Usage: python src/pipeline.py data/HCRSAMOpenData.csv results

1. Load Health Canada's Recalls and Safety Alerts open data (English CSV).
2. Keep food recalls (Organization == CFIA, the agency that issues them).
3. Map the published "Issue" field to 5 hazard groups (the labels).
4. Train a text model that predicts the hazard group from the recall title
   alone. Train on records last updated before 2024, test on 2024 to 2026.
5. Compare with a keyword-rules baseline.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import make_pipeline

ALLERGEN = {"milk", "egg", "peanut", "tree nut", "soy", "wheat", "gluten",
            "sesame seeds", "mustard", "sulphites", "fish",
            "crustacean and shellfish"}
MICROBIAL = {"salmonella", "listeria", "e. coli o157:h7", "norovirus",
             "microbial contamination", "vibrio parahaemolyticus",
             "e. coli - non-pathogenic", "clostridium botulinum",
             "staphylococcus aureus", "e. coli - other pathogenic",
             "cyclospora", "hepatitis a"}
CHEMICAL = {"chemical", "marine biotoxin"}
FOREIGN = {"extraneous material"}
# When one recall lists hazards from several groups, the first group here wins.
GROUPS = ["Microbial", "Chemical", "Foreign matter", "Allergen", "Other"]

KEYWORDS = [
    ("Microbial", ["salmonella", "listeria", "e. coli", "norovirus", "botulinum",
                   "bacteria", "microbial", "vibrio", "staphylococcus",
                   "cyclospora", "hepatitis", "mould", "mold", "yeast"]),
    ("Chemical", ["chemical", "biotoxin", "toxin", "lead", "cleaning", "pesticide",
                  "arsenic", "mercury", "methanol"]),
    ("Foreign matter", ["extraneous", "glass", "metal", "plastic", "pieces", "foreign"]),
    ("Allergen", ["undeclared", "allergen", "milk", "egg", "peanut", "nut", "soy",
                  "wheat", "gluten", "sesame", "mustard", "sulphite", "fish",
                  "shellfish", "crustacean"]),
]


def split_issue(issue):
    """'Milk - Soy' lists two hazards, while 'E. Coli - non-pathogenic' is one,
    so known names are matched longest first."""
    s = issue.lower().strip()
    parts = []
    for name in sorted(MICROBIAL | ALLERGEN | CHEMICAL | FOREIGN, key=len, reverse=True):
        if name in s:
            parts.append(name)
            s = s.replace(name, " ")
    return parts


def issue_to_group(issue):
    if not isinstance(issue, str) or not issue.strip():
        return None
    found = set()
    for part in split_issue(issue):
        if part in MICROBIAL:
            found.add("Microbial")
        elif part in CHEMICAL:
            found.add("Chemical")
        elif part in FOREIGN:
            found.add("Foreign matter")
        elif part in ALLERGEN:
            found.add("Allergen")
    if not found:
        found.add("Other")  # quality, spoilage, labelling, nutrition, unspecified
    return next(g for g in GROUPS if g in found)


def rule_tag(title):
    t = title.lower()
    for group, words in KEYWORDS:
        if any(w in t for w in words):
            return group
    return "Other"


def load_food(src):
    df = pd.read_csv(src, low_memory=False)
    food = df[df["Organization"] == "CFIA"].copy()
    food["year"] = pd.to_datetime(food["Last updated"], errors="coerce").dt.year
    food["Title"] = food["Title"].fillna("").astype(str).str.strip()
    food = food[food["Title"].str.len() > 0]
    food["group"] = food["Issue"].map(issue_to_group)
    return food


def make_model():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )


def main(src, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    total_rows = len(pd.read_csv(src, usecols=["NID"]))
    food = load_food(src)
    labelled = food[food["group"].notna()]
    train = labelled[labelled["year"] < 2024]
    test = labelled[labelled["year"] >= 2024]

    model = make_model().fit(train["Title"], train["group"])
    pred = model.predict(test["Title"])
    rules = test["Title"].map(rule_tag)
    rep = classification_report(test["group"], pred, output_dict=True, zero_division=0)
    metrics = {
        "source_rows": total_rows,
        "food_rows": int(len(food)),
        "labelled_rows": int(len(labelled)),
        "unlabelled_rows": int(food["group"].isna().sum()),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "rules_accuracy": accuracy_score(test["group"], rules),
        "rules_macro_f1": f1_score(test["group"], rules, average="macro"),
        "v1_accuracy": accuracy_score(test["group"], pred),
        "v1_macro_f1": f1_score(test["group"], pred, average="macro"),
        "v1_per_class": {g: {k: rep[g][k] for k in ("precision", "recall", "f1-score", "support")}
                         for g in GROUPS if g in rep},
    }
    (test.assign(pred=pred)[lambda d: d["pred"] != d["group"]]
         [["NID", "Title", "Issue", "group", "pred"]].to_csv(out / "test_errors_v1.csv", index=False))
    (out / "metrics_v1.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
