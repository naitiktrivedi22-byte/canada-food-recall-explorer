"""Model v2: hazard rules written after the round 1 manual check, with the
v1 text model as fallback when no rule fires.

Usage: python src/hybrid_v2.py data/HCRSAMOpenData.csv results

Writes v2 metrics on the 2024-2026 test set, v2 tags for every record with
no published Issue, and a fresh round 2 sample (none of it from round 1)."""
import json
import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

sys.path.insert(0, str(Path(__file__).parent))
import pipeline as p  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ALLERGENS = (r"milk|egg|peanut|nut|almond|cashew|walnut|hazelnut|pecan|pistachio|soy|wheat|"
             r"gluten|sesame|mustard|sulphite|sulfite|fish|shrimp|crustacean|shellfish|coconut")
RULES = [
    ("Chemical", r"residue|\btoxin|histamine|mycotoxin|aflatoxin|patulin|cyanide|nitrofuran|carbadox|"
                 r"additive|pesticide|\bdrug|arsenic|mercury|chemical|contain(s)? lead|levels of lead|"
                 r"cleaning|sanitizer|ammonia"),
    ("Microbial", r"microbiolog|mould|\bmold|bacteria|salmonella|listeria|e\.? ?coli|norovirus|botulinum|"
                  r"clostridium|vibrio|staphylococcus|cyclospora|hepatitis|parasit"),
    ("Foreign matter", r"insect|glass|metal|plastic|extraneous|foreign (matter|material|object)|rubber|stone|wood"),
    ("Allergen", r"undeclared|allergen|improperly declared|presence of (" + ALLERGENS + r")|^gluten in|"
                 r"\bgluten\b.*gluten.free"),
]


def rule(title):
    t = title.lower().strip()
    for group, pattern in RULES:
        if re.search(pattern, t):
            return group
    return None


def main(src, out):
    out = Path(out)
    food = p.load_food(src)
    lab, unl = food[food.group.notna()], food[food.group.isna()]
    train, test = lab[lab.year < 2024], lab[lab.year >= 2024]

    model = p.make_model().fit(train.Title, train.group)
    v2 = [rule(t) or m for t, m in zip(test.Title, model.predict(test.Title))]
    rep = classification_report(test.group, v2, output_dict=True, zero_division=0)
    metrics = {
        "v2_accuracy": accuracy_score(test.group, v2),
        "v2_macro_f1": f1_score(test.group, v2, average="macro"),
        "v2_per_class": {g: {k: rep[g][k] for k in ("precision", "recall", "f1-score", "support")}
                         for g in p.GROUPS if g in rep},
    }

    model_all = p.make_model().fit(lab.Title, lab.group)
    tags = unl[["NID", "Title", "year", "Recall class"]].copy()
    tags["v1"] = model_all.predict(tags.Title)
    tags["rule"] = tags.Title.map(rule)
    tags["v2"] = tags["rule"].fillna(tags["v1"])
    tags.to_csv(out / "untagged_predictions_v2.csv", index=False)

    round1 = pd.read_csv(ROOT / "labels" / "round1.csv")
    r1 = round1.merge(tags[["NID", "v1", "v2"]], on="NID")
    metrics["round1_n"] = len(r1)
    metrics["round1_v1_correct"] = int((r1.v1 == r1.manual).sum())
    metrics["round1_v2_correct_in_sample"] = int((r1.v2 == r1.manual).sum())
    rest = tags[~tags.NID.isin(round1.NID)]
    rest.sample(n=min(60, len(rest)), random_state=11)[["NID", "Title", "v1", "v2"]].to_csv(
        out / "round2_sample.csv", index=False)
    (out / "metrics_v2.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
