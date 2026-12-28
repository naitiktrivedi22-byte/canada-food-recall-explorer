"""Summary numbers for charts: published hazard labels, plus model v2 tags
for records with none. Run after hybrid_v2.py.

Usage: python src/aggregate.py data/HCRSAMOpenData.csv results"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import pipeline as p  # noqa: E402


def main(src, out):
    out = Path(out)
    food = p.load_food(src)
    v2 = pd.read_csv(out / "untagged_predictions_v2.csv")[["NID", "v2"]]
    food = food.merge(v2, on="NID", how="left")
    food["source"] = food["group"].notna().map({True: "published", False: "model"})
    food["tag"] = food["group"].fillna(food["v2"])
    class1 = food["Recall class"].astype(str).str.startswith("Class 1")
    by_year = food.groupby(["year", "tag"]).size().unstack(fill_value=0)
    allergens = {}
    for issue in food.loc[food["source"] == "published", "Issue"]:
        for part in p.split_issue(issue):
            if part in p.ALLERGEN:
                allergens[part] = allergens.get(part, 0) + 1
    res = {
        "food_rows": len(food),
        "published_labels": int((food["source"] == "published").sum()),
        "model_tags": int((food["source"] == "model").sum()),
        "totals": food["tag"].value_counts().to_dict(),
        "class1_share": food.assign(c1=class1).groupby("tag")["c1"].mean().round(3).to_dict(),
        "by_year": {int(y): {k: int(v) for k, v in r.items()} for y, r in by_year.iterrows()},
        "top_published_allergens": dict(sorted(allergens.items(), key=lambda x: -x[1])[:8]),
    }
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=int))
    print(json.dumps({k: v for k, v in res.items() if k != "by_year"}, indent=1, default=int))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
