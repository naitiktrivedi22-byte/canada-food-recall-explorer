"""Score v1 and v2 against the round 2 hand labels in labels/round2.csv.

Usage: python src/score_manual.py results

The labels were set by reading each title with the group rules in the
README. They are matched to predictions by record id (NID)."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def main(out):
    out = Path(out)
    labels = pd.read_csv(ROOT / "labels" / "round2.csv")
    tags = pd.read_csv(out / "untagged_predictions_v2.csv")
    d = labels.merge(tags[["NID", "v1", "v2"]], on="NID")
    res = {"round2_n": len(d),
           "round2_v1_correct": int((d.v1 == d.manual).sum()),
           "round2_v2_correct": int((d.v2 == d.manual).sum())}
    d[d.v2 != d.manual][["NID", "Title", "v2", "manual"]].to_csv(out / "round2_v2_errors.csv", index=False)
    (out / "metrics_manual.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
