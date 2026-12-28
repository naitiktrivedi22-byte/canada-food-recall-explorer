# Canada food recall explorer

Which hazards drive Canadian food recalls, how serious are they, and can a model tag the
recalls that have no published hazard?

This project answers those questions with Health Canada's public **Recalls and Safety
Alerts** data: a data pipeline, a text classifier, two rounds of hand checks, and summary
numbers for charts.

## Results

| Test | Keyword rules | Model v1 | Model v2 |
|---|---|---|---|
| 708 held-out records from 2024 to 2026, published labels | 88.7% accuracy, macro F1 0.69 | 94.9%, macro F1 0.83 | 93.2%, macro F1 0.82 |
| 60 fresh hand-checked records with no published label | not run | 43 of 60 (72%) | 55 of 60 (92%) |

- The strong test score for v1 overstated how it did on the older records with no label.
  Many of those are chemical or natural-toxin recalls (residues, histamine, shellfish
  toxin, mycotoxins), and only 91 labelled chemical examples exist to learn from.
- A first hand check of 60 records found that gap. Model v2 puts hazard rules in front of
  the v1 model, and was then scored on a second set of 60 records it had never seen.
- The fix costs a little on the held-out set: recall for the "Other" group falls from 0.78
  to 0.50, as the rules pull vague titles into named groups.
- The v1 model scores 42 of 60 on round 1. The v2 rules were written after reading round 1,
  so v2's 60 of 60 there is not used as its score.

## What the data shows

- **5,380** food recalls, last updated 2011 to 2026: 2,321 allergen, 1,798 microbial,
  643 foreign matter, 196 chemical and 422 other (published labels, plus v2 tags for the
  867 records with none).
- **53%** of microbial recalls are Class 1, the highest risk, against 41% of allergen
  recalls and 3% of foreign matter recalls.
- **Milk** is the most common published allergen (752 records), then egg (358) and
  sulphites (210).

## Data

Health Canada, Recalls and Safety Alerts, English CSV, from the Open Government Portal:
https://open.canada.ca/data/en/dataset/d38de914-c94c-429b-8ab1-8776c31643e3

- 34,613 records in the file used here (newest record updated 2026-12-24); 5,380 are food
  recalls (Organization = CFIA).
- 4,513 food recalls carry a published hazard in the "Issue" field (for example
  "Milk - Soy" or "Listeria"); 867, all last updated 2011 to 2021, carry none.
- "Last updated" is the only date in the file, so year counts show when a record was last
  updated, which is not always the recall date.

The data file is not stored here. See `data/README.md`.

## Method

1. `src/pipeline.py` maps each published Issue to 5 hazard groups and trains a TF-IDF and
   logistic regression model on the recall title alone. It trains on records last updated
   before 2024, tests on 2024 to 2026, and compares with a keyword baseline.
2. `labels/round1.csv` holds 60 random records with no published label, labelled by hand.
3. `src/hybrid_v2.py` adds hazard rules written from what round 1 showed, with the v1
   model as fallback. It tags every unlabelled record and draws a fresh sample with no
   overlap with round 1.
4. `labels/round2.csv` holds the hand labels for that fresh sample, and
   `src/score_manual.py` scores v1 and v2 against them.
5. `src/aggregate.py` writes the summary numbers in `results/summary.json`.

### Hazard groups used for the hand labels

- **Microbial:** bacteria, viruses, parasites, mould, or a "microbiological" issue.
  Staphylococcus toxin counts here, to match the published "Staphylococcus aureus" label.
- **Chemical:** chemical, drug or pesticide residues, additives, and natural toxins
  (histamine, shellfish toxins, mycotoxins, patulin, cyanide).
- **Foreign matter:** insects, glass, metal, plastic, stones and other extraneous material.
- **Allergen:** an undeclared allergen, or a named allergen present.
- **Other:** labelling, packaging or container problems, quality, spoilage, a cancelled
  recall, or a title that gives no reason.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# save the English CSV as data/HCRSAMOpenData.csv (see data/README.md)
./run_all.sh
```

Outputs go to `results/`. With a newer data file the counts will move, and any record in
the hand-label files that has dropped out of the data is skipped when scoring.

## Limits

- Recall titles are short, and a title with no reason can't be tagged reliably.
- Each hand-check round is 60 records, read by one person.
- Year counts follow "Last updated", not the recall date.

## Notes

- Built with AI coding help.
- Uses public data only. This project is not affiliated with or endorsed by Health Canada
  or the Canadian Food Inspection Agency.
- Contains information licensed under the Open Government Licence - Canada:
  https://open.canada.ca/en/open-government-licence-canada
- Code is under the MIT License (see `LICENSE`).
