# Talent Scouting with Machine Learning

Predicting whether a football player is **average** or **highlighted**, from the scores that scouts gave to the player's skills during matches.

## Business problem

Scouts from [Scoutium](https://scoutium.com/) watch matches and rate players on many attributes, such as passing, speed or positioning. At the end, each scout gives the player a final label. Can a model predict this label from the attribute scores, so that promising players can be found faster?

## Data

Two files with 10,730 rows of scout evaluations:

**`scoutium_attributes.csv`**

| Column | Description |
|---|---|
| `task_response_id` | All evaluations of one scout for one team's squad in one match |
| `match_id` | Match |
| `evaluator_id` | Scout |
| `player_id` | Player |
| `position_id` | Position in that match: 1 goalkeeper, 2 centre back, 3 right back, 4 left back, 5 defensive midfielder, 6 central midfielder, 7 right winger, 8 left winger, 9 attacking midfielder, 10 striker |
| `analysis_id` | All attribute scores of one scout for one player in one match |
| `attribute_id` | Attribute that was scored |
| `attribute_value` | Score given by the scout |

**`scoutium_potential_labels.csv`**: the scout's final label for each player in each match (`potential_label`: average, highlighted or below average). This is the target.

> The dataset is private and is not included in this repository.

## Method

1. **Merge** the attribute scores with the labels on `task_response_id`, `match_id`, `evaluator_id` and `player_id`.
2. **Remove goalkeepers**, who are rated on different skills, and the **below average** label (about 1% of the data).
3. **One row per player:** a pivot table with the mean score of each attribute. The position is one-hot encoded, because its numbers are categories, not amounts.
4. **Models:** logistic regression, random forest and LightGBM, with class weights because highlighted players are the minority.
5. **Evaluation:** 5-fold cross-validation **grouped by player**. A player who was labelled differently by different scouts appears in more than one row; grouping keeps all rows of a player in the same fold, so the model is never tested on a player it has already seen.

## How to run

```bash
pip install -r requirements.txt
python talent_scout.py --attributes data/scoutium_attributes.csv --labels data/scoutium_potential_labels.csv
```

The script prints the share of highlighted players per position and the cross-validation results (ROC AUC, F1, precision, recall, accuracy), and saves a chart of the most important attributes in the `output/` folder.

## Tech stack

Python, pandas, scikit-learn, LightGBM, matplotlib
