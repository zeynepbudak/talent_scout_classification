"""
Talent Scouting with Machine Learning (Scoutium)
================================================

Predicts whether a football player is "average" or "highlighted", from the
scores that scouts gave to the player's attributes during matches.

Steps
    1. Merge the attribute scores with the scouts' final labels
    2. Remove goalkeepers (other attributes) and the rare "below_average" label
    3. One row per player: the mean score of each attribute
    4. Compare models with cross-validation. Folds are grouped by player, so that
       the same player never appears in both the training and the validation fold.

Usage:
    python talent_scout.py --attributes data/scoutium_attributes.csv --labels data/scoutium_potential_labels.csv
"""

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
pd.set_option("display.width", 170)

SEED = 42
KEYS = ["task_response_id", "match_id", "evaluator_id", "player_id"]
POSITIONS = {1: "Goalkeeper", 2: "Centre back", 3: "Right back", 4: "Left back", 5: "Defensive midfielder",
             6: "Central midfielder", 7: "Right winger", 8: "Left winger", 9: "Attacking midfielder", 10: "Striker"}


def load_data(attributes_path, labels_path):
    attributes = pd.read_csv(attributes_path, sep=";")
    labels = pd.read_csv(labels_path, sep=";")
    df = attributes.merge(labels, how="left", on=KEYS)
    df = df[(df["position_id"] != 1) & (df["potential_label"] != "below_average")]
    return df


def player_table(df):
    """One row per player, position and label; one column per attribute (mean score)."""
    table = df.pivot_table(index=["player_id", "position_id", "potential_label"],
                           columns="attribute_id", values="attribute_value").reset_index()
    table.columns = [str(c) if isinstance(c, int) else c for c in table.columns]
    table["target"] = (table["potential_label"] == "highlighted").astype(int)
    table["position"] = table["position_id"].map(POSITIONS)
    return table


def models():
    """Missing attribute scores are filled with the median of the training folds."""
    impute = lambda: SimpleImputer(strategy="median")
    return {
        "Logistic Regression": make_pipeline(impute(), StandardScaler(),
                                             LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Random Forest": make_pipeline(impute(), RandomForestClassifier(
            n_estimators=500, class_weight="balanced", random_state=SEED, n_jobs=-1)),
        "LightGBM": make_pipeline(impute(), LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=15, class_weight="balanced", random_state=SEED, verbose=-1)),
    }


def main():
    parser = argparse.ArgumentParser(description="Talent scouting classification")
    parser.add_argument("--attributes", default="data/scoutium_attributes.csv")
    parser.add_argument("--labels", default="data/scoutium_potential_labels.csv")
    parser.add_argument("--output", default="output", help="Folder for results and figures")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(exist_ok=True)

    table = player_table(load_data(args.attributes, args.labels))
    print(f"Rows (player x position x label): {len(table)}, players: {table['player_id'].nunique()}")
    print("Labels:", table["potential_label"].value_counts().to_dict())
    print("Highlighted share by position:")
    print(table.groupby("position")["target"].agg(["mean", "count"]).round(2).to_string(), "\n")

    attribute_cols = [c for c in table.columns if c.isdigit()]
    X = pd.concat([table[attribute_cols], pd.get_dummies(table["position"], prefix="pos", dtype=int)], axis=1)
    y, groups = table["target"], table["player_id"]

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = ["roc_auc", "f1", "precision", "recall", "accuracy"]
    results = {}
    for name, model in models().items():
        scores = cross_validate(model, X, y, groups=groups, cv=cv, scoring=scoring)
        results[name] = {metric: scores[f"test_{metric}"].mean() for metric in scoring}
    results = pd.DataFrame(results).T.round(3).sort_values("roc_auc", ascending=False)
    print("5-fold cross-validation, grouped by player:")
    print(results)
    results.to_csv(output / "cv_results.csv")

    forest = models()["Random Forest"].fit(X, y)
    importance = pd.Series(forest[-1].feature_importances_, index=X.columns).nlargest(20).sort_values()
    fig, ax = plt.subplots(figsize=(7, 7))
    importance.plot.barh(ax=ax)
    ax.set_xlabel("Importance")
    ax.set_title("Most important attributes (random forest)")
    fig.tight_layout()
    fig.savefig(output / "feature_importance.png", dpi=120)
    plt.close(fig)
    print(f"\nFeature importance saved to {output / 'feature_importance.png'}")


if __name__ == "__main__":
    main()
