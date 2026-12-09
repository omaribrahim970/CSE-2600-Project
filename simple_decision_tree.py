"""
Group 9 (CSE 2600) - Will the lifter make the lift? A simple decision tree.

Predicts whether a powerlifter makes their 2nd or 3rd attempt (made = 1, missed = 0)
with one small decision tree (3 questions deep) trained on OpenIPF data.

Run:  python simple_decision_tree.py
Needs: pip install pandas numpy scikit-learn matplotlib
The data (about 130 MB zipped) downloads automatically the first time.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import confusion_matrix, roc_auc_score


# ======================================================================
# 1. Get the data
# ======================================================================

import glob, os, urllib.request, zipfile

# OpenIPF from OpenPowerlifting: one row per lifter per meet, with all 9 attempts.
# A missed attempt is a negative number (-200 = tried 200 kg and missed).
URL = "https://openpowerlifting.gitlab.io/opl-csv/files/openipf-latest.zip"
if not glob.glob("data/*/*.csv"):
    if not os.path.exists("openipf-latest.zip"):
        print("Downloading OpenIPF data...")
        urllib.request.urlretrieve(URL, "openipf-latest.zip")
    zipfile.ZipFile("openipf-latest.zip").extractall("data")
csv_file = glob.glob("data/*/*.csv")[0]
print("Data file:", csv_file)

LIFTS = ["Squat", "Bench", "Deadlift"]
ATTEMPT_COLS = {lift: [f"{lift}1Kg", f"{lift}2Kg", f"{lift}3Kg"] for lift in LIFTS}
ALL_ATTEMPTS = ATTEMPT_COLS["Squat"] + ATTEMPT_COLS["Bench"] + ATTEMPT_COLS["Deadlift"]
BEST_COLS = [f"Best3{lift}Kg" for lift in LIFTS]
columns = ["Name", "Sex", "Event", "Equipment", "Age", "BodyweightKg", "Place", "Federation", "Date", "MeetName"]

df = pd.read_csv(csv_file, usecols=columns + ALL_ATTEMPTS + BEST_COLS, low_memory=False)
df["Date"] = pd.to_datetime(df["Date"])
print(f"{len(df):,} rows (one per lifter per meet)")


# ======================================================================
# 2. Clean the meets
# ======================================================================

# Remove duplicates; keep full-power (SBD) meets from 2010 on, raw or single-ply, male or female;
# drop no-shows (NS) and doping DQs (DD); drop entries with no attempt data;
# drop the same lifter listed twice at one meet with different numbers.
meet = ["Name", "Date", "Federation", "MeetName"]
df = df.drop_duplicates(subset=meet + ALL_ATTEMPTS + BEST_COLS)

df = df[df["Event"] == "SBD"]
df = df[df["Date"] >= "2010-01-01"]
df = df[df["Equipment"].isin(["Raw", "Single-ply"]) & df["Sex"].isin(["M", "F"])]
df = df[~df["Place"].isin(["NS", "DD"])]
df = df[df[ALL_ATTEMPTS].notna().any(axis=1)]

twice = df.duplicated(subset=meet, keep=False)
df = df[~twice]
print(f"{len(df):,} meet entries left")

# Typo check: each lift's reported best should equal the heaviest made attempt.
# If not, skip that lift for that lifter.
typo = {}
for lift in LIFTS:
    attempts = df[ATTEMPT_COLS[lift]]
    heaviest_made = attempts.where(attempts > 0).max(axis=1)
    reported_best = df[f"Best3{lift}Kg"].where(df[f"Best3{lift}Kg"] > 0)
    matches = ((heaviest_made - reported_best).abs() < 0.01) | (heaviest_made.isna() & reported_best.isna())
    typo[lift] = attempts.notna().any(axis=1) & ~matches
    print(f"{lift}: {typo[lift].sum()} lifts skipped")


# ======================================================================
# 3. Make one row per attempt
# ======================================================================

# Each meet entry becomes up to 6 rows: the 2nd and 3rd attempt on each lift.
# made (the target) = 1 if the weight is positive, 0 if negative.
rows = []
for i, lift in enumerate(LIFTS):
    earlier_lifts = LIFTS[:i]
    misses_before = pd.Series(0, index=df.index)
    for e in earlier_lifts:
        misses_before += (df[ATTEMPT_COLS[e]] < 0).sum(axis=1)

    first, second, third = (df[c] for c in ATTEMPT_COLS[lift])
    for attempt in (2, 3):
        now, before = (second, first) if attempt == 2 else (third, second)
        ok = now.notna() & before.notna() & first.notna() & ~typo[lift]
        weight, prev_weight, opener = now[ok].abs(), before[ok].abs(), first[ok].abs()
        rows.append(pd.DataFrame({
            "Name": df.loc[ok, "Name"], "Date": df.loc[ok, "Date"],
            "lift": lift, "attempt": attempt,
            "made": (now[ok] > 0).astype(int),
            "weight_kg": weight, "jump_kg": weight - prev_weight,
            "jump_pct": 100 * (weight - prev_weight) / prev_weight,
            "jump_over_opener_pct": 100 * (weight - opener) / opener,
            "prev_weight_kg": prev_weight,
            "made_previous": (before[ok] > 0).astype(int),
            "missed_earlier_lift": (misses_before[ok] > 0).astype(int),
            "equipped": (df.loc[ok, "Equipment"] == "Single-ply").astype(int),
            "female": (df.loc[ok, "Sex"] == "F").astype(int),
            "Age": df.loc[ok, "Age"], "BodyweightKg": df.loc[ok, "BodyweightKg"],
        }))
att = pd.concat(rows, ignore_index=True)
print(f"{len(att):,} attempts")

# Remove impossible attempts (almost always typos): weight went down, a 0 kg jump after a make,
# jumps over 25%, bar under 20 kg, bodyweight outside 30-250 kg.
att = att[att["jump_kg"] >= 0]
att = att[~((att["jump_kg"] == 0) & (att["made_previous"] == 1))]
att = att[att["jump_pct"] <= 25]
att = att[(att["prev_weight_kg"] >= 20) & (att["BodyweightKg"].isna() | att["BodyweightKg"].between(30, 250))]
att = att.sort_values("Date").reset_index(drop=True)
print(f"{len(att):,} attempts left, {att['Name'].nunique():,} lifters")
print(f"Made overall: {100 * att['made'].mean():.1f}%")


# ======================================================================
# 4. Predictors and target
# ======================================================================

# Target: made. Predictors: only things known BEFORE the attempt
# (best lift, total, place and points are left out: that would be leakage).
att["third_attempt"] = (att["attempt"] == 3).astype(int)
att["bench"] = (att["lift"] == "Bench").astype(int)
att["deadlift"] = (att["lift"] == "Deadlift").astype(int)

PREDICTORS = ["third_attempt", "jump_pct", "jump_over_opener_pct", "made_previous", "missed_earlier_lift",
              "bench", "deadlift", "equipped", "female", "Age", "BodyweightKg"]
X = att[PREDICTORS]
y = att["made"]
print(X.head())


# ======================================================================
# 5. Split by lifter: 72% training, 8% validation, 20% test
# ======================================================================

# Each lifter goes into exactly one group, so the tree is tested on people it has never seen.
lifter_id = pd.factorize(att["Name"])[0]
n_lifters = lifter_id.max() + 1

rng = np.random.default_rng(42)
shuffled = rng.permutation(n_lifters)
n_test = int(0.2 * n_lifters)
n_val = int(0.1 * (n_lifters - n_test))

group = np.full(n_lifters, "train", dtype=object)
group[shuffled[:n_test]] = "test"
group[shuffled[n_test:n_test + n_val]] = "validation"
att["group"] = group[lifter_id]

train = att["group"] == "train"
test = att["group"] == "test"
print(att.groupby("group")["Name"].nunique().rename("lifters"))


# ======================================================================
# 6. How a decision tree learns
# ======================================================================

# The tree tries every predictor and cut-off, keeps the question that makes the boxes least
# mixed (Gini impurity = 1 - (share made^2 + share missed^2)), and repeats inside each box.
# max_depth=3: 3 questions, 8 final boxes. min_samples_leaf=1000: every box keeps 1,000+ attempts.
tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=1000, random_state=0)
tree.fit(X[train], y[train])
print(tree)


# ======================================================================
# 7. The tree, in plain words
# ======================================================================

# Plain-English questions for the yes/no predictors
QUESTION = {"third_attempt": "3rd attempt?", "made_previous": "Made the last attempt?",
            "missed_earlier_lift": "Missed a lift earlier today?", "bench": "Bench?",
            "deadlift": "Deadlift?", "equipped": "Equipped?", "female": "Female?"}

def question(feature, cutoff):
    if feature in QUESTION:            # yes/no predictor: left (<= 0.5) means No
        return QUESTION[feature]
    if feature == "jump_pct":
        return f"Jump since last attempt over {cutoff:.1f}%?"
    if feature == "jump_over_opener_pct":
        return f"Jump since opener over {cutoff:.1f}%?"
    return f"{feature} over {cutoff:.0f}?"

t = tree.tree_
labels, final_boxes = [], []

def describe(node, path):
    # visit the boxes top to bottom, left before right (the order the picture draws them)
    share = 100 * t.n_node_samples[node] / t.n_node_samples[0]
    made = 100 * t.value[node][0][1] / t.value[node][0].sum()
    if t.children_left[node] == -1:    # a final box
        verdict = "MADE" if made >= 50 else "MISSED"
        labels.append(f"{share:.1f}% of attempts\n{made:.0f}% made\npredicts {verdict}")
        final_boxes.append({"How you get there": "  →  ".join(path), "Share of attempts": f"{share:.1f}%",
                            "% made": f"{made:.0f}%", "Prediction": verdict})
    else:
        q = question(PREDICTORS[t.feature[node]], t.threshold[node])
        labels.append(f"{q}\n{share:.1f}% of attempts, {made:.0f}% made")
        describe(t.children_left[node], path + [q + " No"])
        describe(t.children_right[node], path + [q + " Yes"])

describe(0, [])

plt.figure(figsize=(24, 9))
boxes = plot_tree(tree, class_names=["missed", "made"], filled=True, rounded=True, fontsize=12)
node_boxes = [b for b in boxes if b.get_text().strip() not in ("True", "False")]
for box, text in zip(node_boxes, labels):
    box.set_text(text)
for b in boxes:
    if b.get_text().strip() == "True":
        b.set_text("No  ")
    if b.get_text().strip() == "False":
        b.set_text("  Yes")
plt.title("Our decision tree (left arrow = No, right arrow = Yes)", fontsize=16)
plt.show()

print(pd.DataFrame(final_boxes).to_string(index=False))

lifter = pd.DataFrame([{"third_attempt": 0, "jump_pct": 2.0, "jump_over_opener_pct": 2.0, "made_previous": 1,
                        "missed_earlier_lift": 0, "bench": 0, "deadlift": 0, "equipped": 0, "female": 0,
                        "Age": 25, "BodyweightKg": 83}])
chance = tree.predict_proba(lifter[PREDICTORS])[0, 1]
print(f"Chance he makes it: {100 * chance:.0f}%  ->  prediction: {'made' if chance >= 0.5 else 'missed'}")


# ======================================================================
# 8. Test it on lifters it has never seen
# ======================================================================

chance_made = tree.predict_proba(X[test])[:, 1]
predicted = (chance_made >= 0.5).astype(int)
actual = y[test]
tn, fp, fn, tp = confusion_matrix(actual, predicted).ravel()
n = len(actual)

print("Confusion matrix (number of test attempts):")
matrix = pd.DataFrame([[tp, fn], [fp, tn]], index=["Actually made", "Actually missed"],
                      columns=["Tree said made", "Tree said missed"])
print(matrix.map("{:,}".format).to_string())

print("\nWhat the numbers mean:")
results = pd.DataFrame([
    ["Accuracy", f"{100 * (tp + tn) / n:.1f}%", "Share of attempts the tree called correctly"],
    ["Misclassification", f"{100 * (fp + fn) / n:.1f}%", "Share it got wrong (1 − accuracy)"],
    ["Always guess 'made'", f"{100 * actual.mean():.1f}%", "Accuracy if you just say 'made' every time"],
    ["Sensitivity", f"{100 * tp / (tp + fn):.1f}%", "Of the lifts that were made, the share the tree called 'made'"],
    ["Specificity", f"{100 * tn / (tn + fp):.1f}%", "Of the lifts that were missed, the share the tree called 'missed'"],
    ["AUC", f"{roc_auc_score(actual, chance_made):.3f}", "Shown one make and one miss, how often the make gets the higher chance (coin flip = 0.500)"],
], columns=["Measure", "Result", "What it means"])
print(results.to_string(index=False))


# ======================================================================
# What it tells us
# ======================================================================
