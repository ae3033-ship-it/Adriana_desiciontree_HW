import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree


def report(name, y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    print(f"{name} TN: {tn}")
    print(f"{name} FP: {fp}")
    print(f"{name} FN: {fn}")
    print(f"{name} TP: {tp}")
    print(f"{name} accuracy: {accuracy:.3f}")
    print(f"{name} precision: {precision:.3f}")
    print(f"{name} recall: {recall:.3f}")

df = pd.read_csv("clinic_appointments.csv")
y = (df["no_show"] == "no-show").astype(int)
X = df[
    [
        "lead_time_days",
        "prior_no_shows",
        "age",
        "distance_miles",
        "sms_reminder",
        "new_patient",
        "appointment_hour",
    ]
]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"Training rows: {len(y_train)}")
print(f"Training no-show rate: {y_train.mean() * 100:.1f}%")
print(f"Test rows: {len(y_test)}")
print(f"Test no-show rate: {y_test.mean() * 100:.1f}%")

v1 = DecisionTreeClassifier(max_depth=3, random_state=42)
v1.fit(X_train, y_train)

print(export_text(v1, feature_names=list(X.columns)))

fig, ax = plt.subplots(figsize=(14, 7))
plot_tree(
    v1,
    filled=True,
    rounded=True,
    feature_names=X.columns,
    class_names=["hold", "overbook"],
    fontsize=9,
    ax=ax,
)
fig.tight_layout()
fig.savefig("tree_v1.png", bbox_inches="tight")
plt.close(fig)

baseline_pred = pd.Series(0, index=y_test.index)
report("baseline", y_test, baseline_pred)

v1_test_pred = v1.predict(X_test)
report("v1", y_test, v1_test_pred)

v1_train_accuracy = accuracy_score(y_train, v1.predict(X_train))
v1_test_accuracy = accuracy_score(y_test, v1_test_pred)
print(
    f"v1 training accuracy: {v1_train_accuracy:.3f}  "
    f"v1 test accuracy: {v1_test_accuracy:.3f}"
)

def dollars(amount):
    sign = "-" if amount < 0 else ""
    return f"{sign}${abs(amount):,.2f}"


for name, y_pred in [("baseline", baseline_pred), ("v1", v1_test_pred)]:
    _, fp, fn, _ = confusion_matrix(y_test, y_pred).ravel()
    value = -60 * fp - 120 * fn
    per_appointment = value / 120
    print(f"{name} total test-set value: {dollars(value)}")
    print(f"{name} per-appointment value: {dollars(per_appointment)}")


def decide_slot(appointment):
    row = pd.DataFrame([appointment], columns=X_train.columns)
    prediction = v1.predict(row)[0]
    leaf_id = v1.apply(row)[0]
    decision = "overbook" if prediction == 1 else "hold"
    return decision, leaf_id


appointments = {
    "D": {
        "lead_time_days": 21,
        "prior_no_shows": 1,
        "age": 27,
        "distance_miles": 9.5,
        "sms_reminder": 0,
        "new_patient": 1,
        "appointment_hour": 15,
    },
    "E": {
        "lead_time_days": 3,
        "prior_no_shows": 0,
        "age": 61,
        "distance_miles": 2.0,
        "sms_reminder": 1,
        "new_patient": 0,
        "appointment_hour": 9,
    },
}

for label, appointment in appointments.items():
    decision, leaf_id = decide_slot(appointment)
    print(f"{label} leaf ID: {int(leaf_id)}")
    print(f"{label} decision: {decision}")
