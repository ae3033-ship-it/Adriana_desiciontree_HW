import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

df = pd.read_csv("clinic_appointments.csv")
y = (df["no_show"] == "no-show").astype(int)

df_train, df_test, y_train, y_test = train_test_split(
    df, y, test_size=0.3, random_state=42, stratify=y
)

y_pred = pd.Series(0, index=y_test.index)

majority_code = int(y_train.mode()[0])
majority_label = "no-show" if majority_code == 1 else "checked-in"
accuracy = accuracy_score(y_test, y_pred)
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

print(f"Majority class label: {majority_label}")
print(f"Test baseline accuracy: {accuracy:.3f}")
print(f"TN: {tn}")
print(f"FP: {fp}")
print(f"FN: {fn}")
print(f"TP: {tp}")
