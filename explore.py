import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)
pd.set_option("display.max_rows", None)

df = pd.read_csv("clinic_appointments.csv")

print(df.shape)
print(df.isnull().sum())
print(df.describe())

no_show_counts = df["no_show"].value_counts()
no_show_percentages = df["no_show"].value_counts(normalize=True) * 100
print(no_show_counts)
print(no_show_percentages)
