import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from fairlearn.reductions import ExponentiatedGradient, DemographicParity

# Load dataset
df = pd.read_csv("data/synthetic_data.csv")

# Encode categorical columns
encoder = LabelEncoder()
for col in ["race", "gender", "region"]:
    df[col] = encoder.fit_transform(df[col])

# Split data
X = df.drop("approved", axis=1)
y = df["approved"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Fairness mitigation model
fair_model = ExponentiatedGradient(
    LogisticRegression(),
    constraints=DemographicParity()
)

fair_model.fit(
    X_train,
    y_train,
    sensitive_features=X_train["race"]
)

fair_pred = fair_model.predict(X_test)

print("Mitigation complete")
print(fair_pred[:10])
