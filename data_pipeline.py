import pandas as pd
import numpy as np

np.random.seed(42)

n = 100000

df = pd.DataFrame({
    "age": np.random.randint(18, 60, n),
    "income": np.random.randint(20000, 100000, n),
    "credit_score": np.random.randint(300, 850, n),
    "race": np.random.choice(["A", "B"], n),
    "gender": np.random.choice(["Male", "Female"], n),
    "region": np.random.choice(["Urban", "Rural"], n)
})

df["approved"] = (
    (df["income"] > 50000) &
    (df["credit_score"] > 600)
).astype(int)

df.to_csv("data/synthetic_data.csv", index=False)

print("Dataset created")