from fairlearn.metrics import demographic_parity_difference
from model_training import y_test, pred, X_test

dpd = demographic_parity_difference(
    y_true=y_test,
    y_pred=pred,
    sensitive_features=X_test["race"]
)

print("Bias Score:", dpd)