import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score

df = pd.read_csv("predictions.csv")

y = df["label"].values
prob = df["prob"].values

precision, recall, thresholds = precision_recall_curve(y, prob)

f1 = 2 * precision * recall / (precision + recall + 1e-12)

idx = np.argmax(f1[:-1])

print("Original threshold:", 0.44)
print("Optimal threshold:", thresholds[idx])
print("Best F1:", f1[idx])
print("Sensitivity:", recall[idx])
print("Precision:", precision[idx])
print("AUROC:", roc_auc_score(y, prob))