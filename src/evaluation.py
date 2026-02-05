from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pandas as pd




def evaluate_models(results):
predictions, y_test = results
metrics = []


for model, y_pred in predictions.items():
metrics.append({
'Model': model,
'Accuracy': accuracy_score(y_test, y_pred),
'Precision': precision_score(y_test, y_pred),
'Recall': recall_score(y_test, y_pred),
'F1': f1_score(y_test, y_pred)
})


df = pd.DataFrame(metrics)
df.to_csv('results/metrics_comparison.csv', index=False)
print(df)