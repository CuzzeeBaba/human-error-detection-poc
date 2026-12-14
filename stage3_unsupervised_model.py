import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (confusion_matrix, classification_report,
                             roc_auc_score, roc_curve, accuracy_score)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("=" * 50)
print("STAGE 3 — UNSUPERVISED MODEL (Isolation Forest)")
print("=" * 50)

# ── Load data ───────────────────────────────────
df = pd.read_csv("data/user_features_final.csv")
print(f"\nDataset loaded: {df.shape[0]} users")

# ── Features — NO labels used during training ───
feature_cols = [
    'total_events', 'unique_pcs', 'after_hours_logons',
    'weekend_logons', 'avg_hour', 'std_hour',
    'after_hours_ratio', 'weekend_ratio',
    'O', 'C', 'E', 'A', 'N'
]

X = df[feature_cols]
y_true = df['label']

print(f"\nNOTE: Labels are NOT shown to this model during training.")
print(f"It finds anomalies purely from behaviour patterns.")
print(f"\nNormal users: {(y_true==0).sum()}")
print(f"Actual insider threats: {(y_true==1).sum()}")

# ── Scale the features ──────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("\nFeatures scaled successfully.")

# ── Train Isolation Forest ──────────────────────
print("\nTraining Isolation Forest model...")
iso_model = IsolationForest(
    n_estimators=100,
    contamination=0.103,
    random_state=42
)
iso_model.fit(X_scaled)
print("Model trained successfully!")

# ── Predictions ─────────────────────────────────
raw_predictions = iso_model.predict(X_scaled)
y_pred = (raw_predictions == -1).astype(int)
anomaly_scores = iso_model.score_samples(X_scaled)
anomaly_scores_normalised = -anomaly_scores

# ── Results ─────────────────────────────────────
print("\n--- RESULTS ---")
print(f"Accuracy:  {accuracy_score(y_true, y_pred):.2%}")
print(f"ROC-AUC:   {roc_auc_score(y_true, anomaly_scores_normalised):.2%}")
print("\nDetailed Report:")
print(classification_report(y_true, y_pred,
      target_names=['Normal', 'Insider Threat']))

# ── Confusion Matrix ────────────────────────────
print("Generating confusion matrix chart...")
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges',
            xticklabels=['Normal', 'Insider Threat'],
            yticklabels=['Normal', 'Insider Threat'])
plt.title('Unsupervised Model — Confusion Matrix\n(Isolation Forest)',
          fontsize=13, fontweight='bold')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('models/unsupervised_confusion_matrix.png', dpi=150)
plt.close()
print("Saved: models/unsupervised_confusion_matrix.png")

# ── ROC Curve ───────────────────────────────────
print("Generating ROC curve chart...")
fpr, tpr, _ = roc_curve(y_true, anomaly_scores_normalised)
auc_score = roc_auc_score(y_true, anomaly_scores_normalised)
plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, color='darkorange', lw=2,
         label=f'Isolation Forest (AUC = {auc_score:.2f})')
plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--',
         label='Random guess')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Unsupervised Model — ROC Curve\n(Isolation Forest)',
          fontsize=13, fontweight='bold')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('models/unsupervised_roc_curve.png', dpi=150)
plt.close()
print("Saved: models/unsupervised_roc_curve.png")

# ── Anomaly Score Distribution ──────────────────
print("Generating anomaly score chart...")
df['anomaly_score'] = anomaly_scores_normalised
df['predicted'] = y_pred

plt.figure(figsize=(9, 5))
normal_df = df[df['label']==0]
threat_df = df[df['label']==1]
plt.scatter(range(len(normal_df)),
            normal_df['anomaly_score'],
            c='steelblue', alpha=0.5,
            label='Normal users', s=20)
plt.scatter(range(len(threat_df)),
            threat_df['anomaly_score'],
            c='red', alpha=0.8,
            label='Insider threats', s=40)
threshold = df[df['predicted']==1]['anomaly_score'].min()
plt.axhline(y=threshold, color='orange',
            linestyle='--', label='Detection threshold')
plt.xlabel('User index')
plt.ylabel('Anomaly score (higher = more suspicious)')
plt.title('Unsupervised Model — Anomaly Score Distribution\n(Isolation Forest)',
          fontsize=13, fontweight='bold')
plt.legend()
plt.tight_layout()
plt.savefig('models/unsupervised_anomaly_scores.png', dpi=150)
plt.close()
print("Saved: models/unsupervised_anomaly_scores.png")

# ── Save results ────────────────────────────────
results = {
    'model': 'Isolation Forest (Unsupervised)',
    'accuracy': accuracy_score(y_true, y_pred),
    'roc_auc': roc_auc_score(y_true, anomaly_scores_normalised),
    'true_positives': cm[1][1],
    'false_positives': cm[0][1],
    'true_negatives': cm[0][0],
    'false_negatives': cm[1][0]
}
pd.DataFrame([results]).to_csv(
    'models/unsupervised_results.csv', index=False)
print("\nResults saved to models/unsupervised_results.csv")

print("\n" + "=" * 50)
print("STAGE 3 COMPLETE!")
print("3 charts saved in your models/ folder")
print("=" * 50)