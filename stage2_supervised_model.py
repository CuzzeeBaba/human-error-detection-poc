import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, accuracy_score)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("=" * 50)
print("STAGE 2 — SUPERVISED MODEL (Random Forest)")
print("=" * 50)

# ── Load data ───────────────────────────────────
df = pd.read_csv("data/user_features_final.csv")
print(f"\nDataset loaded: {df.shape[0]} users, {df.shape[1]} columns")

# ── Define features and label ───────────────────
feature_cols = [
    'total_events', 'unique_pcs', 'after_hours_logons',
    'weekend_logons', 'avg_hour', 'std_hour',
    'after_hours_ratio', 'weekend_ratio',
    'O', 'C', 'E', 'A', 'N'
]

X = df[feature_cols]
y = df['label']

print(f"\nFeatures used: {feature_cols}")
print(f"Normal users: {(y==0).sum()}, Insider threats: {(y==1).sum()}")

# ── Split into training and testing sets ────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
print(f"\nTraining set: {len(X_train)} users")
print(f"Testing set:  {len(X_test)} users")

# ── Train the Random Forest model ───────────────
print("\nTraining Random Forest model...")
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight='balanced'
)
rf_model.fit(X_train, y_train)
print("Model trained successfully!")

# ── Make predictions ────────────────────────────
y_pred = rf_model.predict(X_test)
y_prob = rf_model.predict_proba(X_test)[:, 1]

# ── Print results ───────────────────────────────
print("\n--- RESULTS ---")
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.2%}")
print(f"ROC-AUC:   {roc_auc_score(y_test, y_prob):.2%}")
print("\nDetailed Report:")
print(classification_report(y_test, y_pred,
      target_names=['Normal', 'Insider Threat']))

# ── Confusion Matrix ────────────────────────────
print("Generating confusion matrix chart...")
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Normal', 'Insider Threat'],
            yticklabels=['Normal', 'Insider Threat'])
plt.title('Supervised Model — Confusion Matrix\n(Random Forest)', 
          fontsize=13, fontweight='bold')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('models/supervised_confusion_matrix.png', dpi=150)
plt.close()
print("Saved: models/supervised_confusion_matrix.png")

# ── ROC Curve ───────────────────────────────────
print("Generating ROC curve chart...")
fpr, tpr, _ = roc_curve(y_test, y_prob)
auc_score = roc_auc_score(y_test, y_prob)
plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, color='steelblue', lw=2,
         label=f'Random Forest (AUC = {auc_score:.2f})')
plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--',
         label='Random guess')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Supervised Model — ROC Curve\n(Random Forest)',
          fontsize=13, fontweight='bold')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('models/supervised_roc_curve.png', dpi=150)
plt.close()
print("Saved: models/supervised_roc_curve.png")

# ── Feature Importance ──────────────────────────
print("Generating feature importance chart...")
importance_df = pd.DataFrame({
    'feature': feature_cols,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=True)

plt.figure(figsize=(8, 6))
plt.barh(importance_df['feature'], importance_df['importance'],
         color='steelblue')
plt.xlabel('Importance Score')
plt.title('Supervised Model — Feature Importance\n(Random Forest)',
          fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('models/supervised_feature_importance.png', dpi=150)
plt.close()
print("Saved: models/supervised_feature_importance.png")

# ── Save results for comparison later ───────────
results = {
    'model': 'Random Forest (Supervised)',
    'accuracy': accuracy_score(y_test, y_pred),
    'roc_auc': roc_auc_score(y_test, y_prob),
    'true_positives': cm[1][1],
    'false_positives': cm[0][1],
    'true_negatives': cm[0][0],
    'false_negatives': cm[1][0]
}
pd.DataFrame([results]).to_csv('models/supervised_results.csv', index=False)
print("\nResults saved to models/supervised_results.csv")

print("\n" + "=" * 50)
print("STAGE 2 COMPLETE!")
print("3 charts generated in your models/ folder")
print("=" * 50)