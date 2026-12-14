import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("=" * 55)
print("STAGE 4 — SIDE BY SIDE COMPARISON")
print("=" * 55)

# ── Load both results ───────────────────────────
sup = pd.read_csv("models/supervised_results.csv").iloc[0]
uns = pd.read_csv("models/unsupervised_results.csv").iloc[0]

print("\nSupervised results loaded:")
print(sup)
print("\nUnsupervised results loaded:")
print(uns)

# ── Build comparison table ──────────────────────
metrics = {
    'Metric': [
        'Accuracy',
        'ROC-AUC Score',
        'True Positives (Threats Caught)',
        'False Positives (Wrong Flags)',
        'True Negatives (Normal Correct)',
        'False Negatives (Threats Missed)',
        'Requires Labelled Data'
    ],
    'Supervised\n(Random Forest)': [
        f"{sup['accuracy']:.2%}",
        f"{sup['roc_auc']:.2%}",
        int(sup['true_positives']),
        int(sup['false_positives']),
        int(sup['true_negatives']),
        int(sup['false_negatives']),
        'YES'
    ],
    'Unsupervised\n(Isolation Forest)': [
        f"{uns['accuracy']:.2%}",
        f"{uns['roc_auc']:.2%}",
        int(uns['true_positives']),
        int(uns['false_positives']),
        int(uns['true_negatives']),
        int(uns['false_negatives']),
        'NO'
    ]
}

comparison_df = pd.DataFrame(metrics)
print("\nComparison Table:")
print(comparison_df.to_string(index=False))
comparison_df.to_csv("models/comparison_table.csv", index=False)
print("\nSaved: models/comparison_table.csv")

# ── Chart 1: Bar chart comparison ───────────────
print("\nGenerating bar chart comparison...")
categories = ['Accuracy', 'ROC-AUC Score']
sup_values = [sup['accuracy'] * 100, sup['roc_auc'] * 100]
uns_values = [uns['accuracy'] * 100, uns['roc_auc'] * 100]

x = np.arange(len(categories))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 6))
bars1 = ax.bar(x - width/2, sup_values, width,
               label='Supervised (Random Forest)',
               color='steelblue', edgecolor='white')
bars2 = ax.bar(x + width/2, uns_values, width,
               label='Unsupervised (Isolation Forest)',
               color='darkorange', edgecolor='white')

ax.set_ylabel('Score (%)', fontsize=12)
ax.set_title('Model Performance Comparison\nSupervised vs Unsupervised',
             fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(categories, fontsize=12)
ax.set_ylim(0, 110)
ax.legend(fontsize=11)
ax.grid(axis='y', alpha=0.3)

for bar in bars1:
    ax.annotate(f'{bar.get_height():.1f}%',
                xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                xytext=(0, 5), textcoords="offset points",
                ha='center', fontsize=10, fontweight='bold')
for bar in bars2:
    ax.annotate(f'{bar.get_height():.1f}%',
                xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                xytext=(0, 5), textcoords="offset points",
                ha='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('models/comparison_bar_chart.png', dpi=150)
plt.close()
print("Saved: models/comparison_bar_chart.png")

# ── Chart 2: Side by side confusion matrices ────
print("Generating side by side confusion matrices...")
sup_cm = np.array([
    [int(sup['true_negatives']), int(sup['false_positives'])],
    [int(sup['false_negatives']), int(sup['true_positives'])]
])
uns_cm = np.array([
    [int(uns['true_negatives']), int(uns['false_positives'])],
    [int(uns['false_negatives']), int(uns['true_positives'])]
])

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.heatmap(sup_cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Normal', 'Insider Threat'],
            yticklabels=['Normal', 'Insider Threat'],
            ax=axes[0], cbar=False)
axes[0].set_title('Supervised Model\n(Random Forest)',
                  fontsize=13, fontweight='bold')
axes[0].set_ylabel('Actual')
axes[0].set_xlabel('Predicted')

sns.heatmap(uns_cm, annot=True, fmt='d', cmap='Oranges',
            xticklabels=['Normal', 'Insider Threat'],
            yticklabels=['Normal', 'Insider Threat'],
            ax=axes[1], cbar=False)
axes[1].set_title('Unsupervised Model\n(Isolation Forest)',
                  fontsize=13, fontweight='bold')
axes[1].set_ylabel('Actual')
axes[1].set_xlabel('Predicted')

plt.suptitle('Side-by-Side Confusion Matrix Comparison',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('models/comparison_confusion_matrices.png',
            dpi=150, bbox_inches='tight')
plt.close()
print("Saved: models/comparison_confusion_matrices.png")

# ── Chart 3: Threat detection breakdown ─────────
print("Generating threat detection breakdown chart...")
labels = ['Threats\nCaught', 'Threats\nMissed', 'False\nAlarms']
sup_counts = [
    int(sup['true_positives']),
    int(sup['false_negatives']),
    int(sup['false_positives'])
]
uns_counts = [
    int(uns['true_positives']),
    int(uns['false_negatives']),
    int(uns['false_positives'])
]

x = np.arange(len(labels))
fig, ax = plt.subplots(figsize=(10, 6))
bars1 = ax.bar(x - width/2, sup_counts, width,
               label='Supervised (Random Forest)',
               color='steelblue', edgecolor='white')
bars2 = ax.bar(x + width/2, uns_counts, width,
               label='Unsupervised (Isolation Forest)',
               color='darkorange', edgecolor='white')

ax.set_ylabel('Number of Users', fontsize=12)
ax.set_title('Threat Detection Breakdown\nSupervised vs Unsupervised',
             fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=12)
ax.legend(fontsize=11)
ax.grid(axis='y', alpha=0.3)

for bar in bars1:
    ax.annotate(f'{int(bar.get_height())}',
                xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                xytext=(0, 5), textcoords="offset points",
                ha='center', fontsize=11, fontweight='bold')
for bar in bars2:
    ax.annotate(f'{int(bar.get_height())}',
                xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                xytext=(0, 5), textcoords="offset points",
                ha='center', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('models/comparison_threat_breakdown.png', dpi=150)
plt.close()
print("Saved: models/comparison_threat_breakdown.png")

print("\n" + "=" * 55)
print("STAGE 4 COMPLETE!")
print("4 outputs saved in your models/ folder:")
print("  - comparison_table.csv")
print("  - comparison_bar_chart.png")
print("  - comparison_confusion_matrices.png")
print("  - comparison_threat_breakdown.png")
print("=" * 55)