import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (confusion_matrix, classification_report,
                             roc_auc_score, roc_curve, accuracy_score)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── Page configuration ──────────────────────────
st.set_page_config(
    page_title="AI Cybersecurity Threat Detector",
    page_icon="🔒",
    layout="wide"
)

# ── Title and introduction ──────────────────────
st.title("🔒 Detecting Human-Error-Induced Cybersecurity Incidents")
st.markdown("### A Comparative Review of Supervised and Unsupervised Machine Learning Approaches")
st.markdown("""
This dashboard presents a proof-of-concept tool developed as part of an MSc dissertation 
in Information and Communication Technology. It demonstrates how supervised and unsupervised 
machine learning approaches detect insider threats using the **CERT Insider Threat Dataset r4.2**.
""")

st.divider()

# ── Sidebar ─────────────────────────────────────
st.sidebar.title("🔧 Dashboard Controls")
st.sidebar.markdown("Use the options below to explore the tool.")
page = st.sidebar.radio(
    "Navigate to:",
    ["📊 Project Overview",
     "📁 Dataset Explorer",
     "🤖 Supervised Model (Random Forest)",
     "🔍 Unsupervised Model (Isolation Forest)",
     "⚖️ Side-by-Side Comparison",
     "📝 Dissertation Summary"]
)

# ── Load data function ──────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("data/user_features_final.csv")
    return df

df = load_data()

feature_cols = [
    'total_events', 'unique_pcs', 'after_hours_logons',
    'weekend_logons', 'avg_hour', 'std_hour',
    'after_hours_ratio', 'weekend_ratio',
    'O', 'C', 'E', 'A', 'N'
]
X = df[feature_cols]
y = df['label']

# ══════════════════════════════════════════════════
# PAGE 1 — PROJECT OVERVIEW
# ══════════════════════════════════════════════════
if page == "📊 Project Overview":
    st.header("📊 Project Overview")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Employees", "1,000")
    col2.metric("Login Events Analysed", "854,859")
    col3.metric("Insider Threats Identified", "103")
    col4.metric("Normal Users", "897")

    st.divider()

    st.subheader("What This Tool Does")
    st.markdown("""
    This tool applies two machine learning approaches to the same dataset and compares their ability 
    to detect human-error-induced cybersecurity incidents:

    - 🔵 **Supervised Learning (Random Forest):** Trained on labelled data — learns from known examples 
      of insider threats and normal behaviour before making predictions.

    - 🟠 **Unsupervised Learning (Isolation Forest):** Receives no labels — detects anomalies purely 
      by identifying employees whose behaviour is statistically different from everyone else.
    """)

    st.divider()

    st.subheader("Research Questions This Tool Addresses")
    st.markdown("""
    - **RQ2:** How are supervised machine learning methods applied to detect human-error-induced incidents?
    - **RQ3:** How do unsupervised techniques identify anomalous behaviour without prior labelling?
    - **RQ4:** How do supervised and unsupervised approaches compare in performance?
    """)

    st.divider()

    st.subheader("Features Used to Profile Each Employee")
    feature_desc = pd.DataFrame({
        'Feature': feature_cols,
        'Description': [
            'Total number of login/logout events',
            'Number of unique computers used',
            'Number of logins outside working hours',
            'Number of logins on weekends',
            'Average hour of login activity',
            'Consistency of login times (standard deviation)',
            'Proportion of logins that are after hours',
            'Proportion of logins that are on weekends',
            'Openness personality score',
            'Conscientiousness personality score',
            'Extraversion personality score',
            'Agreeableness personality score',
            'Neuroticism personality score'
        ]
    })
    st.dataframe(feature_desc, use_container_width=True)

# ══════════════════════════════════════════════════
# PAGE 2 — DATASET EXPLORER
# ══════════════════════════════════════════════════
elif page == "📁 Dataset Explorer":
    st.header("📁 Dataset Explorer")
    st.markdown("Explore the user behavioural profiles built from the CERT Insider Threat Dataset r4.2.")

    col1, col2 = st.columns(2)
    with col1:
        show_threats = st.checkbox("Show only insider threats", False)
    with col2:
        show_normal = st.checkbox("Show only normal users", False)

    display_df = df.copy()
    if show_threats:
        display_df = df[df['label'] == 1]
    elif show_normal:
        display_df = df[df['label'] == 0]

    st.dataframe(display_df.reset_index(drop=True), use_container_width=True)
    st.caption(f"Showing {len(display_df)} users")

    st.divider()
    st.subheader("Label Distribution")
    col1, col2 = st.columns(2)
    with col1:
        label_counts = df['label'].value_counts()
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.pie([label_counts[0], label_counts[1]],
               labels=['Normal (897)', 'Insider Threat (103)'],
               colors=['steelblue', 'tomato'],
               autopct='%1.1f%%', startangle=90)
        ax.set_title('User Label Distribution')
        st.pyplot(fig)
        plt.close()

    with col2:
        st.markdown("### Dataset Facts")
        st.markdown("""
        - **Source:** CERT Insider Threat Dataset r4.2 (Carnegie Mellon University)
        - **Period:** January 2010 — May 2011
        - **Employees:** 1,000 unique users
        - **Events:** 854,859 logon/logoff records
        - **Features:** 13 behavioural and psychometric variables
        - **Insider threats:** 103 high-risk users (10.3%)
        - **Normal users:** 897 (89.7%)
        """)

# ══════════════════════════════════════════════════
# PAGE 3 — SUPERVISED MODEL
# ══════════════════════════════════════════════════
elif page == "🤖 Supervised Model (Random Forest)":
    st.header("🤖 Supervised Model — Random Forest Classifier")
    st.markdown("""
    The Random Forest model is trained on **labelled data** — it learns what insider threats 
    look like from known examples, then predicts whether unseen users are threats or normal.
    """)

    st.info("🔵 This model REQUIRES labelled training data to function.")

    if st.button("▶ Run Supervised Model"):
        with st.spinner("Training Random Forest model..."):
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.3, random_state=42, stratify=y)
            rf = RandomForestClassifier(
                n_estimators=100, random_state=42, class_weight='balanced')
            rf.fit(X_train, y_train)
            y_pred = rf.predict(X_test)
            y_prob = rf.predict_proba(X_test)[:, 1]

        st.success("✅ Model trained and evaluated successfully!")
        st.divider()

        col1, col2, col3 = st.columns(3)
        col1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.2%}")
        col2.metric("ROC-AUC Score", f"{roc_auc_score(y_test, y_prob):.2%}")
        col3.metric("Threats Caught", f"{confusion_matrix(y_test, y_pred)[1][1]} / {y_test.sum()}")

        st.divider()
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Confusion Matrix")
            cm = confusion_matrix(y_test, y_pred)
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                        xticklabels=['Normal', 'Insider Threat'],
                        yticklabels=['Normal', 'Insider Threat'], ax=ax)
            ax.set_title('Random Forest — Confusion Matrix')
            ax.set_ylabel('Actual')
            ax.set_xlabel('Predicted')
            st.pyplot(fig)
            plt.close()

        with col2:
            st.subheader("ROC Curve")
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            auc = roc_auc_score(y_test, y_prob)
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(fpr, tpr, color='steelblue', lw=2,
                    label=f'AUC = {auc:.2f}')
            ax.plot([0, 1], [0, 1], 'k--', lw=1)
            ax.set_xlabel('False Positive Rate')
            ax.set_ylabel('True Positive Rate')
            ax.set_title('Random Forest — ROC Curve')
            ax.legend()
            st.pyplot(fig)
            plt.close()

        st.subheader("Feature Importance")
        importance_df = pd.DataFrame({
            'Feature': feature_cols,
            'Importance': rf.feature_importances_
        }).sort_values('Importance', ascending=True)
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh(importance_df['Feature'], importance_df['Importance'],
                color='steelblue')
        ax.set_title('Which features matter most?')
        ax.set_xlabel('Importance Score')
        st.pyplot(fig)
        plt.close()

# ══════════════════════════════════════════════════
# PAGE 4 — UNSUPERVISED MODEL
# ══════════════════════════════════════════════════
elif page == "🔍 Unsupervised Model (Isolation Forest)":
    st.header("🔍 Unsupervised Model — Isolation Forest")
    st.markdown("""
    The Isolation Forest model receives **no labels at all**. It detects anomalies purely 
    by identifying users whose behaviour is statistically unusual compared to everyone else.
    """)

    st.warning("🟠 This model works WITHOUT any labelled data — it detects outliers blind.")

    if st.button("▶ Run Unsupervised Model"):
        with st.spinner("Training Isolation Forest model..."):
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            iso = IsolationForest(
                n_estimators=100, contamination=0.103, random_state=42)
            iso.fit(X_scaled)
            raw_pred = iso.predict(X_scaled)
            y_pred = (raw_pred == -1).astype(int)
            scores = -iso.score_samples(X_scaled)

        st.success("✅ Model trained and anomalies detected!")
        st.divider()

        col1, col2, col3 = st.columns(3)
        col1.metric("Accuracy", f"{accuracy_score(y, y_pred):.2%}")
        col2.metric("ROC-AUC Score", f"{roc_auc_score(y, scores):.2%}")
        col3.metric("Threats Caught", f"{confusion_matrix(y, y_pred)[1][1]} / {y.sum()}")

        st.divider()
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Confusion Matrix")
            cm = confusion_matrix(y, y_pred)
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges',
                        xticklabels=['Normal', 'Insider Threat'],
                        yticklabels=['Normal', 'Insider Threat'], ax=ax)
            ax.set_title('Isolation Forest — Confusion Matrix')
            ax.set_ylabel('Actual')
            ax.set_xlabel('Predicted')
            st.pyplot(fig)
            plt.close()

        with col2:
            st.subheader("Anomaly Score Distribution")
            fig, ax = plt.subplots(figsize=(6, 4))
            normal_scores = scores[y == 0]
            threat_scores = scores[y == 1]
            ax.scatter(range(len(normal_scores)), normal_scores,
                       c='steelblue', alpha=0.5, s=15, label='Normal')
            ax.scatter(range(len(threat_scores)), threat_scores,
                       c='tomato', alpha=0.8, s=30, label='Insider Threat')
            ax.axhline(y=scores[y_pred == 1].min(),
                       color='orange', linestyle='--', label='Threshold')
            ax.set_title('Anomaly Scores by User')
            ax.set_xlabel('User Index')
            ax.set_ylabel('Anomaly Score')
            ax.legend()
            st.pyplot(fig)
            plt.close()

# ══════════════════════════════════════════════════
# PAGE 5 — SIDE BY SIDE COMPARISON
# ══════════════════════════════════════════════════
elif page == "⚖️ Side-by-Side Comparison":
    st.header("⚖️ Side-by-Side Model Comparison")
    st.markdown("""
    This page presents the core comparative analysis of the dissertation — 
    how supervised and unsupervised approaches differ in detecting insider threats.
    """)

    try:
        sup = pd.read_csv("models/supervised_results.csv").iloc[0]
        uns = pd.read_csv("models/unsupervised_results.csv").iloc[0]

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### 🔵 Supervised (Random Forest)")
            st.metric("Accuracy", f"{sup['accuracy']:.2%}")
            st.metric("ROC-AUC", f"{sup['roc_auc']:.2%}")
            st.metric("Threats Caught", f"{int(sup['true_positives'])}")
            st.metric("False Alarms", f"{int(sup['false_positives'])}")
            st.metric("Threats Missed", f"{int(sup['false_negatives'])}")
            st.success("✅ Requires labelled training data")

        with col2:
            st.markdown("### 🟠 Unsupervised (Isolation Forest)")
            st.metric("Accuracy", f"{uns['accuracy']:.2%}")
            st.metric("ROC-AUC", f"{uns['roc_auc']:.2%}")
            st.metric("Threats Caught", f"{int(uns['true_positives'])}")
            st.metric("False Alarms", f"{int(uns['false_positives'])}")
            st.metric("Threats Missed", f"{int(uns['false_negatives'])}")
            st.warning("⚠️ Works WITHOUT labelled data")

        st.divider()

        st.subheader("Performance Bar Chart")
        sup_img = plt.imread("models/comparison_bar_chart.png")
        st.image(sup_img, use_column_width=True)

        st.subheader("Side-by-Side Confusion Matrices")
        cm_img = plt.imread("models/comparison_confusion_matrices.png")
        st.image(cm_img, use_column_width=True)

        st.subheader("Threat Detection Breakdown")
        bd_img = plt.imread("models/comparison_threat_breakdown.png")
        st.image(bd_img, use_column_width=True)

        st.divider()
        st.subheader("Key Finding")
        st.info("""
        📌 The supervised model achieves higher precision (99.33% accuracy, zero false alarms) 
        but requires labelled training data which is rarely available in real organisations.
        
        📌 The unsupervised model achieves strong performance (91.60% accuracy) with NO labels, 
        making it the only viable option when ground truth data is unavailable.
        
        📌 A hybrid approach combining both methods is recommended as the optimal solution 
        for real-world human-error-induced cybersecurity incident detection.
        """)

    except FileNotFoundError:
        st.error("Results files not found. Please run Stages 2 and 3 first.")

# ══════════════════════════════════════════════════
# PAGE 6 — DISSERTATION SUMMARY
# ══════════════════════════════════════════════════
elif page == "📝 Dissertation Summary":
    st.header("📝 Dissertation Summary")

    st.markdown("""
    ### Title
    **AI-Based Detection of Human-Error-Induced Cybersecurity Incidents: 
    A Systematic Review of Supervised and Unsupervised Learning Approaches and Predictive Models**
    """)

    st.divider()

    st.markdown("""
    ### Research Gap
    While AI and machine learning have been widely applied to cybersecurity, 
    existing systematic reviews focus primarily on general intrusion detection 
    rather than the specific challenge of human-error-induced incidents. 
    These incidents are technically harder to detect because they occur through 
    legitimate accounts and normal workflows, creating inherent behavioural ambiguity.

    ### Methodology
    This study adopted a Systematic Literature Review (SLR) methodology, 
    screening 260 records across six academic databases and including 50 final studies. 
    A supplementary proof-of-concept tool was developed using the CERT Insider Threat 
    Dataset r4.2 to empirically validate the review findings.

    ### Key Findings
    - Supervised learning achieves high accuracy when labelled data is available
    - Unsupervised learning provides viable detection without any labelling
    - Neither approach alone is sufficient for real-world deployment
    - A hybrid model is the most appropriate recommendation

    ### Contribution
    This dissertation provides the first systematic comparative review specifically 
    focused on human-error-induced cybersecurity incidents, supported by empirical 
    validation through a working proof-of-concept detection tool.
    """)

    st.divider()
    st.markdown("*Developed as part of MSc Information and Communication Technology dissertation*")

# ── Footer ───────────────────────────────────────
st.divider()
st.caption("MSc Dissertation Proof-of-Concept Tool | CERT Insider Threat Dataset r4.2 | "
           "Random Forest & Isolation Forest Comparison")