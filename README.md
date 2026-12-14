================================================================
AI-BASED DETECTION OF HUMAN-ERROR-INDUCED CYBERSECURITY INCIDENTS
A Proof-of-Concept Comparative Tool
MSc Information and Communication Technology Dissertation
================================================================

OVERVIEW
--------
This artefact is a proof-of-concept tool developed to empirically 
demonstrate the comparison between supervised and unsupervised 
machine learning approaches in detecting human-error-induced 
cybersecurity incidents.

It uses the CERT Insider Threat Dataset r4.2 (Carnegie Mellon 
University) and applies two machine learning models:

  - Random Forest Classifier (Supervised Learning)
  - Isolation Forest (Unsupervised Learning)

Results are presented through an interactive Streamlit dashboard.


REQUIREMENTS
------------
- Python 3.8 or higher
- All dependencies listed in requirements.txt


INSTALLATION INSTRUCTIONS
--------------------------
Step 1: Open a terminal or command prompt

Step 2: Navigate to this folder:
        cd cybersecurity_project

Step 3: Create a virtual environment:
        python -m venv venv

Step 4: Activate the virtual environment:
        Windows:  venv\Scripts\activate
        Mac/Linux: source venv/bin/activate

Step 5: Install all required libraries:
        pip install -r requirements.txt


HOW TO RUN THE TOOL
--------------------
Make sure your virtual environment is activated, then run:

        streamlit run stage5_dashboard.py

The dashboard will open in your browser at:
        http://localhost:8501


FILE STRUCTURE
--------------
cybersecurity_project/
│
├── README.txt                        This file
├── requirements.txt                  Required Python libraries
│
├── stage1_explore.py                 Dataset exploration
├── stage1_feature_engineering.py     Feature engineering and labelling
├── stage2_supervised_model.py        Random Forest model
├── stage3_unsupervised_model.py      Isolation Forest model
├── stage4_comparison.py              Side-by-side comparison charts
├── stage5_dashboard.py               Interactive Streamlit dashboard
│
├── data/
│   ├── logon.csv                     Raw CERT dataset - login events
│   ├── device.csv                    Raw CERT dataset - device events
│   ├── email.csv                     Raw CERT dataset - email events
│   ├── file.csv                      Raw CERT dataset - file events
│   ├── http.csv                      Raw CERT dataset - web events
│   ├── psychometric.csv              Employee personality scores
│   └── user_features_final.csv       Processed and labelled dataset
│
└── models/
    ├── supervised_results.csv
    ├── unsupervised_results.csv
    ├── comparison_table.csv
    ├── supervised_confusion_matrix.png
    ├── supervised_roc_curve.png
    ├── supervised_feature_importance.png
    ├── unsupervised_confusion_matrix.png
    ├── unsupervised_roc_curve.png
    ├── unsupervised_anomaly_scores.png
    ├── comparison_bar_chart.png
    ├── comparison_confusion_matrices.png
    └── comparison_threat_breakdown.png


DATASET INFORMATION
--------------------
Name:    CERT Insider Threat Dataset r4.2
Source:  Carnegie Mellon University Software Engineering Institute
URL:     https://kilthub.cmu.edu/articles/dataset/
         Insider_Threat_Test_Dataset/12841247
Records: 854,859 login/logout events
Users:   1,000 employees
Period:  January 2010 - May 2011


KEY RESULTS
-----------
Supervised Model (Random Forest):
  - Accuracy:          99.33%
  - ROC-AUC:           100.00%
  - Threats Caught:    29 out of 31 (test set)
  - False Alarms:      0

Unsupervised Model (Isolation Forest):
  - Accuracy:          91.60%
  - ROC-AUC:           89.47%
  - Threats Caught:    61 out of 103
  - False Alarms:      42

KEY FINDING: The supervised model achieves higher precision but 
requires labelled training data. The unsupervised model performs 
strongly without any labels, making it the only viable option 
when ground truth data is unavailable. A hybrid approach is 
recommended for real-world deployment.


DASHBOARD NAVIGATION
---------------------
The Streamlit dashboard contains six pages:

  1. Project Overview      - Key statistics and research questions
  2. Dataset Explorer      - Interactive data browsing and filtering
  3. Supervised Model      - Live Random Forest training and results
  4. Unsupervised Model    - Live Isolation Forest detection
  5. Side-by-Side Compare  - Full comparative analysis and charts
  6. Dissertation Summary  - Research findings and contribution

================================================================