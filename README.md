# Case Study 5: Bias Audit of a Hiring Algorithm

**Student Name:** Swarn Gupta  
**UID:** 202501100400333  
**Course:** Machine Learning Engineering (MLE) — Case Study 5  

---

## Project Overview
This project performs a **fairness and bias audit** on a hiring classification model using **IBM AI Fairness 360 (AIF360)** and explains individual hiring decisions to stakeholders using **SHAP (SHapley Additive exPlanations)**.

### Objectives
1. Audit a baseline hiring classifier (Logistic Regression) for demographic disparities across `Gender` (`0 = Female / Unprivileged`, `1 = Male / Privileged`).
2. Measure **Demographic Parity** (*Statistical Parity Difference*, *Disparate Impact*) and **Equalized Odds** (*Average Odds Difference*, *Equal Opportunity Difference*).
3. Apply bias mitigation at two stages:
   - **Pre-processing:** `Reweighing` (AIF360)
   - **Post-processing:** `EqOddsPostprocessing` (AIF360)
4. Use **SHAP** to provide transparent global and individual explanations for hiring decisions.

---

## Project Structure
```text
bias-audit-hiring-aif360/
├── data/
│   └── hiring_data.csv              # Synthetic hiring dataset (2,000 applicants)
├── images/
│   ├── 01_hire_rate_by_gender.png   # Historical hiring rate disparity
│   ├── 02_fairness_comparison.png   # Before vs. After fairness & accuracy comparison
│   ├── 03_shap_summary.png          # Global feature importance (SHAP)
│   └── 04_shap_waterfall.png        # Individual applicant SHAP waterfall plot
├── bias_audit_hiring.ipynb          # Complete executed Jupyter Notebook
├── requirements.txt                 # Python dependencies
└── README.md                        # Project documentation & Viva Q&A
```

---

## Dataset (`data/hiring_data.csv`)
A clean, self-contained hiring dataset with **2,000 applicants** and **7 columns**:
- `Experience_Years` (0–15 years)
- `Education_Level` (`1` = Bachelors, `2` = Masters, `3` = PhD)
- `Coding_Test_Score` (20–100)
- `Interview_Score` (25–100)
- `Projects_Count` (integer count)
- `Gender` (**Protected Attribute**: `0` = Female, `1` = Male)
- `Hired` (**Target**: `0` = Rejected, `1` = Hired)

Historical hiring rates in the dataset show clear demographic disparity (`27.7%` for Female vs. `69.9%` for Male).

![Historical Hiring Rate by Gender](images/01_hire_rate_by_gender.png)

---

## Results: Before vs. After Bias Mitigation

| Model | Accuracy | Stat. Parity Diff *(ideal = 0)* | Disparate Impact *(ideal = 1)* | Avg Odds Diff *(ideal = 0)* | Equal Opp Diff *(ideal = 0)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Unmitigated)** | **0.8825** | -0.4595 | 0.3745 | -0.1541 | -0.1190 |
| **Reweighing (Pre-processing)** | 0.8600 | -0.3070 | 0.5165 | **0.0092** | **0.0254** |
| **EqOdds (Post-processing)** | 0.8100 | **-0.2547** | **0.5960** | 0.0199 | 0.0395 |

### Key Takeaways
- **Reweighing** reduced Average Odds Difference from `-0.1541` to `0.0092` (nearly `0`) with only a ~2.25% drop in accuracy.
- **EqOdds Post-processing** achieved the best Demographic Parity (`-0.2547`) and Disparate Impact (`0.5960`) while keeping Equalized Odds close to `0`.
- There is a classic **fairness–accuracy trade-off**: stricter fairness constraints slightly lower overall accuracy on biased historical labels.

![Fairness Comparison](images/02_fairness_comparison.png)

---

## Stakeholder Explainability (SHAP)
To make model decisions transparent to HR teams and applicants:
- **Global Importance** shows which qualifications (`Coding_Test_Score`, `Interview_Score`, `Experience_Years`, etc.) drive hiring decisions overall.
- **Individual Waterfall Plots** break down exactly why a specific applicant was hired or rejected.

![SHAP Summary](images/03_shap_summary.png)
![SHAP Waterfall](images/04_shap_waterfall.png)

---

## How to Run Locally
1. Clone the repository:
   ```bash
   git clone https://github.com/swarn25004333-dev/bias-audit-hiring-aif360.git
   cd bias-audit-hiring-aif360
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Open and run `bias_audit_hiring.ipynb` in Jupyter Notebook or VS Code:
   ```bash
   jupyter notebook bias_audit_hiring.ipynb
   ```

---

## Viva Q&A Cheat-Sheet

1. **What is IBM AI Fairness 360 (AIF360)?**  
   An open-source Python toolkit by IBM that provides fairness metrics to detect bias in datasets/models and algorithms to mitigate bias at pre-processing, in-processing, and post-processing stages.

2. **What is Demographic Parity (Statistical Parity Difference & Disparate Impact)?**  
   - **Demographic Parity** requires that the positive prediction rate ($P(\\hat{Y}=1)$) is equal across protected groups.  
   - **Statistical Parity Difference** = $P(\\hat{Y}=1 \\mid \\text{Unprivileged}) - P(\\hat{Y}=1 \\mid \\text{Privileged})$ (ideal = `0`).  
   - **Disparate Impact** = $\\frac{P(\\hat{Y}=1 \\mid \\text{Unprivileged})}{P(\\hat{Y}=1 \\mid \\text{Privileged})}$ (ideal = `1`; values $< 0.80$ violate the legal *four-fifths rule*).

3. **What is Equalized Odds?**  
   Equalized Odds requires that both the **True Positive Rate (TPR)** and **False Positive Rate (FPR)** are equal across protected groups. AIF360 measures this via **Average Odds Difference** (ideal = `0`).

4. **How does `Reweighing` work?**  
   It is a **pre-processing** technique that assigns weights to training instances based on their `(group, label)` combination so that disadvantaged groups with favorable outcomes receive higher weights—without altering any labels or features.

5. **How does `EqOddsPostprocessing` work?**  
   It is a **post-processing** technique that uses a validation set to adjust predicted labels/thresholds across protected groups to equalize TPR and FPR on unseen data.

6. **Why do we use SHAP after bias mitigation?**  
   Fairness metrics tell us *whether* a model is fair at the group level, while **SHAP** explains *why* an individual applicant received a specific decision, building trust and accountability with HR stakeholders.
