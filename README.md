# Predicting Job Satisfaction from Person-Job Fit
> 💡 This project uses the 2023 National Survey of College Graduates (NSCG), the O\*NET occupation database, and five machine learning models (logistic regression, k-nearest neighbors, random forest, XGBoost, and TabM) to predict whether someone is satisfied at work. It tests a core idea behind swytch: that matching people on what they value, not just on job titles, leads to better outcomes.

---

### 👥 **Team Members**

| Name              | GitHub Handle      | Contribution                                                             |
|-------------------|--------------------|--------------------------------------------------------------------------|
| Jenna Hunte       | @jehunte           | Break Through Tech Coach                                                 |
| Shaimaa Al-Zaman  | @salzaman          | Back-end development in Python using FastAPI and Streamlit, training and feature engineering for logistic regression model.                                                                           |
| Zora Chen         | @zoraaaa03         | Integrated NSCG and O\*NET data and conducted O\*NET EDA. Trained and tuned XGBoost, Logistic Regression, and TabM. Tuned the hyperparameters of teammates’ Random Forest and KNN models and compared all five models across four feature sets using occupation-grouped cross-validation. |
| Bhawna Teerth     | @bhawna-alt        | Did exploratory data analysis and researched candidate models to shape the project's data and modeling direction. Worked with a teammate to integrate the NSCG survey data. Built and evaluated the K-Nearest Neighbors model on the final datasets and compared its results against the other models. Created the final presentation slides on the problem statement, data sources, and data integration.                                                                         |
| Harshitha Sudhakar| @harshitha-sudhakar| Conducted an exploratory data analysis on the American Job Quality Study dataset. Researched potential modeling approaches. Helped identify relevant features from the O*NET dataset to guide feature selection and model development. |
| Alice Peng        | @Yuze279           | Built and evaluated the baseline models (majority-class, logistic regression, random forest, gradient boosting, KNN) on NSCG 2023 using imbalance-aware metrics and group sensitivity checks, and extended the evaluation to GSS 2024 for comparison. Built the final random forest on the same occupation-grouped folds and feature sets as TabM, measured how much each feature set improved AUC, and generated the model comparison and feature importance figures for the final presentation.                                                                          |
| Thu Rein Linn     | @thureinlinn-gif   | Cleaned and explored the NSCG 2023 survey data (EDA), analyzed the final integrated dataset of 74,016 people for class balance, demographics, and missing values, and documented the baseline models and their results.                                                                       |
| Karen Hernandez   | @Karen-H72         | Built and evaluated a random forest model with limited features. Contributed to the front-end development of our app and completed the design of our UX/UI prototype.  |
---

## 🎯 **Project Highlights**

- Developed a machine learning model using gradient boosting to address job dissatisfaction due to value mismatching.
- Achieved 0.7 ROC-AUC, demonstrating job satisfaction prediction ability for swytch.
- Generated actionable insights to inform business decisions at swytch.

---

## 👩🏽‍💻 **Setup and Installation**

Visit https://swytch2d.onrender.com/ to check out our job satisfaction prediction tool!

App:
* See requirements.txt to install dependencies for app
* To run the app locally, download the "app" folder and run this command in terminal: .\.venv\Scripts\python.exe -m streamlit run app.py

Notebooks and Dataset:
* Inside the notebooks folder, there are separate notebooks for each type of model we experimented with.
* Final dataset is in notebooks -> possible data integration -> nscg2023_onet30_2_integration63.csv
* More details on data integration process are included in the notebooks inside the "possible data integration" folder.

---

## 🏗️ **Project Overview**

This project was part of the Break Through Tech AI Program's AI Studio, where student teams work on real problems from host companies. Our host company, swytch, helps people find work that fits who they are. Swytch's core idea is that matching people on what they value, not just on their job titles, leads to happier careers. We tested that idea with data: can we predict whether someone is satisfied at work from how well their personal work values match what their job actually offers?

This matters because unhappy workers are more likely to quit, burn out, or disengage. If fit-based matching really predicts satisfaction, it gives swytch evidence for its approach and a starting point for better job recommendations.

---

## 📊 **Data Exploration**

**Datasets**

| Dataset | What it gives us | Size |
|---|---|---|
| National Survey of College Graduates (NSCG) 2023 | Each person's job satisfaction, personal work values, and background | 94,606 people |
| O*NET 30.2 | Six work value scores for each occupation | 123 occupation profiles used |

**Preparing the data**

* Kept employed people who answered the job satisfaction question: 79,800 people.
* Matched each person's occupation to O*NET. The final dataset has **74,016 people and 63 columns**.
* Left out 5,784 people (7.2%), mostly because O*NET has no work value scores for their occupation.

**What we found**

* Only **9.9%** of people are not satisfied with their job, so we use ROC AUC instead of accuracy.
* People whose job is unrelated to their degree are dissatisfied more than twice as often (17.7% vs. 7.7% for closely related jobs).
* Dissatisfied people are younger (median age 36 vs. 40) and earn less (median salary $72,000 vs. $93,500).
* Women are slightly more often dissatisfied than men (10.6% vs. 9.4%).

**Challenges and assumptions**

* O*NET scores describe an occupation, not a person's specific job.
* About 70% of the people left out are software developers, so our results may not apply to them.
* We did not use satisfaction with pay, benefits, and other job aspects as model inputs, because they are too close to what we are predicting.
* The data covers U.S. college graduates only.


## 🧪 Baseline Model Evaluation

The October milestone focuses on a fair baseline comparator that uses only background factors instead of the later person-job fit features. The evaluation script at [baseline_model_evaluation.py](baseline_model_evaluation.py) implements this setup and is designed to keep the crosswalk and occupation-linking work separate from the prediction task itself.

The baseline workflow uses:

- Stratified train/test splits so the satisfied and unsatisfied groups are represented fairly even when they are imbalanced.
- Metrics that are not fooled by a majority-class baseline: ROC AUC, average precision, balanced accuracy, precision, recall, and F1.
- A short list of qualitative properties for the model review:
  1. Predictive accuracy: does the model separate satisfied and unsatisfied workers?
  2. Satisfaction signal: does it meaningfully capture job-satisfaction variation without simply predicting the majority class?
  3. Group sensitivity: does performance remain stable across demographic or work-status groups?
- Models tried in the evaluation: majority-class baseline, logistic regression, random forest, and a gradient-boosted tree model.

This keeps the baseline honest while preserving the later comparison against fit-based features. The script also includes a group-level sensitivity report to check whether satisfaction predictions vary sharply by sex or similar categories.

The script runs on the cleaned NSCG 2023 file (`data/college_grads_2023/nscg2023_clean.csv`, 79,800 employed college graduates). The target is `not_satisfied` (somewhat or very dissatisfied, 9.9%). It uses the same features, split and model settings as [notebooks/Baseline_Model_Evaluation.ipynb](notebooks/Baseline_Model_Evaluation.ipynb), so its output matches `results/baseline_results.csv`. Run it with `python baseline_model_evaluation.py` (about 15 seconds).

---

## 🧠 **Model Development**

We started with a baseline that used only background factors (age, education, field, sector, and so on), so we had a fair point of comparison. Then we added person-job fit features: each person's work values, the O*NET profile of their job, and the gaps between the two. Each team member owned a model: Logistic Regression, K-Nearest Neighbors, Random Forest, XGBoost/Gradient Boosting, and TabM, a deep learning model for tabular data. We tuned hyperparameters and compared every model across four feature sets, using occupation-grouped cross-validation so that a model is never tested on a job it already saw in training.


---

## 📈 **Results & Key Findings**

Our best models reached a ROC AUC of about 0.70, compared with about 0.65 for the background-only baseline.
Personal work values were the biggest boost. Knowing what people care about at work improved every model.
O*NET job descriptions alone added little on top of that, which suggests that what a person values matters more than the job label.
Overall, the results support swytch's idea that values-based matching is a real signal for job satisfaction.

**Potential visualizations to include:**

* Confusion matrix, precision-recall curve, feature importance plot, prediction distribution, outputs from fairness or explainability tools

---

## 🚀 **Next Steps**

Limitations: the data only covers U.S. college graduates, satisfaction is self-reported, and the survey captures a single point in time, so we can't show cause and effect.
With more time, we would test the models on a broader workforce (for example, the General Social Survey), track people over time, and build richer fit features from O*NET.
We would also run a fuller fairness check across demographic groups.

---

## 📝 **License**

This project is licensed under the MIT License.


---

## 📄 **References** (Optional but encouraged)

National Center for Science and Engineering Statistics, National Survey of College Graduates (NSCG) 2023.
O*NET Resource Center, O*NET 30.2 Database, U.S. Department of Labor.
Gorishniy et al., TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling (2024).

---

## 🙏 **Acknowledgements** (Optional but encouraged)

We thank our Challenge Advisor, James Thompson, and the swytch team for the project and their guidance, our AI Studio Coach, Jenna Hunte, for her support all semester, and the Break Through Tech AI Program for making this experience possible.


