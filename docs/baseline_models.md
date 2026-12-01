# Baseline Models Documentation

**Issue:** #11 (Task #5: Create documentation for baseline models)
**Milestone:** Baseline Models & Evaluation Setup

This document summarizes what our team did for the October baseline models, what we found, and what comes next. All numbers come from the notebooks and result files listed in Section 8.

## 1. Goal

Our project asks whether **person-job fit** (how well what a person values matches what their job offers) can predict job satisfaction.

A **baseline model** is a simple first model that gives us a score to beat. Ours use only **background factors**, such as salary, working hours, age and sex. In November, we add fit information and check whether the score improves.

## 2. Data

- **NSCG 2023** (National Survey of College Graduates): a U.S. government survey. Our cleaned file (`nscg2023_clean.csv`) has **79,800 employed people**.
- **O\*NET 30.2:** a U.S. database that scores what each occupation offers on six work values.
- **Target (what we predict):** whether a person is **not satisfied** with their job ("somewhat" or "very dissatisfied"). Only **9.9%** of people are not satisfied.

## 3. Steps We Took

1. **Compared data sources.** The team reviewed GSS, Gallup and NLSY97 alongside NSCG.
2. **Explored and cleaned NSCG (EDA).** We kept employed people who answered the job satisfaction question, and turned the survey's special codes (like `L` for "question did not apply") into missing values.
3. **Linked NSCG to O\*NET.** NSCG uses its own occupation codes, so the team built a **crosswalk** (a table that translates one set of codes into another). The first version linked 25 occupations (6,849 people). PR #17 expanded it to 123 occupations (74,016 people).
4. **Prepared the features.** A **feature** is an input column for a model. We used:
   - **Numbers:** log of salary (because a few very high salaries stretch the scale), weekly hours, age
   - **Categories:** sex, race/ethnicity, degree, employer sector and size, supervises others, marital status
5. **Trained the baseline models** using only these background features.
6. **Set up a fair evaluation** (Section 4).

**Left out on purpose:**
- **Personal work values and O\*NET data**, because they are saved for the November fit test.
- **`OCEDRLP`** (how related a job is to a person's degree), because it is already a simple fit measure. It was tested separately.
- **`SAT` columns** (satisfaction with each part of a job), because they ask almost the same question as our target. Using them would be **data leakage**, which means giving the model part of the answer.

## 4. Models and Fair Evaluation

| Model | Simple explanation |
|---|---|
| Majority class | Always predicts "satisfied". Shows the score of a useless model. |
| Logistic regression | Gives each feature a weight and adds them up. Simple and easy to explain. |
| Random forest | Combines many decision trees. |
| Gradient boosting | Builds trees one by one, each fixing earlier mistakes. |
| K-nearest neighbors (KNN) | Predicts by looking at the most similar people. |

**Why we can't just use accuracy:** a model that always says "satisfied" is 90% accurate but finds nobody who is unhappy. So we:
- Kept the same 9.9% rate in every training and test split (**stratified splits**)
- Made not satisfied people count more during training (**class weights**)
- Used **ROC AUC** as the main score: how often the model gives a random unhappy person a higher risk score than a random happy person. **0.5 is a coin flip, and 1.0 is perfect.**
- Reported a **95% confidence interval (CI)**, the range where the true score probably falls

## 5. Results

Results on all 79,800 people (test set of 15,960):

| Model | ROC AUC [95% CI] | Share of unhappy people found (recall) |
|---|---|---|
| Majority class | 0.500 | 0% |
| Logistic regression | 0.626 [0.612, 0.640] | 58% |
| KNN | 0.634 [0.620, 0.648] | 64% |
| Random forest | 0.651 [0.636, 0.664] | 58% |
| Gradient boosting | 0.652 [0.637, 0.667] | 53% |

**Main findings:**
- **Background factors predict dissatisfaction better than chance, but only modestly.** The models are useful for spotting higher-risk groups, not for labeling one person. For example, only 16% of the people gradient boosting flags are really not satisfied.
- **There is no single best model.** Random forest and gradient boosting are tied, and with survey weights KNN joins the tie.
- **`OCEDRLP` (job related to degree) helps**, adding about 0.02 AUC.
- **Personal work values help KNN**, raising AUC from 0.652 to 0.680. This KNN baseline includes `OCEDRLP`, so it is not directly comparable with the table.
- **Group caution:** at one shared threshold, the model flags some groups much more often than their real dissatisfaction rates. For example, it flags 38.7% of women and 27.4% of men, although their dissatisfied rates are 10.5% and 9.3%.
- **On the small 25-occupation group** (6,849 people), O\*NET and fit features did not improve KNN. With so few occupations and unhappy people, small gains can't be detected, so this does **not** prove that fit is unimportant.

## 6. Problems We Faced

- **Unequal group sizes (90/10):** handled with stratified splits, class weights and fair metrics.
- **Small first O\*NET group:** only 25 occupations, leaning toward STEM and management jobs. The 74,016-person version fixes most of this.
- **Old O\*NET ratings:** we used O\*NET 30.2 because version 31.0 no longer has Work Values. Most ratings for the first 25 occupations date from 2008.
- **Files changed or removed on `main`:**
  - The 6,849-person file `nscg2023_onet30_2_subset.csv` was replaced and then deleted on November 18. `nscg2023_onet30_2_integration63.csv` is now the only integrated dataset.
  - `Forest.ipynb` and `folds.csv` were deleted on November 11.
  - The older notebooks (baseline evaluation, both KNN notebooks and logistic regression) keep their saved results, but they need updating before they can be re-run.

## 7. Brainstorm and Future Steps

### Integrating satisfaction variables

NSCG asks how satisfied people are with nine parts of their job (salary, benefits, security, advancement and others). These are the `SAT` columns, added to the data in PR #17. Our ideas:

| Idea | Note |
|---|---|
| Keep `SAT` columns out of model inputs | Our current rule, to avoid leakage |
| Use them to choose which work values matter most | Analysis only, not a model input |
| Change the target to "very satisfied vs. the rest" | Groups are closer in size (44/56) |
| Predict one `SAT` column (for example, salary) from the matching fit score | New idea, not tested yet |

### Next steps
- **Track A:** add fit features and measure how much they improve prediction.
- **Track B:** compare different ways of scoring fit.
- Add a neural network for comparison.
- Use the 74,016-person data, with the same splits for every model, so results are fair to compare.

### Decisions the team still needs to make
1. Does `OCEDRLP` belong in the baseline or with the fit features?
2. Should the target stay "not satisfied vs. satisfied", or change to "very satisfied vs. the rest"?
3. Should survey weights be used in training?

## 8. Where to Find the Work

| Work | File |
|---|---|
| NSCG EDA and cleaning | [NSCG_2023_Exploratory_Data_Analysis.ipynb](../notebooks/NSCG_2023_Exploratory_Data_Analysis.ipynb) |
| Linking NSCG to O\*NET | [nscg_onet_data_integration.ipynb](../notebooks/possible%20data%20integration/nscg_onet_data_integration.ipynb) |
| Full evaluation | [Baseline_Model_Evaluation.ipynb](../notebooks/Baseline_Model_Evaluation.ipynb), [baseline_model_evaluation.py](../baseline_model_evaluation.py) |
| Logistic regression | [baseline_logreg.ipynb](../notebooks/baseline_logreg.ipynb) |
| KNN | [KNN_Job_Satisfaction.ipynb](../notebooks/KNN_Job_Satisfaction.ipynb) |
| Random forest | New version `notebooks/Forests.ipynb`, on the `Forest-Evaluation` branch |
| Result tables | [baseline_results.csv](../results/baseline_results.csv), [knn_results.csv](../results/knn_results.csv) |
