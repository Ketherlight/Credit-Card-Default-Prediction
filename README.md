# Credit Card Default Prediction Using Machine Learning

Algorithmic Machine Learning — Fall 2026

## Research question
Can historical financial and demographic information predict next-month credit card payment default, and can cost-sensitive decision threshold tuning reduce missed defaults and illustrative error costs?

## Data
[UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients): 30,000 observations, 23 predictors, 22.12% defaults. Raw data is not stored here; the notebook retrieves it through `ucimlrepo`.

## Methods
Grouped stratified training/validation/test split (17,998 / 6,005 / 5,997); preprocessing within scikit-learn pipelines; three-fold grouped cross-validation; majority baseline, logistic regression, random forest, RBF SVM; validation-only cost-sensitive threshold tuning and financial-only feature ablation.

## Findings
Random forest achieved the strongest conventional held-out F1 (0.5466) and ROC-AUC (0.7819), while SVM achieved the highest accuracy (81.54%) but lower recall (33.06%). Lowering the forest cutoff from 0.50 to 0.35 increased recall from 60.38% to 76.45%, caught 213 additional defaults and introduced 945 additional false positives. Under the illustrative 5:1 false-negative/false-positive cost ratio, total cost fell 3.50% (3,427 to 3,307), although F1 declined. Removing demographic features yielded an F1 of 0.5446, close to the full model. These results do not establish actual financial savings or fairness.

## Reproduce
Install dependencies with `pip install -r requirements.txt`. Open `Credit_Card_Default_Prediction.ipynb` in Jupyter or Google Colab, then run every cell from top to bottom. Internet access is required for data retrieval. The notebook exports results and the environment's package versions. Exact reproducibility should be confirmed with a fresh runtime.

## Author
Sahil Khare — solo project

## References and AI assistance
- [UCI dataset](https://doi.org/10.24432/C55S3H)
- [Yeh & Lien (2009)](https://doi.org/10.1016/j.eswa.2007.12.020)
- [Scikit-learn threshold tuning](https://scikit-learn.org/stable/modules/classification_threshold.html)
- [Scikit-learn pipelines](https://scikit-learn.org/stable/modules/compose.html)

ChatGPT assisted with methodology, initial code, interpretation, report and presentation organization. I executed the analysis in Google Colab.
