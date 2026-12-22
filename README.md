# Week 4 ML Assignments: Heart Disease Prediction (Capstone)

Predicts whether a patient is likely to have heart disease, using the UCI Cleveland data.

- Data cleaning, encoding and feature scaling
- Logistic Regression, Decision Tree and SVM
- `cross_val_score` and `GridSearchCV`
- Accuracy, precision, recall, confusion matrix and ROC curve
- Model saving, loading and prediction with joblib

Slides: `presentation.pptx`. This is a learning project, not a medical tool.

## How to run
```bash
pip install -r requirements.txt
python main.py
```
Data is downloaded from a [public copy](https://github.com/dataprofessor/data) on first run.

## Results
```
                     cv_accuracy  accuracy  precision  recall
Logistic Regression        0.826     0.869      0.812   0.929
Decision Tree              0.739     0.787      0.742   0.821
SVM (tuned)                0.822     0.885      0.818   0.964

SVM best settings: {'model__C': 10, 'model__gamma': 'scale', 'model__kernel': 'linear'}
Selected model: Logistic Regression
Example patient: heart disease unlikely
```

![Confusion matrix](output/confusion_matrix.png)
![ROC curve](output/roc_curve.png)
