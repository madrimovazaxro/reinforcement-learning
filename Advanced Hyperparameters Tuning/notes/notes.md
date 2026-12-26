# Lesson 85 --- Advanced Hyperparameter Tuning

> **Module:** Modern Machine Learning\
> **Topic:** Grid Search, Random Search, and Optuna\
> **Case study:** XGBoost classification on the Pima Indians Diabetes
> dataset\
> **Primary metric:** ROC-AUC

## 1. Learning objectives

By the end of this lesson, you should be able to:

1.  Distinguish model parameters from hyperparameters.
2.  Explain why tuning should use cross-validation.
3.  Establish a baseline before optimization.
4.  Calculate the computational cost of Grid Search.
5.  Compare Grid Search, Random Search, and Optuna.
6.  Implement an Optuna objective and study.
7.  Explain samplers and the basic idea behind `TPESampler`.
8.  Interpret Optuna optimization visualizations.
9.  Preserve the test set for final evaluation.
10. Diagnose differences between CV and test performance.

## 2. Core terminology

  -----------------------------------------------------------------------
  Term                                Definition
  ----------------------------------- -----------------------------------
  Parameter -                          A value learned by a model during
                                      fitting, such as a tree split or a
                                      neural-network weight.

  Hyperparameter -                     A configuration value selected by
                                      the practitioner, such as
                                      `max_depth` or `learning_rate`.

  Search space   -                     The set or range of hyperparameter
                                      values an optimizer may explore.

  Trial    -                           One experiment using one proposed
                                      hyperparameter configuration.

  Objective function   -               A function that builds and
                                      evaluates a model, then returns a
                                      numerical score.

  Study    -                           An Optuna object that manages
                                      trials and optimization.

  Sampler  -                           The component that proposes
                                      hyperparameter configurations for
                                      new trials.

  Cross-validation (CV)     -          A procedure that evaluates a model
                                      across multiple train/validation
                                      splits.

  Overfitting     -                    Learning training-specific patterns
                                      too closely, resulting in weaker
                                      performance on unseen data.

 ( ROC-AUC )                            Area under the Receiver Operating
                                      Characteristic curve; a measure of
                                      ranking/discrimination ability
                                      across classification thresholds.
  -----------------------------------------------------------------------

## 3. Parameters vs. hyperparameters

### 3.1 Model parameters

Parameters are learned from training data during model fitting. Examples
include decision-tree split thresholds and neural-network weights.

### 3.2 Hyperparameters

Hyperparameters are supplied by the practitioner to control the model's
learning process or complexity. Examples for XGBoost include:

-   `max_depth`
-   `learning_rate`
-   `n_estimators`
-   `subsample`

**Parameters are learned by the model; hyperparameters are configuration
choices that we evaluate.** Hyperparameters can be selected manually or
systematically through cross-validation-based tuning.

### 3.3 Important XGBoost hyperparameters

  -----------------------------------------------------------------------
  Hyperparameter          Meaning                 Practical consideration
  ----------------------- ----------------------- -----------------------
  `max_depth`             Maximum depth of an     Larger values allow
                          individual tree.        more complex trees and
                                                  may increase
                                                  overfitting risk.

  `learning_rate`         Shrinkage applied to    Smaller values often
                          each boosting step.     require more boosting
                                                  rounds.

  `n_estimators`          Number of boosting      Consider together with
                          trees.                  `learning_rate`.

  `subsample`             Fraction of training    Values below 1.0
                          rows sampled for each   introduce row
                          tree.                   subsampling and may
                                                  help control
                                                  overfitting.

  `colsample_bytree`      Fraction of features    Can reduce reliance on
                          sampled for each tree.  a small set of
                                                  features.

  `min_child_weight`      Minimum sum of instance Larger values make the
                          weights required in a   model more
                          child.                  conservative.

  `gamma`                 Minimum loss reduction  Larger values make
                          required to make a      splitting more
                          split.                  conservative.

  `reg_alpha`             L1 regularization       Can encourage sparsity.
                          coefficient.            

  `reg_lambda`            L2 regularization       Penalizes large leaf
                          coefficient.            weights.
  -----------------------------------------------------------------------

There is **no universally optimal value** for these settings. Useful
ranges depend on the dataset, model, metric, computational budget, and
interactions among hyperparameters.

Illustrative search ranges (not universal defaults):

  Hyperparameter         Example range
  -------------------- ---------------
  `max_depth`                     2--8
  `learning_rate`            0.01--0.3
  `n_estimators`               50--500
  `subsample`                 0.5--1.0
  `colsample_bytree`          0.5--1.0
  `min_child_weight`             1--10
  `gamma`                         0--5

## 4. Case study: Pima Indians Diabetes dataset

The lesson uses a binary classification dataset with:

-   768 patient observations.
-   8 input features (medical indicators).
-   Target column: `Outcome`; 1 indicates diabetes is present and 0
    indicates it is absent.
-   268 positive cases (approximately 34.9%) and 500 negative cases.

### 4.1 Load and separate features and target

``` python
import pandas as pd
from sklearn.model_selection import train_test_split

repo = "plotly/datasets"
URL = f"https://raw.githubusercontent.com/{repo}/master/diabetes.csv"

df = pd.read_csv(URL)

X = df.drop(columns="Outcome")
y = df["Outcome"]
```

`X` contains the input features; `y` contains the target labels.

### 4.2 Train-test split

``` python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

print(X_train.shape, X_test.shape)
```

This produces approximately 614 training observations and 154 test
observations.

-   `test_size=0.2`: reserves 20% for final evaluation.
-   `stratify=y`: preserves approximately the same class proportions in
    both subsets.
-   `random_state=42`: makes the split reproducible.

**Keep the test set separate during model selection.** Do not repeatedly
evaluate candidate configurations on the test set and choose a winner
from those results.

### 4.3 Data-quality observation

The lesson highlights zero values in medical columns:

-   `Glucose`: 5 zero values.
-   `Insulin`: 374 zero values.

For some medical measurements, zero may represent a missing or invalid
measurement rather than a realistic value. Investigate feature meaning
before deciding how to handle these values. If imputation or other
preprocessing is required, fit it within each cross-validation training
fold, preferably using a `Pipeline`, to avoid leakage.

## 5. Establishing a baseline

A baseline is a reference point for assessing whether tuning improves
model performance.

``` python
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score

model = XGBClassifier(random_state=42)

cv_scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=5,
    scoring="roc_auc"
)

print(cv_scores.round(3))
print(cv_scores.mean().round(3))
```

### 5.1 Five-fold cross-validation

The training data is divided into five folds. The model is trained five
times. Each run uses four folds for training and the remaining fold for
validation. Every fold serves as the validation fold once.

The five validation scores are then averaged.

### 5.2 ROC-AUC

ROC-AUC measures how well a classifier ranks positive examples above
negative examples across possible classification thresholds.

-   AUC = 1.0: perfect ranking on the evaluated data.
-   AUC = 0.5: ranking equivalent to random guessing.
-   Higher AUC is generally better when ROC-AUC is the chosen metric.

ROC-AUC is **not accuracy**. An AUC of 0.80 does not mean that 80% of
observations were classified correctly.

### 5.3 Baseline result reported in the lesson

  Evaluation                   Result
  -------------------- --------------
  Training AUC                  1.000
  Mean 5-fold CV AUC            0.770
  CV fold range          0.739--0.814

The very high training score compared with the lower CV score suggests
overfitting: the model fits training observations extremely well but
generalizes less effectively to held-out folds.

The baseline CV AUC of **0.770** is the reference for the tuning
experiments.

## 6. Why automate hyperparameter tuning?

Suppose we test:

-   4 values for `max_depth`.
-   4 values for `learning_rate`.
-   3 values for `n_estimators`.

The number of combinations is:

\[ 4 `\times 4`{=tex} `\times 3`{=tex} = 48 \]

With five-fold CV:

\[ 48 `\times 5`{=tex} = 240 `\text{ model fits}`{=tex} \]

Six hyperparameters with ten values each would create:

\[ 10\^6 = 1,000,000 `\text{ configurations}`{=tex} \]

This motivates more efficient search strategies.

## 7. Grid Search

### 7.1 Concept

`GridSearchCV` evaluates every combination in a predefined grid. It is
exhaustive **within the grid supplied**; it does not explore values
outside that grid.

### 7.2 Implementation

``` python
from sklearn.model_selection import GridSearchCV

grid = {
    "max_depth": [2, 3, 4, 6],
    "learning_rate": [0.01, 0.05, 0.1, 0.3],
    "n_estimators": [100, 200, 300],
}

gs = GridSearchCV(
    XGBClassifier(random_state=42),
    grid,
    cv=5,
    scoring="roc_auc"
)

gs.fit(X_train, y_train)

print(gs.best_params_)
print(round(gs.best_score_, 3))
```

### 7.3 Lesson-reported result

-   48 parameter combinations.
-   5 CV folds per combination.
-   240 model fits.
-   Best CV AUC: **0.831**.
-   Best parameters:

``` python
{
    "max_depth": 2,
    "learning_rate": 0.05,
    "n_estimators": 100
}
```

This improves on the baseline CV AUC of 0.770. In this experiment, the
shallow tree and relatively small learning rate produced a less complex
boosting configuration.

### 7.4 When Grid Search is useful

Use it when there are only a few hyperparameters, each has a small set
of meaningful candidate values, and exhaustive evaluation of the
specified grid is computationally feasible.

## 8. Random Search

### 8.1 Concept

`RandomizedSearchCV` samples a specified number of configurations from
parameter distributions or candidate lists. It does not need to evaluate
every possible combination.

### 8.2 Implementation

``` python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint, uniform, loguniform

dist = {
    "max_depth": randint(2, 9),
    "learning_rate": loguniform(0.01, 0.3),
    "n_estimators": randint(50, 400),
    "subsample": uniform(0.5, 0.5),
}

rs = RandomizedSearchCV(
    XGBClassifier(random_state=42),
    dist,
    n_iter=20,
    cv=5,
    scoring="roc_auc",
    random_state=42
)

rs.fit(X_train, y_train)

print(rs.best_params_)
print(round(rs.best_score_, 3))
```

### 8.3 Understanding the distributions

-   `randint(2, 9)` samples integers from 2 up to, but excluding, 9: 2
    through 8.
-   `uniform(0.5, 0.5)` samples continuously from 0.5 to 1.0.
-   `loguniform(0.01, 0.3)` samples on a logarithmic scale between 0.01
    and 0.3. This is useful when multiplicative scale matters. It is not
    uniform in ordinary numeric space.

### 8.4 Lesson-reported result

-   `n_iter=20`: 20 sampled configurations.
-   5-fold CV: 100 model fits.
-   Best CV AUC: **0.826**.

### 8.5 Grid Search vs. Random Search

  Measure                      Grid Search   Random Search
  -------------------------- ------------- ---------------
  Configurations evaluated              48              20
  CV folds                               5               5
  Total fits                           240             100
  Best CV AUC in lesson              0.831           0.826

Random Search used 100 rather than 240 fits and achieved a similar CV
result in this experiment.

Random Search is useful when the search space contains many
hyperparameters, training is expensive, or the time budget is limited.
Neither Grid Search nor Random Search adapts its next configuration
based on earlier trial scores.

## 9. Optuna and adaptive optimization

### 9.1 What is Optuna?

Optuna is a hyperparameter optimization framework. It provides tools for
defining search spaces, running trials, tracking results, and selecting
promising configurations.

This lesson uses a **TPE sampler** to make adaptive suggestions based on
previous trials.

### 9.2 Three essential concepts

-   **Trial:** one evaluation of a proposed hyperparameter
    configuration.
-   **Objective:** the function that evaluates one configuration and
    returns a score.
-   **Study:** the object that manages the optimization process and its
    trials.

Simplified workflow:

``` text
Sampler proposes hyperparameters
              ↓
Objective builds the model
              ↓
Cross-validation evaluates the model
              ↓
Objective returns the CV score
              ↓
Study records the trial
              ↓
Sampler uses trial history for a later suggestion
```

### 9.3 What is a sampler?

A sampler is the component that proposes hyperparameter values for a new
trial.

-   Random sampling proposes configurations without adapting to previous
    scores.
-   TPE sampling uses the history of completed trials to guide later
    proposals.

The sampler does **not** train the model. Model training and scoring
happen inside the objective function.

### 9.4 What is TPESampler?

`TPESampler` implements the Tree-structured Parzen Estimator approach.

At a high level, TPE:

1.  Collects parameter configurations and objective values from previous
    trials.
2.  Separates configurations into relatively good and remaining
    observations, based on objective values and an internal threshold.
3.  Models the parameter distributions associated with these groups.
4.  Proposes new configurations that look promising according to those
    models.
5.  Uses the new trial's result to update its history.

This is an adaptive search strategy: later proposals can be influenced
by earlier results.

TPE does not simply copy the best previous configuration. It models
distributions and proposes new candidates; it can still explore
configurations that have not been tried.

### 9.5 Objective function

``` python
import optuna

def objective(trial):
    params = {
        "max_depth": trial.suggest_int(
            "max_depth", 2, 8
        ),
        "learning_rate": trial.suggest_float(
            "learning_rate", 0.01, 0.3, log=True
        ),
        "n_estimators": trial.suggest_int(
            "n_estimators", 50, 400
        ),
        "subsample": trial.suggest_float(
            "subsample", 0.5, 1.0
        ),
    }

    model = XGBClassifier(
        **params,
        random_state=42
    )

    cv_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring="roc_auc"
    )

    return cv_scores.mean()
```

Explanation:

-   `trial.suggest_int()` proposes an integer.
-   `trial.suggest_float()` proposes a floating-point value.
-   `log=True` requests logarithmic sampling for `learning_rate`.
-   `**params` passes dictionary entries as model keyword arguments.
-   `cross_val_score()` evaluates the candidate using five folds.
-   `return cv_scores.mean()` returns the objective value to Optuna.

### 9.6 Create and run a study

``` python
sampler = optuna.samplers.TPESampler(seed=42)

study = optuna.create_study(
    direction="maximize",
    sampler=sampler
)

study.optimize(objective, n_trials=20)

print(round(study.best_value, 3))
print(study.best_params)
```

-   `TPESampler(seed=42)`: selects the TPE strategy and sets a seed for
    reproducibility.
-   `direction="maximize"`: appropriate when a higher score, such as
    ROC-AUC, is better.
-   `direction="minimize"`: appropriate for an objective such as loss or
    error where smaller is better.
-   `n_trials=20`: requests 20 trials.

The lesson illustrates an initial exploratory phase of roughly ten
trials followed by more informed proposals. The exact number of startup
trials depends on sampler configuration and Optuna version; it is not a
universal guarantee.

### 9.7 Lesson-reported Optuna result

  Hyperparameter      Best value
  ----------------- ------------
  `max_depth`                  2
  `learning_rate`          0.014
  `n_estimators`             268
  `subsample`               0.56

Best CV AUC: **0.835**.

With five-fold CV and 20 trials, the objective performs approximately
100 model fits, assuming all trials complete all five folds.

## 10. Optuna visualizations

``` python
from optuna.visualization import (
    plot_optimization_history,
    plot_param_importances,
    plot_slice
)

plot_optimization_history(study).show()
plot_param_importances(study).show()
plot_slice(study).show()
```

### 10.1 Optimization history

Shows objective values across trials and how the best result changes.
Inspect whether later trials improve the best score and whether trial
scores are highly variable.

### 10.2 Parameter importances

Estimates how strongly each parameter influenced objective variation in
the completed study.

Lesson-reported example:

  Parameter           Reported importance
  ----------------- ---------------------
  `subsample`                        0.49
  `max_depth`                        0.25
  `learning_rate`                    0.19
  `n_estimators`                     0.07

In this study and search space, `subsample` was estimated to be the most
influential. This is not a causal conclusion and does not mean it will
always be the most important parameter on another dataset.

### 10.3 Slice plot

Shows sampled parameter values against observed objective values. It can
help identify promising regions or patterns worth investigating.

## 11. Trial budget and search behavior

Lesson-reported results:

  Search configuration             Best CV AUC
  ------------------------------ -------------
  Optuna, 10 trials                      0.822
  Optuna, 20 trials                      0.835
  Optuna, 40 trials                      0.836
  Random Search, 40 iterations           0.833

More trials provide more opportunities to find a good configuration, but
improvement is not guaranteed. Results depend on the search space,
sampler, objective, random seed, and computational budget.

Do not continue tuning indefinitely for a negligible score difference.
Consider computational cost and score stability.

## 12. Final test evaluation

### 12.1 Why the test set must remain separate

Cross-validation on training data supports model selection. The test set
is reserved for a final estimate of generalization.

If test results are repeatedly used to choose hyperparameters, the test
set indirectly becomes part of the tuning process and the final score
can become optimistically biased.

``` text
Training data
     ↓
Cross-validation and hyperparameter tuning
     ↓
Select the configuration
     ↓
Fit the selected model on training data
     ↓
Evaluate once on the untouched test set
```

### 12.2 Test AUC function

``` python
from sklearn.metrics import roc_auc_score

def test_auc(model):
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]

    return round(
        roc_auc_score(y_test, probabilities),
        3
    )
```

-   `fit()` trains the model on the training data.
-   `predict_proba()` returns class probabilities.
-   `[:, 1]` selects the probability of the positive class.
-   `roc_auc_score()` calculates ROC-AUC from true labels and predicted
    probabilities.

### 12.3 Lesson-reported XGBoost results

  Model/search method     CV AUC   Test AUC
  --------------------- -------- ----------
  Default XGBoost          0.770      0.807
  Grid Search              0.831      0.824
  Random Search            0.826      0.828
  Optuna                   0.835      0.821

Observations:

-   All three tuning approaches improved CV AUC over the default
    baseline in this experiment.
-   Optuna achieved the highest reported CV AUC.
-   Random Search achieved the highest reported test AUC among these
    results.
-   Differences are small, and the test set contains only 154
    observations.

Do not conclude that one method is universally best from this single
experiment and split.

## 13. When CV and test scores differ

The lesson's Random Forest experiment reports CV AUC 0.836 and test AUC
0.814. A lower test score does not automatically indicate a coding
error.

Possible explanations:

1.  Sampling variability: a small test set can produce a noisy estimate.
2.  Different sample composition: the test subset may contain harder
    examples.
3.  Overfitting during model selection: extensive optimization can
    overfit the CV process itself.
4.  Data leakage or preprocessing mistakes: information may have crossed
    validation boundaries.
5.  Distribution differences: training and test observations may not be
    identically distributed.

### 13.1 Responsible diagnostic workflow

1.  Do not repeatedly retune based on the test score.
2.  Inspect individual CV fold scores and their standard deviation.
3.  Compare target and feature distributions between training and test
    subsets.
4.  Check duplicates, leakage, and data-quality issues.
5.  Ensure preprocessing is fitted within each fold, using a `Pipeline`
    where appropriate.
6.  If justified by dataset size and task, use repeated stratified CV on
    training data to assess score stability.
7.  Report CV and test results honestly, including uncertainty where
    possible.

Example:

``` python
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    cross_val_score
)

cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=3,
    random_state=42
)

scores = cross_val_score(
    rf_best_model,
    X_train,
    y_train,
    cv=cv,
    scoring="roc_auc"
)

print("Mean AUC:", scores.mean())
print("Standard deviation:", scores.std())
```

Repeated CV does not replace an untouched test set. It is an additional
way to examine validation variability using training data.

## 14. Random Forest mini-project

The lesson applies Optuna to `RandomForestClassifier`.

  -----------------------------------------------------------------------
  Hyperparameter                      Meaning
  ----------------------------------- -----------------------------------
  `n_estimators`                      Number of trees in the forest.

  `max_depth`                         Maximum depth of each tree.

  `min_samples_leaf`                  Minimum number of training samples
                                      required at a leaf node.
  -----------------------------------------------------------------------

### 14.1 Objective function

``` python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

def rf_objective(trial):
    n = trial.suggest_int(
        "n_estimators", 100, 400
    )
    depth = trial.suggest_int(
        "max_depth", 2, 12
    )
    leaf = trial.suggest_int(
        "min_samples_leaf", 1, 20
    )

    model = RandomForestClassifier(
        n_estimators=n,
        max_depth=depth,
        min_samples_leaf=leaf,
        random_state=42
    )

    cv_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring="roc_auc"
    )

    return cv_scores.mean()
```

### 14.2 Run optimization

``` python
sampler = optuna.samplers.TPESampler(seed=42)

rf_study = optuna.create_study(
    direction="maximize",
    sampler=sampler
)

rf_study.optimize(
    rf_objective,
    n_trials=20
)

print(round(rf_study.best_value, 3))
print(rf_study.best_params)
```

### 14.3 Lesson-reported results

  Method                           Test AUC
  ------------------------------ ----------
  Grid Search best estimator          0.824
  Random Search best estimator        0.828
  Optuna best configuration           0.814

The Random Forest Optuna experiment reports CV AUC 0.836 and test AUC
0.814. Investigate the gap using Section 13 rather than selecting new
configurations based on test performance.

## 15. Choosing a tuning strategy

  -----------------------------------------------------------------------
  Situation                           Reasonable starting choice
  ----------------------------------- -----------------------------------
  First model or first experiment     Establish a default baseline

  Two or three hyperparameters with   Grid Search
  few candidate values                

  Many hyperparameters or limited     Random Search
  search budget                       

  More complex search space where     Optuna with an appropriate sampler
  adaptive sampling may help          
  -----------------------------------------------------------------------

These are guidelines, not strict rules. The best strategy depends on
model-training cost, search-space structure, evaluation noise, and
available compute.

The lesson emphasizes that feature quality, data quality, and validation
design often matter more than a very small hyperparameter improvement.

## 16. Common mistakes to avoid

-   Confusing model parameters with hyperparameters.
-   Treating one set of values as universally optimal.
-   Tuning on the test set.
-   Using training performance as evidence of generalization.
-   Comparing methods using inconsistent splits or evaluation
    procedures.
-   Ignoring the number of fits and computational budget.
-   Assuming more trials always improve results.
-   Treating parameter importance as proof of causation.
-   Ignoring missing or invalid data values.
-   Fitting preprocessing on all data before cross-validation.
-   Reporting lecture-provided results as independently reproduced
    results.

## 17. Key takeaways

1.  Hyperparameters are configuration choices that control model
    training and complexity.
2.  Establish a baseline before tuning.
3.  Cross-validation is a stronger basis for comparing configurations
    than training score alone.
4.  Grid Search exhaustively evaluates a predefined grid.
5.  Random Search samples a limited number of configurations.
6.  Optuna manages optimization through studies, trials, objectives, and
    samplers.
7.  A sampler proposes configurations; it does not train the model.
8.  TPESampler uses previous trial history to guide later proposals.
9.  The test set must remain untouched until final evaluation.
10. A high CV score does not guarantee an equally high test score.

### Complete workflow

``` text
Define the problem and metric
          ↓
Inspect and prepare the data
          ↓
Create train/test split
          ↓
Train a baseline model
          ↓
Tune on training data with cross-validation
          ↓
Select a configuration
          ↓
Refit on training data
          ↓
Evaluate once on the test set
          ↓
Report results and limitations
```

## 18. Reproducibility and reporting

The numerical results in this document are **lesson-reported results**
from Dars 85. They are not claimed to have been independently
reproduced.

When reproducing the lesson, record:

-   Python and library versions.
-   Dataset source and preprocessing.
-   Train/test split settings.
-   Cross-validation strategy.
-   Scoring metric.
-   Search space and number of trials.
-   Random seeds.
-   Best hyperparameters.
-   Individual CV scores, mean, and standard deviation.
-   Final test score.
-   Runtime and computational environment.
-   Deviations from the lesson.

Keep a clear distinction between **lecture-reported results** and
**reproduced results**. This makes a GitHub learning repository more
transparent and professionally credible.

## 19. Suggested further study

-   Scikit-learn model selection: `GridSearchCV`, `RandomizedSearchCV`,
    and cross-validation.
-   Scikit-learn metrics: ROC curves and `roc_auc_score`.
-   Optuna concepts: Study, Trial, Objective, Sampler, and TPE.
-   XGBoost parameters: tree complexity, learning rate, sampling, and
    regularization.
-   Data leakage and pipelines.
-   Repeated and nested cross-validation.

**End of Lesson 85 notes.**
