# Advanced Hyperparameter Tuning

This folder documents my study and practical implementation of
**advanced hyperparameter optimization** as part of my Machine Learning
learning journey.

The work is based on **Lesson 85 --- Advanced Hyperparameter Tuning**
from the Modern Machine Learning module at **Najot Ta'lim**. I use the
lesson as a starting point to understand how different search strategies
work, implement them in Python, compare their computational cost and
validation performance, and practice reporting model results
responsibly.

This is a learning and experimentation project. It is not intended to
present the lesson-reported scores as independently verified benchmark
results.

## What I am learning

The central question of this work is:

> How can we find effective model hyperparameters systematically,
> without wasting computational resources or compromising the
> reliability of model evaluation?

The materials focus on:

-   The difference between model parameters and hyperparameters.
-   Search spaces and the role of cross-validation in model selection.
-   Establishing a baseline before optimization.
-   Comparing **Grid Search**, **Random Search**, and **Optuna**.
-   Understanding Optuna studies, trials, objective functions, and
    samplers.
-   Exploring the **Tree-structured Parzen Estimator (TPE)** through
    `TPESampler`.
-   Visualizing optimization history and parameter importance.
-   Comparing validation and held-out test performance.
-   Recognizing overfitting, data-quality issues, and data leakage.
-   Applying hyperparameter optimization to both XGBoost and Random
    Forest models.

## Repository contents

The folder is organized around lesson material, personal study notes,
and hands-on practice.

  ----------------------------------------------------------------------------------------
  File                                                 Description
  ---------------------------------------------------- -----------------------------------
  `Lesson_85.ipynb`                                    Main notebook for the Lesson 85
                                                       experiments: data inspection,
                                                       baseline evaluation, Grid Search,
                                                       Random Search, Optuna tuning,
                                                       visualizations, and final
                                                       evaluation.

  `notes.md`                                           Structured notes explaining the
                                                       concepts, terminology,
                                                       implementation patterns, results,
                                                       and key takeaways from the lesson.

  `Advanced_Hyperparameters_Tuning_Assignment.ipynb`   Practical assignment notebook for
                                                       applying the tuning workflow and
                                                       documenting the analysis.

  `Advanced_Hyperparameter_Tuning_Assignment_2.pdf`    Additional assignment brief using a
                                                       different dataset (if included in
                                                       this folder).
  ----------------------------------------------------------------------------------------

File names may vary slightly as the materials evolve.

## Main notebook experiment: Pima Indians Diabetes

The main lesson notebook uses the **Pima Indians Diabetes** dataset for
a binary classification experiment.

-   **Dataset:** Pima Indians Diabetes
-   **Target column:** `Outcome`
-   **Task:** Predict whether an observation belongs to the positive or
    negative diabetes class.
-   **Models:** `XGBClassifier` and `RandomForestClassifier`
-   **Primary metric:** ROC-AUC
-   **Validation:** 5-fold cross-validation on the training partition
-   **Final evaluation:** A held-out test set

### Dataset source

The notebook loads the CSV directly from the Plotly datasets repository:

-   **Direct CSV:**
    [diabetes.csv](https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv)
-   **Repository:**
    [plotly/datasets](https://github.com/plotly/datasets)

The dataset is loaded in Python with:

``` python
import pandas as pd

DATASET_URL = (
    "https://raw.githubusercontent.com/"
    "plotly/datasets/master/diabetes.csv"
)

df = pd.read_csv(DATASET_URL)
```

The notebook separates the input features from the target:

``` python
X = df.drop(columns="Outcome")
y = df["Outcome"]
```

The target column is excluded from `X` to prevent target leakage.

## Optimization methods explored

### 1. Baseline model

I first evaluate an XGBoost classifier with its default configuration.
This provides a reference score against which tuned configurations can
be compared.

### 2. Grid Search

`GridSearchCV` evaluates every combination in a predefined parameter
grid. It is useful when the search space is relatively small and
exhaustive evaluation is affordable.

### 3. Random Search

`RandomizedSearchCV` samples a specified number of configurations from
parameter distributions. It can explore a wider range of values with a
controlled number of trials.

### 4. Optuna with TPESampler

Optuna provides a framework for defining and managing optimization
studies. In this project, `TPESampler` proposes configurations using
information from previous trials.

The workflow follows this pattern:

``` text
Define search space
       ↓
Sampler proposes hyperparameters
       ↓
Objective builds and evaluates a model
       ↓
Cross-validation returns a score
       ↓
Study records the trial
       ↓
Sampler uses trial history for later suggestions
```

## Evaluation approach

The experiments use a consistent evaluation principle:

1.  Inspect the dataset and define the target.
2.  Split the data into training and test partitions.
3.  Establish a baseline using the training data.
4.  Perform hyperparameter search using cross-validation on the training
    data only.
5.  Select a configuration based on validation performance.
6.  Fit the selected model on the training data.
7.  Evaluate it on the held-out test set after model selection is
    complete.

The test set must not be repeatedly used to select hyperparameters.
Doing so would make it part of the optimization process and could
produce an overly optimistic final estimate.

**ROC-AUC** is the primary metric in the main experiment. It measures a
classifier's ability to rank positive observations above negative
observations across classification thresholds; it is not the same as
accuracy.


## Tools and libraries

The work uses the following Python ecosystem:

-   Python
-   pandas and NumPy
-   scikit-learn
-   XGBoost
-   Optuna
-   SciPy
-   Matplotlib / Plotly (where used for visualization)
-   Jupyter Notebook

Install the main dependencies with:

``` bash
pip install pandas numpy scikit-learn xgboost optuna scipy matplotlib plotly jupyter
```

If the notebook uses additional packages or specific versions, install
them as needed and record the environment used for the experiment.

## How to run

1.  Clone or download the repository.
2.  Open the `Advanced Hyperparameters Tuning` folder.
3.  Create and activate a Python virtual environment (recommended).
4.  Install the dependencies listed above.
5.  Open the notebook:

``` bash
jupyter notebook
```

6.  Run `Lesson_85.ipynb` from top to bottom.

The notebook downloads the Pima dataset from its source URL, so a
working internet connection is required when loading the data. Run the
assignment notebook separately if you want to complete the practice
tasks.

## Learning outcomes

Through this folder, I am developing practical understanding of how to:

-   Design a reasonable hyperparameter search space.
-   Choose a search strategy based on the number of parameters and
    computational budget.
-   Implement reproducible experiments.
-   Interpret cross-validation scores and optimization visualizations.
-   Compare model selection results with final test performance.
-   Identify possible overfitting and data-quality concerns.
-   Document experiments transparently rather than reporting scores
    without context.

The numerical values shown in the lesson notes are identified as
**lesson-reported results**. They should not be interpreted as
independently reproduced results unless the corresponding notebook has
been executed and the outputs verified in the current environment.

## Learning source and attribution

The educational structure and original lesson context for this folder
come from:

**Najot Ta'lim --- Lesson 85: Advanced Hyperparameter Tuning**\
Modern Machine Learning module.

The lesson introduces Grid Search, Random Search, Optuna, XGBoost,
Random Forest, cross-validation, and final test evaluation. The notebook
exercises, personal notes, and assignments in this folder are part of my
learning and practice workflow based on that material.

All credit for the original teaching materials belongs to their
respective creators and **Najot Ta'lim**. This repository is my personal
study documentation and implementation practice; it is not an official
Najot Ta'lim repository and is not intended to redistribute the original
course slides.

## Current scope

This folder focuses specifically on **hyperparameter tuning and model
evaluation**. It is one part of my broader Machine Learning learning
repository. As I continue studying, I plan to add further topics,
experiments, and projects in separate folders.

------------------------------------------------------------------------

*Maintained as part of my personal Machine Learning study and
portfolio.*
