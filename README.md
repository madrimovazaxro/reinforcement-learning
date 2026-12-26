# Machine Learning Learning Repository

A structured record of my journey in machine learning: the concepts I
study, the experiments I implement, the questions I investigate, and the
practical skills I develop along the way.

This repository is intended to grow over time as I progress through
machine learning topics. Rather than serving as a collection of copied
course materials, it documents my own learning process through organized
notes, coding notebooks, experiments, and practice assignments.

> **Current focus:** Advanced Hyperparameter Tuning\
> **Learning source:** Najot Ta'lim machine learning course materials,
> supported by my own notes, implementations, and additional practice.

## Purpose

The goal of this repository is to turn theoretical machine learning
concepts into practical, reproducible work. For each topic, I aim to:

-   Understand the underlying concepts and when they are useful.
-   Write structured notes in my own words.
-   Implement the techniques in Jupyter notebooks.
-   Practice with independent assignments and different datasets.
-   Compare model performance using appropriate validation strategies
    and evaluation metrics.
-   Keep a clear record of experiments, observations, and lessons
    learned.

This repository is both a personal study archive and a public portfolio
of my progress as an aspiring machine learning engineer.

## Repository structure

``` text
.
└── Advanced Hyperparameter Tuning/
    ├── notes/
    ├── assignment/
    └── notebooks/
    └── README.md
    
```

The folder currently contains the materials for one learning module. The
exact filenames and notebook count may evolve as the work is updated.

### Advanced Hyperparameter Tuning

This module focuses on how to improve machine learning models by
systematically selecting their hyperparameters.

The materials cover:

-   **Model parameters vs. hyperparameters** --- understanding what a
    model learns during training and what must be configured before
    training.
-   **Cross-validation** --- estimating model generalization using
    multiple training and validation folds.
-   **Grid Search** --- evaluating every combination in a predefined
    search space.
-   **Random Search** --- sampling a limited number of configurations
    from parameter distributions.
-   **Optuna** --- automating hyperparameter optimization through an
    objective function and study.
-   **TPESampler** --- using previous trial results to guide subsequent
    parameter suggestions.
-   **Model evaluation** --- comparing cross-validation results with
    performance on a held-out test set.
-   **Overfitting and generalization** --- understanding why a strong
    training score does not necessarily indicate a reliable model.

The notebooks contain practical implementations and experiments. The
notes summarize the concepts, while the assignments provide additional
opportunities to apply the methods independently.

## Learning workflow

For each topic, I follow a practical workflow:

1.  **Study** --- learn the concepts from the course and supporting
    references.
2.  **Document** --- write concise, structured notes in my own words.
3.  **Implement** --- translate the concepts into Python code and
    notebooks.
4.  **Experiment** --- test methods, parameter ranges, and evaluation
    strategies.
5.  **Analyze** --- interpret results, compare approaches, and identify
    limitations.
6.  **Practice** --- complete assignments that apply the same concepts
    to new problems.
7.  **Improve** --- refine the code, explanations, and repository
    organization.

The intention is to understand not only how to run an algorithm or
library, but also why a particular approach is appropriate and how to
evaluate its results responsibly.

## Tools and technologies

The current module uses or may use the following tools:

-   Python
-   Jupyter Notebook
-   pandas and NumPy
-   scikit-learn
-   XGBoost
-   Optuna
-   Matplotlib and Optuna visualization tools
-   Git and GitHub

The specific dependencies may vary by notebook. Where possible, package
versions and experiment settings should be recorded to make results
easier to reproduce.

## Learning sources and attribution

The current learning module is based in part on the **Najot Ta'lim
Machine Learning course**, particularly its lesson materials on Advanced
Hyperparameter Tuning.

Najot Ta'lim is acknowledged as the educational source that introduced
and guided the topics studied in this module. The notes, explanations,
practice assignments, code organization, and additional experiments in
this repository are prepared as part of my own learning process.

**Source attribution:** - **Educational provider:** Najot Ta'lim -
**Source material:** Najot Ta'lim Machine Learning course, *Advanced
Hyperparameter Tuning* lesson and related course materials -
**Repository content:** My own study notes, notebook implementations,
experiments, and practice assignments based on the topics covered

The original course slides and other restricted course materials are not
intended to be redistributed through this repository. Please refer to
Najot Ta'lim for the original educational materials. All third-party
datasets, libraries, and external references should retain their
respective attribution and license information.

## Important note about the current module

Hyperparameter tuning is a model-development and optimization topic
commonly used in supervised machine learning. It is not, by itself, a
reinforcement learning topic. This repository may expand into
reinforcement learning in the future, but the current
`Advanced Hyperparameter Tuning` module documents general machine
learning model selection and evaluation.

## Status

**In progress.** The repository currently contains one completed or
actively maintained learning module: `Advanced Hyperparameter Tuning`.

As I continue studying, I plan to add new topic folders with their own
notes, notebooks, assignments, and experiment reports. Content will be
added incrementally rather than presenting the repository as a finished
course or a production-ready ML system.

## How to use this repository

You can explore the `Advanced Hyperparameter Tuning` folder to:

1.  Read the topic notes before reviewing the code.
2.  Open the notebooks to follow the implementations and experiments.
3.  Attempt the assignments independently.
4.  Compare your results with the explanations and experiment reports,
    where available.

For reproducibility, use the dataset sources and package instructions
documented in the relevant notebook or assignment. Results may differ
across software versions, random seeds, and execution environments.

## Disclaimer

This is an educational repository documenting an ongoing learning
process. The notebooks and experiments are intended for study and
practice; they are not presented as production systems or professional
model benchmarks. Reported results should be interpreted in the context
of their dataset, validation design, and experimental setup.
