# CARDEKHO USED-CAR PRICE INTELLIGENCE
## MASTER DEVELOPMENT SPECIFICATION — VERSION 1.0

---

# 1. PROJECT IDENTITY

Project name: CarDekho Used-Car Price Intelligence

Python package name: cardekho

Python source package path:
src/cardekho/

Primary objective:
Build a machine learning system to predict used-car selling prices in India.

Secondary objectives:
1. Analyse age-related resale price patterns and brand resale differences.
2. Develop market pricing intelligence by comparing listing asking prices against model-estimated prices.

Application framework: Streamlit.

The project must be reproducible, modular, testable and academically defensible.

# 2. PYTHON ENVIRONMENT

Existing local environments:
- Python 3.9.6: currently associated with the existing .venv.
- Python 3.10.17: available through uv.

Preferred project interpreter: Python 3.10.17, subject to dependency compatibility.

Instructions:
1. Inspect the existing .venv before making changes.
2. Do not delete, overwrite or modify the existing environment without approval.
3. Prefer a separate project environment using Python 3.10.17.
4. Verify package compatibility.
5. Record the selected Python version in README.md and pyproject.toml.
6. Use reproducible dependency configuration.

# 3. EXACT PROJECT DIRECTORY STRUCTURE

Create:

cardekho-used-car-intelligence/
│
├── data/
│   ├── raw/
│   │   └── .gitkeep
│   ├── interim/
│   │   └── .gitkeep
│   └── processed/
│       └── .gitkeep
│
├── notebooks/
│   └── .gitkeep
│
├── src/
│   └── cardekho/
│       ├── __init__.py
│       ├── config.py
│       ├── data_loader.py
│       ├── validation.py
│       ├── logging_config.py
│       └── utils.py
│
├── app/
│   └── .gitkeep
│
├── models/
│   └── .gitkeep
│
├── reports/
│   ├── figures/
│   └── tables/
│
├── tests/
│   ├── __init__.py
│   └── test_project_setup.py
│
├── configs/
│   └── config.yaml
│
├── docs/
│   ├── MASTER_DEVELOPMENT_SPEC.md
│   ├── PROJECT_PLAN.md
│   ├── METHODOLOGY.md
│   ├── PROJECT_STATUS.md
│   ├── DEVELOPMENT_LOG.md
│   ├── DECISIONS.md
│   ├── DATA_DICTIONARY.md
│   └── USER_GUIDE.md
│
├── .env.example
├── .gitignore
├── .pre-commit-config.yaml
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── Makefile
├── README.md
└── LICENSE

Additional source modules may be created as the project develops.

Do not create empty modules for every future phase unnecessarily.

# 4. REQUIRED SETUP FILES

## README.md

Include:
- Project overview.
- Business objectives.
- Project architecture.
- Technology stack.
- Python environment setup.
- Dependency installation.
- Notebook execution instructions.
- Testing instructions.
- Streamlit launch instructions.
- Dataset acquisition instructions.
- Project limitations.

## pyproject.toml

Configure:
- Project metadata.
- Python version requirement.
- Dependency management.
- Package discovery for src/cardekho.
- Ruff configuration.
- Pytest configuration.

## requirements.txt

Runtime dependencies:
- pandas
- numpy
- scipy
- scikit-learn
- matplotlib
- seaborn
- plotly
- statsmodels
- xgboost
- catboost
- shap
- optuna
- streamlit
- joblib
- pyyaml
- python-dotenv

## requirements-dev.txt

Development dependencies:
- pytest
- pytest-cov
- jupyter
- ipykernel
- ruff
- pre-commit

Use compatible and reproducible versions.
Do not blindly install the newest versions.

## .gitignore

Ignore:
- .venv/
- .venv-cardekho/
- venv/
- __pycache__/
- .pytest_cache/
- .ruff_cache/
- .ipynb_checkpoints/
- .env
- Raw and processed datasets unless explicitly approved for version control.
- Generated model binaries.
- Temporary files.
- OS-specific files.

Preserve directory placeholders using .gitkeep.

## .env.example

Include placeholder environment variables only.
Never include actual secrets or credentials.

## configs/config.yaml

Centralize:
- Project name.
- Random seed: 42.
- Data paths.
- Target variable: selling_price.
- Training proportion: 0.70.
- Validation proportion: 0.15.
- Test proportion: 0.15.
- Number of CV folds: 5.
- Experiment configuration.
- Model artifact paths.

## Makefile

Provide commands for:
- Environment setup.
- Dependency installation.
- Running tests.
- Linting.
- Formatting.
- Running Streamlit.

## .pre-commit-config.yaml

Configure formatting and code-quality checks.

# 5. MANDATORY DOCUMENTATION FILES

## docs/PROJECT_PLAN.md

Document all project phases, objectives, deliverables and acceptance criteria.

## docs/METHODOLOGY.md

Document:
- Research methodology.
- CRISP-DM alignment.
- Data splitting.
- Preprocessing.
- Regression models.
- Validation.
- Evaluation.
- Explainability.
- Business analysis.

## docs/PROJECT_STATUS.md

Maintain:
- Current phase.
- Overall status.
- Completed phases.
- Current tasks.
- Pending tasks.
- Blockers.
- Latest test results.
- Latest Git commit.
- Next action.
- Last updated date.

## docs/DEVELOPMENT_LOG.md

Record:
- Date.
- Phase.
- Work completed.
- Files created.
- Files modified.
- Commands executed.
- Actual test results.
- Issues and resolutions.
- Next steps.

## docs/DECISIONS.md

Record important technical and methodological decisions with rationale, date and approval status.

## docs/DATA_DICTIONARY.md

Document actual dataset columns, types, descriptions, units, missingness and validation rules after inspecting the CSV.

## docs/USER_GUIDE.md

Create during the application development phase.

# 6. PROJECT DEVELOPMENT PHASES

Phase 00: Project setup and environment.

Phase 01: Business understanding and dataset acquisition.

Phase 02: Data understanding and exploratory data analysis.

Phase 03: Data cleaning and preparation.

Phase 04: Train/validation/test splitting and feature engineering.

Phase 05: Rough dimensionality reduction and feature selection.

Phase 06: Regression model development.

Phase 07: Cross-validation, hyperparameter tuning and final evaluation.

Phase 08: Explainability, clustering and business intelligence.

Phase 09: Streamlit application and final delivery.

# 7. DATA SCIENCE EXPERIMENTAL STRATEGY

Use:
- Training: 70%.
- Validation: 15%.
- Test: 15%.
- Random state: 42.
- Five-fold shuffled KFold on the training partition.

Price-quantile stratification may be used for regression splitting after checking bin sizes.

Preprocessing must be fitted only on appropriate training data or training folds.

Use validation data for model selection.

Never use the test set for:
- Feature selection.
- Hyperparameter tuning.
- Imputation fitting.
- Scaling fitting.
- Model selection.

Once the final model is selected:
1. Refit on training plus validation.
2. Evaluate once on the untouched test set.

# 8. CANDIDATE REGRESSION MODELS

Develop:

1. Dummy Regressor.
2. Linear Regression.
3. Decision Tree Regressor.
4. Random Forest Regressor.
5. Support Vector Regression.
6. XGBoost Regressor.
7. CatBoost Regressor.

Compare:
- Raw selling price.
- log1p-transformed selling price.

Calculate final metrics on the original INR scale.

Metrics:
- MAE.
- RMSE.
- R².
- MdAPE.

Do not use classification methods such as:
- Logistic Regression.
- Classification SVM.
- LDA.
- Confusion matrices.
- SMOTE or class balancing.

The target variable is continuous.

# 9. FEATURE ANALYSIS

Investigate:
- Correlation analysis.
- Mutual Information Regression.
- SelectKBest.
- PCA experiments.
- Permutation importance.
- SHAP.
- Feature ablation.

Use only methods that are appropriate and provide useful results.

PCA and clustering are experiments, not compulsory steps in the predictive pipeline.

# 10. SOFTWARE ENGINEERING REQUIREMENTS

- Use modular Python code.
- Use type hints and docstrings.
- Use logging in reusable modules.
- Use centralized configuration.
- Use scikit-learn Pipeline and ColumnTransformer where appropriate.
- Maintain appropriate model-specific preprocessing paths.
- Write unit tests.
- Validate user inputs.
- Handle errors explicitly.
- Persist preprocessing and model together.
- Store experiment configurations and metadata.
- Avoid hardcoded absolute paths.
- Do not commit credentials or sensitive information.

# 11. MANDATORY TRACKING RULES

After every meaningful implementation:

1. Update PROJECT_STATUS.md.
2. Append to DEVELOPMENT_LOG.md.
3. Update DECISIONS.md when decisions change.
4. Record model experiments in reports/experiment_log.csv.
5. Record actual test results.
6. Record outstanding issues and next actions.

Never claim that a test passed unless it was executed.

Never mark a phase complete without satisfying its acceptance criteria.

# 12. PHASE COMPLETION PROTOCOL

At the end of each phase, STOP and provide:

- Phase number and name.
- Objectives completed.
- Files created.
- Files modified.
- Implementation details.
- Commands executed.
- Actual test results.
- Generated reports or screenshots.
- Decisions made.
- Known issues.
- Outstanding tasks.
- Recommended next phase.

Wait for project-owner approval before beginning the next phase.

# 13. FIRST AUTHORIZED TASK: PHASE 00

Start with Phase 00 only.

1. Inspect the repository and existing files.
2. Inspect existing Python environments.
3. Create the required directory structure.
4. Create all required setup files.
5. Set up the importable package cardekho.
6. Create configuration and logging.
7. Configure dependencies and development tools.
8. Create initial tests.
9. Verify installation and imports.
10. Run tests and linting.
11. Update progress-tracking files.
12. Submit the Phase 00 completion report.

Restrictions:
- Do not download or analyse the dataset yet.
- Do not develop machine learning models yet.
- Do not invent dataset information.
- Do not overwrite the existing Python 3.9.6 environment.
- Do not mark untested items as complete.
- Do not begin Phase 01 without project-owner approval.

The goal is to create a professional, reproducible and academically defensible data science application.
