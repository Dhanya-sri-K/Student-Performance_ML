# Student Performance Predictor

A machine learning–based web application that analyzes student academic and behavioral data to predict performance scores, classify learners into performance tiers, visualize learning patterns, and suggest targeted academic improvements.

---

## Introduction

Educational institutions often struggle to identify students who need early academic support. Traditional evaluation relies heavily on past exam results and manual judgment, which makes it difficult to anticipate future outcomes or understand which factors—study habits, attendance, sleep, prior scores, and background—most strongly influence results.

The **Student Performance Predictor** addresses this gap by applying supervised machine learning to structured student records. The system supports exploratory data analysis (EDA), trains and compares multiple prediction models, reports accuracy metrics, visualizes feature importance, and delivers personalized recommendations through an interactive Streamlit dashboard. Educators and administrators can use it to spot at-risk students, compare groups, and guide data-informed interventions.

---

## Objective

Develop an end-to-end ML platform that:

1. Analyzes academic and behavioral student data to **predict performance scores** (0–100).
2. **Classifies** students into performance categories (At Risk, Average, Good, Excellent).
3. Provides **dataset analysis and visual analytics** for trend discovery.
4. Reports **model accuracy** across multiple algorithms.
5. Highlights **feature importance** to show what drives outcomes.
6. Offers **comparative analytics** across groups and individual students.
7. Generates **recommendations for academic improvement** based on input profiles.
8. Exposes an **interactive prediction form** and intuitive dashboard for live use and demonstration.

---

## Features

### Data analysis and visualization
- Overview metrics: total students, average performance, at-risk and excellent counts.
- Histogram of performance scores and pie chart of category distribution.
- Interactive EDA: data preview, customizable scatter plots, box plots by parental education, correlation heatmap.

### Machine learning and evaluation
- **Regression** models to predict numeric `performance_score`:
  - Linear Regression
  - Random Forest Regressor
  - Gradient Boosting Regressor
- **Classification** models to predict `performance_category`:
  - Logistic Regression
  - Random Forest Classifier
  - Gradient Boosting Classifier
- Train/test split (80/20) with fixed random seed for reproducibility.
- Metrics stored in `models/metrics.json` and shown in the **Model accuracy** tab:
  - Regression: R², MAE, RMSE
  - Classification: accuracy, macro F1
- Automatic selection of the best regression model (highest R²) for default predictions.

### Prediction and recommendations
- Interactive form: gender, parental education, lunch type, study hours, attendance, sleep, previous score, assignment completion, extracurricular, tutoring, internet access.
- Outputs predicted score and performance category.
- Rule-based **recommendation engine** with priority levels (High / Medium / Low) for study habits, attendance, wellness, assignments, and advisor support.

### Comparative analytics
- Group comparisons by performance category, gender, or parental education (mean, min, max, count).
- Side-by-side bar chart comparing two students from the dataset.

### Feature importance
- Horizontal bar charts for tree-based regression models (Random Forest, Gradient Boosting) to identify influential predictors.

### Dashboard controls
- Sidebar: **Train / Retrain models** and regression model selector.
- Six tabs: Overview, Dataset & EDA, Predict, Compare, Feature importance, Model accuracy.

---

## Methodology

### 1. Data collection and preparation
- A dataset of **1,000 student records** is generated via `scripts/generate_data.py` and saved as `data/students.csv`.
- Each record includes demographic/context fields and numeric behavioral inputs. The target `performance_score` is derived from a weighted combination of inputs plus controlled noise, so models learn realistic relationships.
- Performance categories are assigned from score ranges:
  - **At Risk:** 0–50  
  - **Average:** 50–70  
  - **Good:** 70–85  
  - **Excellent:** 85–100  

**Input features used for modeling:**

| Feature | Type | Description |
|--------|------|-------------|
| `study_hours` | Numeric | Daily study hours |
| `attendance_percent` | Numeric | Class attendance (%) |
| `sleep_hours` | Numeric | Average sleep per night |
| `previous_score` | Numeric | Prior exam score |
| `assignments_completed_percent` | Numeric | Assignment completion (%) |
| `extracurricular` | Binary (0/1) | Participation in extracurricular activities |
| `tutoring` | Binary (0/1) | Receiving tutoring |
| `internet_access` | Binary (0/1) | Reliable internet access |
| `gender` | Categorical | Male / Female |
| `parental_education` | Categorical | High School, Some College, Bachelor, Master, PhD |
| `lunch_type` | Categorical | Standard / Free/Reduced |

### 2. Preprocessing
- Numeric features: **StandardScaler** (zero mean, unit variance).
- Categorical features: **OneHotEncoder** (unknown categories ignored at inference).
- Steps are wrapped in a scikit-learn **ColumnTransformer** inside each model **Pipeline** to avoid data leakage.

### 3. Model training
- Data split: **80% train, 20% test** (`random_state=42`).
- Three regression and three classification algorithms are trained independently.
- Trained pipelines are saved with **joblib** under `models/`.
- Feature importance JSON files are exported for tree-based regressors.

### 4. Evaluation
- **Regression:** R² (explained variance), MAE (average absolute error in score points), RMSE (penalizes large errors).
- **Classification:** accuracy and macro-averaged F1 across categories.
- Example results on the bundled dataset (your run may vary slightly):
  - Best regression (Linear Regression): **R² ≈ 0.72**, **MAE ≈ 3.8**, **RMSE ≈ 4.8**
  - Classification accuracy: **~79%** (Logistic Regression on test set)

### 5. Inference and recommendations
- User inputs are assembled into a single-row DataFrame and passed through the saved pipeline.
- Predicted score and category are returned to the UI.
- Recommendations apply transparent rules (e.g., low study hours → suggest increasing study time; low attendance → prioritize attendance improvement).

### 6. Deployment interface
- **Streamlit** (`app.py`) loads data, models, and metrics, and renders Plotly charts for all visualizations.

---

## Tech stack

| Layer | Technology | Role |
|-------|------------|------|
| Language | Python 3.10+ | Core development |
| Data handling | pandas, NumPy | Loading, transformation, analysis |
| Machine learning | scikit-learn | Preprocessing, models, metrics, train/test split |
| Visualization | Plotly, Matplotlib, Seaborn | Interactive and static charts |
| Web UI | Streamlit | Dashboard, forms, tabs |
| Model storage | joblib | Serialize trained pipelines and metrics |

**Dependencies** are listed in `requirements.txt`.

---

## Setup and steps to run

### Prerequisites
- Python 3.10 or newer installed
- Git (optional, for cloning the repository)
- Terminal: PowerShell (Windows) or bash (macOS/Linux)

### Step 1: Open the project folder

```powershell
cd C:\Users\DhanyaSri\Downloads\Round2
```

Adjust the path if your clone is located elsewhere.

### Step 2: Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv venv
.\venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Generate the dataset

```bash
python scripts/generate_data.py
```

This creates `data/students.csv` with 1,000 records. Run again only if you want a fresh synthetic dataset.

### Step 5: Train machine learning models

```bash
python -m src.train
```

This trains all regression and classification models, writes `.joblib` files to `models/`, and saves `models/metrics.json`. Required before using predictions in the dashboard (or use **Train / Retrain models** in the app sidebar).

### Step 6: Launch the dashboard

```bash
streamlit run app.py
```

Your browser should open automatically. If not, open the URL shown in the terminal (typically **http://localhost:8501**).

### Step 7: Use the application
1. **Overview** — Review high-level statistics and distributions.  
2. **Dataset & EDA** — Explore correlations and relationships.  
3. **Predict** — Enter student details and click **Predict performance**.  
4. **Compare** — Analyze groups or two specific students.  
5. **Feature importance** — Inspect key predictors.  
6. **Model accuracy** — View training metrics for all models.  

To retrain without the terminal, click **Train / Retrain models** in the sidebar.

### Troubleshooting

| Issue | Solution |
|-------|----------|
| `Model not found` on predict | Run `python -m src.train` or use the sidebar train button |
| `students.csv` missing | Run `python scripts/generate_data.py` |
| Port already in use | Run `streamlit run app.py --server.port 8502` |
| Package errors | Ensure the virtual environment is activated, then reinstall requirements |

### Using your own data (optional)
Replace `data/students.csv` with anonymized institutional data that includes the same column names and types, then rerun **Step 4** (if regenerating) and **Step 5** to retrain models.

---

## Submission notes (Round 2 assignment)

For assignment delivery:
1. Push this project to a **public GitHub** repository with this README.
2. Record a **Loom** video covering: self-introduction, problem explanation, methodology summary, and a live demo of the dashboard (EDA, training, prediction, recommendations, comparisons).
3. Ensure reviewers can reproduce the app using the setup steps above.

---

## Author and license

Built as a practical ML assignment project demonstrating prediction, visualization, and decision-support for education. Dataset is synthetic for demonstration; replace with real anonymized data only where permitted by your institution’s data policy.
