# AI Job Salary Prediction Using Machine Learning

An end-to-end Machine Learning project that predicts job salaries using
job-related, experience, education, company, location, work-arrangement,
and technical-skill information.

The project uses a trained **Gradient Boosting Regressor** model and an
interactive **Streamlit** web application to estimate salaries from
user-provided job details.

------------------------------------------------------------------------

## Project Overview

Salary levels vary based on several factors, including job title,
professional experience, education, company characteristics, location,
employment type, and technical skills.

This project uses historical job-related data to learn patterns between
these factors and salary. Multiple regression algorithms were
experimented with, evaluated, and compared before selecting a model for
the application.

The goal is to demonstrate an end-to-end Machine Learning workflow, from
model development and evaluation to an interactive application and cloud
deployment.

## Key Features

-   Predict an estimated salary using a trained Machine Learning
    pipeline.
-   Interactive web interface built with Streamlit.
-   Capture job title, employment type, experience, and education
    details.
-   Include company, industry, and location information.
-   Account for remote-work ratio and benefits score.
-   Select relevant technical skills.
-   Automatically calculate engineered features required by the model.
-   Display the estimated salary and allow users to review submitted
    inputs.

## Machine Learning Workflow

1.  Data collection and preparation.
2.  Data cleaning and preprocessing.
3.  Exploratory Data Analysis (EDA).
4.  Feature engineering.
5.  Numerical and categorical feature preprocessing.
6.  Training multiple regression algorithms.
7.  Hyperparameter tuning and cross-validation.
8.  Model evaluation and comparison.
9.  Saving the selected model pipeline.
10. Building the Streamlit application.
11. Deployment using Streamlit Community Cloud.

## Models Experimented With

The following regression algorithms were evaluated:

-   Linear Regression
-   Ridge Regression
-   Lasso Regression
-   Elastic Net
-   K-Nearest Neighbors (KNN) Regressor
-   Decision Tree Regressor
-   Random Forest Regressor
-   Gradient Boosting Regressor
-   Support Vector Regression (SVR)

### Selected Model: Gradient Boosting Regressor

Gradient Boosting was selected based on its cross-validation performance
and competitive test-set results.

## Model Performance

The following results were recorded during model evaluation:

  Metric                     Result
  ----------------------- ---------
  Cross-validation RMSE      20,308
  Test RMSE                  20,215
  Test MAE                   14,697
  Test R² Score             0.88795

**Metric explanations:**

-   **R² Score:** Indicates how much of the variation in the target
    variable is explained by the model.
-   **MAE (Mean Absolute Error):** The average absolute difference
    between actual and predicted values.
-   **RMSE (Root Mean Squared Error):** Measures prediction error while
    penalizing larger errors more heavily.

These are recorded evaluation results. Performance on new data may
differ. The currency and unit of the target should be interpreted
according to the original dataset.

## Input Features

The application collects information from several groups.

### Job Information

-   Job title
-   Employment type
-   Industry
-   Job description length
-   Posting month
-   Days to application deadline

### Experience and Education

-   Experience level
-   Years of experience
-   Education required

### Company and Location

-   Company name
-   Company size
-   Company location
-   Employee residence

### Work Arrangement and Benefits

-   Remote-work ratio
-   Benefits score

### Technical Skills

The model includes skill indicators for:

-   AWS
-   Azure
-   Computer Vision
-   Data Visualization
-   Deep Learning
-   Docker
-   Google Cloud Platform (GCP)
-   Git
-   Hadoop
-   Java
-   Kubernetes
-   Linux
-   MLOps
-   Mathematics
-   Natural Language Processing (NLP)
-   PyTorch
-   Python
-   R
-   SQL
-   Scala
-   Spark
-   Statistics
-   Tableau
-   TensorFlow

The application also derives additional features, including total
selected skills, squared years of experience, and skills per year of
experience.

## Technology Stack

  Category               Technologies
  ---------------------- -----------------------------
  Programming Language   Python
  Data Processing        Pandas, NumPy
  Machine Learning       Scikit-learn
  Selected Algorithm     Gradient Boosting Regressor
  Experiment Tracking    MLflow
  Model Serialization    Joblib / Pickle
  Web Application        Streamlit
  Version Control        Git, GitHub
  Deployment             Streamlit Community Cloud

## Repository Structure

``` text
AI-Job-Salary-Prediction/
│
├── app.py
│   └── Streamlit application
│
├── model.pkl
│   └── Trained Machine Learning pipeline
│
├── requirements.txt
│   └── Python dependencies
│
├── README.md
│   └── Project documentation
│
└── .gitignore
    └── Files excluded from Git tracking
```

## Installation and Setup

Follow these steps to run the application locally.

### 1. Clone the Repository

Replace `YOUR_USERNAME` with your GitHub username.

``` bash
git clone https://github.com/YOUR_USERNAME/AI-Job-Salary-Prediction.git
```

### 2. Navigate to the Project Folder

``` bash
cd AI-Job-Salary-Prediction
```

### 3. Create a Virtual Environment

``` bash
python -m venv venv
```

### 4. Activate the Environment

**Windows PowerShell:**

``` powershell
venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

``` cmd
venv\Scripts\activate.bat
```

**Linux / macOS:**

``` bash
source venv/bin/activate
```

### 5. Install Dependencies

``` bash
pip install -r requirements.txt
```

### 6. Run the Application

``` bash
streamlit run app.py
```

Open the local URL shown in the terminal. By default, Streamlit usually
uses:

``` text
http://localhost:8501
```

## How to Use the Application

1.  Open the application in your browser.
2.  Enter the job title and employment details.
3.  Select the experience level and enter years of experience.
4.  Choose the required education level.
5.  Enter company, industry, and location information.
6.  Select the relevant technical skills.
7.  Complete the remaining job-related fields.
8.  Click **Estimate Salary**.
9.  Review the estimated salary and the submitted input values.

------------------------------------------------------------------------

*Developed as a practical Data Science and Machine Learning project,
covering model experimentation, evaluation, and deployment.*
