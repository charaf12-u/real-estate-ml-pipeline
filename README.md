<div align="center">
  <img src="asset/logo.png" alt="Project Logo" width="220" />
  <br/>
  
  <a href="https://git.io/typing-svg">
    <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&size=26&pause=1000&color=007ACC&center=true&vCenter=true&width=600&lines=Intelligent+Real+Estate+Analytics;End-to-End+Machine+Learning+Pipeline;Automated+Insights+%26+Reporting" alt="Typing SVG" />
  </a>
</div>

<p align="center">
  A state-of-the-art Machine Learning pipeline designed to extract real estate data, perform advanced feature engineering, predict property values, and classify luxury assets using robust predictive models.
</p>

<div align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/scikit_learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="Scikit-Learn" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas" />
  <img src="https://img.shields.io/badge/PostgreSQL-316192?style=for-the-badge&logo=postgresql&logoColor=white" alt="PostgreSQL" />
</div>

<br>

## Overview

This project implements a complete, automated data science workflow. It handles everything from database connections to data cleaning, modeling, and automated report generation. It focuses on two main predictive tasks:

1. **Price Regression**: Predicting the continuous price of real estate properties using Linear Regression and Random Forest Regressors.
2. **Luxury Classification**: Identifying high-end, luxury properties using SMOTE for class balancing, followed by Logistic Regression and Random Forest Classifiers.

## Pipeline Architecture

- **Data Integration**: Connects dynamically to a PostgreSQL database (`ml_schema`) using SQLAlchemy to fetch the latest property data.
- **Data Cleaning & Imputation**: Eliminates duplicates and anomalous data (e.g., surfaces > 1000 m²). Employs grouped median strategies to impute missing geographical coordinates intelligently.
- **Feature Engineering**: Derives new composite features such as `rooms_density`, `surface_per_room`, and calculates geodesic distance to the city center.
- **Model Training**: Standardizes features, encodes categorical variables, and trains optimized models.
- **Automated Reporting**: Generates a formatted `.docx` report summarizing evaluation metrics (MAE, RMSE, F1-Score, ROC-AUC) and feature importance.

## Directory Structure

```text
machine_learning_pipeline/
├── asset/              # Project assets (Logo)
├── config/             # Database connection and environment config
├── data/               # Local CSV snapshots of the database
├── docs/               # Auto-generated Word reports
├── Finalmodels/        # Serialized trained models (.pkl)
├── logs/               # Execution logs
├── models/             # Training scripts (Regression & Classification)
├── notebooks/          # Exploratory Data Analysis (EDA)
├── src/                # Core modules (Cleaning, Encoding, SMOTE, etc.)
├── main.py             # Main execution orchestrator
├── requirment.txt      # Project dependencies
└── .gitignore          # Version control ignore rules
```

## Setup & Execution

**1. Clone the repository and navigate to the folder:**
```bash
git clone <repository_url>
cd machine_learning_pipeline
```

**2. Configure the environment:**
Create a `.env` file in the root directory with your PostgreSQL credentials:
```env
DB_USER=your_user
DB_PASSWORD=your_password
DB_HOST=localhost
DB_PORT=5432
DB_NAME=your_database
```

**3. Install dependencies:**
```bash
pip install -r requirment.txt
```

**4. Run the pipeline:**
```bash
python main.py
```

<br>

<div align="center">
  <i>Developed with precision for advanced predictive analytics.</i>
</div>
