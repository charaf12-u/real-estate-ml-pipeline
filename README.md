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

---

## 🎯 Executive Summary

> An end-to-end Machine Learning ecosystem built to automate real estate analysis. From database ingestion to advanced modeling and automated reporting, this pipeline minimizes manual intervention while maximizing predictive accuracy.

### 🧠 Core Predictive Tasks

| Task | Objective | Target Variable | Algorithms Used | Key Metrics |
| :--- | :--- | :--- | :--- | :--- |
| **Regression** | Predict continuous property values | `price` | Linear Regression, Random Forest | MAE, RMSE, R² |
| **Classification** | Identify high-end luxury assets | `luxury_flag` | Logistic Regression, Random Forest | Accuracy, F1-Score, ROC-AUC |

---

## ⚙️ Pipeline Architecture

The workflow is completely automated and structured into 5 sequential stages:

**1. Data Integration (PostgreSQL)**
Data is dynamically fetched from the `ml_schema` database using **SQLAlchemy**, ensuring the models always train on the most recent property data.

**2. Cleaning & Smart Imputation**
*   Eliminates anomalies (e.g., properties > 1000 m²).
*   Imputes missing geographical coordinates using localized **Grouped Medians** (by city and district).

**3. Advanced Feature Engineering**
*   Generates composite metrics: `rooms_density`, `surface_per_room`.
*   Computes spatial relationships: **Geodesic distance** to Casablanca's city center.

**4. Model Training & Optimization**
*   Addresses class imbalances in luxury properties using **SMOTE**.
*   Applies `StandardScaler` and `OneHotEncoder` before fitting optimized models.

**5. Automated Insights Generation**
Automatically compiles a formatted `.docx` report summarizing model performances, regression errors, classification matrices, and global feature importance.

---

## 📂 Project Structure

<details>
<summary><b>Click to expand the repository tree</b></summary>
<br>

```text
machine_learning_pipeline/
├── asset/              # Project visual assets (Logo)
├── config/             # Environment & PostgreSQL credentials
├── data/               # Local CSV dataset snapshots
├── docs/               # Auto-generated .docx ML reports
├── Finalmodels/        # Serialized models ready for deployment (.pkl)
├── logs/               # Execution trace logs
├── models/             # ML training algorithms
├── notebooks/          # Exploratory Data Analysis (EDA)
├── src/                # Core ML modules (Cleaning, SMOTE, Scaling)
├── main.py             # Main execution orchestrator
├── requirment.txt      # Python dependencies
└── .gitignore          # Version control ignore rules
```
</details>

---

## 🚀 Setup & Execution

**1. Clone the repository**
```bash
git clone <repository_url>
cd machine_learning_pipeline
```

**2. Configure the Environment**
Create a `.env` file in the root directory to link your database:
```ini
DB_USER=your_user
DB_PASSWORD=your_password
DB_HOST=localhost
DB_PORT=5432
DB_NAME=your_database
```

**3. Install Dependencies**
```bash
pip install -r requirment.txt
```

**4. Launch the Pipeline**
Execute the orchestrator to run the full workflow from data extraction to report generation:
```bash
python main.py
```

<br>

<div align="center">
  <i>Developed with precision for advanced predictive analytics.</i>
</div>
