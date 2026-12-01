<div align="center">

# 🛒 E-Commerce Customer Behaviour Analysis & Churn Prediction

**An end-to-end Data Analytics, Machine Learning and Generative AI dashboard.**

[![Live App](https://img.shields.io/badge/🚀_Live_App-Streamlit-FF4B4B?style=for-the-badge)](https://ecommercechurndashboard.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Gemini](https://img.shields.io/badge/Google_Gemini-GenAI-4285F4?style=for-the-badge&logo=googlegemini&logoColor=white)](https://ai.google.dev/)

### 👉 [**Open the live dashboard**](https://ecommercechurndashboard.streamlit.app/) 👈

<sub>The app runs on Streamlit Community Cloud and may take a few seconds to wake up if it has been idle.</sub>

</div>

---

## 📌 Overview

This application analyses e-commerce transaction data to uncover customer behaviour patterns and predict churn with multiple machine learning models. It is enhanced with **Google Gemini AI**, which turns the results into plain-English business insights and retention recommendations.

| | |
|---|---|
| 🧾 **Transactions analysed** | 250,000 |
| 👥 **Unique customers** | 49,673 |
| 📉 **Churn rate** | ~20% |
| 🧮 **Engineered features** | 15 per customer |
| 🤖 **Models benchmarked** | 5 |
| 📊 **Interactive visualisations** | 14+ |

---

## ✨ Features

| Module | What it does |
|---|---|
| **Data Preprocessing** | Deduplication, missing-value handling, encoding and scaling |
| **Feature Engineering** | Customer-level CLV approximation, recency, tenure, return rate, purchase diversity |
| **Exploratory Data Analysis** | 14+ interactive Plotly charts across demographics, purchase behaviour and churn |
| **5 ML Models** | Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost |
| **Model Evaluation** | Accuracy, Precision, Recall, F1 and ROC-AUC with visual comparisons |
| **Explainability** | Confusion matrices, ROC curves, feature importance and SHAP values |
| **Gemini AI Insights** | Automated EDA summaries, churn explanations, retention recommendations and natural-language Q&A |
| **Interactive Prediction** | Real-time churn-risk gauge for a custom customer profile |

---

## 🧭 App Walkthrough

The sidebar has seven pages:

1. 🏠 **Home**: project summary and key metrics
2. 📋 **Dataset Overview**: structure, data types and quality checks
3. 📊 **Exploratory Data Analysis**: demographics, purchase behaviour and churn analysis
4. 🤖 **Churn Prediction**: train the models and score a custom customer
5. 📈 **Model Performance**: side-by-side comparison of all 5 models
6. 💡 **AI Business Insights**: Gemini-generated EDA summary, churn explanation and a Q&A box
7. 🎯 **Recommendations**: AI-generated retention strategy

<!--
📸 Add screenshots here for a big visual upgrade, e.g.:
![Dashboard](assets/dashboard.png)
-->

---

## 🛠️ Tech Stack

| Area | Tools |
|---|---|
| **Language** | Python |
| **Data** | Pandas, NumPy |
| **Machine Learning** | scikit-learn, XGBoost, SHAP, joblib |
| **Visualisation** | Plotly, Matplotlib, Seaborn |
| **App framework** | Streamlit |
| **Generative AI** | Google Gemini API (`google-genai`) |
| **Deployment** | Streamlit Community Cloud |

---

## 🚀 Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/TanushxD/ecommerce_churn_dashboard.git
cd ecommerce_churn_dashboard

# 2. Install dependencies (Python 3.11+ recommended)
pip install -r requirements.txt

# 3. Add your Gemini API key (optional, only needed for the AI features)
#    macOS / Linux:
export GEMINI_API_KEY="your_key_here"
#    Windows PowerShell:
$env:GEMINI_API_KEY="your_key_here"

# 4. Launch the app
streamlit run app.py
```

Then open **http://localhost:8501**.

> 💡 You can also put the key in a `.env` file as `GEMINI_API_KEY=your_key_here`. Never commit your real key to GitHub.

---

## ☁️ Deploy Your Own Copy

1. Fork this repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **Create app**.
3. Select your fork, branch `master` and main file `app.py`.
4. Under **Advanced settings**, choose Python 3.11 or 3.12 and add this under **Secrets**:
   ```toml
   GEMINI_API_KEY = "your_key_here"
   ```
5. Click **Deploy**.

---

## 🤖 Model Details

| Model | Type |
|---|---|
| Logistic Regression | Linear classifier |
| Decision Tree | Tree-based |
| Random Forest | Bagging ensemble |
| Gradient Boosting | Boosting ensemble |
| XGBoost | Optimised boosting |

Data is split 80/20 (stratified), all models are evaluated on the same test set, and the best model is selected by **ROC-AUC** and saved to `models/best_model.joblib`.

---

## 🧠 GenAI Integration

Uses Google Gemini (`gemini-2.0-flash`) to:

- Generate automated EDA summaries
- Explain likely churn drivers from feature importances
- Produce actionable retention recommendations
- Answer natural-language questions about the dataset

The AI features need a `GEMINI_API_KEY`. Without one, the rest of the dashboard still works.

---

## 📁 Project Structure

```
├── app.py                      # Main Streamlit application
├── requirements.txt            # Python dependencies
├── .streamlit/config.toml      # Streamlit server settings
├── data/
│   └── ecommerce_data.csv      # Dataset
├── models/
│   └── best_model.joblib       # Trained best model
├── utils/
│   ├── preprocessing.py        # Data cleaning & encoding
│   ├── feature_engineering.py  # Customer-level feature creation
│   ├── model_training.py       # Model training & saving
│   ├── evaluation.py           # Metrics & visualisation
│   ├── visualization.py        # EDA plots
│   └── gemini_utils.py         # Gemini AI integration
└── README.md
```

---

## ⚠️ Dataset Note

The dataset is **synthetic** and was built for learning and demonstration. Model scores on it do not reflect real-world churn performance. The pipeline is designed to work with real transaction data: swap in your own CSV with the same columns and retrain.

---

## 👤 Author

**Namala Tanush**
Final-year B.Tech (AI & ML) · Aspiring Data Analyst

[![GitHub](https://img.shields.io/badge/GitHub-TanushxD-181717?style=flat&logo=github)](https://github.com/TanushxD)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Namala_Tanush-0A66C2?style=flat&logo=linkedin)](https://www.linkedin.com/in/namala-tanush-294416328/)

⭐ If you found this project useful, consider giving it a star!
