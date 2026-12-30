# 🏥 Patient Length of Stay Prediction

## 📌 Project Overview

The **Patient Length of Stay Prediction** project uses Machine Learning regression algorithms to predict the number of days a patient may need to stay in a hospital based on patient-related and medical attributes.

The project follows an end-to-end Machine Learning workflow, including Exploratory Data Analysis (EDA), data preprocessing, model development, performance evaluation, hyperparameter tuning, and deployment using an interactive Streamlit web application.

## 🎯 Project Objectives

- Analyze hospital patient data to identify important patterns.
- Perform data cleaning and preprocessing.
- Build and compare multiple regression models.
- Evaluate model performance using regression metrics.
- Select and tune the best-performing model.
- Develop an interactive web application for patient stay predictions.

## 📂 Dataset Information

- Dataset file: `Patient_Length_of_Stay.csv`
- Number of records: 10,001 (verify against your actual CSV).
- Original dataset features: 28.
- Target variable: `lengthofstay`.
- Problem type: Supervised Machine Learning – Regression.

The target variable represents the number of days a patient stays in the hospital.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning |
| XGBoost | Gradient boosting |
| Streamlit | Web application |
| Joblib | Model serialization |
| Jupyter Notebook | Model development |

## 🤖 Machine Learning Algorithms

Five regression algorithms are implemented and compared:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. Gradient Boosting Regressor
5. XGBoost Regressor

## 🔄 Project Workflow

1. Dataset collection and loading
2. Exploratory Data Analysis (EDA)
3. Data cleaning and preprocessing
4. Feature preparation
5. Model training
6. Model performance comparison
7. Hyperparameter tuning
8. Final model selection
9. Model saving
10. Streamlit application development

## 📊 Model Evaluation Metrics

The regression models are evaluated using:

- **MAE:** Mean Absolute Error
- **MSE:** Mean Squared Error
- **RMSE:** Root Mean Squared Error
- **R² Score:** Coefficient of Determination

Actual model evaluation results are available in `model_evaluation_results.csv`.

## 🌐 Streamlit Web Application

The project includes an interactive Streamlit application that allows users to enter patient-related information and receive an estimated hospital length of stay.

### Application Features

- Patient information input
- Length of stay prediction
- Interactive user interface
- Dataset overview
- Prediction results

## 📁 Project Structure

```text
Patient-Length-of-Stay-Prediction/
│
├── Patient_Length_of_Stay.csv
├── Patient_Length_of_Stay.ipynb
├── app.py
├── requirements.txt
├── model_evaluation_results.csv
│
├── models/
│   └── best_patient_los_model.pkl
│
├── README.md
└── .gitignore
```

*The model filename and folder contents should match your actual project files.*

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/SivaBanala/Patient-Length-of-Stay-Prediction-project.git
```

### 2. Navigate to the project folder

```bash
cd Patient-Length-of-Stay-Prediction-project
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 🚀 Future Enhancements

- Improve prediction performance through advanced feature engineering.
- Explore additional regression algorithms.
- Add more interactive visualizations.
- Enhance the application interface.
- Deploy the application to a cloud platform.

## 👨‍💻 Author

**Sivanjaneya Banala**

- GitHub: https://github.com/SivaBanala

## ⚠️ Disclaimer

This project is developed for educational and demonstration purposes only. Predictions are estimates and should not be used for actual medical diagnosis, treatment, or clinical decision-making.
