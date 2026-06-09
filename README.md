Project Structure:
customer-churn-prediction/
│
├── data/
│   ├── customer_data.csv
│   └── processed_customer_data.csv
│
├── notebooks/
│   └── churn_analysis.ipynb
│
├── sql/
│   ├── schema.sql
│   ├── etl_pipeline.sql
│   └── rfm_analysis.sql
│
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── predict.py
│   └── utils.py
│
├── dashboard/
│   └── Churn_Dashboard.pbix
│
├── models/
│   └── random_forest.pkl
│
├── requirements.txt
├── README.md
└── main.py
**1. Data Preprocessing**
 import pandas as pd
from sklearn.preprocessing import LabelEncoder

def preprocess_data(file_path):
    df = pd.read_csv(file_path)
    df.drop_duplicates(inplace=True)
    df.fillna(df.median(numeric_only=True), inplace=True)
    cat_cols = df.select_dtypes(include='object').columns
    le = LabelEncoder()
    for col in cat_cols:
        df[col] = le.fit_transform(df[col].astype(str))
    return df
**2. Feature Engineering**
    import pandas as pd
def create_features(df):
    df['AvgMonthlySpend'] = (
        df['TotalCharges'] /
        (df['Tenure'] + 1)
    )
    df['ServiceCount'] = (
        df['PhoneService'] +
        df['InternetService'] +
        df['StreamingTV']
    )
    return df
**3. Train Churn Prediction Model**
  import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, recall_score

from data_preprocessing import preprocess_data
from feature_engineering import create_features

df = preprocess_data("data/customer_data.csv")

df = create_features(df)

X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    random_state=42
)

model.fit(X_train, y_train)

pred = model.predict(X_test)
prob = model.predict_proba(X_test)[:,1]

auc = roc_auc_score(y_test, prob)
recall = recall_score(y_test, pred)

print(f"AUC Score: {auc:.3f}")
print(f"Recall: {recall:.3f}")

joblib.dump(model, "models/random_forest.pkl")
**4. Churn Prediction Script**
import pandas as pd
import joblib

model = joblib.load("models/random_forest.pkl")

new_data = pd.read_csv("data/new_customers.csv")

scores = model.predict_proba(new_data)[:,1]

new_data["Churn_Probability"] = scores

new_data.to_csv(
    "data/churn_predictions.csv",
    index=False
)

print("Predictions generated successfully.")
**5. SQL ETL Pipeline**
CREATE TABLE customer_data (
    CustomerID VARCHAR(50),
    Gender VARCHAR(20),
    Tenure INT,
    MonthlyCharges FLOAT,
    TotalCharges FLOAT,
    Churn INT
);
**sql/etl_pipeline.sql**
CREATE TABLE customer_cleaned AS

SELECT DISTINCT
       CustomerID,
       Gender,
       COALESCE(Tenure,0) AS Tenure,
       MonthlyCharges,
       TotalCharges,
       Churn
FROM customer_data;
**6. RFM Segmentation SQL
sql/rfm_analysis.sql**
WITH rfm AS
(
SELECT
CustomerID,

MAX(TransactionDate) AS Recency,

COUNT(OrderID) AS Frequency,

SUM(Amount) AS Monetary

FROM transactions

GROUP BY CustomerID
)

SELECT *
FROM rfm;
**7. Main Pipeline
main.py**
import subprocess

print("Training model...")

subprocess.run(
    ["python", "src/train_model.py"]
)

print("Generating churn predictions...")

subprocess.run(
    ["python", "src/predict.py"]
)

print("Pipeline completed.")
**8. Requirements
requirements.txt
**
pandas
numpy
scikit-learn
matplotlib
seaborn
joblib
jupyter
