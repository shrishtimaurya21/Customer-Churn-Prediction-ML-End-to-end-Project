import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns 

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df=pd.read_csv("customer_churn_dataset-testing-master.csv")
df1=pd.read_csv("customer_churn_dataset-training-master.csv")
print(df1.head())
print(df1.info())
print(df.head())
print(df.info())

df.drop(['customerID'], axis=1, inplace=True)

print(df.isnull().sum())

sns.countplot(x='Churn', data=df)
plt.title('Churn Distribution')
plt.show()

sns.boxplot(x='Churn', y='Tenure', data=df)
plt.title('Tenure vs Churn')
plt.show()

cat_cols= ['Gender', 'Subscription Type', 'Contract Length']

le=LabelEncoder()
for col in cat_cols:
    df[col]=le.fit_transform(df[col])

x=df.drop('churn', axis=1)
y=df['churn']

scaler= StandardScaler()
x_scaled= scaler.fit_transform(x)

x_train,x_test,y_train,y_test=train_test_split(x_scaled,y,test_size=0.2, random_state=42, stratify=y)

log_model=LogisticRegression(max_iter=1000)
log_model.fit(x_train,y_train)
y_pred_log=log_model.predict(x_test)
print("Logistic Regression Accuracy:", accuracy_score(y_test, y_pred_log))
print(classification_report(y_test,y_pred_log))

rf_model=RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42)
rf_model.fit(x_train, y_train)
y_pred_rf=rf_model.predict(x_test)
print("Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf))
print(classification_report(y_test,y_pred_rf))

cm=confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix - Random Forest')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

feature_importance=pd.Series(rf_model.feature_importances_, index=x.columns).sort_values(ascending=False)

plt.figure(figsize=(8,5))
feature_importance.head(10).plot(kind='barh')
plt.title('Top 10 Feature Importances')
plt.show()