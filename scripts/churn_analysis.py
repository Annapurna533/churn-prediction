import pandas as pd

data = pd.read_csv(r"C:\Users\dell\OneDrive\Desktop\churn-prediction\data\Telco-Customer-Churn.csv")

print(data.head())

print("\nShape of data:", data.shape)

print("\nColumns:")
print(data.columns)

print("\nInfo:")
print(data.info())
print("\nMissing Values:")
print(data.isnull().sum())
data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')
data = data.drop("customerID", axis=1)
import seaborn as sns
import matplotlib.pyplot as plt

sns.countplot(x='Churn', data=data)
plt.title("Churn Distribution")
plt.show()
sns.countplot(x='Contract', hue='Churn', data=data)
plt.title("Churn by Contract Type")
plt.show()
sns.boxplot(x='Churn', y='MonthlyCharges', data=data)
plt.title("Churn vs Monthly Charges")
plt.show()
sns.boxplot(x='Churn', y='tenure', data=data)
plt.title("Churn vs Tenure")
plt.show()
# Convert Yes/No to 1/0
binary_cols = ['Partner','Dependents','PhoneService','PaperlessBilling','Churn']

for col in binary_cols:
    data[col] = data[col].map({'Yes':1, 'No':0})
data = pd.get_dummies(data, drop_first=True)
data = data.dropna()
X = data.drop('Churn', axis=1)
y = data['Churn']
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)
from sklearn.linear_model import LogisticRegression

# Create model
model = LogisticRegression(max_iter=1000)


# Train model
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
from sklearn.ensemble import RandomForestClassifier

# Create model
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)

# Train model
rf_model.fit(X_train, y_train)

# Predict
y_pred_rf = rf_model.predict(X_test)
print("Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_rf))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf))
import pandas as pd

# Get feature importance
importances = rf_model.feature_importances_

feature_names = X.columns

# Create dataframe
feat_imp = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
})

# Sort
feat_imp = feat_imp.sort_values(by='Importance', ascending=False)

# Show top 10
print(feat_imp.head(10))
# Example new customer
new_customer = X_test.iloc[0]

# Predict
prediction = model.predict(new_customer.values.reshape(1, -1))

print("Prediction (0 = Stay, 1 = Churn):", prediction)


