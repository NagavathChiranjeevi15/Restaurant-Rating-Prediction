
# ==========================================
# COGNIFYZ MACHINE LEARNING INTERNSHIP
# TASK 1: PREDICT RESTAURANT RATINGS
# ==========================================

# 1. Import Libraries
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score


# 2. Load Dataset
data = pd.read_csv("Dataset .csv")

print("Dataset Loaded Successfully!")
print("\nDataset Shape:", data.shape)


# 3. Data Cleaning
data["Cuisines"] = data["Cuisines"].fillna("Unknown")

print("\nMissing Values After Cleaning:")
print(data.isnull().sum())


# 4. Select Features and Target
X = data[[
    "City",
    "Cuisines",
    "Average Cost for two",
    "Has Table booking",
    "Has Online delivery",
    "Price range",
    "Votes"
]]

y = data["Aggregate rating"]


# 5. Identify Categorical Features
categorical_features = [
    "City",
    "Cuisines",
    "Has Table booking",
    "Has Online delivery"
]

numerical_features = [
    "Average Cost for two",
    "Price range",
    "Votes"
]


# 6. One-Hot Encoding
X_encoded = pd.get_dummies(
    X,
    columns=categorical_features,
    drop_first=True,
    dtype=int
)

print("\nEncoded Features Shape:", X_encoded.shape)


# 7. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)


# 8. Create and Train Model
model = LinearRegression()

model.fit(X_train, y_train)

print("\nModel Training Completed!")


# 9. Predict Restaurant Ratings
y_pred = model.predict(X_test)

print("\nPredicted Ratings:")
print(y_pred[:10])


# 10. Model Evaluation
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("Mean Absolute Error:", mae)
print("R2 Score:", r2)


# 11. Improved Feature Importance
X_test_original = X.loc[X_test.index].copy()

baseline_mae = mean_absolute_error(y_test, y_pred)

importance_results = []

for feature in X.columns:

    shuffled_X = X_test_original.copy()

    shuffled_X[feature] = (
        shuffled_X[feature]
        .sample(frac=1, random_state=42)
        .to_numpy()
    )

    shuffled_encoded = pd.get_dummies(
        shuffled_X,
        columns=categorical_features,
        drop_first=False,
        dtype=int
    )

    shuffled_encoded = shuffled_encoded.reindex(
        columns=X_train.columns,
        fill_value=0
    )

    shuffled_pred = model.predict(shuffled_encoded)

    shuffled_mae = mean_absolute_error(
        y_test,
        shuffled_pred
    )

    importance = shuffled_mae - baseline_mae

    importance_results.append({
        "Feature": feature,
        "Importance": importance
    })


importance_df = pd.DataFrame(importance_results)

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nImproved Feature Importance:")
print(importance_df)

print("\nTASK 1 COMPLETED!")
