# Restaurant Rating Prediction

## 1. Project Overview
This project is developed as part of the Cognifyz Technologies Machine Learning Internship.

The main objective is to predict restaurant aggregate ratings using Machine Learning techniques.

## 2. Dataset Information
- Dataset: Restaurant Dataset
- Total Records: 9,551
- Total Columns: 21
- Target Variable: Aggregate rating

## 3. Technologies Used
- Python
- Pandas
- Scikit-learn

## 4. Machine Learning Algorithm
Linear Regression

## 5. Data Preprocessing
- Handled missing values in the Cuisines column.
- Selected relevant input features.
- Applied One-Hot Encoding to categorical features.
- Split the dataset into training and testing data.

## 6. Model Evaluation
- Mean Absolute Error (MAE): 0.9822
- R² Score: 0.3661

## 7. Feature Importance
The model showed that City, Has Online delivery, Cuisines, and Price range were among the more influential features.

## 8. Conclusion
A Linear Regression model was developed to predict restaurant ratings. The model was evaluated using MAE and R² score. The results provide a baseline for further model improvement.