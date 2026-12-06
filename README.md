
# Bank Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange)
![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-green)

## Project Overview

Customer churn is a major challenge in the banking industry. When customers leave a financial institution, banks lose potential revenue, customer relationships, and future business opportunities.

This project applies supervised and unsupervised machine learning techniques to predict bank customer churn and identify customer segments based on financial characteristics, demographics, and banking behavior.

The project combines predictive modeling with customer segmentation to demonstrate how financial institutions can use data analytics to better understand customer behavior and develop targeted retention strategies.

## Project Objectives

- Identify customer characteristics associated with bank customer churn.
- Predict whether a customer is likely to leave the bank.
- Implement and compare multiple machine learning classification models.
- Evaluate different model configurations using cross-validation.
- Segment customers using K-Means clustering.
- Identify customer groups with higher churn rates.
- Explore practical business applications within the banking industry.

## Dataset

The project uses a bank customer churn dataset containing 10,000 customer records.

The dataset includes the following customer attributes:

| Feature | Description |
|---|---|
| CreditScore | Customer credit score |
| Geography | Customer country of residence |
| Gender | Customer gender |
| Age | Customer age |
| Tenure | Number of years with the bank |
| Balance | Customer account balance |
| NumOfProducts | Number of banking products used |
| HasCrCard | Whether the customer has a credit card |
| IsActiveMember | Whether the customer is an active member |
| EstimatedSalary | Estimated annual salary |
| Exited | Whether the customer left the bank |

The target variable is `Exited`:

- `0` — Customer stayed with the bank.
- `1` — Customer left the bank.

Approximately 20.37% of customers in the dataset left the bank, creating a class imbalance that was considered during model evaluation.

## Technologies and Libraries

- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- GitHub

## Project Methodology

### 1. Exploratory Data Analysis

Exploratory data analysis was performed to understand customer characteristics and identify patterns associated with churn.

Visualizations include:

- Customer churn distribution
- Customer age and churn
- Account balance and churn
- Number of banking products and churn
- Customer activity and churn
- Correlation heatmap

### 2. Data Preprocessing

The dataset was prepared for machine learning through the following steps:

- Removing unnecessary customer identifiers
- Checking for missing values and duplicate records
- Encoding categorical variables using one-hot encoding
- Separating independent features from the target variable
- Splitting the dataset into 80% training and 20% testing data
- Applying stratified sampling
- Standardizing features using StandardScaler where appropriate

The final classification dataset consisted of 8,000 training records and 2,000 testing records.

### 3. Supervised Machine Learning

Two classification algorithms were implemented:

**Logistic Regression**

Logistic Regression was used as a baseline classification model to estimate the probability of customer churn.

**Random Forest**

Random Forest was implemented to capture more complex and nonlinear relationships between customer characteristics and churn by combining multiple decision trees.

Both models were evaluated using accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrices.

## Classification Results

| Evaluation Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 80.80% | **86.45%** |
| Precision | 58.91% | **78.33%** |
| Recall | 18.67% | **46.19%** |
| F1-Score | 0.2836 | **0.5811** |
| ROC-AUC | 0.7748 | **0.8526** |

Random Forest outperformed Logistic Regression across all five evaluation metrics on the testing dataset.

Random Forest correctly identified 188 customers who left the bank, compared to 76 customers identified by Logistic Regression.

Although Random Forest demonstrated stronger predictive performance, its recall indicates that there is still room for improvement in identifying customers at risk of leaving.

### Model Variations and Cross-Validation

Seven classification model configurations were evaluated using five-fold stratified cross-validation.

| Model Configuration | Accuracy | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression - Default | 0.8105 | 0.2141 | 0.3148 | 0.7628 |
| Logistic Regression - C=0.1 | 0.8096 | 0.2092 | 0.3088 | 0.7629 |
| Logistic Regression - Balanced | 0.7079 | 0.6847 | 0.4884 | 0.7662 |
| Random Forest - 100 Trees | 0.8591 | 0.4503 | 0.5656 | 0.8504 |
| Random Forest - 200 Trees | 0.8591 | 0.4528 | 0.5670 | 0.8517 |
| Random Forest - Max Depth 10 | 0.8612 | 0.4380 | 0.5625 | 0.8596 |
| Random Forest - Balanced | 0.8574 | 0.4325 | 0.5522 | 0.8490 |

Random Forest with a maximum depth of 10 achieved the highest cross-validation ROC-AUC score of 0.8596.

Balanced Logistic Regression achieved the highest recall of 68.47%, demonstrating the trade-off between identifying more customers at risk of churn and maintaining classification accuracy.

### Feature Importance

Random Forest feature importance was used to identify the customer characteristics that contributed most to the model's predictions.

The five highest-ranked features were:

1. Age
2. Estimated Salary
3. Credit Score
4. Account Balance
5. Number of Banking Products

Age was the highest-ranked feature in the Random Forest model. Feature importance reflects contributions to model predictions and does not establish causation.

## Unsupervised Machine Learning

### K-Means Clustering

K-Means clustering was implemented to identify customer segments based on similarities in financial characteristics and banking behavior.

Clustering configurations ranging from 2 to 10 clusters were evaluated using:

- Elbow Method
- Silhouette Score
- Customer Cluster Profiles
- Principal Component Analysis (PCA)

Six clusters were selected because this configuration achieved the highest silhouette score of 0.1645 among the configurations tested.

The relatively low silhouette score indicates that some customer segments overlap and are not strongly separated.

### Customer Segmentation Results

| Cluster | Number of Customers | Churn Rate |
|---|---:|---:|
| Cluster 0 | 2,505 | 12.61% |
| Cluster 1 | 1,728 | 16.44% |
| Cluster 2 | 961 | 32.05% |
| Cluster 3 | 1,979 | 32.44% |
| Cluster 4 | 1,725 | 8.17% |
| Cluster 5 | 1,102 | 31.40% |

Clusters 2, 3, and 5 demonstrated churn rates above 30%, significantly higher than the dataset's average churn rate of 20.37%.

Cluster 3 had the highest churn rate at 32.44%, while Cluster 4 had the lowest churn rate at 8.17%.

These findings demonstrate how customer segmentation can complement classification models by identifying groups of customers with different levels of churn risk.

## Key Findings

- Random Forest demonstrated stronger classification performance than Logistic Regression.
- Age was the highest-ranked feature in the Random Forest model.
- Customer activity was associated with customer retention.
- Customers with two banking products had the lowest observed churn rate among product groups.
- Six customer segments were identified through K-Means clustering.
- Three customer segments had churn rates exceeding 30%.
- Classification accuracy alone is insufficient when evaluating an imbalanced churn dataset.

## Business Applications

Financial institutions can potentially use the techniques demonstrated in this project to:

- Identify customers who may be at risk of leaving.
- Develop targeted customer retention campaigns.
- Improve customer engagement strategies.
- Identify customer segments requiring additional attention.
- Personalize banking services based on customer needs.
- Support data-driven business decisions.

Combining classification and clustering allows financial institutions to understand both individual customer churn risk and broader customer behavior patterns.

## Limitations and Future Improvements

Although the models produced useful results, several limitations remain:

- The dataset contains an imbalance between customers who stayed and customers who left.
- Random Forest failed to identify more than half of the customers who actually left in the testing dataset.
- The relatively low silhouette score indicates overlap between customer segments.
- The dataset does not include customer satisfaction, transaction history, or reasons for leaving.

Future improvements could include:

- Additional feature engineering
- Hyperparameter optimization
- SMOTE or other class imbalance techniques
- Classification threshold adjustments
- Additional algorithms such as XGBoost
- Alternative clustering algorithms
- Additional customer behavioral and transactional data
- Fairness evaluation and model monitoring

## Repository Structure

```text
bank-customer-churn-prediction/
├── Bank_Customer_Churn_Prediction.ipynb
├── Churn_Modelling.csv
└── README.md
```

## How to Run the Project

1. Open the Jupyter notebook included in this repository.
2. Select the Open in Colab option.
3. Upload the `Churn_Modelling.csv` dataset into the Colab session.
4. Select Runtime > Run all.
5. Review the generated visualizations, model evaluation results, and customer segmentation analysis.

[Open Project in Google Colab](https://colab.research.google.com/github/samirmelgar7/bank-customer-churn-prediction/blob/main/Bank_Customer_Churn_Prediction.ipynb)

## Conclusion

This project demonstrates how supervised and unsupervised machine learning can be applied to customer churn analysis within the banking industry.

Random Forest achieved a testing accuracy of 86.45% and a ROC-AUC score of 0.8526, while K-Means clustering identified six customer segments with varying levels of churn risk.

By combining predictive modeling, exploratory data analysis, and customer segmentation, this project highlights the potential of machine learning to support customer retention and data-driven decision-making within financial institutions.

## Author

**Samir Melgar**

- University of Rhode Island
- Computer Science
- Minor in Business Analytics and Intelligence
- CSC 310 — Machine Learning Project

GitHub: [samirmelgar7](https://github.com/samirmelgar7)

---

*Developed as an academic machine learning project at the University of Rhode Island.*
