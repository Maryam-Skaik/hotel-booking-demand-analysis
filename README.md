# 🏨 Hotel Booking Demand Analysis & Cancellation Prediction

![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-ff6f00?style=for-the-badge\&logo=tensorflow)
![KMeans](https://img.shields.io/badge/K--Means-Clustering-success?style=for-the-badge)
![PCA](https://img.shields.io/badge/PCA-Dimensionality%20Reduction-purple?style=for-the-badge)
![ANN](https://img.shields.io/badge/Artificial%20Neural%20Networks-Classification-red?style=for-the-badge)

---

## 📖 Overview

Hotel cancellations create significant operational and financial challenges for the hospitality industry. Unexpected cancellations can lead to revenue loss, inefficient resource allocation, inaccurate occupancy forecasting, and suboptimal pricing decisions.

This project applies both **Unsupervised Learning** and **Deep Learning** techniques to analyze hotel booking behavior, identify meaningful customer segments, and predict booking cancellations before arrival.

The project combines:

* Customer Segmentation using K-Means Clustering
* Dimensionality Reduction using PCA
* Booking Cancellation Prediction using Artificial Neural Networks (ANNs)
* Class Imbalance Handling
* Business Insight Generation

The result is a complete end-to-end Data Science workflow that transforms raw booking records into actionable business intelligence.

---

## 🎯 Business Objectives

The project addresses two major business questions:

### 1. Customer Segmentation

Identify distinct groups of hotel customers based on their booking behavior and travel characteristics.

Goals:

* Discover meaningful customer segments
* Understand differences between guest groups
* Identify high-value customer profiles
* Support personalized marketing strategies

### 2. Booking Cancellation Prediction

Predict whether a reservation will be canceled before arrival.

Goals:

* Detect high-risk bookings
* Improve occupancy forecasting
* Reduce revenue loss
* Support proactive customer retention strategies

---

## 📊 Dataset Description

The dataset contains historical hotel reservation records from both:

* Resort Hotels
* City Hotels

Each record represents a single booking and includes information related to:

### Guest Information

* Country
* Adults
* Children
* Babies
* Customer Type

### Booking Characteristics

* Lead Time
* Booking Changes
* Deposit Type
* Distribution Channel
* Market Segment

### Stay Information

* Weekend Nights
* Week Nights
* Room Type
* Parking Requirements
* Special Requests

### Historical Customer Behavior

* Repeated Guest Status
* Previous Cancellations
* Previous Successful Bookings

### Pricing Information

* Average Daily Rate (ADR)

### Target Variable

`is_canceled`

* 0 → Booking Completed
* 1 → Booking Canceled

---

## 🧹 Data Preparation

Several preprocessing steps were performed to ensure data quality.

### Missing Value Handling

#### Company

The `company` column contained more than 94% missing values and was removed.

#### Agent

Missing values were replaced with a placeholder value indicating no booking agent information.

#### Country

Missing values were replaced with:

```text
Unknown
```

#### Children

Missing values were replaced with:

```text
0
```

and converted to integer type.

### Duplicate Removal

Duplicate booking records were identified and removed to avoid bias during modeling.

---

## 📈 Exploratory Data Analysis

Exploratory analysis revealed several important patterns:

### Booking Outcomes

* Approximately 72.5% of bookings were completed
* Approximately 27.5% were canceled

### Lead Time

* Most bookings were made within a relatively short period before arrival
* Distribution was heavily right-skewed
* Some reservations were made more than 700 days in advance

### Average Daily Rate (ADR)

* Most bookings were concentrated within normal pricing ranges
* Significant outliers were present
* ADR exhibited a strong positive skew

### Customer Behavior

* Most bookings involved two adults
* Repeat guests represented a small proportion of customers
* Online travel agencies dominated booking channels

### Correlation Analysis

The correlation matrix showed:

* Generally low multicollinearity
* Moderate relationships between stay duration variables
* Weak direct linear relationships with cancellation status

This suggests that cancellation behavior depends on complex interactions between multiple features rather than simple linear relationships.

---

## 👥 Customer Segmentation Using K-Means

### Preprocessing

Before clustering:

* Numerical features were standardized using StandardScaler
* Categorical features were encoded using One-Hot Encoding

A preprocessing pipeline was built using:

```python
ColumnTransformer
```

---

### Determining Optimal Number of Clusters

Two methods were used:

#### Elbow Method

Measured clustering compactness using inertia.

#### Silhouette Analysis

Measured cluster separation quality.

Both techniques suggested:

```text
K = 3
```

as the optimal number of clusters.

---

### Cluster Profiles

#### Cluster 0 — Family & High-Spending Guests

Characteristics:

* Highest ADR
* More children
* Longer stays
* Highest cancellation tendency

Business Value:

* High revenue potential
* Requires targeted retention strategies

---

#### Cluster 1 — Standard Hotel Guests

Characteristics:

* Largest customer segment
* Average spending patterns
* Predominantly City Hotel bookings

Business Value:

* Core customer base
* Stable booking behavior

---

#### Cluster 2 — Loyal Returning Guests

Characteristics:

* Highest proportion of repeated guests
* Lowest cancellation rate
* Highest parking demand
* Strong Resort Hotel preference

Business Value:

* Most reliable customer group
* Ideal candidates for loyalty programs

---

## 🤖 Booking Cancellation Prediction

### Feature Engineering Pipeline

The predictive modeling workflow included:

#### Data Leakage Prevention

Removed:

* reservation_status
* reservation_status_date

These variables directly reveal the final booking outcome.

#### Data Preprocessing

* Standardization of numerical features
* One-Hot Encoding of categorical variables

#### Dimensionality Reduction

Principal Component Analysis (PCA) was applied.

Results:

| Metric             | Value  |
| ------------------ | ------ |
| Original Features  | 249    |
| PCA Components     | 50     |
| Explained Variance | 98.25% |

The reduced feature space preserved nearly all useful information while significantly lowering complexity.

---

## 🧠 Deep Learning Models

Three ANN architectures were evaluated.

---

### Model 1 — Baseline ANN

Architecture:

```text
Input
 ↓
Dense(64, ReLU)
 ↓
Dense(1, Sigmoid)
```

#### Results

| Metric        | Value  |
| ------------- | ------ |
| Test Accuracy | 83.38% |
| Test Loss     | 0.3584 |

---

### Model 2 — Deep ANN

Architecture:

```text
Input
 ↓
Dense(128, ReLU)
 ↓
Dense(64, ReLU)
 ↓
Dense(1, Sigmoid)
```

#### Results

| Metric        | Value  |
| ------------- | ------ |
| Test Accuracy | 81.97% |
| Test Loss     | 0.4406 |

Observation:

The model exhibited signs of overfitting and did not generalize as well as the baseline model.

---

### Model 3 — Regularized ANN

Architecture:

```text
Input
 ↓
Dense(128, ReLU)
 ↓
Dropout(0.30)
 ↓
Dense(64, ReLU)
 ↓
Dense(1, Sigmoid)
```

Additional Techniques:

* Dropout Regularization
* Early Stopping

#### Results

| Metric        | Value  |
| ------------- | ------ |
| Test Accuracy | 84.68% |
| Test Loss     | 0.3384 |

This model achieved the strongest overall performance.

---

## ⚖️ Handling Class Imbalance

Although cancellation records represented a minority class, accurately detecting them is critical for business operations.

To improve minority-class detection:

```python
compute_class_weight()
```

was used.

---

### Performance Before Class Weighting

#### Not Canceled

| Metric    | Score |
| --------- | ----- |
| Precision | 0.88  |
| Recall    | 0.92  |
| F1-Score  | 0.90  |

#### Canceled

| Metric    | Score |
| --------- | ----- |
| Precision | 0.74  |
| Recall    | 0.66  |
| F1-Score  | 0.70  |

---

### Performance After Class Weighting

#### Not Canceled

| Metric    | Score |
| --------- | ----- |
| Precision | 0.93  |
| Recall    | 0.81  |
| F1-Score  | 0.87  |

#### Canceled

| Metric    | Score |
| --------- | ----- |
| Precision | 0.62  |
| Recall    | 0.83  |
| F1-Score  | 0.71  |

#### Key Improvement

Cancellation Recall:

```text
0.66 → 0.83
```

The model became significantly better at identifying bookings likely to be canceled.

---

## 🏆 Final Model Selection

| Model           | Accuracy | Loss   |
| --------------- | -------- | ------ |
| Baseline ANN    | 83.38%   | 0.3584 |
| Deep ANN        | 81.97%   | 0.4406 |
| Regularized ANN | 84.68%   | 0.3384 |

### Selected Model

✅ Regularized ANN

Reasons:

* Highest test accuracy
* Lowest loss
* Better generalization
* Improved robustness through Dropout and Early Stopping

---

## 💼 Business Impact

The developed solution can support hotel management by:

### Revenue Protection

Predicting cancellations before arrival helps reduce financial losses.

### Occupancy Optimization

Improves room allocation and occupancy forecasting.

### Customer Retention

Allows targeted interventions for high-risk reservations.

### Better Pricing Strategies

Supports smarter deposit and pricing policies based on cancellation risk.

### Customer Understanding

Segmentation reveals distinct customer groups with different behaviors and value profiles.

---

## 📌 Key Findings

* Three meaningful customer segments were identified using K-Means.
* Family travelers generated the highest revenue but also showed the highest cancellation tendency.
* Loyal repeat guests exhibited the lowest cancellation rates.
* PCA reduced dimensionality from 249 features to 50 components while preserving 98.25% of information.
* The regularized ANN achieved the strongest predictive performance.
* Class weighting substantially improved cancellation detection.
* Customer behavior and booking characteristics provide strong predictive signals for reservation outcomes.

---

## 🚀 Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-Learn
* TensorFlow / Keras
* K-Means Clustering
* PCA
* Artificial Neural Networks (ANN)

---

## 🎓 Project Outcome

This project demonstrates a complete end-to-end Data Science workflow that combines customer analytics and predictive modeling to address real-world hospitality challenges.

By integrating clustering, dimensionality reduction, and deep learning techniques, the project successfully transforms raw hotel reservation data into actionable insights that can improve operational efficiency, customer understanding, occupancy planning, and revenue management.
