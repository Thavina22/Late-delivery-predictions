# APL Logistics - Machine Learning-Based Late Delivery Risk Prediction

## Project Overview

The APL Logistics Late Delivery Risk Prediction project is a machine learning-based decision support system designed to predict whether an order is likely to experience a late delivery.

Late deliveries can result in customer dissatisfaction, SLA violations, operational inefficiencies, additional logistics costs, and revenue loss. This project applies supervised machine learning techniques to historical supply chain data to identify delivery-risk patterns and provide early warnings for potentially delayed shipments.

The project includes a complete machine learning pipeline covering data preprocessing, exploratory data analysis, feature engineering, model training, hyperparameter tuning, model evaluation, visualization, explainability, and real-time prediction through a Streamlit web application.

---

## Objectives

The primary objectives of this project are:

- Analyze historical logistics and order data to identify factors associated with delivery delays.
- Perform data cleaning and preprocessing on the APL Logistics dataset.
- Engineer and transform features suitable for machine learning.
- Compare multiple classification algorithms.
- Optimize the selected model using hyperparameter tuning.
- Evaluate model performance using multiple classification metrics.
- Analyze feature importance and model behavior.
- Develop a prediction module for new shipment records.
- Provide an interactive Streamlit application for real-time late delivery risk prediction.
- Generate visual reports and evaluation artifacts for analysis and documentation.

---

## Problem Statement

In global supply chain operations, identifying delivery delays only after they occur can lead to reactive and costly operational decisions.

A predictive system can identify potentially delayed shipments before delivery, allowing logistics teams to take proactive actions such as:

- Monitoring high-risk shipments.
- Reviewing shipping and carrier conditions.
- Evaluating alternative routes.
- Prioritizing critical shipments.
- Communicating proactively with customers.
- Improving operational planning.

This project addresses this problem by developing a classification model that predicts the late delivery risk of an order.

---

## Dataset

The project uses the APL Logistics historical order dataset.

### Dataset Statistics

| Property | Value |
|---|---:|
| Records | 180,519 |
| Original Features | 40 |
| Target Variable | `Late_delivery_risk` |
| Training Samples | 144,415 |
| Testing Samples | 36,104 |
| Final Features | 30 |
