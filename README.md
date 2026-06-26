# Intelligent Crop Recommendation System

## Overview
This project is an agricultural recommendation engine designed to predict the optimal crop for a given set of soil and environmental conditions. It leverages both heuristic distance-based algorithms and machine learning (Gradient Boosting) to provide highly accurate, agronomically sound crop recommendations. 

## Dataset
The dataset contains 2,200 perfectly balanced records (100 instances for each of the 22 crops). 

Target Variable:
label: The recommended crop (e.g., Rice, Maize, Chickpea, Apple, Coffee, etc.)

Baseline Features:
* Soil Nutrients (ppm): `N` (Nitrogen), `P` (Phosphorus), `K` (Potassium)
* Climate Data: `temperature` (°C), `humidity` (%), `rainfall` (mm)
* Soil Chemistry: `ph`

## Feature Engineering
To improve algorithmic interpretability and recommendation accuracy, four domain-specific features were engineered from the raw sensor data:
1. NPK Score: `N + P + K` (Total soil nutrient load).
2. Growing Condition Index (GCI): `Rainfall / Temperature` (A moisture availability metric that accounts for heat-driven evaporation).
3. Soil Suitability Category: Categorical binning of `pH` into `Acidic` (<5.5), `Neutral` (5.5 - 7.5), and `Alkaline` (>7.5).
4. Fungal Disease Risk Proxy: `Temperature * Humidity` (An environmental hostility index penalizing crops susceptible to rot).

## Exploratory Data Analysis (EDA) Insights
* Climate Constraints: `Rainfall` is a critical predictive boundary. Crops like Rice and Jute show high water demand (>150mm), while Muskmelon and Lentil are highly drought-tolerant.
* Distribution Skewness: Features like `K`, `P`, `N`, `Humidity`, and `Rainfall` are strongly multimodal or skewed, creating distinct biological clusters (dead zones) that tree-based algorithms exploit perfectly without requiring scaling or log transformations.
* Variance: Primary soil nutrients (N, P, K) exhibit high Coefficients of Variation, making them strong separators for crop sub-families.

## Recommendation Approaches

### 1. The "Filter and Rank" Heuristic
A transparent, rule-based approach mimicking human agronomy:
* Hard Boundary Elimination: Instantly filters out mathematically impossible crops based on absolute minimum/maximum tolerances for `pH` and `Rainfall`.
* Euclidean Distance Ranking: Ranks the surviving crops by calculating the 3D spatial distance between the input soil's NPK profile and the crop's ideal NPK centroid.

### 2. Gradient Boosting (XGBoost)
A production-ready machine learning pipeline evaluating all non-linear environmental interactions simultaneously.
* Utilizes `LabelEncoder` for target transformation.
* Trained via `XGBClassifier` with `multi:softprob` to output a top-3 ranked confidence list rather than a single hard prediction.
* Naturally handles the multimodal data distributions without requiring `StandardScaler`.


