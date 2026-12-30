# 🌱 Verdant

**Soil moisture forecasting using machine learning.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-success)

## Overview

Verdant is an independent machine-learning project that predicts next-hour soil moisture using simulated environmental data.

The project explores whether a custom multiple linear regression model can outperform a simple persistence baseline while achieving comparable performance to scikit-learn.

## Features

- Configurable environmental simulation with reproducible random seeds.
- Synthetic temperature, humidity, soil moisture, and watering data.
- Automated data processing and feature engineering.
- Multiple linear regression implemented from scratch using NumPy.
- Custom gradient descent and feature standardization.
- Chronological training and testing.
- Automated model evaluation, CSV exports, and visualizations.

## How It Works

1. Generate synthetic environmental data.
2. Process measurements into machine-learning datasets.
3. Split each dataset chronologically into 80% training and 20% testing data.
4. Train custom and scikit-learn regression models.
5. Compare predictions against a persistence baseline.
6. Export and visualize experimental results.

The models use temperature, humidity, current soil moisture, and scheduled next-hour watering to predict future moisture levels.

## Results

Average test performance across four simulation trials:

| Model | Mean Absolute Error |
|---|---:|
| Persistence Baseline | 0.512647 |
| Scikit-learn Linear Regression | 0.058291 |
| Custom Linear Regression | **0.057912** |

The custom model achieved an average **87.63% reduction in prediction error** against the persistence baseline while closely matching scikit-learn's performance.

![Model Comparison](figures/model_comparison.png)

## Installation

Install the required dependencies:

```bash
pip install numpy pandas scikit-learn matplotlib pytest
```

With the simulation datasets available, run the experiments:

```bash
python src/train_model.py
```

## Limitations

Verdant uses synthetic data and simplified environmental relationships. Its performance has not been validated against physical sensor measurements or entirely unseen simulation trials. Predictions also assume that future watering events are known in advance.

## Project Purpose

Verdant was built to develop practical skills in Python, machine learning, numerical computing, data engineering, and experimental evaluation, with an emphasis on understanding machine-learning algorithms rather than treating them as black boxes.

---

**Completed December 2026.**