# 🌱 VERDANT

<div align="center">

### Machine Learning for Soil Moisture Forecasting

**A software-based machine-learning platform for environmental simulation, time-series forecasting, and comparative model evaluation.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Numerical_Computing-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data_Engineering-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine_Learning-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557C?style=for-the-badge)

![Status](https://img.shields.io/badge/STATUS-COMPLETE-2EA44F?style=flat-square)
![Version](https://img.shields.io/badge/VERSION-1.0-228B22?style=flat-square)
![Data](https://img.shields.io/badge/DATA-SYNTHETIC-6B7280?style=flat-square)

*Simulate. Analyze. Predict.*

</div>

---

## 🌿 Overview

**Verdant** is an independent machine-learning project investigating whether environmental conditions and historical measurements can be used to accurately forecast soil moisture.

The system combines a configurable environmental simulator, a time-series data processing pipeline, and a custom multiple linear regression algorithm implemented from scratch using NumPy.

Verdant evaluates its custom implementation against both scikit-learn's linear regression model and a persistence forecasting baseline across four controlled simulation trials.

The project was developed to explore the mathematical foundations of machine learning, numerical computing, data engineering, and reproducible software experimentation.

### Research Question

> Can a lightweight machine-learning model predict next-hour soil moisture using environmental measurements and historical moisture values more accurately than a persistence forecasting baseline?

### Key Results

| Metric | Result |
|---|---:|
| Mean persistence baseline MAE | 0.512647 |
| Mean custom regression MAE | 0.057912 |
| Mean scikit-learn regression MAE | 0.058291 |
| Mean error reduction across trials | **87.63%** |
| Mean absolute MAE difference between implementations | 0.000507 |

The custom regression model achieved substantially lower prediction error than the persistence baseline while closely matching the performance of scikit-learn.

These results are limited to simulated environmental data.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| Environmental Simulation | Configurable hourly temperature, humidity, and soil moisture generation |
| Watering Simulation | Custom watering schedules and quantities |
| Reproducibility | Seeded stochastic environmental simulations |
| Data Engineering | Raw data processing, feature engineering, and dataset generation |
| Custom Machine Learning | Multiple linear regression implemented from scratch using NumPy |
| Gradient Descent | Custom weight and bias gradient calculations and iterative optimization |
| Feature Standardization | Reusable feature scaler with zero-variance handling |
| Benchmarking | Comparison against scikit-learn and persistence forecasting |
| Automated Experiments | Multi-trial training, evaluation, and CSV export |
| Data Visualization | Comparative model performance figures using Matplotlib |
| Automated Testing | Pytest-based simulation validation |

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Environmental Simulator] --> B[Raw Time-Series Data]
    B --> C[Data Processing]
    C --> D[ML Dataset Preparation]
    D --> E[Chronological 80/20 Split]

    E --> F[Feature Standardization]
    F --> G[Custom Multiple Linear Regression]

    E --> H[Scikit-learn Linear Regression]
    E --> I[Persistence Baseline]

    G --> J[Model Evaluation]
    H --> J
    I --> J

    J --> K[Multi-Trial Experiments]
    K --> L[CSV Results]
    L --> M[Statistical Analysis]
    L --> N[Matplotlib Visualization]
```

The pipeline separates environmental simulation, dataset preparation, model training, and experimental evaluation into distinct components.

This structure allows different forecasting methods to be evaluated using the same underlying observations and experimental conditions.

---

## 🔬 Environmental Simulation

Verdant generates synthetic hourly environmental measurements using a configurable simulation engine.

### Simulation Parameters

| Parameter | Description |
|---|---|
| `initial_moisture` | Starting soil moisture level |
| `trial_hours` | Simulation duration in hours |
| `temperature` | Baseline environmental temperature |
| `humidity` | Baseline relative humidity |
| `watering_hours` | Scheduled watering events |
| `watering_amount` | Moisture added during watering |
| `trial_seed` | Random seed for reproducibility |

### Temperature Modeling

Daily temperature fluctuations are represented using a sinusoidal function with stochastic variation.

$$
T(t)=T_{base}+3\sin\left(\frac{2\pi(t-8)}{24}\right)+\epsilon_T
$$

### Humidity Modeling

Humidity follows an inverse sinusoidal pattern.

$$
H(t)=H_{base}-8\sin\left(\frac{2\pi(t-8)}{24}\right)+\epsilon_H
$$

### Soil Moisture Modeling

Hourly moisture loss is calculated using a simplified environmental relationship:

$$
L=0.15+0.02(T-20)+0.005(60-H)+\epsilon
$$

Where:

- $T$ represents environmental temperature.
- $H$ represents relative humidity.
- $\epsilon$ represents stochastic variation.
- $L$ represents simulated hourly moisture loss.

Watering events introduce additional moisture according to a configurable schedule.

These equations are designed to generate controlled synthetic datasets rather than accurately reproduce the full physical behavior of real soil systems.

---

## 📊 Data Engineering

Raw simulation measurements are processed into structured datasets suitable for supervised machine learning.

The preprocessing pipeline includes:

- Hourly moisture changes.
- Three-hour rolling averages of moisture.
- Environmental measurements.
- Watering event information.
- Next-hour target generation.
- Removal of observations without a corresponding prediction target.

### Model Features

| Feature | Description |
|---|---|
| `Temperature` | Current environmental temperature |
| `Humidity` | Current relative humidity |
| `Moisture` | Current soil moisture |
| `Watered_Next_Hour` | Whether watering is scheduled for the following hour |

### Prediction Target

`Next_Moisture` represents soil moisture at the following hourly time step.

The model therefore performs one-step-ahead forecasting.

The next-hour watering feature assumes that the watering schedule is known before predictions are generated.

---

## 🧠 Custom Machine Learning Implementation

A central component of Verdant is its multiple linear regression algorithm, implemented independently using NumPy rather than relying exclusively on existing machine-learning libraries.

### Multiple Linear Regression

The model predicts soil moisture using a weighted combination of input features and a bias term.

$$
\hat{y}=b+\sum_{j=1}^{p}w_jx_j
$$

Where:

- $x_j$ represents an input feature.
- $w_j$ represents its corresponding learned weight.
- $b$ represents the bias.
- $\hat{y}$ represents predicted next-hour soil moisture.

### Mean Squared Error

During training, the model minimizes Mean Squared Error:

$$
J(w,b)=\frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)^2
$$

### Gradient Calculations

The gradient of the loss function with respect to each weight is calculated as:

$$
\frac{\partial J}{\partial w_j}
=
\frac{2}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)x_{ij}
$$

The bias gradient is calculated as:

$$
\frac{\partial J}{\partial b}
=
\frac{2}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)
$$

### Gradient Descent

Model parameters are iteratively updated to minimize prediction error.

$$
w_j \leftarrow w_j-\alpha\frac{\partial J}{\partial w_j}
$$

$$
b \leftarrow b-\alpha\frac{\partial J}{\partial b}
$$

Where $\alpha$ represents the learning rate.

The implementation includes vectorized predictions, loss calculation, weight and bias gradients, parameter updates, iterative training, and training loss tracking.

### Feature Standardization

Because environmental features have different numerical scales, Verdant implements a reusable feature scaler.

$$
z=\frac{x-\mu}{\sigma}
$$

The scaler calculates feature means and standard deviations using training observations exclusively. The same fitted parameters are then applied to testing observations.

Features with zero variance are handled by replacing their standard deviation with one.

### Training Configuration

| Hyperparameter | Value |
|---|---:|
| Learning rate | 0.01 |
| Training epochs | 1,000 |
| Initial weights | Zero |
| Initial bias | Zero |
| Loss function | Mean Squared Error |
| Optimization | Batch gradient descent |
| Feature scaling | Standardization |

---

## 📏 Experimental Methodology

### Chronological Train-Test Split

Each simulation trial is divided chronologically:

- **80% training data**
- **20% testing data**

Observations are not randomly shuffled.

This preserves temporal ordering and allows models to be evaluated on later observations that were not used during training.

### Compared Prediction Methods

| Method | Description |
|---|---|
| Persistence Baseline | Predicts that next-hour moisture equals current moisture |
| Custom MLR | NumPy-based multiple linear regression trained using gradient descent |
| Scikit-learn MLR | Established linear regression implementation used as a reference |

The persistence baseline is defined as:

$$
\hat{M}_{t+1}=M_t
$$

Comparing against this baseline establishes whether the machine-learning models provide predictive value beyond simply repeating the latest measurement.

### Evaluation Metric

All prediction methods are evaluated using Mean Absolute Error:

$$
MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
$$

MAE measures average absolute prediction error in the target variable's units. Lower values indicate more accurate predictions.

### Relative Improvement

Percentage error reduction against the persistence baseline is calculated as:

$$
I=\frac{MAE_{baseline}-MAE_{custom}}{MAE_{baseline}}\times100
$$

### Automated Experimentation

Verdant automates model training and evaluation across four simulation trials.

For each trial, the experiment pipeline records:

- Persistence baseline MAE.
- Custom regression MAE.
- Scikit-learn regression MAE.
- Percentage improvement against the baseline.
- Absolute MAE difference between regression implementations.

Results are consolidated into a pandas DataFrame and exported to CSV for subsequent analysis.

---

## 📈 Experimental Results

### Aggregate Performance

The following results represent averages across four simulation trials, with models trained and evaluated separately within each trial.

| Prediction Method | Mean Test MAE |
|---|---:|
| Persistence Baseline | 0.512647 |
| Scikit-learn Linear Regression | 0.058291 |
| **Custom Multiple Linear Regression** | **0.057912** |

### Performance Summary

| Metric | Result |
|---|---:|
| Mean per-trial error reduction against baseline | **87.626866%** |
| Mean absolute MAE difference between regression models | 0.000507 |
| Number of simulation trials | 4 |

### Comparative Visualization

![Comparative model performance across simulation trials](figures/model_comparison.png)

*Mean Absolute Error across simulation trials. Lower values indicate better predictive performance.*

### Interpretation

The custom multiple linear regression implementation achieved substantially lower forecasting error than the persistence baseline.

Its performance also closely matched scikit-learn's implementation, providing evidence that the custom gradient descent and feature standardization pipeline successfully learned the underlying simulated relationships.

Although the custom model achieved a marginally lower average MAE, the difference is insufficient to establish that it is generally superior to scikit-learn.

The experimental findings support the project's research hypothesis within the controlled synthetic environment.

---

## 📁 Repository Structure

```text
Verdant/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── ml/
│   └── results/
│       └── model_comparison.csv
│
├── figures/
│   └── model_comparison.png
│
├── src/
│   ├── simulation.py
│   ├── data_analysis.py
│   ├── prepare_ml_data.py
│   ├── train_model.py
│   └── models/
│       └── mlr.py
│
├── tests/
├── requirements.txt
└── README.md
```

---

## 🚀 Installation and Usage

### Prerequisites

- Python 3.12
- pip
- Git

### Install Dependencies

From the repository root:

```bash
python -m pip install -r requirements.txt
```

Alternatively, install the primary dependencies directly:

```bash
python -m pip install numpy pandas scikit-learn matplotlib pytest
```

### Run the Experiments

With the simulation CSV files available in `data/raw/`, run:

```bash
python src/train_model.py
```

The experiment functions train and evaluate both regression implementations, compare their performance against the persistence baseline, and export comparative results.

### Experimental Outputs

```text
data/results/model_comparison.csv
figures/model_comparison.png
```

### Run Automated Tests

```bash
python -m pytest
```

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Numerical Computing | NumPy |
| Data Engineering | Pandas |
| Machine Learning | Custom NumPy implementation, Scikit-learn |
| Data Visualization | Matplotlib |
| Automated Testing | Pytest |
| Development Environment | Visual Studio Code |
| Version Control | Git / GitHub |

---

## ⚠️ Limitations

Verdant is a software-only experimental prototype, and its findings should be interpreted within that scope.

- **Synthetic data:** All environmental measurements are generated by a simulator rather than collected from physical sensors.
- **Simplified environmental relationships:** The simulation does not fully represent soil composition, drainage, plant uptake, or other physical processes.
- **Known watering schedules:** Predictions assume that next-hour watering events are known in advance.
- **Within-trial evaluation:** Models are trained and tested separately within each simulation trial. Generalization to entirely unseen environmental trials has not been established.
- **Limited experimental scale:** Four simulation trials are insufficient to establish broad statistical generalizability.
- **Linear modeling assumptions:** Multiple linear regression may not adequately capture more complex, nonlinear environmental relationships.

The reported results demonstrate predictive performance under controlled simulation conditions, not validated real-world forecasting accuracy.

---

## 🔭 Potential Future Work

Potential extensions beyond the completed v1.0 scope include:

- Validation using real-world environmental datasets.
- Cross-trial generalization experiments.
- Comparison with nonlinear machine-learning algorithms.
- Additional environmental variables and more realistic soil dynamics.
- Multi-step moisture forecasting.
- Expanded automated testing and model diagnostics.

These extensions are not required for the current software-only implementation.

---

## 🎯 Project Objectives

Verdant was developed as an independent technical learning project with an emphasis on understanding and implementing the underlying mechanisms of machine learning.

The project provided practical experience in:

- Object-oriented Python programming.
- NumPy vectorization and numerical computation.
- Pandas-based data engineering.
- Mathematical implementation of supervised learning.
- Gradient descent and optimization.
- Feature standardization.
- Time-series evaluation.
- Experimental design and benchmarking.
- Data visualization.
- Reproducible software development.

Rather than treating machine-learning algorithms as black boxes, Verdant explores their mathematical foundations through direct implementation and comparative experimentation.

---

<div align="center">

### 🌱 VERDANT

**From environmental simulation to predictive intelligence.**

*Python • Machine Learning • Numerical Computing • Data Engineering*

**Version 1.0 | December 2026**

</div>