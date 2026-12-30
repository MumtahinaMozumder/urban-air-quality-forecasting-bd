<div align="center">

# 🌫️ Explainable Urban Air Quality Forecasting & Health Advisory System

**Multi-Horizon PM<sub>2.5</sub> Prediction (+1h to +24h), US EPA AQI Advisories & SHAP Explainability for Bangladesh**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![ML & DL](https://img.shields.io/badge/Models-XGBoost%20%7C%20LSTM%20%7C%20Ridge-189FDD)](#benchmark-results-2026-holdout-test-set)
[![Explainability](https://img.shields.io/badge/XAI-SHAP-7E57C2)](https://shap.readthedocs.io/)
[![Live App](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://bd-urban-aqi-forecaster.streamlit.app)
[![Status](https://img.shields.io/badge/Status-Deployed-2EA44F)](#project-roadmap)

[**🚀 Live Web App**](https://bd-urban-aqi-forecaster.streamlit.app) • [Overview](#-overview--problem-context) • [Capabilities](#-core-capabilities) • [Results](#-benchmark-results-2026-holdout-test-set) • [Workflow](#-system-workflow) • [Run Locally](#-run-locally) • [Team & Course](#-team--course-information)

</div>

---

## 📌 Overview & Problem Context

Fine particulate matter (**PM<sub>2.5</sub>**) from traffic, brick kilns, and seasonal weather shifts poses a severe health threat across major cities in Bangladesh—particularly **Dhaka, Chattogram, Rajshahi, and Sylhet**. Vulnerable groups, including children, older adults, and individuals with respiratory or cardiovascular conditions, currently lack accessible tools to anticipate upcoming air quality spikes.

Existing air quality platforms fall short in three critical ways:
1. **Reactive Reporting Only:** They display current pollution levels without forecasting upcoming deterioration over the next 1 to 24 hours.
2. **Missing Meteorological Context:** They do not show how wind speed, rainfall, humidity, and temperature disperse or trap pollutants.
3. **Black-Box Outputs:** Even where forecasts exist, they fail to explain *why* pollution is rising or falling, reducing public trust and actionability.

This project builds and deploys an **Explainable Urban Air Quality Forecasting and Health Advisory System** in Python that predicts **PM<sub>2.5</sub> concentrations 1, 6, 12, and 24 hours ahead**, translates results into **US EPA Air Quality Index (AQI)** health guidance, and uses **SHAP** alongside a weather **"What-If" Simulator** and an **interactive Bangladesh map** to make every forecast transparent.

> **Live Deployment:** Explore the interactive dashboard on Streamlit Community Cloud: **[bd-urban-aqi-forecaster.streamlit.app](https://bd-urban-aqi-forecaster.streamlit.app)**

---

## 🚀 Core Capabilities

| Module / Feature | Description |
| :--- | :--- |
| **Multi-City Horizon Forecasting** | Predicts hourly PM<sub>2.5</sub> levels at **+1h, +6h, +12h, and +24h** across Chattogram, Dhaka, Rajshahi, and Sylhet. |
| **Smart Auto-Routing** | **`Auto (Best per Horizon)`** routes **+1h, +6h, and +12h** to **XGBoost** and **+24h** to **LSTM** based on 2026 holdout MAE. |
| **Personalized Health Advisory** | Converts predicted PM<sub>2.5</sub> to US EPA AQI with tailored mask, workout, and ventilation guidance for *General Public, Asthma / Respiratory, Children & Elderly,* and *Outdoor Athlete* profiles. |
| **Weather "What-If" Simulator** | Real-time sliders for wind speed, humidity, and precipitation to simulate meteorological impacts against the baseline forecast. |
| **Interactive Bangladesh AQI Map** | OpenStreetMap visualization (`plotly.express.scatter_map`) displaying color-coded +24h AQI forecasts across all four cities. |
| **Explainable AI (SHAP)** | Global feature importance summary and local SHAP waterfall plots explaining exact feature contributions for individual predictions. |
| **Model Benchmarking & Diagnostics** | Interactive metrics tables, bar charts, actual-vs-predicted plots, US EPA AQI confusion matrices, and LSTM loss curves. |

---

## 📊 Benchmark Results (2026 Holdout Test Set)

### Regression Performance (`MAE` / `RMSE` in µg/m³, `R²`)

| Horizon | Model | MAE ↓ | RMSE ↓ | R² ↑ | Macro-F1 | Skill vs. Persistence |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **+1h** | **XGBoost** | **2.575** | **4.828** | **0.9787** | 0.8197 | **+29.09%** |
| +1h | Ridge | 2.773 | 4.961 | 0.9775 | **0.8968** | +23.66% |
| +1h | Persistence | 3.632 | 6.406 | 0.9625 | 0.8682 | 0.00% |
| +1h | LSTM | 6.012 | 9.282 | 0.9211 | 0.6060 | -65.92% |
| **+12h** | **XGBoost** | **11.326** | **16.738** | **0.7438** | 0.4209 | **+42.26%** |
| +12h | Ridge | 11.772 | 17.329 | 0.7254 | **0.4711** | +39.98% |
| +12h | LSTM | 11.902 | 17.828 | 0.7078 | 0.4237 | +39.14% |
| +12h | Persistence | 19.615 | 28.810 | 0.2411 | 0.3746 | 0.00% |
| **+24h** | **LSTM** | **12.176** | 18.265 | 0.6930 | **0.4225** | **+7.05%** |
| +24h | XGBoost | 12.256 | **18.168** | **0.6976** | 0.3667 | +6.46% |

> **Key Takeaway:** Tree-based gradient boosting (**XGBoost**) dominates short- and medium-term forecasting (+1h to +12h), while the deep learning sequence model (**LSTM**) slightly outperforms on +24h MAE—motivating the app's **Auto (Best per Horizon)** routing.

---
### 📈 Visual Diagnostics & Explainability

#### Model Benchmark Comparison (MAE, RMSE & R²)
<p align="center">
  <img src="reports/fig1_benchmark_comparison.png" alt="Model Benchmark Comparison (MAE, RMSE, R2)" width="96%">
</p>

#### US EPA AQI Confusion Matrices (+1h & +24h XGBoost)
<p align="center">
  <img src="reports/fig3_confusion_matrix_aqi.png" alt="US EPA AQI Confusion Matrices (+1h and +24h XGBoost)" width="96%">
</p>

#### Global SHAP Feature Importance (+24h)
<p align="center">
  <img src="reports/shap_summary_24h.png" alt="Global SHAP Feature Importance (+24h)" width="80%">
</p>

<details>
<summary><b>Click to view additional diagnostics (Actual vs. Predicted & LSTM Loss Curve)</b></summary>

<br>

**Actual vs. Predicted PM<sub>2.5</sub> Trajectory & Scatter**
<p align="center">
  <img src="reports/fig2_actual_vs_predicted.png" alt="Actual vs Predicted PM2.5" width="96%">
</p>

**LSTM Multi-Horizon Training vs. Validation Loss**
<p align="center">
  <img src="reports/fig4_lstm_training_curve.png" alt="LSTM Training vs Validation Loss Curve" width="75%">
</p>

</details>

## 🏗️ System Workflow

<p align="center">
  <img src="workflow_flowchart.jpeg" alt="System Workflow: Explainable Urban Air Quality Forecasting and Health Advisory System" width="96%">
</p>

---

## ⚙️ Methodology & Pipeline

### 1. Data Collection & Feature Engineering
- **Data Sources:** ~150,528 hourly records (**August 2022 – November 2026**) collected from Open-Meteo's **Air Quality API** (PM<sub>2.5</sub>, PM<sub>10</sub>, NO<sub>2</sub>, SO<sub>2</sub>, CO, O<sub>3</sub>, dust, AQI) and **Historical Weather API** (temperature, humidity, rainfall, wind speed/direction, pressure, cloud cover).
- **Preprocessing & Features:** Missing-value handling, gap removal, cyclical/temporal indicators (`month_sin`, `hour`, `weekend`), pollutant ratios (`fine_ratio`), meteorological dispersion (`stagnation_index`), lag features, 6-hour and 24-hour rolling statistics, and multi-horizon targets (`t+1h`, `t+6h`, `t+12h`, `t+24h`).

### 2. Leakage-Free Chronological Splitting
Data is partitioned strictly by time without shuffling, and `RobustScaler` is fitted **exclusively on the training split** before transforming validation and test sets:

| Split | Date Range | Role |
| :--- | :--- | :--- |
| **Training Set** | Aug 2022 – Dec 2024 | Model fitting & `RobustScaler` calibration |
| **Validation Set** | Jan 2025 – Dec 2025 | Hyperparameter tuning via 5-fold `TimeSeriesSplit` |
| **Testing Set** | Jan 2026 – Nov 2026 | Final unseen holdout evaluation |

### 3. Modeling, Evaluation & Deployment
- **Models Benchmarked:** Persistence Baseline, Ridge Regression, XGBoost, and LSTM.
- **Evaluation Metrics:** Regression accuracy (**MAE, RMSE, R<sup>2</sup>**, and skill gain over Persistence) and US EPA AQI classification (**Accuracy, Precision, Recall, Macro-F1**, and **Confusion Matrices**).
- **Explainability & App:** **SHAP** (`TreeExplainer`) integrated into a **Streamlit + Plotly** web application hosted on **Streamlit Community Cloud**.

---

## 🛠️ Tech Stack

| Category | Tools & Libraries |
| :--- | :--- |
| **Core Language & Data** | Python 3.12, Pandas, NumPy, Open-Meteo REST APIs |
| **Machine Learning & DL** | Scikit-Learn (`RobustScaler`, `TimeSeriesSplit`, Ridge), XGBoost, TensorFlow / Keras (LSTM), Joblib |
| **Explainability** | SHAP (`TreeExplainer`, Waterfall & Summary plots) |
| **Visualization & UI** | Streamlit, Plotly, Matplotlib, Seaborn |
| **Deployment** | Streamlit Community Cloud (Python 3.12) |

---

## 📁 Repository Structure

```text
urban-air-quality-forecasting-bd/
├── app/
│   └── app.py                                             # Interactive Streamlit dashboard
├── data/
│   └── processed/                                         # Scaled train/val/test datasets
├── models/                                                # Saved XGBoost, Ridge, LSTM & scaler artifacts
├── notebooks/
│   ├── 01_preprocessing_and_aqi.ipynb                     # EDA, feature engineering & splitting
│   └── 02_model_training_and_shap.ipynb                   # Training, benchmarking & SHAP figures
├── reports/                                               # Benchmark CSVs & diagnostic figures (PNG)
├── src/
│   ├── aqi_converter.py                                   # US EPA AQI & personalized health logic
│   └── data_loader.py                                     # Open-Meteo API ingestion script
├── requirements.txt                                       # Deployment dependencies
├── workflow_flowchart.jpeg                                # End-to-end system workflow diagram
├── 241000412_section 5_CSE 466_project proposal.pdf       # Approved project proposal
└── README.md                                              # Project documentation

```

---

## 💻 Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/MumtahinaMozumder/urban-air-quality-forecasting-bd.git

# 2. Create and activate a virtual environment (Python 3.12 recommended)
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the Streamlit app
streamlit run app/app.py

```

---

## 🗺️ Project Roadmap

* [x] Problem formulation, literature review, and system workflow design
* [x] Automated hourly data ingestion pipeline via Open-Meteo APIs
* [x] Data cleaning, feature engineering, and chronological train/val/test pipeline
* [x] Training, tuning, and benchmarking of Persistence, Ridge, XGBoost, and LSTM
* [x] Diagnostic visualizations (confusion matrices, scatter plots, LSTM loss curves)
* [x] SHAP explainability integration, interactive map, and What-If simulator
* [x] Live deployment on Streamlit Community Cloud

### Planned Future Extensions

* **Real-Time Polling:** Scheduled hourly API updates for continuous live forecasting.
* **Regional Expansion:** Extending coverage to Khulna, Barishal, and Rangpur.
* **Exportable Advisories:** Downloadable daily air quality health reports for schools and clinics.

---

## 👥 Team & Course Information

| Name | Student ID | Section | Contribution |
| --- | --- | --- | --- |
| **Mumtahina Mozumder** | `241000412` | `05` | End-to-End Pipeline, Modeling, SHAP, Streamlit App & Deployment |

* **Course:** CSE 466.5 — Python-Based Project
* **Instructor:** Sourav Adhikary, Lecturer, School of Science, Engineering & Technology (SoSET)
* **Institution:** East Delta University

---

## 📚 References & Data Sources

1. **Open-Meteo Air Quality API:** [https://open-meteo.com/en/docs/air-quality-api](https://open-meteo.com/en/docs/air-quality-api)
2. **Open-Meteo Historical Weather API:** [https://open-meteo.com/en/docs/historical-weather-api](https://open-meteo.com/en/docs/historical-weather-api)
3. **U.S. Environmental Protection Agency (EPA):** *Technical Assistance Document for the Reporting of Daily Air Quality – The Air Quality Index (AQI)*, EPA-454/B-24-002, May 2024.
4. **XGBoost:** T. Chen and C. Guestrin, *"XGBoost: A Scalable Tree Boosting System,"* ACM SIGKDD, 2016.
5. **SHAP:** S. M. Lundberg and S.-I. Lee, *"A Unified Approach to Interpreting Model Predictions,"* NeurIPS, 2017.
6. **LSTM:** S. Hochreiter and J. Schmidhuber, *"Long Short-Term Memory,"* Neural Computation, 1997.
