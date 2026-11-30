<div align="center">

# 🌫️ Explainable Urban Air Quality Forecasting & Health Advisory System

**Short-Term PM<sub>2.5</sub> Prediction, US EPA AQI Advisories & SHAP Explainability for Bangladesh**

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![ML & DL](https://img.shields.io/badge/Models-XGBoost%20%7C%20LSTM%20%7C%20Ridge-189FDD)](#methodology--pipeline)
[![Explainability](https://img.shields.io/badge/XAI-SHAP-7E57C2)](https://shap.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit%20%26%20Plotly-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Status](https://img.shields.io/badge/Phase-Proposal%20%26%20Architecture-2EA44F)](#project-roadmap)

[Overview](#-overview--problem-context) • [Capabilities](#-core-capabilities) • [Workflow](#-system-workflow) • [Methodology](#-methodology--pipeline) • [Tech Stack](#-tech-stack) • [Team & Course](#-team--course-information)

</div>

---

## 📌 Overview & Problem Context

Fine particulate matter (**PM<sub>2.5</sub>**) from traffic, brick kilns, and seasonal weather shifts poses a severe health threat across major cities in Bangladesh—particularly **Dhaka, Chattogram, Rajshahi, and Sylhet**. Vulnerable groups, including children, older adults, and individuals with respiratory or cardiovascular conditions, currently lack accessible tools to anticipate upcoming air quality spikes.

Existing air quality platforms fall short in three critical ways:
1. **Reactive Reporting Only:** They display current pollution levels without forecasting upcoming deterioration over the next 1 to 24 hours.
2. **Missing Meteorological Context:** They do not show how wind speed, rainfall, humidity, and temperature disperse or trap pollutants.
3. **Black-Box Outputs:** Even where forecasts exist, they fail to explain *why* pollution is rising or falling, reducing public trust and actionability.

This project builds an **Explainable Urban Air Quality Forecasting and Health Advisory System** in Python that predicts **PM<sub>2.5</sub> concentrations 1, 6, 12, and 24 hours ahead**, translates results into **US EPA Air Quality Index (AQI)** health guidance, and uses **SHAP** alongside a weather **"What-If" Simulator** to make every forecast transparent.

> **Current Stage:** Initial Proposal & System Architecture *(Submitted November 30, 2026)*. Data ingestion scripts, trained models, and the live Streamlit application will be added during implementation.

---

## 🚀 Core Capabilities

| Module / Feature | Description |
| :--- | :--- |
| **Multi-City Horizon Forecasting** | Predicts hourly PM<sub>2.5</sub> levels at **+1h, +6h, +12h, and +24h** across Chattogram, Dhaka, Rajshahi, and Sylhet. |
| **US EPA AQI Health Advisory** | Maps forecasted PM<sub>2.5</sub> values into standard US EPA AQI categories with tailored precautions for general and sensitive groups. |
| **Weather "What-If" Simulator** | Interactive controls allowing users to adjust wind speed, humidity, and rainfall to observe real-time impacts on predicted air quality. |
| **Explainable AI (SHAP)** | Visualizes global feature importance and local drivers explaining why individual hourly forecasts increase or decrease. |
| **Model Benchmarking View** | Side-by-side comparison of Persistence, Ridge Regression, XGBoost, and LSTM across error metrics and AQI confusion matrices. |

---

## 🏗️ System Workflow

<p align="center">
  <img src="workflow_flowchart.jpg" alt="System Workflow: Explainable Urban Air Quality Forecasting and Health Advisory System" width="96%">
</p>

---

## ⚙️ Methodology & Pipeline

### 1. Data Collection & Feature Engineering
* **Data Sources:** ~150,528 hourly records (**August 2022 – November 2026**) collected from Open-Meteo's **Air Quality API** (PM<sub>2.5</sub>, PM<sub>10</sub>, NO<sub>2</sub>, SO<sub>2</sub>, CO, O<sub>3</sub>, dust, AQI) and **Historical Weather API** (temperature, humidity, rainfall, wind speed/direction, pressure, cloud cover).
* **Preprocessing & Features:** Missing-value handling, gap removal, temporal indicators (`hour`, `month`, `weekend`), pollutant lag features, 6-hour and 24-hour rolling statistics, wind ratios, and multi-horizon targets (`t+1h`, `t+6h`, `t+12h`, `t+24h`).

### 2. Leakage-Free Chronological Splitting
Data is partitioned strictly by time without shuffling, and `RobustScaler` is fitted **exclusively on the training split** before transforming validation and test sets:

| Split | Date Range | Role |
| :--- | :--- | :--- |
| **Training Set** | Aug 2022 – Dec 2024 | Model fitting & `RobustScaler` calibration |
| **Validation Set** | Jan 2025 – Dec 2025 | Hyperparameter tuning via 5-fold `TimeSeriesSplit` |
| **Testing Set** | Jan 2026 – Nov 2026 | Final unseen holdout evaluation |

### 3. Modeling, Evaluation & Deployment
* **Models Benchmarked:** Persistence Baseline, Ridge Regression, XGBoost, and LSTM.
* **Evaluation Metrics:** Regression accuracy (**MAE, RMSE, R<sup>2</sup>**, and skill gain over Persistence) and US EPA AQI classification (**Macro-F1** and **Confusion Matrices**).
* **Explainability & App:** **SHAP** feature attribution integrated into a **Streamlit + Plotly** web application hosted on **Streamlit Community Cloud**.

---

## 🛠️ Tech Stack

| Category | Tools & Libraries |
| :--- | :--- |
| **Core Language & Data** | Python, Pandas, NumPy, Open-Meteo REST APIs |
| **Machine Learning & DL** | Scikit-Learn (`RobustScaler`, `TimeSeriesSplit`, Ridge), XGBoost, TensorFlow / Keras (LSTM) |
| **Explainability** | SHAP |
| **Frontend & Deployment** | Streamlit, Plotly, Streamlit Community Cloud |

---

## 📁 Repository Contents & Roadmap

```text
├── README.md                                              # Project documentation & architecture overview
├── 241000412_section 5_CSE 466_project proposal.pdf       # Approved project proposal document
└── workflow_flowchart.jpeg                                 # End-to-end system & ML pipeline diagram

```

### Project Roadmap

* [x] Problem formulation, literature review, and system workflow design
* [ ] Automated hourly data ingestion pipeline via Open-Meteo APIs
* [ ] Data cleaning, feature engineering, and chronological train/val/test pipeline
* [ ] Training, tuning, and benchmarking of Persistence, Ridge, XGBoost, and LSTM
* [ ] SHAP explainability integration and Streamlit Community Cloud deployment

### Planned Future Extensions

* **Real-Time Polling:** Scheduled hourly API updates for continuous live forecasting.
* **Regional Expansion:** Extending coverage to Khulna, Barishal, and Rangpur.
* **Exportable Advisories:** Downloadable daily air quality health reports for schools and clinics.

---

## 👥 Team & Course Information

| Name | Student ID | Section | Contribution (Proposal Phase) |
| --- | --- | --- | --- |
| **Mumtahina Mozumder** | `241000412` | `05` | Project Proposal, Workflow Architecture & Repository Setup |

* **Course:** CSE 466.5 — Python-Based Project
* **Instructor:** Sourav Adhikary, Lecturer, School of Science, Engineering & Technology (SoSET)
* **Institution:** East Delta University
* **Submission Date:** November 30, 2026

---
## 📚 References & Data Sources

1. **Open-Meteo Air Quality API:** [https://open-meteo.com/en/docs/air-quality-api](https://open-meteo.com/en/docs/air-quality-api)
2. **Open-Meteo Historical Weather API:** [https://open-meteo.com/en/docs/historical-weather-api](https://open-meteo.com/en/docs/historical-weather-api)
3. **U.S. Environmental Protection Agency (EPA):** *Technical Assistance Document for the Reporting of Daily Air Quality – The Air Quality Index (AQI)*, EPA-454/B-24-002, May 2024.
4. **XGBoost:** T. Chen and C. Guestrin, *"XGBoost: A Scalable Tree Boosting System,"* ACM SIGKDD, 2016.
5. **SHAP:** S. M. Lundberg and S.-I. Lee, *"A Unified Approach to Interpreting Model Predictions,"* NeurIPS, 2017.
6. **LSTM:** S. Hochreiter and J. Schmidhuber, *"Long Short-Term Memory,"* Neural Computation, 1997.
