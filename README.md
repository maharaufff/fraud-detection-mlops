# Fraud Detection System using Machine Learning & MLOps

## Overview

This project is an end-to-end **Fraud Detection System** built using **Machine Learning** and **MLOps** best practices. It is designed to detect fraudulent credit card transactions through a REST API while demonstrating a complete production-style machine learning workflow.

Unlike traditional machine learning notebooks, this project includes data preprocessing, model training, model evaluation, API development, automated testing, Docker containerization, and CI/CD automation using GitHub Actions.

---

## Project Objectives

* Detect fraudulent credit card transactions using Machine Learning.
* Build a production-ready REST API using FastAPI.
* Apply proper software engineering practices.
* Containerize the application with Docker.
* Automate testing and builds using GitHub Actions.
* Deploy the application to the cloud.

---

## Tech Stack

### Machine Learning

* Python
* Pandas
* NumPy
* Scikit-learn
* Joblib

### Backend

* FastAPI
* Uvicorn
* Pydantic

### Testing

* Pytest
* Insomnia

### DevOps

* Docker
* GitHub Actions

### Version Control

* Git
* GitHub

---

## Project Structure

```text
fraud-detection-mlops/
│
├── app/
│   ├── api/
│   ├── core/
│   ├── models/
│   ├── services/
│   └── main.py
│
├── ml/
│   ├── preprocessing/
│   ├── training/
│   ├── evaluation/
│   ├── artifacts/
│   └── notebooks/
│
├── data/
│
├── tests/
│
├── docs/
│
├── deployment/
│
├── scripts/
│
├── .github/
│   └── workflows/
│
├── Dockerfile
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Features

* Credit card fraud prediction
* Machine Learning pipeline
* Data preprocessing
* Model evaluation
* REST API with FastAPI
* Interactive Swagger documentation
* Automated unit testing
* Docker support
* GitHub Actions CI/CD
* Cloud deployment

---

## Dataset

This project uses the **Credit Card Fraud Detection Dataset**.

The dataset contains anonymized transaction features generated using Principal Component Analysis (PCA).

**Target Variable**

* `0` → Legitimate Transaction
* `1` → Fraudulent Transaction

> **Note:** The dataset is intentionally excluded from this repository because of its size. Place `creditcard.csv` inside the `data/` directory before running the project.

---

## Getting Started

### Clone the Repository

```bash
git clone https://github.com/maharaufff/fraud-detection-mlops.git
cd fraud-detection-mlops
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

#### Windows

```bash
venv\Scripts\activate
```

#### Linux / macOS

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Run the API

```bash
uvicorn app.main:app --reload
```

Or choose another port if needed:

```bash
uvicorn app.main:app --reload --port 8001
```

---

## API Documentation

After starting the server, open:

```
http://127.0.0.1:8000/docs
```

or

```
http://127.0.0.1:8001/docs
```

---

## Development Workflow

```
main
│
└── develop
      │
      ├── feature/model-training
      ├── feature/api
      ├── feature/testing
      ├── feature/docker
      ├── feature/ci
      └── feature/deployment
```

---

## Roadmap

* [x] Project initialization
* [x] Git repository setup
* [x] FastAPI project structure
* [x] Dataset exploration
* [ ] Data preprocessing pipeline
* [ ] Feature scaling
* [ ] Model training
* [ ] Model evaluation
* [ ] Save trained model
* [ ] Prediction API
* [ ] Unit testing
* [ ] Docker containerization
* [ ] GitHub Actions CI
* [ ] Cloud deployment
* [ ] Complete documentation

---

## Future Improvements

* Random Forest classifier
* XGBoost model
* Hyperparameter tuning
* Model versioning
* Model monitoring
* Explainable AI (SHAP)
* Authentication for API
* Logging and monitoring
* Continuous Deployment

---

## Author

**Maha Rauf**

BS Computer Science
COMSATS University Islamabad, Lahore Campus

---

## License

This project is licensed under the MIT License.
