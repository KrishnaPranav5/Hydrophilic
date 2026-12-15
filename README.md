
# Hydrophilic

### AI-Powered Water Quality Monitoring and Analysis System

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![MySQL](https://img.shields.io/badge/MySQL-4479A1?logo=mysql&logoColor=white)
![SHAP](https://img.shields.io/badge/Explainable_AI-SHAP-purple)
![Gemini](https://img.shields.io/badge/Google-Gemini_AI-blue)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?logo=javascript&logoColor=black)

## Overview

Hydrophilic is an AI-powered water quality monitoring and decision-support system designed for municipal water management departments.

The system combines machine learning, explainable AI, geographical visualization, historical data analysis and generative AI to support water quality assessment and informed decision-making.

## Problem Statement

Traditional water quality monitoring involves analyzing multiple physicochemical parameters, identifying contamination risks and interpreting historical records.

Hydrophilic aims to simplify this process through automated classification, interactive visualization, explainable predictions and knowledge-based recommendations.

## Key Features

### Water Quality Classification

- Random Forest-based water quality classification.
- Safe and unsafe classification with probability scores.
- Analysis of physicochemical water quality parameters.
- Pre-trained machine learning model.

### Critical Region Identification

- Interactive geographical visualization of Telangana districts.
- Region-wise water quality assessment.
- Identification of potentially unsafe water regions.
- GeoJSON-based geographical data representation.

### Historical Trend Analysis

- Historical water quality visualization.
- District-wise and water-body-wise analysis.
- Monitoring of water quality parameters over time.
- Graphical representation of recorded water quality results.

### Explainable AI

- SHAP-based interpretation of machine learning predictions.
- Identification of influential water quality parameters.
- Improved transparency of model predictions.

### AI-Powered Water Quality Advisor

- Google Gemini API integration.
- Knowledge-based water quality recommendations.
- Water treatment and utilization guidance.
- Integration with water quality standards and reference knowledge.

### Reports and Data Management

- MySQL-based data management.
- Historical report management.
- Recommendation caching.
- Graph generation for water quality analysis.

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | HTML, CSS, JavaScript |
| Backend | FastAPI, Uvicorn |
| Machine Learning | Random Forest, Scikit-learn |
| Explainable AI | SHAP |
| Generative AI | Google Gemini API |
| Database | MySQL |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, GeoJSON |
| Model Serialization | Joblib |

## System Architecture

```mermaid
flowchart TD
    A[Frontend Dashboard] <--> B[FastAPI Backend]
    B <--> C[(MySQL Database)]
    B --> D[ML Prediction Service]
    D --> E[Random Forest Model]
    D --> F[SHAP Explainability]
    B --> G[AI Advisor]
    G --> H[Google Gemini API]
    G --> I[Water Quality Knowledge Base]
    B --> J[Graphs and Reports]
    B --> K[Geographical Data]
```

## Machine Learning

Hydrophilic uses a trained Random Forest classification model to assess water quality based on physicochemical measurements.

The machine learning workflow includes:

1. Water sample input.
2. Data preprocessing.
3. Machine learning classification.
4. Prediction probability estimation.
5. SHAP-based feature interpretation.
6. Knowledge-based recommendations.

The trained model is available at:

`ml/models/water_quality_model.pkl`

## Repository Structure

```text
Hydrophilic/
├── backend/
│   ├── database.py
│   ├── graphs.py
│   ├── main.py
│   ├── recommendation_manager.py
│   └── report_manager.py
├── data/
│   ├── knowledge_base/
│   └── telangana_districts.geojson
├── frontend/
│   ├── css/
│   ├── images/
│   ├── js/
│   ├── index.html
│   ├── map.html
│   └── historical.html
├── ml/
│   ├── models/
│   ├── diagnosis_engine.py
│   ├── gemini_advisor.py
│   ├── knowledge_retriever.py
│   ├── model_loader.py
│   ├── predict_samples.py
│   ├── prediction_service.py
│   └── shap_explainer.py
├── scripts/
├── sql/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Getting Started

### Clone the Repository

```bash
git clone https://github.com/KrishnaPranav5/Hydrophilic.git
cd Hydrophilic
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Environment Configuration

Create a `.env` file using `.env.example` as a reference.

```env
DB_HOST=localhost
DB_PORT=3306
DB_USER=your_username
DB_PASSWORD=your_password
DB_NAME=your_database
GEMINI_API_KEY=your_api_key
GEMINI_MODEL=gemini-3.6-flash
```

Configure a MySQL database and review the SQL
initialization scripts available in the `sql/` directory.

### Database Scripts

- `sql/create_historical_reports.sql`
- `sql/create_recommendation_cache.sql`

Additional database setup may be required.

## Future Enhancements

- Real-time IoT sensor integration.
- Automated contamination alerts.
- Predictive water quality forecasting.
- Integration with municipal monitoring infrastructure.
- Cloud-based deployment.
- Expanded geographical coverage.

## Data Sources and Attribution

Geographical data attribution and licensing information
are available in:

- `data/LICENSE_INDIAN_SHAPEFILES.txt`
- `data/SOURCE_METADATA.json`

## Disclaimer

Hydrophilic is an academic decision-support project.
Its predictions and AI-generated recommendations should
not replace certified laboratory testing or official
water safety assessments.


## Application Screenshots

### 1. Home Dashboard

Centralized dashboard providing access to geographical
water quality monitoring and historical analysis modules.

![Home Dashboard](screenshots/home.png)

### 2. Critical Region Identification

Interactive district-level map of Telangana featuring
water quality risk classification, monthly water-body
assessments, prediction probabilities and sample coverage.

![Critical Region Identification](screenshots/critical-region.png)

### 3. Historical Trend Analysis

Water-body-specific historical analysis featuring:

- Safe and unsafe prediction probability trends.
- Dynamic water quality parameter analysis.
- Safe and unsafe prediction distribution.
- Turbidity trends and recorded sample statistics.

![Historical Trend Analysis](screenshots/historical.png)

### 4. AI Water Utilization and Treatment Advisor

AI-assisted decision support featuring:

- Identification of parameters exceeding acceptable limits.
- Severity-based parameter classification.
- Comparison against water quality standards.
- Alternative water utilization recommendations.
- Supporting references and verification requirements.

![AI Water Advisor](screenshots/ai-advisor.png)

> Screenshots represent demonstration data and model
> estimates, not official water safety certifications.

## License

This project's original source code is licensed under the
MIT License. See the [LICENSE](LICENSE) file for details.

Third-party datasets, geographical assets and reference
materials remain subject to their respective licenses.
