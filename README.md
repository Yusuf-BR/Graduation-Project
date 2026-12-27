# AI-Powered Model for Prospecting Optimization

An AI-powered prospecting solution developed for **Visionary Ventures Consulting (VVC)** as a graduation project for the Bachelor's degree in Big Data and Data Analysis, academic year 2024–2025.

The project combines machine learning, probabilistic lead scoring, data analysis, and Large Language Models (LLMs) to help businesses identify promising prospects, understand market opportunities, and make more informed prospecting decisions.

> **Project status:** Academic prototype.

## Overview

Prospecting can be time-consuming when businesses must manually evaluate large numbers of potential clients. This project addresses that challenge by transforming prospect data into conversion predictions and actionable business insights.

The application provides four main modules:

### 1. Lead Scoring

- Processes labeled and unlabeled prospect datasets.
- Applies feature engineering and preprocessing.
- Trains and calibrates an XGBoost classification model.
- Estimates conversion probabilities for new prospects.
- Categorizes prospects into Hot, Warm, and Cold segments.
- Exports the scored dataset.

### 2. Knowledge Base Builder

Transforms scored prospect data into a searchable knowledge base.

- Generates structured question-and-answer pairs from prospect records and aggregated insights.
- Creates semantic embeddings using Sentence Transformers (`all-MiniLM-L6-v2`).
- Builds a FAISS vector index for similarity-based retrieval.
- Stores the generated knowledge in JSON and FAISS files.

### 3. Insights Dashboard

Provides a business-oriented view of prospecting results.

- Interactive filtering by industry, region, and country.
- Key performance indicators for prospect conversion potential.
- Visual analysis of industries and geographical markets.
- Identification of underperforming industries.
- Automated PDF report generation.

### 4. AI Assistant

A Retrieval-Augmented Generation (RAG) assistant that answers questions about the scored prospect data.

- Retrieves relevant information from the FAISS knowledge base.
- Uses retrieved context to generate responses.
- Supports OpenAI models and locally hosted LLMs through LM Studio.
- Provides prospect-related answers and strategic recommendations.

## System Workflow

```mermaid

flowchart TB
    U["User"] --> UI

    subgraph APP["Presentation Layer — Streamlit"]
        UI["Main Interface"]
        LS["Lead Scoring"]
        KB["Knowledge Base Builder"]
        DB["Insights Dashboard"]
        AS["AI Assistant"]

        UI --> LS
        UI --> KB
        UI --> DB
        UI --> AS
    end

    subgraph ML["Machine Learning Pipeline"]
        L["Labeled Dataset"]
        UL["Unlabeled Dataset"]
        FE["Feature Engineering"]
        TRAIN["Model Training & Hyperparameter Tuning"]
        CAL["Probability Calibration"]
        TH["Decision Threshold Optimization"]
        XGB["XGBoost Model"]
        SCORE["Scored Leads — Probabilities & Categories"]

        L --> FE
        UL --> FE
        FE --> TRAIN --> CAL --> TH --> XGB
        XGB --> SCORE
    end

    LS --> L
    LS --> UL
    LS --> SCORE

    subgraph KNOW["Knowledge Base Construction"]
        QAG["Q&A Generation"]
        EMB["Sentence Transformers\nall-MiniLM-L6-v2"]
        INDEX["FAISS Vector Index"]
        MAP["Q&A ID Mapping"]

        QAG --> EMB --> INDEX
        QAG --> MAP
    end

    SCORE --> QAG
    SCORE --> DB

    subgraph BI["Business Intelligence"]
        FILTER["Industry / Country / Region Filters"]
        KPI["KPIs & Performance Metrics"]
        VIZ["Interactive Visualizations"]
        ALERT["Underperforming Sector Alerts"]
        PDF["PDF Report Generation"]

        FILTER --> KPI
        FILTER --> VIZ
        FILTER --> ALERT
        KPI --> PDF
        VIZ --> PDF
    end

    DB --> FILTER

    subgraph RAG["Retrieval-Augmented Generation"]
        QUERY["User Business Query"]
        QEMB["Query Embedding"]
        SEARCH["FAISS Similarity Search"]
        CHECK{"Relevant Match?"}
        CONTEXT["Retrieved Q&A Context"]
        FALLBACK["Fallback Response"]
        PROMPT["Prompt Construction"]
        LLM{"Selected LLM Backend"}
        OPENAI["OpenAI API"]
        LOCAL["LLaMA via LM Studio"]
        PARSE["Response Parsing"]
        ANSWER["Answer & Recommendations"]

        QUERY --> QEMB --> SEARCH --> CHECK
        CHECK -- No --> FALLBACK
        CHECK -- Yes --> CONTEXT --> PROMPT --> LLM
        LLM --> OPENAI
        LLM --> LOCAL
        OPENAI --> PARSE
        LOCAL --> PARSE
        PARSE --> ANSWER
    end

    AS --> QUERY
    INDEX --> SEARCH
    MAP --> CONTEXT

    classDef interface fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef ml fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef knowledge fill:#f3e8ff,stroke:#9333ea,color:#581c87
    classDef business fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef rag fill:#fee2e2,stroke:#dc2626,color:#7f1d1d

    class UI,LS,KB,DB,AS interface
    class L,UL,FE,TRAIN,CAL,TH,XGB,SCORE ml
    class QAG,EMB,INDEX,MAP knowledge
    class FILTER,KPI,VIZ,ALERT,PDF business
    class QUERY,QEMB,SEARCH,CHECK,CONTEXT,FALLBACK,PROMPT,LLM,OPENAI,LOCAL,PARSE,ANSWER rag

```

## Methodology

The project follows **CRISP-DM (Cross-Industry Standard Process for Data Mining)**, an iterative and business-oriented methodology.

Its main phases are:

1. **Business Understanding:** Identify the prospecting challenge and define the business objectives.
2. **Data Understanding:** Explore the available data, identify patterns, and understand relevant variables.
3. **Data Preparation:** Clean and transform the data and perform feature engineering.
4. **Modeling:** Develop machine learning models for prospect conversion prediction.
5. **Evaluation:** Assess model effectiveness against the project's objectives.
6. **Deployment:** Integrate the developed solution into an interactive application.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming language | Python |
| Application interface | Streamlit |
| Machine learning | XGBoost, Scikit-learn |
| Data processing | Pandas, NumPy |
| Feature engineering | Python, Scikit-learn |
| Embeddings | Sentence Transformers |
| Vector search | FAISS |
| Generative AI | OpenAI API, LLaMA through LM Studio |
| RAG | Retrieval-Augmented Generation |
| Visualization | Plotly |
| PDF reports | ReportLab |

## Project Structure

```text
.
├── main.py
├── ML_workflow.py
├── Feature_Engineering/
│   └── utils.py
├── B2b_Qa_Generator.py
├── faiss_engine.py
├── rag_engine.py
├── Assistant.py
├── Dashboard.py
├── assistant.css
├── requirements.txt
├── assets/
└── outputs/                 # Generated files
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Yusuf-BR/Graduation-Project.git
cd Graduation-Project
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure the LLM

For the OpenAI backend, create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_api_key
```

Alternatively, use the local LM Studio backend. Start its local server and make sure the configured model is available at the application's expected endpoint.

### 5. Run the application

```bash
streamlit run main.py
```

## Usage

1. Open the **Lead Scoring** page and upload a labeled dataset and an unlabeled dataset.
2. Generate conversion probabilities and download the scored dataset.
3. Open the **Knowledge Base Builder** and upload the scored dataset.
4. Allow the application to generate Q&A pairs and build the FAISS index.
5. Explore prospecting results through the **Insights** dashboard.
6. Use the **Assistant** to ask questions and obtain recommendations based on the generated knowledge base.

## Project Scope and Limitations

This project is an academic prototype intended to demonstrate how machine learning and generative AI can support business prospecting.

- Input datasets must follow the expected structure used by the preprocessing pipeline.
- The assistant requires either an OpenAI API configuration or a compatible local LM Studio setup.
- The knowledge base must be generated before the RAG assistant can use it.
- The application is not presented as a production-ready enterprise platform.

## Author

**Youssef Ben Romdhane**

Graduation Project — Big Data and Data Analysis  
Higher Institute of Multimedia Arts of Manouba (ISAMM)  
University of Manouba — Tunisia  
Academic Year: 2024–2025

**Host Organization:** Visionary Ventures Consulting (VVC)

## Documentation

[Read the Graduation Project Report](docs/Graduation_project_report.pdf)
