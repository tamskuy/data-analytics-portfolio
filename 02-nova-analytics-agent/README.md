# NOVA – AI-Powered Analytics Agent

An AI-powered analytics assistant designed to simplify data exploration, querying, and analysis through natural language interactions.

NOVA combines Large Language Models (LLMs), database querying, Python-based data processing, and interactive visualization in a single application.

## Overview

NOVA is a locally operated analytics assistant built with Python and Streamlit. It allows users to interact with datasets, explore data characteristics, generate analytical queries, and visualize results through a conversational interface.

The project explores how AI can support analytical workflows by reducing the complexity of writing SQL queries and performing repetitive data exploration tasks.

## Key Features

- **Natural Language Interaction:** Ask analytical questions using everyday language.
- **SQL Analytics:** Generate and execute SQL queries against supported databases.
- **Dataset Analysis:** Upload CSV and Excel files for data exploration and analysis.
- **Automated Data Profiling:** Inspect dataset structures, column types, and data characteristics.
- **Python-Based Analysis:** Perform analytical operations using Python.
- **Data Visualization:** Generate interactive charts to communicate analytical findings.
- **Conversation History:** Maintain previous interactions within the application.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| AI / LLM | Ollama, Qwen 2.5 |
| Database | Microsoft SQL Server |
| Data Processing | Pandas, DuckDB |
| Query Validation | SQLGlot |
| Visualization | Plotly |
| File Processing | OpenPyXL |

## Project Structure

```text
02-nova-analytics-agent/
├── app.py
├── agent.py
├── assistant_core.py
├── dataset_agent.py
├── chat_storage.py
├── ollama_client.py
├── check_versions.py
├── business_metrics.json
├── business_rules.json
├── schema_context.json
├── schema_context.txt
├── schema_relationships.json
├── agent_context.txt
├── nova_debug_prompt.txt
├── requirements.txt
├── requirements-assistant.txt
├── requirements-multisource.txt
├── 01_Data_Exploration.ipynb
├── 02_SQL_Analytics.ipynb
└── README.md
```

## Installation & Setup

### Prerequisites

- Python
- Ollama
- Qwen 2.5 model
- Microsoft SQL Server (for database-based analytics)

### 1. Clone the Repository

```bash
git clone https://github.com/tamskuy/data-analytics-portfolio.git
cd data-analytics-portfolio/02-nova-analytics-agent
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the AI Model

Install and run Ollama, then pull the model:

```bash
ollama pull qwen2.5:7b
```

### 5. Run the Application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal to access NOVA.

## Notebooks

The repository also includes analytical notebooks:

- `01_Data_Exploration.ipynb` – Dataset exploration and preliminary analysis.
- `02_SQL_Analytics.ipynb` – SQL-based analytical exercises.

## Project Status

NOVA is an ongoing personal development project focused on exploring AI-assisted analytics, natural language querying, and automated data analysis workflows.


## Application Screenshots

### 1. NOVA Main Interface

![NOVA Main Interface](screenshots/01-nova-home.png)

### 2. SQL Analytics

![SQL Analytics](screenshots/02-sql-analytics.png)

### 3. Additional Analysis

![Additional Analysis](screenshots/03-additional-analysis.png)

### 4. Data Visualization

![Data Visualization](screenshots/04-data-visualization.png)


## Author

**Rama Harris Egatama**

Information Systems Student | Data Analytics & Business Intelligence

- GitHub: [@tamskuy](https://github.com/tamskuy)
- Email: rama.harrisegatama03@gmail.com
