# End-to-End Machine Learning Pipeline com Apache Airflow

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Apache Airflow](https://img.shields.io/badge/Apache%20Airflow-2.10.1-017CEE?style=for-the-badge&logo=Apache%20Airflow&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Processing-150458?style=for-the-badge&logo=pandas&logoColor=white)

> **Resumo Executivo:** Prova de conceito (PoC) de engenharia de Machine Learning que estrutura e automatiza o ciclo completo de vida de um modelo preditivo — ingestão, pré-processamento, treinamento, avaliação e inferência — utilizando **Apache Airflow 2.10.1** em ambiente local desacoplado.

---

## 1. Problema de Negócio e Decisão Arquitetural

Modelos de Machine Learning mantidos exclusivamente em scripts isolados ou Jupyter Notebooks dificultam o re-treinamento recorrente, a rastreabilidade de falhas e a padronização das etapas de pré-processamento.

Este projeto transforma um fluxo analítico manual em um **pipeline orquestrado e reproduzível**, projetado inicialmente em ambiente local leve (`Airflow Standalone` + `SequentialExecutor` / `LocalExecutor` e persistência em sistema de arquivos/SQLite) para validar a lógica das DAGs e o isolamento de tarefas antes do empacotamento em containers e migração para nuvem.

### Principais Características Implementadas
* **Orquestração Modular:** Separação clara entre extração/tratamento de dados, treinamento, validação de métricas e geração de predições.
* **Controle de Qualidade (Quality Gate):** Avaliação automatizada de performance antes da disponibilização do artefato final do modelo.
* **Rastreabilidade:** Logs centralizados por tarefa na interface web do Airflow, facilitando diagnóstico de falhas e reprocessamento (*backfill*).

---

## 2. Arquitetura do Fluxo

```text
[Dados Brutos (CSV / Fonte Local)]
               │
               ▼
┌──────────────────────────────────────────────────────────┐
│  1. Ingestão & Pré-processamento (Pandas)                │
│     Limpeza ──▶ Tratamento de Nulos ──▶ Feature Eng.     │
└──────────────────────────────┬───────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────┐
│  2. Treinamento & Avaliação (Scikit-learn)               │
│     Split Treino/Teste ──▶ Fit ──▶ Cálculo de Métricas   │
└──────────────────────────────┬───────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────┐
│  3. Persistência & Inferência                            │
│     Serialização (.pkl/.joblib) ──▶ Predições em Lote    │
└──────────────────────────────────────────────────────────┘
```

*(Nota: Adicione aqui uma captura de tela da aba **Graph** ou **Grid** do Airflow mostrando a DAG executada com sucesso).*

---

## 3. Stack Tecnológica

* **Orquestração:** Apache Airflow `2.10.1`
* **Manipulação e Engenharia de Dados:** Python `3.11`, Pandas
* **Modelagem Preditiva:** Scikit-learn
* **Metadados e Persistência Local:** SQLite (banco padrão do Airflow Standalone) e armazenamento estruturado local
* **Versionamento:** Git & GitHub

---

## 4. Estrutura do Repositório

```text
AirflowProjectML/
├── dags/
│   └── [nome_da_sua_dag].py      # Definição da DAG, agendamento e encadeamento das tasks
├── src/                          # Módulos Python desacoplados (ETL, treino, avaliação)
├── data/                         # Dados de entrada, intermediários e predições geradas
├── models/                       # Artefatos dos modelos treinados
├── requirements.txt              # Dependências do projeto
└── README.md
```

---

## 5. Métricas e Resultados do Modelo

* **Problema Modelado:** `[Ex: Classificação de churn / Previsão de demanda / Risco de crédito]`
* **Algoritmo Utilizado:** `[Ex: RandomForestClassifier / GradientBoosting / LogisticRegression]`
* **Performance em Validação:**
  * **Acurácia / ROC-AUC:** `[0.XX]`
  * **F1-Score:** `[0.XX]`
  * **Precision / Recall:** `[0.XX / 0.XX]`

---

## 6. Como Executar Localmente

### Pré-requisitos
* Python `3.11` (recomendado o uso de ambiente virtual via `conda` ou `venv`)
* Sistema operacional Linux ou macOS (em Windows, recomenda-se WSL2)

### Passo a passo de instalação

```bash
# 1. Clone o repositório
git clone https://github.com/MigguuelT/AirflowProjectML.git
cd AirflowProjectML

# 2. Crie e ative um ambiente virtual isolado (exemplo com Conda)
conda create -n airflow_ml python=3.11 -y
conda activate airflow_ml

# 3. Instale o Apache Airflow 2.10.1 utilizando o arquivo oficial de constraints
AIRFLOW_VERSION=2.10.1
PYTHON_VERSION="$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
CONSTRAINT_URL="https://raw.githubusercontent.com/apache/airflow/constraints-${AIRFLOW_VERSION}/constraints-${PYTHON_VERSION}.txt"

pip install "apache-airflow==${AIRFLOW_VERSION}" --constraint "${CONSTRAINT_URL}"

# 4. Instale as bibliotecas de Ciência de Dados
pip install pandas scikit-learn
```

### Inicializando o Airflow

```bash
# Define a pasta atual do projeto como diretório raiz do Airflow
export AIRFLOW_HOME=$(pwd)

# Inicializa o banco SQLite, cria usuário admin e sobe Webserver + Scheduler
airflow standalone
```

1. Copie a senha do usuário `admin` exibida no terminal durante a inicialização (ou consulte o arquivo `standalone_admin_password.txt`).
2. Acesse `http://localhost:8080` no navegador.
3. Localize a DAG do projeto, ative o seletor (*Unpause DAG*) e clique em **Trigger DAG** para acompanhar a execução das etapas.

---

## 7. Roadmap de Evolução

* [ ] **Containerização:** Empacotar o ambiente com `Dockerfile` e `docker-compose.yaml` (`LocalExecutor` + PostgreSQL) para eliminar dependências do sistema operacional hospedeiro.
* [ ] **Experiment Tracking:** Integrar **MLflow** para versionamento formal de hiperparâmetros, métricas e modelos.
* [ ] **Validação de Dados:** Adicionar contratos de schema com **Pandera** antes da etapa de treinamento.
* [ ] **Deploy em Nuvem:** Migrar armazenamento de artefatos e dados para **Google Cloud Storage (GCS)** e **BigQuery**.

---

## Autor

**Miguel Torikachvili** — Data Scientist & MLOps  
[LinkedIn](https://www.linkedin.com/in/SEU-PERFIL-AQUI) • [GitHub](https://github.com/MigguuelT)
