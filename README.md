# Tech Challenge Fase 04 — Previsão de Ações com LSTM

**FIAP — Deep Learning e IA**

Modelo LSTM para prever o preço de fechamento de ações (ticker configurável via Yahoo Finance), com pipeline completa de treinamento e API REST para inferência.

---

## Requisitos do edital

| # | Requisito | Implementação |
|---|-----------|---------------|
| 1 | Coleta e pré-processamento | `src/data/` + yfinance |
| 2 | Modelo LSTM + métricas | `src/model/` — MAE, RMSE, MAPE |
| 3 | Salvamento do modelo | `artifacts/model.keras`, `scaler.pkl`, `metadata.json` |
| 4 | API REST | FastAPI — `/predict`, `/health`, `/docs` |
| 5 | Monitoramento | `/metrics` (Prometheus), logs e tempo de resposta |

---

## Estrutura do projeto

```text
TECH4/
├── src/            # Código-fonte (dados, modelo, API)
├── scripts/        # Pipeline de treino e teste de carga
├── tests/          # Testes automatizados
├── artifacts/      # Modelo treinado (gerado)
├── data/           # Dados brutos e processados
├── reports/        # Métricas e gráficos
├── config.yaml     # Hiperparâmetros e caminhos
├── Dockerfile      # Imagem da API
└── docker-compose.yml
```

---

## Pré-requisitos

- Python 3.11+
- Docker (opcional, para deploy em contêiner)

---

## Instalação

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS
pip install -r requirements.txt
```

---

## Uso

### 1. Treinar o modelo

Executa download dos dados, pré-processamento, treino LSTM e salvamento dos artefatos:

```bash
python scripts/run_pipeline.py
```

Saídas principais:

- `artifacts/` — modelo, scaler e metadados
- `reports/metrics.json` — MAE, RMSE, MAPE
- `data/raw/*.csv` — histórico baixado do Yahoo Finance

### 2. Subir a API localmente

```bash
uvicorn src.api.main:app --reload --port 8000
```

Documentação interativa: http://localhost:8000/docs

### 3. Exemplo de predição

Envie pelo menos 60 valores de fechamento (`lookback` padrão):

```bash
curl -X POST http://localhost:8000/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"close\": [98.1, 98.5, 99.0, ...], \"steps\": 1}"
```

### 4. Docker

Treine o modelo antes do build para gerar `artifacts/`:

```bash
python scripts/run_pipeline.py
docker compose up --build
```

### 5. Testes

```bash
pytest -v
```

### 6. Monitoramento

```bash
python scripts/load_test.py http://localhost:8000
curl http://localhost:8000/metrics
```

Endpoints úteis: `/health`, `/ready`, `/metadata`, `/metrics`.

---

## Configuração

Parâmetros em [`config.yaml`](config.yaml) ou variáveis de ambiente:

| Variável | Padrão | Descrição |
|----------|--------|-----------|
| `SYMBOL` | DIS | Ticker Yahoo Finance |
| `START_DATE` | 2018-01-01 | Início dos dados |
| `END_DATE` | 2024-07-20 | Fim dos dados |
| `ARTIFACTS_PATH` | artifacts/ | Pasta do modelo |
| `PORT` | 8000 | Porta da API |

---

## Métricas de avaliação

Após o treino, consulte `reports/metrics.json`:

- **MAE** — erro absoluto médio
- **RMSE** — raiz do erro quadrático médio
- **MAPE** — erro percentual absoluto médio

---

## Deploy em nuvem (opcional)

1. Treine localmente e inclua `artifacts/` no deploy (ou gere no CI).
2. Publique com o `Dockerfile` em Render, Railway, Azure ou similar.
3. Registre a URL da API em produção neste README.

---


