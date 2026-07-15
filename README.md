# Tech Challenge Fase 04 — Previsão de Ações com LSTM

Projeto desenvolvido para o Tech Challenge da Fase 04 da Pós-Tech da FIAP.

A solução utiliza uma rede neural recorrente LSTM para prever o próximo preço de fechamento da ação da The Walt Disney Company (`DIS`) com base nos 60 fechamentos anteriores.

O projeto contempla:

- coleta de dados históricos;
- validação e pré-processamento;
- análise exploratória;
- criação de um modelo baseline;
- treinamento e refinamento de uma LSTM;
- avaliação com MAE, RMSE e MAPE;
- disponibilização do modelo por uma API REST;
- documentação com Swagger/OpenAPI;
- monitoramento com métricas Prometheus;
- logs estruturados;
- testes automatizados;
- conteinerização com Docker;
- teste de carga concorrente.

> Este projeto foi desenvolvido para fins acadêmicos e não representa uma recomendação de investimento.

---

## Objetivo

Criar um pipeline completo de Machine Learning capaz de:

1. coletar dados históricos de uma ação;
2. validar e preparar a série temporal;
3. criar sequências para treinamento;
4. treinar e avaliar um modelo LSTM;
5. salvar os artefatos necessários para inferência;
6. disponibilizar previsões por meio de uma API REST;
7. monitorar o desempenho e os recursos utilizados pela aplicação.

---

## Fluxo da solução

```text
Yahoo Finance
      │
      ▼
Coleta e validação dos dados
      │
      ▼
Análise exploratória
      │
      ▼
Pré-processamento e criação das sequências
      │
      ├──────────────► Modelo baseline
      │
      ▼
Treinamento e refinamento da LSTM
      │
      ▼
Avaliação com MAE, RMSE e MAPE
      │
      ▼
model.keras + scaler.pkl + metadata.json
      │
      ▼
API REST com FastAPI
      │
      ├──────────────► Swagger/OpenAPI
      ├──────────────► Métricas Prometheus
      ├──────────────► Logs estruturados
      └──────────────► Docker
```

---

## Requisitos atendidos

| Requisito | Implementação |
|---|---|
| Coleta dos dados | Yahoo Finance por meio da biblioteca `yfinance` |
| Pré-processamento | Validação, normalização e criação de janelas temporais |
| Modelo preditivo | Rede neural recorrente LSTM com TensorFlow/Keras |
| Ajuste de hiperparâmetros | Experimentos e refinamentos com diferentes configurações |
| Avaliação | MAE, RMSE e MAPE |
| Persistência | Modelo Keras, scaler e metadados |
| API REST | FastAPI |
| Documentação da API | Swagger/OpenAPI |
| Monitoramento | Prometheus, logs estruturados e tempo de inferência |
| Testes | Pytest e FastAPI TestClient |
| Contêiner | Docker e Docker Compose |
| Teste de carga | Requisições concorrentes com `httpx` |

---

## Tecnologias utilizadas

- Python 3.11
- TensorFlow e Keras
- Pandas
- NumPy
- Scikit-learn
- yfinance
- FastAPI
- Uvicorn
- Pydantic
- Prometheus Client
- Pytest
- HTTPX
- Docker
- Docker Compose

---

## Configuração final

| Parâmetro | Valor |
|---|---:|
| Ação | `DIS` |
| Data inicial | `2018-01-01` |
| Data final configurada | `2026-07-01` |
| Último pregão coletado | `2026-06-30` |
| Lookback | 60 pregões |
| Horizonte | 1 pregão |
| Treino | 70% |
| Validação | 15% |
| Teste | 15% |
| Unidades LSTM | 64 |
| Dropout | 0,0 |
| Learning rate | 0,001 |
| Batch size | 32 |
| Limite de épocas | 250 |
| Early stopping | 20 épocas |
| Melhor época | 121 |
| Seed | 42 |

A data final informada ao Yahoo Finance é exclusiva. Por isso, embora a configuração termine em `2026-07-01`, o último pregão presente nos dados é `2026-06-30`.

---

## Resultados do modelo

A coleta resultou em 2.134 registros históricos. Após a criação das janelas com lookback de 60 pregões, foram obtidas 2.074 sequências.

A divisão dos dados foi realizada cronologicamente, sem embaralhamento:

| Conjunto | Amostras |
|---|---:|
| Treinamento | 1.451 |
| Validação | 311 |
| Teste | 312 |
| Total | 2.074 |

A separação cronológica evita que informações futuras sejam utilizadas durante o treinamento.

### Experimento selecionado

O modelo final foi escolhido pela menor perda no conjunto de validação.

| Parâmetro | Valor |
|---|---:|
| Experimento | `refine_04_no_dropout_extended` |
| Unidades LSTM | 64 |
| Dropout | 0,0 |
| Learning rate | 0,001 |
| Batch size | 32 |
| Limite de épocas | 250 |
| Melhor época | 121 |
| Early stopping patience | 20 |
| Menor `val_loss` | 0,00018956 |

O limite de 250 épocas foi utilizado como teto. O `EarlyStopping` permitiu identificar o melhor ponto do treinamento sem manter o modelo treinando indefinidamente após a estabilização da validação.

### Métricas no conjunto de teste

| Modelo | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| Baseline de persistência | **1,2934** | **1,9062** | **1,2398%** |
| LSTM final | 1,2947 | 1,9141 | 1,2417% |

O baseline utiliza a estratégia de considerar que o próximo fechamento será igual ao último fechamento conhecido. Essa é uma referência forte para previsões financeiras de apenas um pregão à frente.

A LSTM apresentou resultados muito próximos do baseline:

| Métrica | Diferença aproximada da LSTM |
|---|---:|
| MAE | 0,10% maior |
| RMSE | 0,42% maior |
| MAPE | 0,16% maior |

Embora a LSTM não tenha superado o baseline, o refinamento reduziu consideravelmente os erros em relação às primeiras versões do modelo. A comparação foi mantida para apresentar os resultados de forma transparente e tecnicamente fundamentada.

Os resultados completos estão disponíveis em:

- [`reports/experiment_results.json`](reports/experiment_results.json)
- [`reports/refinement_results.json`](reports/refinement_results.json)
- [`artifacts/metadata.json`](artifacts/metadata.json)

### Curva de treinamento e validação

O gráfico apresenta a evolução da função de perda durante o treinamento do modelo final.

![Curva de perda de treinamento e validação](docs/images/loss_curve.png)

A melhor perda de validação foi encontrada na época 121.

### Valores reais e previstos

O gráfico abaixo compara os valores reais do conjunto de teste com as previsões produzidas pela LSTM.

![Valores reais e previstos pela LSTM](docs/images/lstm_real_vs_predicted.png)

O modelo acompanha a tendência geral da série, mas tende a suavizar mudanças mais abruptas no preço.

### Comparação entre LSTM e baseline

![Comparação entre valores reais, LSTM e baseline](docs/images/models_real_vs_predicted.png)

Como o baseline repete o último fechamento conhecido, ele acompanha de perto os valores reais em previsões de apenas um passo à frente. A LSTM final ficou praticamente empatada com essa referência.

---

## Estrutura do projeto

```text
TECHCHALLENGE4/
├── artifacts/
│   ├── model.keras
│   ├── scaler.pkl
│   └── metadata.json
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
│   └── images/
│       ├── loss_curve.png
│       ├── lstm_real_vs_predicted.png
│       └── models_real_vs_predicted.png
│
├── reports/
│   ├── experiment_results.csv
│   ├── experiment_results.json
│   ├── refinement_results.csv
│   ├── refinement_results.json
│   └── load_test_results.json
│
├── scripts/
│   ├── evaluate_current_model.py
│   ├── exploratory_analysis.py
│   ├── load_test.py
│   ├── plot_predictions.py
│   ├── promote_best_model.py
│   ├── run_baseline.py
│   ├── run_experiments.py
│   ├── run_pipeline.py
│   └── validate_data.py
│
├── src/
│   ├── api/
│   ├── artifacts/
│   ├── data/
│   └── model/
│
├── tests/
│   ├── test_api.py
│   └── test_preprocess.py
│
├── config.yaml
├── Dockerfile
├── docker-compose.yml
├── pytest.ini
├── requirements.txt
└── README.md
```

### Principais módulos

| Diretório | Responsabilidade |
|---|---|
| `src/data` | Coleta e pré-processamento dos dados |
| `src/model` | Criação, treinamento e avaliação da LSTM |
| `src/artifacts` | Carregamento e utilização dos artefatos |
| `src/api` | Endpoints, schemas, inferência, logs e métricas |
| `scripts` | Execução das etapas do projeto |
| `tests` | Testes automatizados |
| `artifacts` | Modelo, scaler e metadados finais |
| `reports` | Resultados dos experimentos e testes |
| `docs/images` | Gráficos apresentados na documentação |

---

## Instalação

### Clonar o repositório

```bash
git clone https://github.com/BernardoBarro/TECHCHALLENGE4.git
cd TECHCHALLENGE4
```

### Criar o ambiente virtual

```bash
python -m venv .venv
```

No Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

No Linux ou macOS:

```bash
source .venv/bin/activate
```

### Instalar as dependências

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## Configuração

Os parâmetros principais estão no arquivo [`config.yaml`](config.yaml).

```yaml
symbol: DIS
start_date: "2018-01-01"
end_date: "2026-07-01"
lookback: 60
forecast_horizon: 1
train_ratio: 0.70
val_ratio: 0.15
test_ratio: 0.15
random_seed: 42

model:
  lstm_units: 64
  dropout: 0.0
  learning_rate: 0.001
  batch_size: 32
  epochs: 250
  early_stopping_patience: 20
```

---

## Executar o pipeline

O pipeline principal realiza coleta, pré-processamento, treinamento, avaliação e persistência dos artefatos.

```bash
python scripts/run_pipeline.py
```

Para utilizar o arquivo de dados já coletado:

```bash
python scripts/run_pipeline.py --skip-download
```

> O repositório já contém os artefatos do modelo final. Não é necessário treinar novamente para iniciar a API.

---

## Scripts auxiliares

| Script | Finalidade |
|---|---|
| `validate_data.py` | Valida coleta, datas, valores e divisões dos dados |
| `exploratory_analysis.py` | Gera a análise exploratória |
| `run_baseline.py` | Avalia o baseline de persistência |
| `evaluate_current_model.py` | Avalia o modelo salvo e compara com o baseline |
| `plot_predictions.py` | Gera gráficos de valores reais e previstos |
| `run_experiments.py` | Executa experimentos de hiperparâmetros |
| `promote_best_model.py` | Promove o experimento escolhido para os artefatos finais |
| `load_test.py` | Executa o teste de carga da API |

### Executar os experimentos iniciais

```bash
python scripts/run_experiments.py --suite initial
```

### Executar os refinamentos

```bash
python scripts/run_experiments.py --suite refinement
```

### Promover o melhor refinamento

```bash
python scripts/promote_best_model.py --results-file refinement_results.json
```

---

## Executar a API localmente

Com o ambiente virtual ativo:

```bash
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

A documentação interativa estará disponível em:

```text
http://127.0.0.1:8000/docs
```

---

## Endpoints

| Método | Endpoint | Descrição |
|---|---|---|
| `GET` | `/health` | Verifica se a API está respondendo |
| `GET` | `/ready` | Verifica se o modelo está carregado |
| `GET` | `/metadata` | Retorna informações do modelo |
| `POST` | `/predict` | Gera uma previsão |
| `GET` | `/metrics` | Expõe as métricas Prometheus |
| `GET` | `/docs` | Documentação Swagger |
| `GET` | `/openapi.json` | Especificação OpenAPI |

O modelo aceita no mínimo 60 preços positivos e finitos e prevê um único passo à frente.

---

## Exemplos de utilização da API

### Verificar a saúde da aplicação

```bash
curl http://127.0.0.1:8000/health
```

Resposta:

```json
{
  "status": "ok"
}
```

### Verificar se o modelo está pronto

```bash
curl http://127.0.0.1:8000/ready
```

Resposta:

```json
{
  "ready": true,
  "model_loaded": true,
  "symbol": "DIS"
}
```

### Consultar os metadados

```bash
curl http://127.0.0.1:8000/metadata
```

Resposta:

```json
{
  "model_version": "1.0.0",
  "symbol": "DIS",
  "lookback": 60,
  "forecast_horizon": 1,
  "metrics": {
    "mae": 1.2947068214416504,
    "rmse": 1.9141486883163452,
    "mape": 1.241727352142334
  }
}
```

### Gerar uma previsão

A requisição deve possuir pelo menos 60 preços positivos e finitos. Quando mais de 60 valores são enviados, o modelo utiliza os 60 fechamentos mais recentes.

```bash
curl --request POST \
  --url http://127.0.0.1:8000/predict \
  --header "Content-Type: application/json" \
  --data '{
    "close": [
      95.2, 95.4, 95.6, 95.8, 96.0,
      96.2, 96.4, 96.6, 96.8, 97.0,
      97.2, 97.4, 97.6, 97.8, 98.0,
      98.2, 98.4, 98.6, 98.8, 99.0,
      99.2, 99.4, 99.6, 99.8, 100.0,
      100.2, 100.4, 100.6, 100.8, 101.0,
      101.2, 101.4, 101.6, 101.8, 102.0,
      102.2, 102.4, 102.6, 102.8, 103.0,
      103.2, 103.4, 103.6, 103.8, 104.0,
      104.2, 104.4, 104.6, 104.8, 105.0,
      105.2, 105.4, 105.6, 105.8, 106.0,
      106.2, 106.4, 106.6, 106.8, 107.0
    ],
    "steps": 1
  }'
```

Exemplo de resposta:

```json
{
  "symbol": "DIS",
  "predictions": [
    106.83078002929688
  ],
  "horizon": 1,
  "lookback_used": 60,
  "currency": "USD",
  "generated_at": "2026-07-14T22:31:11.367845+00:00"
}
```

O campo `predictions` contém o fechamento previsto para o próximo pregão.

### Exemplo no PowerShell

```powershell
$close = 1..60 |
ForEach-Object {
    [math]::Round(
        95 + ($_ * 0.2),
        2
    )
}

$body = @{
    close = $close
    steps = 1
} | ConvertTo-Json

Invoke-RestMethod `
    -Method Post `
    -Uri "http://127.0.0.1:8000/predict" `
    -ContentType "application/json" `
    -Body $body
```

### Horizonte não suportado

O modelo foi treinado para apenas um passo à frente. Uma requisição com `steps` maior que 1 retorna HTTP 400.

Exemplo de resposta:

```json
{
  "detail": "O modelo suporta no máximo 1 passo(s) de previsão."
}
```

### Janela insuficiente

Uma requisição com menos de 60 fechamentos retorna HTTP 400.

Exemplo de resposta:

```json
{
  "detail": "Janela insuficiente: envie pelo menos 60 valores em 'close'."
}
```

O texto da resposta também pode conter um identificador de requisição para rastreamento nos logs.

---

## Testes automatizados

Execute a suíte completa:

```bash
python -m pytest -v
```

Os testes cobrem:

- pré-processamento;
- health check;
- readiness;
- metadados;
- documentação OpenAPI;
- previsão válida;
- janela insuficiente;
- preços não positivos;
- valores não finitos;
- horizonte não suportado;
- limite máximo de valores;
- métricas;
- cabeçalho de rastreamento;
- campos obrigatórios.

---

## Docker

Os artefatos finais já estão versionados e são copiados para a imagem.

### Construir e iniciar

```bash
docker compose up --build --detach
```

### Verificar o estado

```bash
docker compose ps
```

O contêiner deve aparecer como:

```text
healthy
```

### Acompanhar os logs

```bash
docker compose logs --follow api
```

### Encerrar

```bash
docker compose down
```

A aplicação é executada com um usuário interno sem privilégios de administrador.

---

## Monitoramento

A API disponibiliza métricas compatíveis com Prometheus em:

```text
http://127.0.0.1:8000/metrics
```

Entre as métricas disponíveis estão:

| Métrica | Descrição |
|---|---|
| `http_requests_total` | Quantidade de chamadas por método, rota e status |
| `http_request_duration_seconds` | Distribuição do tempo total das requisições |
| `predict_inference_duration_seconds` | Tempo utilizado apenas pela inferência |
| `app_process_resident_memory_bytes` | Memória RAM utilizada pela aplicação |
| `process_cpu_seconds_total` | Tempo acumulado de CPU |
| `process_resident_memory_bytes` | Memória do processo medida pelo coletor padrão |

Os logs são estruturados em JSON e incluem:

- horário UTC;
- nível do log;
- identificador da requisição;
- método HTTP;
- rota;
- status;
- duração total;
- duração da inferência.

Exemplo:

```json
{
  "timestamp": "2026-07-15T01:20:00+00:00",
  "level": "INFO",
  "request_id": "5bd7f080-53fd-4ef0-a93e-f852f9107097",
  "path": "/predict",
  "method": "POST",
  "status": 200,
  "duration_ms": 200.5,
  "inference_ms": 39.34
}
```

O cabeçalho `X-Request-ID` permite relacionar a resposta recebida com o registro correspondente nos logs.

No Docker, os logs utilizam rotação automática com limite de três arquivos de aproximadamente 10 MB.

---

## Teste de carga

Com a API em execução:

```bash
python scripts/load_test.py \
    http://127.0.0.1:8000 \
    --requests 100 \
    --concurrency 5 \
    --warmup 5
```

No PowerShell:

```powershell
python scripts/load_test.py `
    http://127.0.0.1:8000 `
    --requests 100 `
    --concurrency 5 `
    --warmup 5
```

O relatório é salvo em:

```text
reports/load_test_results.json
```

### Resultado obtido

O teste foi executado localmente contra a API em Docker, utilizando cinco requisições simultâneas.

| Configuração | Resultado |
|---|---:|
| Requisições medidas | 100 |
| Requisições de aquecimento | 5 |
| Concorrência | 5 |
| Sucessos | 100 |
| Falhas | 0 |
| Taxa de erro | 0,00% |
| Tempo total | 4,01 segundos |
| Throughput | 24,92 requisições/segundo |
| Latência mínima | 193,28 ms |
| Latência média | 200,50 ms |
| Mediana | 198,76 ms |
| P95 | 211,48 ms |
| P99 | 217,20 ms |
| Latência máxima | 218,30 ms |

Durante o teste:

- todas as requisições retornaram HTTP 200;
- o contêiner permaneceu saudável;
- nenhuma exceção da aplicação foi registrada;
- as métricas Prometheus contabilizaram 105 inferências, incluindo as cinco requisições de aquecimento.

O relatório completo está disponível em:

[`reports/load_test_results.json`](reports/load_test_results.json)

---

## Artefatos finais

| Arquivo | Finalidade |
|---|---|
| `artifacts/model.keras` | Arquitetura e pesos da LSTM |
| `artifacts/scaler.pkl` | Normalização utilizada no treinamento |
| `artifacts/metadata.json` | Configuração, métricas e informações do modelo |

O modelo carregado pela API corresponde ao experimento:

```text
refine_04_no_dropout_extended
```

---

## Deploy em nuvem

O deploy em nuvem será realizado após a revisão final do projeto pelo grupo.

Quando a publicação estiver concluída, esta seção será atualizada com:

- plataforma utilizada;
- URL pública da API;
- URL da documentação Swagger;
- instruções de teste do serviço publicado.

---

## Equipe

| Integrante | E-mail |
|---|---|
| Bernardo Cenci Barro | bernardo.barro@gmail.com |
| Carlos Eduardo Araujo Del Isola | carlos.ed3@hotmail.com |
| Guilherme Klein Klug | guilherme.kleinklug@gmail.com |
| Karina Marques de Oliveira | karinamarquesp@outlook.com.br |
| Henrique Walmir Schuler | henriquewschuler@gmail.com |

---

## Licença e uso

Projeto acadêmico desenvolvido para a FIAP.

Os dados financeiros são obtidos por meio do Yahoo Finance e devem ser utilizados apenas para fins educacionais e experimentais.
