# Tech Challenge Fase 04 — Previsão de Ações com LSTM

Projeto desenvolvido para o Tech Challenge da Fase 04 da Pós-Tech em Machine Learning Engineering da FIAP.

A solução utiliza uma rede neural recorrente Long Short-Term Memory (LSTM) para prever o próximo preço de fechamento da ação da The Walt Disney Company, identificada pelo ticker `DIS`, com base nos 60 fechamentos anteriores.

O projeto contempla toda a pipeline de Machine Learning:

- coleta de dados históricos;
- validação e pré-processamento;
- análise exploratória;
- criação de um modelo baseline;
- treinamento e refinamento de uma LSTM;
- avaliação com MAE, RMSE e MAPE;
- salvamento do modelo, scaler e metadados;
- disponibilização do modelo por meio de uma API REST;
- documentação com Swagger/OpenAPI;
- monitoramento com métricas Prometheus;
- logs estruturados;
- testes automatizados;
- conteinerização com Docker;
- teste de carga concorrente.

> Este projeto foi desenvolvido para fins acadêmicos e não representa uma recomendação de investimento.

---

## Objetivo

Criar uma solução completa de Machine Learning capaz de:

1. coletar dados históricos de uma ação;
2. validar e preparar a série temporal;
3. criar sequências para o treinamento do modelo;
4. construir e treinar uma rede LSTM;
5. ajustar hiperparâmetros utilizando dados de validação;
6. avaliar o modelo com métricas adequadas;
7. salvar os artefatos necessários para inferência;
8. disponibilizar previsões por meio de uma API REST;
9. monitorar o desempenho e os recursos utilizados pela aplicação;
10. permitir a execução reproduzível por meio de Docker.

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
| Coleta de dados históricos | Yahoo Finance por meio da biblioteca `yfinance` |
| Pré-processamento | Validação, tratamento, normalização e criação de janelas temporais |
| Modelo preditivo | Rede neural recorrente LSTM com TensorFlow/Keras |
| Treinamento | Divisão cronológica entre treino, validação e teste |
| Ajuste de hiperparâmetros | Experimentos e refinamentos com diferentes configurações |
| Avaliação | MAE, RMSE e MAPE |
| Salvamento do modelo | Modelo Keras, scaler e metadados |
| API REST | FastAPI |
| Documentação da API | Swagger/OpenAPI |
| Monitoramento | Prometheus, logs estruturados, CPU, memória e tempo de inferência |
| Testes automatizados | Pytest e FastAPI TestClient |
| Contêiner para deploy | Docker e Docker Compose |
| Teste de carga | Requisições concorrentes com `httpx` |
| Vídeo demonstrativo | Entregue separadamente |
| Link público | Não aplicável, pois não foi realizado deploy em nuvem |

---

## Tecnologias utilizadas

- Python 3.11
- TensorFlow
- Keras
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
- Matplotlib
- Docker
- Docker Compose

---

## Configuração final

| Parâmetro | Valor |
|---|---:|
| Ação | `DIS` |
| Data inicial | `2018-01-01` |
| Data final configurada | `2026-07-01` |
| Primeiro pregão coletado | `2018-01-02` |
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

A coleta foi realizada com o parâmetro `auto_adjust=True`, fazendo com que os valores de fechamento considerem os ajustes históricos fornecidos pelo Yahoo Finance.

---

## Coleta e pré-processamento

A coleta resultou em 2.134 registros históricos.

O pré-processamento realiza:

- ordenação cronológica;
- remoção de datas duplicadas;
- validação de valores ausentes e inválidos;
- preenchimento limitado de valores ausentes;
- utilização da coluna `Close`;
- normalização com `MinMaxScaler`;
- criação de sequências de 60 pregões;
- separação cronológica em treino, validação e teste.

O scaler é ajustado somente sobre a porção inicial dos dados destinada ao treinamento. Dessa forma, os dados futuros de validação e teste não influenciam o cálculo da normalização.

Após a criação das janelas temporais, foram obtidas 2.074 sequências:

| Conjunto | Amostras | Formato |
|---|---:|---|
| Treinamento | 1.451 | `(1451, 60, 1)` |
| Validação | 311 | `(311, 60, 1)` |
| Teste | 312 | `(312, 60, 1)` |
| Total | 2.074 | — |

A separação foi realizada sem embaralhamento para preservar a ordem temporal e impedir que informações futuras fossem utilizadas no treinamento.

---

## Arquitetura do modelo

O modelo final possui a seguinte arquitetura:

```text
Entrada: (60, 1)
      │
      ▼
LSTM: 64 unidades
      │
      ▼
Dropout: 0,0
      │
      ▼
Dense: 1 saída
```

A saída representa o preço de fechamento previsto para o próximo pregão.

O modelo utiliza:

- otimizador Adam;
- learning rate de `0.001`;
- função de perda MSE;
- MAE como métrica auxiliar durante o treinamento;
- `EarlyStopping`;
- `ModelCheckpoint`;
- restauração dos pesos da melhor época.

---

## Seleção e refinamento do modelo

Foram executadas duas etapas de experimentação:

1. experimentos iniciais com diferentes quantidades de unidades LSTM, dropout e learning rate;
2. refinamentos sobre as configurações que apresentaram melhor desempenho.

O critério utilizado para selecionar o modelo foi a menor perda no conjunto de validação (`min_val_loss`).

O conjunto de teste foi utilizado para apresentar as métricas finais dos modelos, enquanto o ranking foi definido pela validação.

### Experimento selecionado

| Parâmetro | Valor |
|---|---:|
| Experimento | `refine_04_no_dropout_extended` |
| Unidades LSTM | 64 |
| Dropout | 0,0 |
| Learning rate | 0,001 |
| Batch size | 32 |
| Limite de épocas | 250 |
| Épocas executadas | 141 |
| Melhor época | 121 |
| Early stopping patience | 20 |
| Menor `val_loss` | 0,00018956 |

O limite de 250 épocas foi utilizado como teto. O treinamento foi interrompido na época 141 após 20 épocas sem melhora na perda de validação, mantendo os pesos correspondentes à melhor época, a época 121.

Os resultados completos estão disponíveis em:

- [`reports/experiment_results.json`](reports/experiment_results.json)
- [`reports/refinement_results.json`](reports/refinement_results.json)
- [`artifacts/metadata.json`](artifacts/metadata.json)

> Novas execuções podem apresentar pequenas variações devido às operações internas das bibliotecas de Deep Learning e às características do ambiente de execução.

---

## Métricas no conjunto de teste

As métricas utilizadas foram:

- **MAE — Mean Absolute Error:** erro absoluto médio;
- **RMSE — Root Mean Squared Error:** raiz do erro quadrático médio;
- **MAPE — Mean Absolute Percentage Error:** erro percentual absoluto médio.

### Resultado final

| Modelo | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| Baseline de persistência | **1,2934** | **1,9062** | **1,2398%** |
| LSTM final | 1,2947 | 1,9141 | 1,2417% |

O baseline utiliza a estratégia de considerar que o próximo fechamento será igual ao último fechamento conhecido.

Essa é uma referência forte para previsões financeiras de apenas um pregão à frente, pois preços consecutivos normalmente apresentam alta correlação.

A LSTM apresentou resultados muito próximos do baseline:

| Métrica | Diferença aproximada da LSTM |
|---|---:|
| MAE | 0,10% maior |
| RMSE | 0,42% maior |
| MAPE | 0,16% maior |

Embora a LSTM não tenha superado o baseline, o refinamento reduziu consideravelmente os erros em relação às primeiras configurações testadas.

A comparação com o baseline foi mantida para apresentar os resultados de forma transparente e tecnicamente fundamentada.

---

## Gráficos

### Curva de treinamento e validação

O gráfico apresenta a evolução da função de perda durante o treinamento do modelo final.

![Curva de perda de treinamento e validação](docs/images/loss_curve.png)

A menor perda de validação foi encontrada na época 121.

### Valores reais e previstos

O gráfico abaixo compara os valores reais do conjunto de teste com as previsões produzidas pela LSTM.

![Valores reais e previstos pela LSTM](docs/images/lstm_real_vs_predicted.png)

O modelo acompanha a tendência geral da série, mas tende a suavizar mudanças mais abruptas no preço.

### Comparação entre LSTM e baseline

![Comparação entre valores reais, LSTM e baseline](docs/images/models_real_vs_predicted.png)

Como o baseline repete o último fechamento conhecido, ele acompanha de perto os valores reais em previsões de apenas um passo à frente.

A LSTM final ficou praticamente empatada com essa referência.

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
├── requirements-lock.txt
└── README.md
```

### Principais módulos

| Diretório | Responsabilidade |
|---|---|
| `src/data` | Coleta e pré-processamento dos dados |
| `src/model` | Construção, treinamento e avaliação da LSTM |
| `src/artifacts` | Salvamento, carregamento e inferência com os artefatos |
| `src/api` | Endpoints, schemas, inferência, logs e métricas |
| `scripts` | Execução das diferentes etapas do projeto |
| `tests` | Testes automatizados |
| `artifacts` | Modelo, scaler e metadados finais |
| `reports` | Resultados dos experimentos e testes |
| `docs/images` | Gráficos utilizados na documentação |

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

### Atualizar o pip

```bash
python -m pip install --upgrade pip
```

### Instalar as dependências principais

```bash
python -m pip install -r requirements.txt
```

### Reproduzir exatamente o ambiente testado

O arquivo `requirements-lock.txt` registra as versões exatas instaladas no ambiente utilizado durante o desenvolvimento e a geração dos artefatos.

```bash
python -m pip install -r requirements-lock.txt
```

Entre as versões críticas utilizadas estão:

| Biblioteca | Versão |
|---|---:|
| TensorFlow | 2.21.0 |
| Keras | 3.15.0 |
| Scikit-learn | 1.9.0 |

Para o uso normal da aplicação, o `requirements.txt` é suficiente. O arquivo de lock é recomendado quando for necessário reproduzir o ambiente com as mesmas versões.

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

paths:
  raw_dir: data/raw
  processed_dir: data/processed
  artifacts_dir: artifacts
  reports_dir: reports
```

---

## Execução rápida

O repositório já contém os três artefatos necessários para a inferência:

```text
artifacts/model.keras
artifacts/scaler.pkl
artifacts/metadata.json
```

Por esse motivo, não é necessário treinar novamente o modelo para executar a API.

### Executar localmente

Com o ambiente virtual ativo:

```bash
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

A documentação interativa estará disponível em:

```text
http://127.0.0.1:8000/docs
```

### Executar com Docker

```bash
docker compose up --build --detach
```

Verifique o estado:

```bash
docker compose ps
```

Após o carregamento do TensorFlow e dos artefatos, o contêiner deve aparecer como:

```text
healthy
```

A API estará disponível em:

```text
http://127.0.0.1:8000
```

A documentação Swagger estará disponível em:

```text
http://127.0.0.1:8000/docs
```

---

## Executar o pipeline principal

O pipeline principal realiza:

1. coleta dos dados;
2. pré-processamento;
3. treinamento;
4. avaliação;
5. salvamento dos artefatos.

```bash
python scripts/run_pipeline.py
```

O pipeline utiliza os parâmetros presentes no `config.yaml`.

Para reutilizar um arquivo já coletado:

```bash
python scripts/run_pipeline.py --skip-download
```

> O parâmetro `--skip-download` somente deve ser utilizado quando o CSV correspondente já existir dentro de `data/raw/`.

Os dados brutos em CSV e os arrays processados em NPZ são gerados localmente e não são versionados no repositório.

---

## Reproduzir o treinamento do zero

Para reproduzir todas as etapas utilizadas no projeto, execute os comandos na ordem abaixo.

### 1. Coletar, validar e processar os dados

```bash
python scripts/validate_data.py
```

Esse comando:

- baixa os dados do Yahoo Finance;
- valida datas e valores;
- salva o CSV em `data/raw/`;
- cria as sequências;
- salva os arrays processados em `data/processed/`.

### 2. Gerar a análise exploratória

```bash
python scripts/exploratory_analysis.py
```

### 3. Executar o baseline

```bash
python scripts/run_baseline.py
```

### 4. Executar os experimentos iniciais

```bash
python scripts/run_experiments.py --suite initial
```

### 5. Executar os refinamentos

```bash
python scripts/run_experiments.py --suite refinement
```

A suíte de refinamento permite que cada configuração utilize até 250 épocas, respeitando o `EarlyStopping` definido para cada experimento.

### 6. Promover o melhor refinamento

```bash
python scripts/promote_best_model.py --results-file refinement_results.json
```

O comando copia o modelo, o scaler, os metadados e os relatórios do experimento vencedor para os diretórios finais.

### 7. Avaliar o modelo promovido

```bash
python scripts/evaluate_current_model.py
```

### 8. Gerar novamente os gráficos de previsão

```bash
python scripts/plot_predictions.py
```

> Os resultados podem variar ligeiramente entre novas execuções. Os artefatos e relatórios versionados no repositório correspondem ao modelo selecionado para a entrega.

---

## Scripts auxiliares

| Script | Finalidade |
|---|---|
| `validate_data.py` | Coleta e valida os dados e os arrays processados |
| `exploratory_analysis.py` | Gera a análise exploratória e seus gráficos |
| `run_baseline.py` | Avalia o baseline de persistência |
| `evaluate_current_model.py` | Avalia o modelo salvo e compara com o baseline |
| `plot_predictions.py` | Gera os gráficos de valores reais e previstos |
| `run_experiments.py` | Executa as suítes de experimentos e refinamentos |
| `promote_best_model.py` | Promove o experimento escolhido para os artefatos finais |
| `run_pipeline.py` | Executa a pipeline principal |
| `load_test.py` | Executa o teste de carga da API |

---

## Endpoints da API

| Método | Endpoint | Descrição |
|---|---|---|
| `GET` | `/health` | Verifica se a API está respondendo |
| `GET` | `/ready` | Verifica se o modelo está carregado |
| `GET` | `/metadata` | Retorna informações e métricas do modelo |
| `POST` | `/predict` | Gera a previsão do próximo fechamento |
| `GET` | `/metrics` | Expõe as métricas no formato Prometheus |
| `GET` | `/docs` | Documentação Swagger |
| `GET` | `/openapi.json` | Especificação OpenAPI |

O modelo aceita:

- no mínimo 60 preços;
- no máximo 10.000 preços por requisição;
- apenas valores positivos e finitos;
- somente uma previsão à frente (`steps = 1`).

Quando mais de 60 valores são enviados, são utilizados os 60 valores mais recentes.

---

## Exemplos de utilização da API

### Health check

```bash
curl http://127.0.0.1:8000/health
```

Resposta:

```json
{
  "status": "ok",
  "version": "1.0.0"
}
```

### Readiness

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

### Metadados do modelo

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

A requisição abaixo envia 60 preços de fechamento:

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

O valor presente em `predictions` representa o fechamento previsto para o próximo pregão.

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

---

## Validações e erros

### Janela insuficiente

Uma requisição com menos de 60 valores retorna HTTP 400:

```json
{
  "detail": "Janela insuficiente: envie pelo menos 60 valores em 'close'."
}
```

### Horizonte não suportado

Uma requisição com `steps` maior que 1 retorna HTTP 400:

```json
{
  "detail": "O modelo suporta no máximo 1 passo(s) de previsão."
}
```

### Valores inválidos

Preços iguais ou menores que zero, valores infinitos ou `NaN` retornam HTTP 422.

As mensagens de erro HTTP 400 e HTTP 500 podem incluir um `request_id`, utilizado para localizar a requisição nos logs.

---

## Testes automatizados

Execute a suíte completa:

```bash
python -m pytest -v
```

A suíte possui 20 casos de teste, considerando os cenários parametrizados.

Os testes cobrem:

- formatos do pré-processamento;
- separação temporal;
- ausência de valores `NaN`;
- health check;
- readiness;
- comportamento sem modelo carregado;
- metadados;
- documentação OpenAPI;
- favicon;
- previsão válida;
- janela insuficiente;
- preços não positivos;
- valores não finitos;
- campo obrigatório ausente;
- horizonte não suportado;
- limite máximo de valores;
- métricas Prometheus;
- cabeçalho `X-Request-ID`.

Não é necessário manter o Uvicorn aberto para executar os testes. O `TestClient` chama a aplicação diretamente durante a suíte.

---

## Docker

Os artefatos finais estão versionados e são copiados para a imagem Docker.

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

### Testar o contêiner

```bash
curl http://127.0.0.1:8000/ready
```

### Acompanhar os logs

```bash
docker compose logs --follow api
```

### Encerrar

```bash
docker compose down
```

A aplicação é executada dentro do contêiner com o usuário sem privilégios `appuser`.

Os artefatos são montados como somente leitura:

```text
./artifacts:/app/artifacts:ro
```

---

## Monitoramento

A API disponibiliza métricas compatíveis com Prometheus em:

```text
http://127.0.0.1:8000/metrics
```

### Métricas da aplicação

| Métrica | Descrição |
|---|---|
| `http_requests_total` | Quantidade de chamadas por método, rota e status |
| `http_request_duration_seconds` | Distribuição do tempo total das requisições |
| `predict_inference_duration_seconds` | Tempo utilizado apenas pela inferência |
| `app_process_resident_memory_bytes` | Memória RAM utilizada pela aplicação |

### Métricas do processo

O cliente Prometheus também disponibiliza métricas do processo em ambientes compatíveis:

| Métrica | Descrição |
|---|---|
| `process_cpu_seconds_total` | Tempo acumulado de CPU |
| `process_resident_memory_bytes` | Memória residente do processo |
| `process_virtual_memory_bytes` | Memória virtual do processo |
| `process_open_fds` | Descritores de arquivos abertos |
| `process_max_fds` | Limite máximo de descritores |

---

## Logs estruturados

As requisições são registradas em formato JSON e incluem:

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

Os níveis são definidos de acordo com o status HTTP:

| Status | Nível |
|---|---|
| 200–399 | `INFO` |
| 400–499 | `WARNING` |
| 500 ou superior | `ERROR` |

O cabeçalho `X-Request-ID` permite relacionar a resposta recebida pelo cliente com a entrada correspondente nos logs.

No Docker, os logs utilizam rotação automática com:

```text
Tamanho máximo por arquivo: 10 MB
Quantidade máxima de arquivos: 3
```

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

O teste foi executado localmente contra a API em Docker com cinco requisições simultâneas.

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
- nenhuma requisição falhou;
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

A API valida no startup se:

- o modelo existe;
- o scaler existe;
- os metadados existem;
- o lookback é válido;
- o formato de entrada do modelo corresponde aos metadados;
- o scaler possui os métodos necessários.

O modelo carregado pela API corresponde ao experimento:

```text
refine_04_no_dropout_extended
```

---

## Deploy e disponibilidade

A API foi preparada e validada para execução por meio de Docker e Docker Compose.

Nesta entrega, não foi realizado deploy em um provedor de nuvem. Por esse motivo, não há uma URL pública da aplicação.

Para executar o serviço localmente:

```bash
docker compose up --build --detach
```

A API ficará disponível em:

```text
http://127.0.0.1:8000
```

A documentação Swagger ficará disponível em:

```text
http://127.0.0.1:8000/docs
```

O vídeo demonstrativo da aplicação será entregue separadamente, conforme solicitado no trabalho.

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

## Limitações

- o modelo foi treinado apenas com a variável de fechamento;
- a previsão possui horizonte de um único pregão;
- eventos externos, notícias e indicadores econômicos não são utilizados;
- resultados passados não garantem previsões futuras;
- a solução possui finalidade acadêmica;
- a LSTM apresentou desempenho muito próximo, mas ligeiramente inferior ao baseline de persistência.

---

## Licença e uso

Projeto acadêmico desenvolvido para a FIAP.

Os dados financeiros são obtidos por meio do Yahoo Finance e devem ser utilizados apenas para fins educacionais e experimentais.
