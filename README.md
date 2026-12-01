# SentiA

O **SentiA** é um sistema de apoio à análise de sessões clínicas que combina processamento de áudio, inteligência artificial e documentação em PDF.

O fluxo principal recebe um arquivo de áudio, gera sua transcrição, classifica as emoções presentes no texto com um modelo BERT ajustado por fine-tuning e usa engenharia de prompt em um modelo de linguagem executado pelo Ollama para produzir uma minuta estruturada. Ao final, o sistema cria um relatório em PDF com gráfico, sentimento predominante, minuta e transcrição integral.

> O SentiA é uma ferramenta de apoio e não substitui o julgamento de profissionais de saúde. As informações geradas devem ser revisadas antes do uso clínico ou documental.

## Funcionalidades

- Transcrição de áudio em português com Whisper.
- Classificação de texto em seis emoções:
  - Alegria
  - Tristeza
  - Medo
  - Raiva
  - Surpresa
  - Nojo
- Fine-tuning incremental do modelo BERT em português.
- Análise de transcrições extensas por divisão em trechos com sobreposição.
- Cálculo das probabilidades médias e da distribuição percentual das emoções.
- Geração de resumo, tópicos da sessão e próximos passos por prompt engineering.
- Relatório em PDF com gráfico de radar e transcrição integral.
- API HTTP assíncrona com acompanhamento do status do processamento.
- Armazenamento de exemplos rotulados no PostgreSQL para treinamento incremental.

## Como funciona

### 1. Transcrição

A API recebe o áudio e o encaminha para `faster-whisper`. O projeto utiliza o modelo `medium`, executado localmente em CPU com computação `int8` e filtro VAD.

A saída é um arquivo `.txt` contendo o texto integral reconhecido.

Arquivos aceitos:

- `.mp3`
- `.wav`
- `.m4a`
- `.mp4`
- `.ogg`
- `.webm`
- `.mpeg`

O limite atual de upload é de 100 MB.

### 2. Fine-tuning e classificação de sentimento

O classificador parte de um modelo pré-treinado em português:

- Base: `neuralmind/bert-base-portuguese-cased`
- Biblioteca: Hugging Face Transformers
- Tipo: classificação de sequência
- Saídas: seis classes emocionais

No treinamento inicial, os dados são carregados de `classifier/data/sentimentos.csv`. O conjunto é dividido em treino e validação com estratificação. O texto é tokenizado com até 256 tokens e o modelo é ajustado por 3 épocas, usando taxa de aprendizado `2e-5`.

O modelo treinado é salvo em `classifier/models/sentiment_model_v0/` e novas versões podem ser criadas pelo fluxo incremental.

No treinamento incremental:

1. Novos exemplos são registrados na tabela `sentimentos` do PostgreSQL.
2. O sistema aguarda pelo menos cinco registros ainda não utilizados.
3. A versão mais recente do modelo é carregada.
4. Os novos exemplos são usados em duas épocas adicionais.
5. Uma nova versão publicada recebe o próximo número disponível.
6. Os registros utilizados são marcados como treinados.
7. Apenas as cinco versões mais recentes são mantidas.

O arquivo `classifier/data/validacao_sentimentos.csv` é usado como conjunto independente de validação nas versões incrementais.

### 3. Análise de textos longos

Como o modelo BERT possui um limite finito de contexto, a transcrição é dividida em trechos de até 512 tokens, incluindo os tokens especiais do tokenizer.

Os trechos possuem uma sobreposição padrão de 40 tokens para preservar contexto nas fronteiras entre partes da transcrição. Cada trecho é enviado ao modelo em lotes e recebe:

- emoção predominante;
- probabilidades para as seis emoções;
- texto decodificado do trecho.

O sentimento geral é calculado pela maior média das probabilidades entre todos os trechos. A distribuição percentual representa a proporção de trechos em que cada emoção foi a classe mais provável.

O resultado é salvo em JSON em `source/`.

### 4. Engenharia de prompt para a minuta

Após a classificação, a transcrição é enviada ao Ollama para compor a documentação da sessão. O modelo é configurado por três prompts separados:

- resumo da sessão em um parágrafo;
- tópicos simples discutidos;
- próximos passos para acompanhamento.

Os prompts usam um contorno XML para delimitar a transcrição e instruem o modelo a:

- manter fidelidade às evidências;
- não inventar informações;
- organizar a documentação clínica de forma objetiva.

As respostas usam temperatura baixa (`0.2`) para reduzir variação e são limitadas a até 1024 tokens cada.

Modelo padrão:

- Ollama: `llama3.2:1b`
- Endpoint: `/api/chat`
- Modo: geração não contínua (`stream: false`)

O modelo pode ser alterado pelas variáveis de ambiente `OLLAMA_MODEL` e `OLLAMA_BASE_URL`.

### 5. Geração do relatório

O módulo de sumarização monta um PDF com:

1. nome do paciente;
2. sentimento geral;
3. gráfico de radar das probabilidades médias;
4. probabilidades por emoção;
5. resumo da sessão;
6. tópicos discutidos;
7. próximos passos;
8. transcrição integral.

Os resultados são armazenados em `source/` com os nomes:

- `transcricao_<paciente>_<timestamp>.txt`
- `resultado_transcricao_<paciente>_<timestamp>.json`
- `sumarizacao_<paciente>_<timestamp>.pdf`

## Estrutura do projeto

```text
SentiA/
├── app/
│   └── main.py                 # API FastAPI e orquestração do pipeline
├── classifier/
│   ├── train.py                # Fine-tuning inicial
│   ├── treinar_incremental.py  # Fine-tuning incremental versionado
│   ├── predict.py              # Predição por trechos
│   ├── eval.py                 # Avaliação e matriz de confusão
│   ├── data/
│   └── models/
├── transcritor/
│   └── main.py                 # Transcrição com Whisper
├── summary/
│   └── main.py                 # Prompts, PDF e gráfico
├── source/
│   └── arquivos gerados
├── docker-compose.yml
└── requirements.txt
```

## Instalação

### Pré-requisitos

- Python 3.11 ou superior
- PostgreSQL
- Ollama
- Dependências necessárias para áudio e execução PyTorch

### Ambiente local

Crie e ative um ambiente virtual:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Crie um arquivo `.env` na raiz do projeto:

```dotenv
POSTGRES_DB=sentia
POSTGRES_USER=sentia
POSTGRES_PASSWORD=sentia
DATABASE_URL=postgresql+psycopg://sentia:sentia@localhost:5432/sentia

OLLAMA_MODEL=llama3.2:1b
OLLAMA_BASE_URL=http://localhost:11434
```

Inicie o Ollama e obtenha o modelo configurado:

```powershell
ollama pull llama3.2:1b
ollama serve
```

Inicie a API:

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Documentação interativa:

- Swagger: `http://localhost:8000/docs`
- OpenAPI: `http://localhost:8000/openapi.json`

## Uso da API

### Verificar o estado dos serviços

```powershell
curl http://localhost:8000/health
curl http://localhost:8000/health/database
curl http://localhost:8000/health/llm
```

### Gerar um relatório

O nome do paciente deve conter apenas letras, números, `_` ou `-`, com até 80 caracteres.

```powershell
curl.exe -X POST `
  -F "audio=@C:\caminho\sessao.wav" `
  http://localhost:8000/relatorio/Paciente001
```

A resposta contém o identificador da sessão e o endpoint de acompanhamento:

```text
/relatorio/Paciente001_20261201_025704/status
```

Consulte o progresso:

```powershell
curl.exe http://localhost:8000/relatorio/Paciente001_20261201_025704/status
```

Baixe o PDF:

```powershell
curl.exe -o relatorio.pdf http://localhost:8000/relatorios/Paciente001_20261201_025704
```

### Listar modelos e métricas

```powershell
curl http://localhost:8000/models
```

### Iniciar o treinamento inicial

```powershell
curl http://localhost:8000/treino_inicial
```

Também é possível executar diretamente:

```powershell
python classifier/train.py
python classifier/eval.py
python classifier/treinar_incremental.py
```

### Registrar exemplos para treinamento incremental

```powershell
curl.exe -X POST http://localhost:8000/sentimentos `
  -H "Content-Type: application/json" `
  -d "{\"texto\":\"Estou muito feliz com meu progresso.\",\"sentimento\":\"alegria\"}"
```

Sempre que houver cinco exemplos pendentes, o endpoint tenta iniciar uma nova versão do modelo.

## Docker Compose

O arquivo `docker-compose.yml` define três serviços:

- `api`: aplicação FastAPI;
- `postgres`: PostgreSQL 16;
- `ollama`: servidor de modelos Ollama.

Volumes persistentes são usados para banco e modelos.

Antes de iniciar os serviços, certifique-se de que existe um `Dockerfile` compatível na raiz do projeto:

```powershell
docker compose up -d --build
docker compose ps
```

Exemplo para preparar o modelo dentro do serviço Ollama:

```powershell
docker exec sentia-ollama ollama pull llama3.2:1b
```

## Variáveis de ambiente

| Variável | Descrição | Padrão |
|---|---|---|
| `DATABASE_URL` | URL SQLAlchemy usada pela API e pelo PostgreSQL | Obrigatória |
| `POSTGRES_DB` | Nome do banco PostgreSQL | `sentia` |
| `POSTGRES_USER` | Usuário do banco | `sentia` |
| `POSTGRES_PASSWORD` | Senha do banco | `sentia` |
| `OLLAMA_MODEL` | Modelo usado para prompts e chat | `llama3.2:1b` |
| `OLLAMA_BASE_URL` | URL da API Ollama | `http://localhost:11434` |

## Avaliação do modelo

O módulo `classifier/eval.py` compara as previsões com o conjunto `validacao_sentimentos.csv` e calcula:

- acurácia;
- precisão macro;
- recall macro;
- F1 macro;
- relatório por classe;
- matriz de confusão.

As métricas ficam disponíveis pela API em `GET /models`, para todas as versões válidas encontradas em `classifier/models/`.

## Dados, privacidade e segurança

O sistema processa conteúdo sensível, incluindo áudio, transcrições, emoções e nomes de pacientes. Antes de usar em ambiente real:

- proteja os diretórios `source/` e `classifier/models/`;
- configure autenticação e autorização na API;
- trate banco PostgreSQL e volumes Docker como dados sensíveis;
- defina regras de retenção e exclusão;
- use armazenamento cifrado e HTTPS;
- revise regras de consentimento e conformidade aplicáveis;
- valide os resultados por um profissional responsável;
- evite colocar dados reais em exemplos, logs ou repositórios.
