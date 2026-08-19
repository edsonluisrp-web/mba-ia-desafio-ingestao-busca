# Desafio MBA Engenharia de Software com IA - Full Cycle

Ingestão de um PDF em um banco vetorial (PostgreSQL + pgVector) e busca semântica via CLI, usando LangChain. As respostas são geradas somente com base no conteúdo do PDF ingerido.

## Pré-requisitos

- Python 3.10+
- Docker e Docker Compose
- Uma API Key da OpenAI **ou** da Google (Gemini)

## Configuração

1. Suba o banco de dados:

   ```bash
   docker compose up -d
   ```

2. Crie e ative um ambiente virtual:

   ```bash
   python -m venv venv
   # Linux/Mac
   source venv/bin/activate
   # Windows
   venv\Scripts\activate
   ```

3. Instale as dependências:

   ```bash
   pip install -r requirements.txt
   ```

4. Copie o `.env.example` para `.env` e preencha as variáveis:

   ```bash
   cp .env.example .env
   ```

   Preencha **apenas um** dos provedores (OpenAI ou Google) com a respectiva API Key. `DATABASE_URL` já vem configurada para o banco do `docker-compose.yml`. Ajuste `PDF_PATH` caso queira ingerir outro arquivo (por padrão usa `document.pdf` na raiz do projeto).

   > **Nota sobre o modelo de embeddings do Gemini:** o enunciado original sugere `models/embedding-001`, mas esse modelo (assim como `text-embedding-004`) foi descontinuado pelo Google e não está mais disponível para novas API Keys (confirmado via `ModelService.ListModels`). Por isso o projeto usa `models/gemini-embedding-001`, o modelo de embeddings vigente da Gemini Developer API.

## Execução

1. Ingestão do PDF (lê o arquivo, gera os chunks/embeddings e grava no Postgres):

   ```bash
   python src/ingest.py
   ```

2. Chat via linha de comando:

   ```bash
   python src/chat.py
   ```

   Digite sua pergunta e receba a resposta baseada exclusivamente no conteúdo do PDF. Digite `sair` para encerrar.

## Como funciona

- **Ingestão (`src/ingest.py`)**: carrega o PDF com `PyPDFLoader`, divide o texto em chunks de 1000 caracteres com overlap de 150 (`RecursiveCharacterTextSplitter`), gera os embeddings e persiste os vetores no Postgres via `PGVector`.
- **Busca (`src/search.py`)**: vetoriza a pergunta do usuário, busca os 10 chunks mais relevantes (`similarity_search_with_score`, `k=10`), monta o prompt com o contexto recuperado e chama a LLM configurada.
- **Chat (`src/chat.py`)**: laço de leitura/resposta no terminal, reutilizando a função de busca.
