from dotenv import load_dotenv
from langchain_postgres import PGVector

from config import DATABASE_URL, PG_VECTOR_COLLECTION_NAME, get_embeddings, get_llm

load_dotenv()

PROMPT_TEMPLATE = """
CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""


def search_prompt(question=None):
    try:
        embeddings = get_embeddings()
        store = PGVector(
            embeddings=embeddings,
            collection_name=PG_VECTOR_COLLECTION_NAME,
            connection=DATABASE_URL,
            use_jsonb=True,
        )
        llm = get_llm()
    except Exception as error:
        print(f"Erro ao inicializar a busca: {error}")
        return None

    def ask(pergunta):
        resultados = store.similarity_search_with_score(pergunta, k=10)
        contexto = "\n\n".join(documento.page_content for documento, _score in resultados)

        prompt = PROMPT_TEMPLATE.format(contexto=contexto, pergunta=pergunta)
        resposta = llm.invoke(prompt)
        return resposta.content

    if question is not None:
        return ask(question)

    return ask
