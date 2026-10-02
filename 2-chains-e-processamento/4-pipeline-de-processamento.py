from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

# Pipeline de processamento em pipe (|): cada estágio consome a saída do anterior.
# Fluxo: texto PT-BR -> tradução EN -> resumo 4 palavras -> string limpa (parser).

# Carrega OPENROUTER_API_KEY do .env.
load_dotenv()

# Mesmo modelo dos scripts 1, 2 e 3.
model = ChatOpenRouter(
    model="nvidia/nemotron-3-ultra-550b-a55b:free",
    temperature=0,
)

# Texto inicial em português que entra no pipeline.
texto_inicial = (
    "A inteligência artificial está transformando diversas áreas, "
    "desde a medicina até a educação, trazendo novas possibilidades "
    "e desafios para a sociedade moderna."
)

# --- Estágio 1: tradução PT-BR -> EN ---
prompt_traducao = PromptTemplate.from_template(
    "Traduza o texto abaixo para inglês. Responda apenas com a tradução, sem comentários.\n\n{texto}"
)

# --- Estágio 2: resumo em exatamente 4 palavras (em inglês) ---
# Importante: instruir "in English" — sem isso, modelo responde no idioma do prompt.
prompt_resumo = PromptTemplate.from_template(
    "Summarize the text below in exactly 4 words, in English. "
    "Respond only with the 4 words.\n\n{texto}"
)

# StrOutputParser: extrai só o .content do AIMessage -> str limpa.
# Sem parser, a saída do model seria um objeto AIMessage (com metadata).
parser = StrOutputParser()

# RunnableLambda reempacota a str traduzida no dict que o prompt_resumo espera.
# Model devolve str (via parser); PromptTemplate precisa de dict {"texto": ...}.
reempacota = RunnableLambda(lambda traducao: {"texto": traducao})

# Cada pedaço é um Runnable; o | encadeia: saída de 1 vira entrada do próximo.
# Fluxo completo:
#   dict {"texto"} -> prompt_traducao -> model (traduz) -> str EN
#   -> parser -> str limpa -> reempacota -> dict -> prompt_resumo
#   -> model (resume) -> str 4 palavras -> parser -> str final
pipeline = (
    prompt_traducao
    | model
    | parser
    | reempacota
    | prompt_resumo
    | model
    | parser
)

# Um só .invoke() roda os 2 calls de LLM em sequência.
resultado = pipeline.invoke({"texto": texto_inicial})

# Output final: string já limpa (sem objeto AIMessage).
print(f"Texto original (PT-BR):\n{texto_inicial}\n")
print(f"Resumo final (4 palavras):\n{resultado}")

# --- Passo a passo manual (para ver cada estágio isolado) ---
# chain1 = prompt_traducao | model | parser
# traducao = chain1.invoke({"texto": texto_inicial})
# print(traducao)  # texto em inglês
#
# chain2 = prompt_resumo | model | parser
# resumo = chain2.invoke({"texto": traducao})
# print(resumo)  # 4 palavras
