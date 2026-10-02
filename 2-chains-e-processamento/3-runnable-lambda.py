from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda

# RunnableLambda: embrulha uma função comum (ou lambda) para virar um Runnable.
# Runnable = objeto que aceita .invoke(), .batch() e composição com | (pipe).
# Sem isso, função pura não entra em chain junto com prompt/model.

# Carrega as variáveis do .env (OPENROUTER_API_KEY) para o ambiente.
load_dotenv()

# Mesmo modelo usado nos scripts 1 e 2.
# temperature=0 torna a resposta mais determinística.
model = ChatOpenRouter(
    model="nvidia/nemotron-3-ultra-550b-a55b:free",
    temperature=0,
)

# --- Exemplo 1: RunnableLambda isolado (só números, sem LLM) ---

# Função simples de números: dobra o valor.
def dobra(x: int) -> int:
    return x * 2

# RunnableLambda(dobra) converte a função em Runnable.
runnable_dobra = RunnableLambda(dobra)

# .invoke() executa a função com 1 entrada.
print(runnable_dobra.invoke(5))  # 10

# .batch() executa a função com várias entradas de uma vez (lista de entradas).
print(runnable_dobra.batch([1, 2, 3]))  # [2, 4, 6]


# --- Exemplo 2: lambda anônima ---

# Lambda = função sem nome, útil para operações curtas de números.
runnable_soma = RunnableLambda(lambda x: x + 10)
print(runnable_soma.invoke(5))  # 15


# --- Exemplo 3: composição com pipe (|) só com lógica de números ---

# Cada pedaço é um Runnable; o | encadeia: saída de 1 vira entrada do próximo.
# Fluxo: 5 -> dobra (10) -> soma 10 (20) -> quadrado (400).
pipeline = (
    RunnableLambda(lambda x: x * 2)      # passo 1: dobra
    | RunnableLambda(lambda x: x + 10)   # passo 2: soma
    | RunnableLambda(lambda x: x ** 2)   # passo 3: eleva ao quadrado
)

print(pipeline.invoke(5))  # 400


# --- Exemplo 4: função com dict de entrada (estilo LangChain) ---

# Em chains reais a entrada costuma ser dict (mesmo formato do prompt/model).
def area_retangulo(dados: dict) -> float:
    return dados["base"] * dados["altura"]


runnable_area = RunnableLambda(area_retangulo)
print(runnable_area.invoke({"base": 10, "altura": 3}))  # 30.0


# --- Exemplo 5: RunnableLambda misturado com LLM na mesma chain ---

# Prepara o dict de entrada para o template {assunto}/{numero}.
# Recebe int, devolve dict — formato que o PromptTemplate espera.
def monta_entrada(numero: int) -> dict:
    return {"assunto": "número ímpar", "numero": numero}


# Formata a saída do modelo (AIMessage) em str pronta para exibir.
def formata_saida(msg) -> str:
    return f"Resposta do modelo:\n{msg.content}"


# Template com placeholders {assunto} e {numero}.
prompt = PromptTemplate.from_template(
    "Explique {assunto} e diga se {numero} é par ou ímpar, em 1 frase."
)

# Chain completa: RunnableLambda -> PromptTemplate -> model -> RunnableLambda.
# Fluxo: int -> dict -> string pronta -> AIMessage -> str formatada.
chain_com_lambda = (
    RunnableLambda(monta_entrada)
    | prompt
    | model
    | RunnableLambda(formata_saida)
)

# Um só .invoke() roda a chain inteira; entrada é só um número.
saida = chain_com_lambda.invoke(7)
print(saida)


# Resumo do conceito:
# 1. Função pura -> RunnableLambda -> ganha .invoke()/.batch().
# 2. Runnable se compõe com | igual Lego: fn_a | prompt | model | fn_b.
# 3. Pode misturar lógica de números/texto entre prompts e modelos na mesma chain.
