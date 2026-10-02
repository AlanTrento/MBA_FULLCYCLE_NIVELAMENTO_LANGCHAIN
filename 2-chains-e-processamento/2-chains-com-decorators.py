from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import BaseMessage, AIMessage
# @chain transforma uma função comum em Runnable:
# passa a aceitar .invoke(), .batch() e composição com |.
from langchain_core.runnables import chain

# Carrega OPENROUTER_API_KEY do .env.
load_dotenv()

# Mesmo modelo dos exemplos anteriores.
model = ChatOpenRouter(
    model="nvidia/nemotron-3-ultra-550b-a55b:free",
    temperature=0,
)


# @chain torna esta função um Runnable de verdade.
# Entrada: dict {"assunto": "..."} — saída: lista de mensagens prontas para o model.
@chain
def prepara_pergunta(dados: dict) -> list[BaseMessage]:
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Você é um assistente didático. Responda em português."),
        ("user", "Explique {assunto} em 2 frases simples."),
    ])
    # form_messages aplica a injeção do dict no template.
    return prompt.format_messages(**dados)


# Segunda função com @chain — também vira Runnable.
# Entrada: AIMessage do model — saída: str pronta para exibir.
@chain
def formata_resposta(msg: AIMessage) -> str:
    # .content carrega o texto gerado pelo modelo.
    return f"Resposta formatada:\n{msg.content}"


# Primeira chain: explica o assunto (1º call de LLM).
# Fluxo: dict -> prepara_pergunta -> model -> formata_resposta -> str.
chain_explicacao = prepara_pergunta | model | formata_resposta


# Entrada: str vinda da chain anterior — saída: mensagens para o 2º call.
@chain
def prepara_resumo(texto: str) -> list[BaseMessage]:
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Você é um editor conciso. Responda em português."),
        ("user", "Resuma em 1 linha o texto abaixo:\n\n{texto}"),
    ])
    # Injeção do texto da 1ª chain no novo template.
    return prompt.format_messages(texto=texto)


# Saída final da 2ª chain: str pronta para exibir.
@chain
def formata_resumo(msg: AIMessage) -> str:
    return f"Resumo final:\n{msg.content}"


# Segunda chain: consome a str da primeira e gera o resumo (2º call de LLM).
# Reusa a mesma instância `model` — só muda o prompt.
chain_resumo = prepara_resumo | model | formata_resumo

# Chain de chains: str da 1ª alimenta a 2ª automaticamente.
# Fluxo completo: dict -> messages -> AIMessage -> str -> messages -> AIMessage -> str.
full = chain_explicacao | chain_resumo

# Um só .invoke roda as duas chains em sequência.
saida = full.invoke({"assunto": "o que é uma chain"})

# Para ver a 1ª chain isolada (sem rodar a 2ª):
# parcial = chain_explicacao.invoke({"assunto": "o que é uma chain"})
# print(parcial)

# Saída final é o resumo (str da última chain).
print(saida)
