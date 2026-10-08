import os
import sys

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

# create_react_agent, AgentExecutor e hub vivem em langchain_classic neste ambiente
# pylint: disable=no-name-in-module
from langchain_classic.agents import create_react_agent, AgentExecutor
from langchain_classic import hub

# Força UTF-8 no console do Windows para evitar erros com acentos e emojis
sys.stdout.reconfigure(encoding="utf-8")

# Carrega variáveis do arquivo .env (GROQ_API_KEY)
load_dotenv()

# =====================================================================
# CONFIGURAÇÃO DO MODELO (Mesmo do arquivo 1 via Groq)
# =====================================================================
model = ChatOpenAI(
    model="openai/gpt-oss-120b",
    openai_api_key=os.getenv("GROQ_API_KEY"),
    openai_api_base="https://api.groq.com/openai/v1",
    temperature=0,
)


# =====================================================================
# TOOLS (FERRAMENTAS) - Idênticas ao arquivo 1 para comparação direta
# =====================================================================
@tool
def calculator(expression: str) -> str:
    """Useful for evaluating mathematical expressions.
    Input should be a single math expression string (e.g. 2 + 2 or (50 * 2) + 25).
    """
    try:
        expressao_limpa = expression.strip().strip("'\"")
        resultado = eval(expressao_limpa, {"__builtins__": {}}, {})
        return f"O resultado é {resultado}"
    except Exception as erro:
        return f"Erro ao calcular expressão: {erro}"


@tool
def web_search_mock(query: str) -> str:
    """Useful for searching countries and their capital cities.
    Input should be the name of a country (e.g. Brasil, França, Japão).
    """
    data = [
        ("Brasil", "Brasília"),
        ("Japão", "Tóquio"),
        ("Argentina", "Buenos Aires"),
        ("Alemanha", "Berlim"),
        ("Canadá", "Ottawa"),
        ("Itália", "Roma"),
        ("Portugal", "Lisboa"),
    ]

    termo = query.strip().lower()
    for pais, capital in data:
        if pais.lower() in termo or termo in pais.lower():
            return f"A capital do país {pais} é {capital}."

    return "Não sei a capital desse país."


tools = [calculator, web_search_mock]


# =====================================================================
# PROMPT VIA LANGCHAIN HUB (hwchase17/react)
# =====================================================================
# DIFERENÇA PRINCIPAL EM RELAÇÃO AO ARQUIVO 1:
# Em vez de criar um PromptTemplate manual com regras customizadas em pt-BR,
# aqui fazemos o download direto do prompt canônico mantido no repositório
# público do LangChain Hub.

print("\n📡 Baixando prompt 'hwchase17/react' do LangChain Hub...")

# Em versões recentes da biblioteca langsmith, o download de prompts públicos
# exige autorização explícita via flag de ambiente por segurança:
os.environ["LANGSMITH_DANGEROUSLY_PULL_PUBLIC_PROMPT"] = "true"

try:
    prompt = hub.pull("hwchase17/react")
except Exception:
    # Caso a versão instalada do cliente use o parâmetro direto
    from langsmith import Client
    client = Client()
    prompt = client.pull_prompt("hwchase17/react", dangerously_pull_public_prompt=True)

# Exibe o prompt baixado para você ver exatamente como ele é por dentro
print("\n" + "=" * 70)
print("📄 CONTEÚDO DO PROMPT BAIXADO DO HUB:")
print("=" * 70)
print(prompt.template)
print("=" * 70 + "\n")


# =====================================================================
# AGENTE REACT & AGENT EXECUTOR
# =====================================================================
agent = create_react_agent(llm=model, tools=tools, prompt=prompt)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True,
    max_iterations=2,
)


# =====================================================================
# EXECUÇÃO DE TESTE
# =====================================================================
def executar_teste(titulo: str, pergunta: str) -> None:
    print("\n" + "=" * 70)
    print(f"📌 {titulo}")
    print(f"❓ Pergunta: {pergunta}")
    print("=" * 70)

    resultado = agent_executor.invoke({"input": pergunta})

    print("-" * 70)
    print(f"✅ RESPOSTA FINAL: {resultado['output']}")
    print("-" * 70 + "\n")


if __name__ == "__main__":
    executar_teste(
        "Teste 1: Pergunta de Matemática (Calculator)",
        "Quanto é (50 * 2) + 25?",
    )

    executar_teste(
        "Teste 2: Pergunta de Capital existente (Web Search Mock)",
        "Qual é a capital da França?",
    )
