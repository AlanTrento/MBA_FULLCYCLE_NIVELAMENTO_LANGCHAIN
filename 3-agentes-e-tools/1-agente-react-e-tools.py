import os
import sys

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.prompts import PromptTemplate
# create_react_agent e AgentExecutor vivem em langchain_classic (ou langchain.agents)
# pylint: disable=no-name-in-module
from langchain_classic.agents import create_react_agent, AgentExecutor

# Console Windows (cp1252) quebra com chars especiais do LLM; força UTF-8.
sys.stdout.reconfigure(encoding="utf-8")

# Carrega variáveis do .env (GROQ_API_KEY)
load_dotenv()

# Usamos ChatOpenAI apontando para a API da Groq (compatível com OpenAI):
# - Gratuito, ultrarrápido (centenas de tokens/segundo)
# - Modelo: llama-3.3-70b-versatile (ou llama-3.1-8b-instant)
# Obs: 'llama-prompt-guard' é apenas um classificador de segurança (22M params),
# para agentes/chat usamos o modelo generativo Llama 3.
model = ChatOpenAI(
    model="openai/gpt-oss-120b",
    openai_api_key=os.getenv("GROQ_API_KEY"),
    openai_api_base="https://api.groq.com/openai/v1",
    temperature=0,
)


# =====================================================================
# TOOLS (FERRAMENTAS)
# =====================================================================

@tool
def calculator(expression: str) -> str:
    """Useful for evaluating mathematical expressions.
    Input should be a single math expression string (e.g. 2 + 2 or (50 * 2) + 25).
    """
    try:
        # Limpa aspas ou espaços que o modelo possa colocar no Action Input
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
    # Base simples com lista de tuplas (pais, capital)
    data = [
        ("Brasil", "Brasília"),
        ("França", "Paris"),
        ("Japão", "Tóquio"),
        ("Argentina", "Buenos Aires"),
        ("Alemanha", "Berlim"),
        ("Canadá", "Ottawa"),
        ("Itália", "Roma"),
        ("Portugal", "Lisboa"),
    ]

    termo = query.strip().lower()

    # Loop simples desempacotando direto nas 2 variáveis: pais e capital
    for pais, capital in data:
        if pais.lower() in termo or termo in pais.lower():
            return f"A capital do país {pais} é {capital}."

    return "Não sei a capital desse país."


# Lista de tools disponíveis para o agente
tools = [calculator, web_search_mock]


# =====================================================================
# TEMPLATE REACT COM REGRAS E FORMATO PADRÃO
# =====================================================================
react_prompt_template = """Answer the following questions as best you can. You have access to the following tools:

{tools}

RULES:
1. You can ONLY use the tools listed above: [{tool_names}]. Never invent other tools.
2. For math calculations, you MUST use the "calculator" tool.
3. For country capitals, you MUST use the "web_search_mock" tool. Pass only the country name in "Action Input".
4. When "web_search_mock" returns "Não sei a capital desse país.", DO NOT repeat the search and DO NOT use internal knowledge. Immediately answer with Final Answer: Não sei a capital desse país.
5. In "Action Input", pass only the raw input without quotes.
6. The "Final Answer" MUST directly answer the original question in Brazilian Portuguese (pt-BR).

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question in Brazilian Portuguese (pt-BR)

Begin!

Question: {input}
Thought:{agent_scratchpad}"""

prompt = PromptTemplate.from_template(react_prompt_template)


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
# TESTES / EXECUÇÕES COM SAÍDA FORMATADA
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

    executar_teste(
        "Teste 3: Pergunta de Capital não cadastrada",
        "Qual é a capital da Islândia?",
    )
