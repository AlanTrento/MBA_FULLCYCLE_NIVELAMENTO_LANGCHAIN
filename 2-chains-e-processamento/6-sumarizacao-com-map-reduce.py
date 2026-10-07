import os
import sys
import time

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
# load_summarize_chain vive em langchain_classic (pacote instalado no venv).
# Export é lazy via __getattr__ — runtime OK, pylint não resolve.
# pylint: disable=no-name-in-module
from langchain_classic.chains import load_summarize_chain

# Console Windows (cp1252) quebra com chars especiais do LLM; força UTF-8.
sys.stdout.reconfigure(encoding="utf-8")

# Carrega OPENROUTER_API_KEY do .env.
load_dotenv()

# Usamos ChatOpenAI apontando para a base da OpenRouter:
# - Muito mais estável que o SDK alternativo (não entra em time.sleeps internos)
# - Modelo liquid 2.6B gratuito e ultrarrápido
# - request_timeout=35: tempo justo e suficiente para o modelo gerar sem abortar antes da hora
model = ChatOpenAI(
    model="liquid/lfm-2.5-2.6b:free",
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
    temperature=0,
    request_timeout=35,
    max_retries=3,
)


def invocar_com_retry(
    runnable,
    entrada,
    config=None,
    max_tentativas=None,
    intervalo_espera=10,
    max_espera=45,
):
    """
    Invoca o runnable com tolerância a falhas.
    Se der erro de rede ou instabilidade, tenta novamente após o intervalo.
    """
    tentativa = 1
    while True:
        try:
            if config:
                return runnable.invoke(entrada, config=config)
            return runnable.invoke(entrada)
        except KeyboardInterrupt:
            print("\nExecução cancelada pelo usuário (Ctrl+C).")
            raise
        except Exception as e:
            if max_tentativas is not None and tentativa >= max_tentativas:
                print(f"\n❌ [ERRO] Limite de {max_tentativas} tentativas atingido.")
                raise

            # Aumenta a espera a cada falha, respeitando o teto de max_espera
            espera = min(intervalo_espera * tentativa, max_espera)
            print(f"\n⚠️  [Erro no modelo] Tentativa {tentativa} falhou: {e}")
            print(f"⏳ Aguardando {espera}s para tentar novamente (Tentativa {tentativa + 1})...\n")
            time.sleep(espera)
            tentativa += 1


# Texto longo em inglês — mesmo artigo sobre IA utilizado no script 5.
texto_longo = """
Artificial intelligence has reshaped the modern world in ways that would have
seemed impossible just a few decades ago. From healthcare to transportation,
the influence of intelligent systems continues to grow at an accelerating pace.
In medicine, AI algorithms now assist doctors in detecting diseases earlier and
more accurately than ever before. Machine learning models can analyze medical
images such as X-rays, MRIs, and CT scans, identifying patterns that human eyes
might miss. This capability has led to earlier diagnoses of cancers, heart
conditions, and neurological disorders, ultimately saving lives.

In the realm of transportation, self-driving vehicles are no longer science
fiction. Companies around the world are testing autonomous cars, trucks, and
even delivery drones. These systems rely on a combination of cameras, sensors,
and deep learning algorithms to navigate complex environments safely. While
fully autonomous driving is still a work in progress, the technology has already
reduced human error in many assisted-driving features found in modern cars.

Education is another field being transformed by artificial intelligence.
Personalized learning platforms adapt to each student's strengths and
weaknesses, providing customized lessons and feedback. Teachers benefit from
AI tools that automate grading and administrative tasks, freeing up time to
focus on instruction and mentorship. During the global pandemic, online
learning accelerated, and AI-powered tools helped bridge the gap between
traditional classrooms and remote education.

The business world has also embraced AI with open arms. Companies use machine
learning to analyze customer behavior, optimize supply chains, and detect
fraud in financial transactions. Chatbots and virtual assistants handle
thousands of customer inquiries simultaneously, providing instant responses
and freeing human agents to tackle more complex issues. Predictive analytics
helps businesses anticipate market trends and make data-driven decisions with
greater confidence.

However, the rise of artificial intelligence is not without challenges.
Concerns about privacy, bias, and job displacement have sparked intense
debates among policymakers, ethicists, and technologists. AI systems are only
as good as the data they are trained on, and biased data can lead to unfair
outcomes in hiring, lending, and law enforcement. Ensuring transparency and
accountability in AI decision-making remains a critical priority.

Looking ahead, the future of AI promises even more remarkable advancements.
Generative models are creating art, music, and literature that blur the line
between human and machine creativity. Quantum computing may soon supercharge
AI capabilities, solving problems that are currently intractable. As these
technologies evolve, society must continue to grapple with the ethical and
implications of increasingly intelligent machines, striving to harness their
potential for the greater good.
"""


def separador_titulo(texto: str) -> None:
    """Imprime título delimitado por '=' na tela."""
    print("\n" + "=" * 70)
    print(texto)
    print("=" * 70)


# =====================================================================
# 1. DIVISÃO EM DOCUMENTOS (RecursiveCharacterTextSplitter)
# =====================================================================
separador_titulo("1. Divisão do texto em documentos")

# No map_reduce precisamos de múltiplos Document para que a etapa de Map
# processe cada bloco separadamente.
# Usamos chunk_size=1500 para gerar apenas 2 blocos maiores,
# reduzindo o processo a apenas 2 chamadas no MAP + 1 no REDUCE.
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,
    chunk_overlap=100,
    separators=["\n\n", "\n", ". ", " ", ""],
)

docs = splitter.create_documents([texto_longo])
print(f"Texto original: {len(texto_longo)} caracteres")
print(f"Dividido em: {len(docs)} documentos (Document objects)")
for idx, doc in enumerate(docs, start=1):
    print(f"  - Documento {idx}: {len(doc.page_content)} caracteres")


# =====================================================================
# 2. LOAD_SUMMARIZE_CHAIN com map_reduce e verbose=True
# =====================================================================
separador_titulo("2. Executando load_summarize_chain (map_reduce | verbose=True)")

print("Configurando chain:")
print("  - chain_type: 'map_reduce'")
print("  - verbose: True")
print("  - return_intermediate_steps: True (permite inspecionar cada resumo do MAP)")
print("  - llm: liquid/lfm-2.5-2.6b:free")
print("\nFluxo do Map-Reduce:")
print("  1. MAP: Resume cada um dos documentos de forma isolada")
print("  2. REDUCE: Recebe todos os resumos intermediários e gera o resumo consolidado\n")

chain = load_summarize_chain(
    llm=model,
    chain_type="map_reduce",
    verbose=True,
    return_intermediate_steps=True,
)

print("Invocando a chain com os documentos...\n")
inicio = time.time()
resultado = invocar_com_retry(chain, docs, config={"max_concurrency": 1})
duracao = time.time() - inicio

print(f"\nConcluído em {duracao:.2f} segundos!")


# =====================================================================
# 3. PASSOS INTERMEDIÁRIOS (ETAPA MAP)
# =====================================================================
if "intermediate_steps" in resultado:
    separador_titulo("3. Passos Intermediários do MAP (Resumos individuais)")
    for i, resumo_intermediario in enumerate(resultado["intermediate_steps"], start=1):
        print(f"--- [MAP] Resumo do Documento {i} ---")
        print(resumo_intermediario)
        print()


# =====================================================================
# 4. RESULTADO FINAL (ETAPA REDUCE)
# =====================================================================
separador_titulo("4. Resultado Final Consolidado (REDUCE)")
print(resultado["output_text"])

