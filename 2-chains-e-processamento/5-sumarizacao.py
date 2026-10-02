"""Sumarização de texto longo: split manual (chunk a chunk) vs load_summarize_chain."""

import sys
import time

from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
# load_summarize_chain vive em langchain_classic (pacote installed no venv).
# Export é lazy via __getattr__ — runtime OK, pylint não resolve.
# pylint: disable=no-name-in-module
from langchain_classic.chains import load_summarize_chain

# Console Windows (cp1252) quebra com chars do LLM (ex: \u2011); força UTF-8.
sys.stdout.reconfigure(encoding="utf-8")

# Carrega OPENROUTER_API_KEY do .env.
load_dotenv()

# Modelo GRATUITO diferente do nemotron-ultra dos scripts 1-4.
model = ChatOpenRouter(
    model="nvidia/nemotron-3-super-120b-a12b:free",
    temperature=0,
)


def invocar_com_retry(runnable, entrada, tentativas=8):
    """Invoca runnable com retry crescente (free tier tem rate limit)."""
    # Modelo free tem rate limit; espera crescente entre tentativas.
    for tentativa in range(tentativas):
        try:
            return runnable.invoke(entrada)
        # Retry precisa pegar qualquer erro de API (rate limit, timeout, etc).
        # pylint: disable=broad-exception-caught
        except Exception as e:
            if tentativa == tentativas - 1:
                raise
            espera = 10 * (tentativa + 1)
            print(f"  [rate limit] tentativa {tentativa + 1} falhou ({e}), aguardando {espera}s...")
            time.sleep(espera)
    raise RuntimeError("invocar_com_retry: nenhuma tentativa executada")

# Texto longo em inglês — assunto neutro para sumarização.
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
# EXEMPLO 1 — RecursiveCharacterTextSplitter (chunk_size + chunk_overlap)
# =====================================================================
separador_titulo("EXEMPLO 1: RecursiveCharacterTextSplitter")

# chunk_size = tamanho máximo de caracteres por pedaço.
# chunk_overlap = quantos caracteres do pedaço anterior são repetidos no próximo
#                 (para manter contexto na emenda entre chunks).
# Valores maiores = menos chunks = menos calls de LLM (importante em free tier).
splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=80,
    separators=["\n\n", "\n", ". ", " ", ""],
)

chunks = splitter.split_text(texto_longo)

print(f"Texto original: {len(texto_longo)} caracteres")
print("chunk_size=600 | chunk_overlap=80")
print(f"Resultado: {len(chunks)} chunks criados\n")

# Mostra os 3 primeiros chunks para observar o corte e o overlap.
for i, chunk in enumerate(chunks[:3], start=1):
    print(f"--- Chunk {i} ({len(chunk)} chars) ---")
    print(chunk)
    print()

# Demonstra o overlap: fim de chunk 1 + início de chunk 2.
print("--- Demonstração de OVERLAP (fim chunk 1 vs início chunk 2) ---")
print(f"Fim do chunk 1: ...{chunks[0][-80:]}")
print(f"Início do chunk 2: {chunks[1][:80]}...")
print("(Trecho em comum = chunk_overlap mantendo contexto)\n")

# Resumo manual: manda cada chunk para o LLM e concatena (sem load_summarize_chain).
separador_titulo("Resumo manual chunk-by-chunk (1 call de LLM por chunk)")

sumariza_chunk = (
    "Summarize the following text in 1 short sentence in English:\n\n{chunk}"
)

resumos = []
for i, chunk in enumerate(chunks, start=1):
    # Pausa entre calls — free tier tem rate limit por minuto.
    if i > 1:
        time.sleep(6)
    resposta = invocar_com_retry(model, sumariza_chunk.format(chunk=chunk))
    resumo = resposta.content
    resumos.append(resumo)
    print(f"Chunk {i}/{len(chunks)} -> {resumo}")

print(f"\nResumo final concatenado ({len(resumos)} frases):")
print(" ".join(resumos))


# =====================================================================
# EXEMPLO 2 — load_summarize_chain (sumarização automática em 2 estágios)
# =====================================================================
separador_titulo("EXEMPLO 2: load_summarize_chain")

# Pausa maior antes do 2º bloco — free tier cobra rate limit por minuto.
print("(pausa 30s para respeitar rate limit do free tier...)")
time.sleep(30)

# load_summarize_chain espera uma lista de Document (objeto LangChain).
# Document é o formato padrão para textos que chains consomem.
documents = [Document(page_content=texto_longo)]

print(f"Documento criado: {len(documents)} Document, {len(texto_longo)} chars")
print("Chain type: stuff — texto inteiro num prompt só (1 call de LLM)\n")

# chain_type="stuff": joga o texto inteiro num único prompt (1 call de LLM).
#   Ideal aqui: texto curto cabe, e free tier tem rate limit agressivo.
# Outros tipos:
#   map_reduce = resume cada pedaço (MAP) e combina (REDUCE) — N+1 calls
#   refine     = refina iterativamente, pedaço a pedaço
chain = load_summarize_chain(
    llm=model,
    chain_type="stuff",
    verbose=True,  # verbose=True imprime cada passo da chain na tela
)

print("Executando chain (verbose=True mostra o fluxo interno)...\n")
resposta_final = invocar_com_retry(chain, documents)

print("\n--- RESULTADO FINAL (load_summarize_chain) ---")
print(resposta_final["output_text"])


# =====================================================================
# RESUMO DOS 2 MÉTODOS
# =====================================================================
separador_titulo("Comparação dos 2 métodos")
print(
    """
EXEMPLO 1 (RecursiveCharacterTextSplitter):
  - Você controla chunk_size e chunk_overlap manualmente
  - Você monta a chain (loop + prompt + model)
  - Flexível total, mas mais código

EXEMPLO 2 (load_summarize_chain):
  - Splitter interno (usa defaults ou você passa text_splitter)
  - chain_type decide estratégia (map_reduce, stuff, refine)
  - verbose=True mostra o processo interno
  - Menos código, abstração pronta
"""
)
