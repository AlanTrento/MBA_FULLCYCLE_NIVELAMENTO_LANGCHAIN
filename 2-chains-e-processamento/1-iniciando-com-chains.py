from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langchain_core.prompts import PromptTemplate

# Carrega as variáveis do .env (OPENROUTER_API_KEY) para o ambiente.
load_dotenv()

# Mesmo modelo usado nos scripts de 1-fundamento.
# temperature=0 torna a resposta mais determinística.
model = ChatOpenRouter(
    model="nvidia/nemotron-3-ultra-550b-a55b:free",
    temperature=0,
)

# Template com placeholder {assunto}.
# Na invocação, o valor vindo do dict substitui o placeholder.
prompt = PromptTemplate.from_template(
    "Explique {assunto} em 2 frases simples."
)

# Chain = template encadeado ao modelo via operador |.
# Fluxo: dict -> prompt.format -> string pronta -> model.invoke -> AIMessage.
chain = prompt | model

# Injeção de dados: a chave "assunto" do dict é injetada no template.
# Este é o ponto de "um lado para o outro": input -> template -> model.
response = chain.invoke({"assunto": "o que é uma chain"})

# response é um AIMessage; .content contém o texto gerado pelo modelo.
print(f"Resposta do modelo:\n{response.content}")
