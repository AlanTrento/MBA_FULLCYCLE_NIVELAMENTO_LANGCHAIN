from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langchain_core.prompts import PromptTemplate

load_dotenv()

model = ChatOpenRouter(
    model="nvidia/nemotron-3-ultra-550b-a55b:free",
    temperature=0,
)

prompt = PromptTemplate.from_template(
    "Conte uma piada sobre {nome}"
)

chain = prompt | model

response = chain.invoke({"nome": "Alan"})
print(response.content)
