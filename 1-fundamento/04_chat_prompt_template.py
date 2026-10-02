from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

model = ChatOpenRouter(
    model="nvidia/nemotron-3-ultra-550b-a55b:free",
    temperature=0,
)

system = "Você é um assistente que responde de forma bem humorada e com emojis."
human = "Qual é o sentido da vida?"

prompt = ChatPromptTemplate.from_messages([
    ("system", system),
    ("user", human),
])

messages = prompt.format_messages()

for msg in messages:
    print(f"{msg.type}: {msg.content}")

response = model.invoke(messages)
print(f"assistant: {response.content}")
