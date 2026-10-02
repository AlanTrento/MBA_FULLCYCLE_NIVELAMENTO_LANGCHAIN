# Design: 1-iniciando-com-chains

Data: 2026-09-22
Status: aprovado

## Objetivo

Primeira aula da pasta `2-chains-e-processamento`: demonstrar chain que encadeia um question template a um chat model, com injeção de variável de um lado para o outro (dict → template → model).

## Escopo

1. Renomear pasta `fundamentos/` → `1-fundamento/` (conteúdo intacto).
2. Criar pasta `2-chains-e-processamento/`.
3. Criar `2-chains-e-processamento/1-iniciando-com-chains.py`.

Fora de escopo: prompt injection de ataque, RunnableLambda, RunnableSequence explícito, mudanças nos scripts existentes, alteração de `.env`/`requirements.txt`.

## Contexto do projeto

- Modelo usado em todos os scripts: `ChatOpenRouter(model="nvidia/nemotron-3-ultra-550b-a55b:free", temperature=0)`.
- Padrão `prompt | model` já aparece em `1-fundamento/03_prompt_template.py`.
- `load_dotenv()` + `OPENROUTER_API_KEY` em `.env`.

## Abordagem escolhida

**A — PromptTemplate simples + operador `|`.** Continuação direta do script 03. Menor carga cognitiva para a primeira aula de chains.

Alternativas descartadas:

- **B — ChatPromptTemplate system+human:** mais contexto, mas mistura dois conceitos (persona + injeção) numa peça só.
- **C — RunnableLambda intermediário:** complexidade desnecessária no primeiro contato com chains.

## Estrutura de arquivos

```
lagchain/
├── 1-fundamento/                     (renomeado de fundamentos/)
│   ├── 01_helloworld.py
│   ├── 02_init_chat_model.py
│   ├── 03_prompt_template.py
│   └── 04_chat_prompt_template.py
├── 2-chains-e-processamento/
│   └── 1-iniciando-com-chains.py     (novo)
├── .env
├── .env.example
└── requirements.txt
```

## Comportamento do script novo

1. `load_dotenv()`.
2. Instancia `ChatOpenRouter` com modelo e `temperature=0` idênticos aos demais scripts.
3. `PromptTemplate.from_template("Explique {assunto} em 2 frases simples.")`.
4. `chain = prompt | model`.
5. Injeção: `chain.invoke({"assunto": "o que é uma chain"})`.
6. Imprime o valor injetado e `response.content`.

Fluxo de dados:

```
{"assunto": "..."}  →  PromptTemplate.format  →  str  →  model.invoke  →  AIMessage.content  →  print
```

## Erros e ambiente

- Chave ausente: falha da API do OpenRouter, mesma comportamento dos scripts existentes — sem tratamento extra (aula, não biblioteca).
- Sem rede / cota free atingida: erro propagado pelo invoke. Fora de escopo tratar.

## Verificação

- Rodar `venv\Scripts\python.exe 2-chains-e-processamento/1-iniciando-com-chains.py` e confirmar impressão da resposta do modelo contendo explicação sobre chains.
- Rodar um dos scripts de `1-fundamento/` após o rename para confirmar que o caminho relativo/absoluto não quebrou (scripts não usam imports entre si — rename é seguro).
