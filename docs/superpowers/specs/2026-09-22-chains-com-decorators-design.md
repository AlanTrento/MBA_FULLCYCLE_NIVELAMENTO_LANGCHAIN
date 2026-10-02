# Design: 2-chains-com-decorators

Data: 2026-09-22
Status: aprovado

## Objetivo

Exemplo didático 2 da pasta `2-chains-e-processamento`: mostrar `@chain` decorators criando Runnables custom que se encadeiam com `|` e rodam via `.invoke()`, sobre a base do arquivo 1.

## Escopo

1. Criar `2-chains-e-processamento/2-chains-com-decorators.py`.
2. Arquivo 1 fica intacto (base de referência).

Fora de escopo: streaming, batch, retries, tratamento de erro, mudanças no arquivo 1, novas dependências.

## Abordagem escolhida

**A — `prepara | model | formata`:** duas funções `@chain` com papel único (entrada e saída), modelo no meio.

Descartadas: **B** (só pós-processamento, assimetria) e **C** (`@chain` englobando tudo, esconde composição com `|`).

## Comportamento do script

1. `load_dotenv()`; `ChatOpenRouter(model="nvidia/nemotron-3-ultra-550b-a55b:free", temperature=0)` — idêntico aos demais scripts.
2. `@chain def prepara_pergunta(dados: dict) -> list[BaseMessage]`: `ChatPromptTemplate.from_messages([("system", ...), ("user", "... {assunto} ...")])`, retorna `format_messages()`.
3. `@chain def formata_resposta(msg: AIMessage) -> str`: retorna `msg.content` com prefixo simples (ex: `"Resposta: "`).
4. `chain = prepara_pergunta | model | formata_resposta`.
5. `saida = chain.invoke({"assunto": "o que é uma chain"})`; print da string.
6. Comentários pertinentes em cada passo (decorator, tipos, `|`, invoke).

Fluxo de dados:

```
dict → prepara_pergunta → list[BaseMessage] → model → AIMessage → formata_resposta → str
```

## Verificação

- `venv\Scripts\python.exe 2-chains-e-processamento/2-chains-com-decorators.py` com `PYTHONIOENCODING=utf-8` — imprime string formatada contendo explicação sobre chains.
- Confirmar que `chain` aceita `.invoke` (Runnable) e que arquivo 1 continua rodando.
