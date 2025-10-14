---
trigger: always_on
---

# Code generation and suggestions

## Python 

### General 

- Use type hints 
- Use following libraries when nedded
 - [datacalsses](https://docs.python.org/3/library/dataclasses.html)
 - [dateutil](https://dateutil.readthedocs.io/en/stable/)
 -  [requests](requests) 
- 
Do not use icons in comments or console output unless specifically asked for
- Keep code concise  
- As a general rule - Do not write printout console or logs unless asked to
 - Avoid with pretty prints like [rich] library etc uless usked specifically
 - Avoid icons and emojies 
 - for denug data use {variable=} notations
 
- Add # comments 
 - Long comments use # for each line
 - You can use """ for method comments only if this is nedded for openapi/ swagger etc.. since those are not formatted well in IDEs adn interfere with sluent reading
- Prefer more modern and fluent coding: Functional and piping ( aka LangChain ) or a builder pattern when appropriate

### Formatting

- Use the same line for function and parameters, 
 - Example: `PineconeVectorStore.from_documents( docs, embeddings, index_name=os.getenv("PINECONE_INDEX_NAME"))`

- Use 1 line for function call and definition when the total line length is <= 120 characters otherwise break into single argument in a line
 - Example:

```
PineconeVectorStore.from_documents( docs,

embeddings,

index_name=os.getenv("PINECONE_INDEX_NAME")

another_argument="value"

yet_another_argument="value"

)

```