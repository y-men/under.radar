---
description: A Code Generation Guide
auto_execution_mode: 3
---

# Code generation and suggestions

## Python 

### General 

- Use type hints 
- Use following libraries when nedded
 - [datacalsses](https://docs.python.org/3/library/dataclasses.html)
 - [dateutil](https://dateutil.readthedocs.io/en/stable/)

 -  [requests](requests) 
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

