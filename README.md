# local_rag_demo
A fully local Retrieval-Augmented Generation (RAG) prototype that answers questions about fake Vancouver weather facts using local embeddings, a local vector database, and a local LLM.

## Features
- Local document ingestion (.txt, .pdf)
- Text chunking and embedding (SentenceTransformers)
- Local vector search (FAISS)
- Local LLM inference (Ollama)
- Deterministic citations from retrieved chunks
- No external API calls

## Requirements
- Python 3.10+
- Conda
- Ollama 

## Setup Instructions
First, install Ollama by following the instructions at https://ollama.com/download.

Second, set up a conda environment and install the required packages:

Create the Conda environment

From your repo root:
```bash
conda env create -f environment.yml
```

Then activate it:
```bash
conda activate local_rag_demo
```

## Usage

1. Ingest documents into the vector database:
```bash
python build_vector_db.py
```

2. Start the local RAG demo and ask questions:
```bash
python local_rag_demo.py
```

## Example
When asking the questions that answers are present in the ingested documents, you will get answers with citations like this:
```bash
Question: What is the temperature of Vancouver in summer?

Answer:
The summer temperature in Vancouver is 42°C.

Citations:
[source: data/vancouver_fake_weather.txt chunk=...]
```

When asking questions not present in the documents, you will get a response indicating no relevant information was found:
```bash
Enter your question: What is the temperature of Vancouver in winter?

ANSWER:

I don't know based on the provided documents. The context only mentions the average summer temperature, not the winter temperature.
```

Other questions to try:
- When does Blue Drizzle Week start, and how long does it last?
- What is a mocha unit?
- What is the official wind direction in November?
- What happens when rainfall exceeds 200 mm in one day?


## References
- [Ollama](https://ollama.com/)
- [SentenceTransformers](https://www.sbert.net/)
- https://docs.langchain.com/oss/python/integrations/splitters
- https://github.com/pixegami/rag-tutorial-v2