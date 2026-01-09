import json
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import requests

DB_DIR = Path("db")
INDEX_PATH = DB_DIR / "faiss.index"
META_PATH = DB_DIR / "metadata.jsonl"

# This the local Ollama API endpoint and api/generate is used for text completion
OLLAMA_API_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "mistral"

# Number of top similar chunks to retrieve
TOP_K = 5

# Reference: https://github.com/pixegami/rag-tutorial-v2/blob/main/query_data.py 
# The prompt is designed to ensure the model only uses the provided context to answer the question.
PROMPT_TEMPLATE = """
You must answer ONLY using the provided CONTEXT.
If the answer is not in the context, say: "I don't know based on the provided documents."

Do NOT include citations, sources, or references in your answer.


CONTEXT:
{context}

QUESTION: {question}

ANSWER:
"""

def load_meta():
    """Load the metadata from the JSONL file in the same order as vectors were added to FAISS"""
    meta = []
    with open(META_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            meta.append(json.loads(line))
    return meta

# Reference: https://github.com/pixegami/rag-tutorial-v2/blob/main/query_data.py
def build_prompt(question: str, passages: list[dict]) -> str:
    """
    Create a prompt that forces the model to use only retrieved text to answer the question.
    
    Args:
        question (str): The user's natural-language question.
        passages (list[dict]): A list of retrieved chunk metadata dictionaries.
            Each dictionary contains:
                - 'text': the chunk content
                - 'source': the source file path
                - 'page': the page number (or None for non-PDF files)
                - 'chunk_id': a unique identifier for the chunk
    Returns:
        str: A formatted prompt string that includes grounding instructions,
        retrieved context, the question, and an answer placeholder for the LLM.
    
    """
    context_parts = []
    # Add each passage with its metadata to the context
    for i, p in enumerate(passages):
        context_parts.append(f"({i}) {p['text']}\n")
    
    # Combine all context parts into a single block
    context_block = "\n".join(context_parts)
    
    # Format and return the final prompt
    return PROMPT_TEMPLATE.format(
        context=context_block, 
        question=question
        )

def query_ollama(prompt: str) -> str:
    """Call the local Ollama API to get a response for the given prompt."""
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "temperature": 0.1
    }
    # Send the POST request to the Ollama API
    response = requests.post(OLLAMA_API_URL, json=payload, timeout=120)
    # Raise an error if the request was unsuccessful
    response.raise_for_status()
    
    # Convert the response to Dictionary and return the generated response text
    return response.json()['response'].strip()

def main():
    if not INDEX_PATH.exists() or not META_PATH.exists():
        print("Vector database not found. Please run build_vector_db.py first.")
        return

    question = input("Enter your question: ").strip()
    
    if not question:
        print("No question provided.")
        return

    # 1) Load FAISS index and metadata
    index = faiss.read_index(str(INDEX_PATH))
    meta = load_meta()
    
    # 2) Embed the question using the same embedding model as indexing
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    qvec = embedding_model.encode([question], normalize_embeddings=True)
    qvec = np.array(qvec, dtype='float32')
    
    # 3) Search the FAISS index for top-k similar chunks
    scores, ids = index.search(qvec, TOP_K)
    retrieved_chunks = [meta[i] for i in ids[0] if i != -1] # -1 indicates no more results

    # 4) Build the prompt using only retrieved chunks
    prompt = build_prompt(question, retrieved_chunks)
    
    # 5) Query the Ollama model with the constructed prompt
    answer = query_ollama(prompt)
    
    
    # 6) Print the answer with citations
    print("\nANSWER:\n")
    print(answer)
    
    print("\nCITATIONS:\n")
    for rc in retrieved_chunks:
        if rc['page'] is not None:
            print(f"[source: {rc['source']}#page={rc['page']} chunk={rc['chunk_id']}]")    
        else:
            print(f"[source: {rc['source']} chunk={rc['chunk_id']}]")
    
if __name__ == "__main__":
    main()        
    
    
    