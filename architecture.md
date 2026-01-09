# Architecture Overview

This document provides an overview of the local Retrieval-Augmented Generation (RAG) pipeline architecture used in the `local_rag_demo` project. The system is designed to answer questions about Vancouver weather facts using local resources, including embeddings, a vector database, and a local language model.

## Pipeline Overview
1. Document Ingestion (.txt, .pdf)
2. Text Chunking 
3. Embedding Generation (SentenceTransformers)
4. Vector storage and retrieval (FAISS)
5. Prompt Construction
6. Local LLM Inference (Ollama)
7. Response Generation with Citations

## Key Design Choices

### Document Ingestion
- Used direct file reading for .txt and pdfplumber for text-based PDFs.
- Ensured support for multiple document formats to enhance flexibility.

### Text Chunking
- Used LangChain's RecursiveCharacterTextSplitter for robust, overlap-aware chunking.
- Configured chunk size and overlap to balance context retention and retrieval efficiency. `Chunk size = 800` is a large enough to preserve meaning and small enough to stay focused. 

### Embedding Generation
- Employed SentenceTransformers (all-MiniLM-L6-v2) from Hugging Face for generating high-quality text embeddings.
- `all-MiniLM-L6-v2` is small and fast and has good semantic quality.
- Chose this model for its balance of performance and computational efficiency.

### Vector Storage and Retrieval
- Used FAISS for local vector storage and similarity search.
- FAISS was chosen as the local vector database because it is lightweight, fast, and easy to run fully offline with minimal setup. It supports efficient nearest-neighbor search over embedding vectors and can be saved as a local index file, which is ideal for a simple CLI-based prototype.  
- Implemented cosine similarity for effective nearest neighbor search.

### Prompt Construction
- Constructed prompts by combining user queries with retrieved document chunks.
- Ensured clarity and context in prompts to improve LLM response quality.

### Local LLM Inference
- Used a local instance of Ollama for language model inference.
- Chose 'Mistral' for its strong performance in text generation tasks.
- No external API calls were made, ensuring data privacy and low latency.
- Model is constrained to answer only based on provided context, returning a default message when no relevant information is found.

### Response Generation with Citations
- Generated responses that include citations from the retrieved document chunks.
- Citations are attached deterministically using retrieval metadata.
- This avoids hallucinations and enhances answer reliability.

### Limitations 
- CLI only; no web interface.
- No testing files included.


