import os, json
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import pdfplumber
from langchain.text_splitter import RecursiveCharacterTextSplitter


DATA_DIR = "data"
DB_DIR = "db"
INDEX_PATH = os.path.join(DB_DIR, "faiss.index")
META_PATH = os.path.join(DB_DIR, "metadata.jsonl")

def read_pdf(path):
    """Extract text from each page of the PDF and return as a list of (text, page_number) tuples."""
    with pdfplumber.open(path) as pdf:
        pages = []
        # List to hold (text, page_number) tuples
        for page_number, page in enumerate(pdf.pages, start=1):
            text = page.extract_text()
            if text is None:
                continue
            # Remove trailing and leading whitespace
            text = text.strip()
            if not text:
                continue
            # Append the cleaned text and page number
            pages.append((text, page_number))
    return pages

# Reference: https://github.com/pixegami/rag-tutorial-v2/blob/main/populate_database.py
def split_text_with_langchain(text):
    """Split text into chunks using LangChain's RecursiveCharacterTextSplitter."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=80
    )
    return splitter.split_text(text)



def main():
    
    # Create DB_DIR if it doesn't exist
    Path(DB_DIR).mkdir(exist_ok=True)
    
    # Load the embedding model
    model = SentenceTransformer('all-MiniLM-L6-v2')

    all_chunks = []
    all_meta = [] 
   
    # Process each Text file and PDF in the DATA_DIR
    for p in Path(DATA_DIR).rglob('*'): # rglob: recursively find all files
        if p.suffix.lower() == '.txt':
            text = p. read_text(encoding='utf-8', errors='ignore')
            # j: the index of the chunk; ch: the chunk text
            for j, ch in enumumerate(split_text_with_langchain(text)):
                all_chunks.append(ch)
                all_meta.append({
                    'source': str(p),
                    'page': None,
                    'chunk_id': f"{p.stem}-c{j}",  # p.stem = filename without the extension, "vancouver_fake_weather-c0"
                    'text': ch            
                    })          
                
        elif p.suffix.lower() == '.pdf':
            for page_text, page_number in read_pdf(p):
                for j, ch in enumerate(split_text_with_langchain(page_text)):
                    all_chunks.append(ch)
                    all_meta.append({
                        'source': str(p),
                        'page': page_number,
                        'chunk_id': f"{p.stem}-p{page_number}-c{j}",
                        'text': ch
                    })
    if not all_chunks:
        print("No text data found in the data directory.")
        return

    # Generate embeddings for all chunks
    embeddings = model.encode(all_chunks, normalize_embeddings=True)
    # FAISS requires float32 numpy array
    embeddings = np.array(embeddings, dtype='float32')
    
    # Create FAISS index and FAISS requires the vector dimensionality when creating the index
    index = faiss.IndexFlatIP(embeddings.shape[1])  # Inner Product (for normalized vectors, this is equivalent to cosine similarity)
    # Add all embeddings to the index
    index.add(embeddings)
    
    # Save metadata to a JSONL file
    faiss.write_index(index, INDEX_PATH)
    with open(META_PATH, 'w', encoding='utf-8') as f:
        for item in all_meta:
            f.write(json.dumps(item) + '\n')
    
    print(f"Indexed {len(all_chunks)} text chunks into FAISS index at '{INDEX_PATH}'")
    
if __name__ == "__main__":
    main()
    

