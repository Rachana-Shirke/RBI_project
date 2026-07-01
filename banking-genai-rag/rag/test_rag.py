import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from ingestion.parquet_loader import load_parquet_data
from preprocessing.text_chunker import create_documents, chunk_documents
from vector_db.faiss_store import FAISSVectorStore
from rag.rag_pipeline import build_llm, build_prompt, generate_answer

# Load data
train_path = os.path.join(PROJECT_ROOT, "data", "banking_qa", "train.parquet")
df = load_parquet_data(train_path)

# Prepare docs
documents = create_documents(df[:100])
chunked_docs = chunk_documents(documents)

# Vector DB
vector_store = FAISSVectorStore()
vector_store.build_index(chunked_docs)

# RAG components
llm = build_llm()
prompt = build_prompt()

# User question
query = "What relaxations did RBI give during COVID for regulatory returns?"

retrieved_docs = vector_store.search(query, top_k=3)

answer = generate_answer(
    llm=llm,
    prompt=prompt,
    query=query,
    retrieved_docs=retrieved_docs
)

print("\n🧠 QUESTION:\n", query)
print("\n📘 ANSWER:\n", answer)
