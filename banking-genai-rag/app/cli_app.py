import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from ingestion.parquet_loader import load_parquet_data
from preprocessing.text_chunker import create_documents, chunk_documents
from vector_db.faiss_store import FAISSVectorStore
from rag.rag_pipeline import build_llm, build_prompt, generate_answer

print("\n🔹 Loading banking GenAI system... Please wait 🔹\n")

# Load data
train_path = os.path.join(PROJECT_ROOT, "data", "banking_qa", "train.parquet")
df = load_parquet_data(train_path)

# Prepare documents
documents = create_documents(df[:200])
chunked_docs = chunk_documents(documents)

# Vector DB
vector_store = FAISSVectorStore()
vector_store.build_index(chunked_docs)

# RAG components
llm = build_llm()
prompt = build_prompt()

print(" System ready. Ask your banking question.\n")
print("Type 'exit' to quit.\n")

while True:
    query = input(" Your Question: ")

    if query.lower() == "exit":
        print(" Exiting GenAI Banking Assistant")
        break

    retrieved_docs = vector_store.search(query, top_k=3)

    answer = generate_answer(
        llm=llm,
        prompt=prompt,
        query=query,
        retrieved_docs=retrieved_docs
    )

    print("\n Answer:\n", answer)
    print("\n" + "-" * 80)
