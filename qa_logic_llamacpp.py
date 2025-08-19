import psycopg2
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer
from llama_cpp import Llama

# --- Configuration ---

DB_CONFIG = {
    'dbname': 'ocr_vector_db',
    'user': 'postgres',
    'password': 'system',
    'host': 'localhost',
    'port': '5432'
}

# --- Model Initialization ---

print("QA Logic: Initializing Sentence Transformer (Retriever) model...")
# This model is used to turn text into vectors for searching.
retriever_model = SentenceTransformer('all-MiniLM-L6-v2')
print("QA Logic: Retriever model initialized.")

# --- REMOVED: The Cross-Encoder (Re-ranker) model is no longer needed. ---

print("QA Logic: Initializing Llama.cpp model...")
try:
    llm = Llama(
      model_path="./tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
      chat_format="llama-2",
      n_ctx=4096,
      n_threads=None,
      n_gpu_layers=0
    )
    print("QA Logic: Llama.cpp model initialized.")
except Exception as e:
    print(f"Error initializing Llama.cpp model: {e}")
    print("Please ensure you have downloaded the GGUF model file and the path is correct.")
    exit()


# --- The Main RAG Function ---

def answer_question(question: str, filename: str) -> str:
    """
    Answers a question using a simplified Retrieve-and-Generate RAG pipeline.
    """
    conn = None
    try:
        # 1. Embed the user's question for the retrieval
        print(f"Embedding question: '{question}'")
        question_vector = retriever_model.encode(question)

        # 2. Retrieve the most relevant documents from the database
        print(f"Step 1: Retrieving top 5 potential chunks from '{filename}'...")
        conn = psycopg2.connect(**DB_CONFIG)
        register_vector(conn)
        cur = conn.cursor()

        # Fetch the top 5 most similar chunks directly.
        cur.execute("""
            SELECT content FROM pdf_text_vectors
            WHERE file_name = %s
            ORDER BY content_vector <-> %s
            LIMIT 5;
        """, (filename, question_vector))
        
        retrieved_chunks = [row[0] for row in cur.fetchall()]

        if not retrieved_chunks:
            return f"The document '{filename}' was not found in the database."

        # --- REMOVED: Re-ranking step is no longer needed. ---

        # 3. Build the final context directly from the retrieved chunks
        print("Step 2: Building final context...")
        final_context = "\n---\n".join(retrieved_chunks)

        # 4. Generate an answer using the retrieved context
        messages = [
            {"role": "system", "content": "You are a helpful assistant that answers questions based ONLY on the context provided. If the answer is not in the context, say 'The answer is not available in the provided document.'"},
            {"role": "user", "content": f"Context:\n{final_context}\n\nQuestion: {question}"}
        ]

        print("Generating answer with Llama.cpp...")
        output = llm.create_chat_completion(messages=messages, max_tokens=256, temperature=0.7)
        
        answer = output['choices'][0]['message']['content'].strip()
        return answer

    except Exception as e:
        print(f"An error occurred in answer_question: {e}")
        return "An error occurred while trying to generate an answer."
    finally:
        if conn:
            cur.close()
            conn.close()
