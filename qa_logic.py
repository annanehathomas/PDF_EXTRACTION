import psycopg2
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer
import torch
from transformers import pipeline

# --- Database and Model Configuration ---

DB_CONFIG = {
    'dbname': 'ocr_vector_db',
    'user': 'postgres',
    'password': 'system',
    'host': 'localhost',
    'port': '5432'
}

print("QA Logic: Initializing Sentence Transformer model...")
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
print("QA Logic: Sentence Transformer model initialized.")

print("QA Logic: Initializing TinyLLaMA model...")
# This will download the model on first run (it's >2GB)
generator = pipeline(
    'text-generation',
    model='TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    torch_dtype=torch.bfloat16,
    device_map="auto" # Automatically uses GPU if available
)
print("QA Logic: TinyLLaMA model initialized.")



# --- The Main RAG Function ---

def answer_question(question: str, filename: str) -> str:
    """
    Answers a question based on the content of a specific PDF file using RAG.
    
    Args:
        question: The user's question.
        filename: The name of the file to search within.

    Returns:
        The generated answer from the language model.
    """
   # threshold = 0.5
    conn = None
    try:
        # 1. Embed the user's question
        print(f"Embedding question: '{question}'")
        question_vector = embedding_model.encode(question)

        # 2. Retrieve relevant context from the database
        print(f"Searching for context in '{filename}'...")
        conn = psycopg2.connect(**DB_CONFIG)
        register_vector(conn)
        cur = conn.cursor()

        # Search for the top 3 most relevant text chunks from the specified file
        # This query finds the vectors closest to the question's vector
        cur.execute("""
            SELECT content FROM pdf_text_vectors
            WHERE file_name = %s
            ORDER BY content_vector <=> %s 
            LIMIT 1;
        """, (filename, question_vector))
        
        results = cur.fetchall()

        cur.execute("""
            SELECT content FROM pdf_text_vectors
            WHERE file_name = %s 
            ORDER BY content_vector <=> %s 
            LIMIT 1;
        """, (filename,question_vector))

        results = cur.fetchall()
        if not results:
            return "I could not find any relevant information in the document to answer that question."

        #Combine the retrieved text chunks into a single context string
        retrieved_context = "\n---\n".join([row[0] for row in results])
        # print(f"Retrieved Context:\n{retrieved_context[:500]}...")

        # 3. Generate an answer using the LLM with a specific prompt format
        # This prompt format is specific to TinyLlama chat models.
        prompt = f"""<|system|>
You are a helpful assistant that answers questions based ONLY on the context provided below.
If the answer is not in the context, say 'The answer is not available in the provided document.' Do not use any outside knowledge.</s>
<|user|>
Context:
{retrieved_context}

Question: {question}</s>
<|assistant|>
"""
        print("Generating answer with TinyLLaMA...")
        
        # --- FIXED: Enabled sampling to allow temperature and top_p ---
        # The parameters 'temperature' and 'top_p' are only used when the model
        # is "sampling" from a probability distribution of possible next words.
        # To enable this, you must set do_sample=True.
        sequences = generator(
            prompt,
            max_new_tokens=256,
            do_sample=True, # Must be True to use temperature/top_p
            temperature=0.7,
            top_k=50,
            top_p=0.95
        )
        
        # Clean up the output to get only the assistant's response
        answer = sequences[0]['generated_text'].split("<|assistant|>")[1].strip()
        return answer

    except Exception as e:
        print(f"An error occurred in answer_question: {e}")
        return "An error occurred while trying to generate an answer."
    finally:
        if conn:
            cur.close()
            conn.close()
