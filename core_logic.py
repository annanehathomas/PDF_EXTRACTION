# core_logic.py

import fitz # To convert each page into hight quality image 
import easyocr   # To convert the text in the image to string 
import psycopg2   # To enable connection with postgreSQL db
import os
from sentence_transformers import SentenceTransformer    #Pre-trained models , To convert text into vector embeddings
import numpy as np
from pgvector.psycopg2 import register_vector # To convert a NumPy array from Python into the special VECTOR format

# --- Database and Model Configuration ---

DB_CONFIG = {
    'dbname': 'ocr_vector_db',
    'user': 'postgres',
    'password': 'system',
    'host': 'localhost',
    'port': '5432'
}

print("Initializing Sentence Transformer model...")
# The path to the folder containing all the model files
local_model_path = r'C:\Users\NEHA THOMAS\PDF_EXTRACTION_SAMPLE_PROJECT\models--sentence-transformers--all-MiniLM-L6-v2\snapshots\c9745ed1d9f207416be6d2e6f8de32d1f16199bf'
# Load the model from that local path
embedding_model = SentenceTransformer(local_model_path)
#embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
print("Model initialized.")

# --- Main Function ---

def extract_and_vectorize_pdf(pdf_path):
    """
    Extracts text from a PDF, converts it to vector embeddings,
    and stores only the vectors, filename, and page number in the database.
    """
    conn = None

    try:
        print(f"Opening PDF document: '{pdf_path}'...")
        doc = fitz.open(pdf_path)
        file_name = os.path.basename(pdf_path)

        print("Connecting to the PostgreSQL database...")
        conn = psycopg2.connect(**DB_CONFIG)
        register_vector(conn)
        cur = conn.cursor()

        # --- MODIFIED TABLE SCHEMA ---
        # The 'content' column has been removed.
        print("Ensuring 'pdf_text_vectors' table exists...")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS pdf_text_vectors (
                id SERIAL PRIMARY KEY,
                file_name TEXT,
                page_number INT,
                content TEXT,
                content_vector VECTOR(384),
                created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
            );
        """)
        #cur.execute("""
         #   CREATE TABLE IF NOT EXISTS vectors_table (
          #      id SERIAL PRIMARY KEY,
           #     file_name TEXT,
           #     page_number INT,
           #     content TEXT,
            #    content_vector VECTOR(384),
             #   created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
           # );
        #""")    

        reader = easyocr.Reader(['en'], gpu=False)

        num_pages = len(doc)
        print(f"Found {num_pages} pages to process.")

        for page_num in range(num_pages):
            page = doc.load_page(page_num)
            print(f"  -> Processing Page {page_num + 1}/{num_pages}...")

            # 1. Extract text (still needed to generate the vector)
            pix = page.get_pixmap(dpi=300)
            image_bytes = pix.tobytes("png")
            result = reader.readtext(image_bytes, detail=0, paragraph=True)
            text = '\n'.join(result)

            if not text.strip():
                print(f"  -> Page {page_num + 1} has no text, skipping.")
                continue

            # 2. Generate the vector
            print(f"  -> Generating vector for page {page_num + 1}...")
            vector = embedding_model.encode(text)

            # 3. --- MODIFIED INSERT STATEMENT ---
            # We now only insert the filename, page number, and the vector.
            print(f"  -> Storing vector in the database...")
            cur.execute("""
                INSERT INTO pdf_text_vectors (file_name, page_number, content , content_vector)
                VALUES (%s, %s, %s, %s);
            """, (file_name, page_num + 1, text, vector))

        print("Committing all changes to the database...")
        conn.commit()
        print("\nText extraction and vectorization complete.")
        # We don't need to return the text anymore, just a success message.
        return "Successfully processed and vectorized the PDF."

    except Exception as e:
        error_message = f"An unexpected error occurred: {e}"
        print(error_message)
        if conn:
            conn.rollback()
        return error_message
    finally:
        if conn:
            cur.close()
            conn.close()
            print("Database connection closed.")

# Standalone testing block
if __name__ == '__main__':
    if os.path.exists('provisional_certificate.pdf'):
        success_message = extract_and_vectorize_pdf('provisional_certificate.pdf')
        print(success_message)
    else:
        print("Place a file named 'provisional_certificate.pdf' in the directory to test.")