# core_logic.py

import fitz # PyMuPDF
import easyocr
import psycopg2
import os
from sentence_transformers import SentenceTransformer
import numpy as np
from pgvector.psycopg2 import register_vector
import re

# --- Configurations (Keep this section the same) ---
DB_CONFIG = {
    'dbname': 'ocr_vector_db',
    'user': 'postgres',
    'password': 'system',
    'host': 'localhost',
    'port': '5432'
}

print("Initializing Sentence Transformer model...")
local_model_path = r'C:\Users\NEHA THOMAS\PDF_EXTRACTION_SAMPLE_PROJECT\models--sentence-transformers--all-MiniLM-L6-v2\snapshots\c9745ed1d9f207416be6d2e6f8de32d1f16199bf'
embedding_model = SentenceTransformer(local_model_path)
print("Model initialized.")

print("Initializing OCR Reader...")
reader = easyocr.Reader(['en'], gpu=False)
print("OCR Reader initialized.")

# --- Helper function for paragraph chunking ---
def chunk_text_by_paragraph(text: str, min_chunk_size: int = 50):
    """Splits text into paragraphs."""
    chunks = re.split(r'\n\s*\n', text)
    return [chunk.strip() for chunk in chunks if len(chunk.strip()) >= min_chunk_size]

# --- NEW: Helper function to format a table as Markdown ---
def format_table_as_markdown(table_data):
    """Converts a list of lists into a Markdown table string."""
    markdown_str = ""
    # Header row
    header = [str(cell) if cell is not None else '' for cell in table_data[0]]
    markdown_str += "| " + " | ".join(header) + " |\n"
    # Separator line
    markdown_str += "| " + " | ".join(["---"] * len(header)) + " |\n"
    # Data rows
    for row in table_data[1:]:
        data = [str(cell) if cell is not None else '' for cell in row]
        markdown_str += "| " + " | ".join(data) + " |\n"
    return markdown_str

def extract_and_vectorize_pdf(pdf_path):
    """
    Extracts tables and text from a PDF, formats them, splits into chunks,
    and stores their vector embeddings in the database.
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

        # --- Using a single, unified table name ---
        table_name = "pdf_chunks"
        print(f"Ensuring '{table_name}' table exists...")
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS {table_name} (
                id SERIAL PRIMARY KEY,
                file_name TEXT,
                page_number INT,
                chunk_id INT,
                content_type TEXT, -- NEW: 'paragraph' or 'table'
                content TEXT,
                content_vector VECTOR(384),
                created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
            );
        """)
        # Create an index for faster search, if it doesn't exist
        cur.execute(f"CREATE INDEX IF NOT EXISTS hnsw_index ON {table_name} USING HNSW (content_vector vector_l2_ops);")

        chunk_counter = 0
        for page_num, page in enumerate(doc):
            print(f"  -> Processing Page {page_num + 1}/{len(doc)}...")
            all_page_chunks = []
            
            # --- STEP 1: Detect and Extract Tables ---
            found_tables = list(page.find_tables()) 
            table_bboxes = [fitz.Rect(t.bbox) for t in found_tables]
            
            print(f"    -> Found {len(found_tables)} potential tables.")

            for i, table in enumerate(found_tables):
                # Extract data from the specific table object
                table_data = table.extract()
                if not table_data: continue
                
                # --- STEP 2: Format table as Markdown ---
                markdown_table = format_table_as_markdown(table_data)
                all_page_chunks.append(('table', markdown_table))
                print(f"    -> Found and formatted Table {i+1} on page {page_num + 1}")

            # --- STEP 3: Extract Remaining Paragraph Text ---
            # Get all text blocks, then filter out any that are inside a table's bounding box
            text_blocks = page.get_text("blocks")
            paragraph_text = ""
            for block in text_blocks:
                block_rect = fitz.Rect(block[:4])
                # Check if this block is inside any of the detected table areas
                is_part_of_table = any(block_rect.intersects(table_box) for table_box in table_bboxes)
                if not is_part_of_table:
                    paragraph_text += block[4] + "\n"
            
            # Chunk the remaining paragraph text
            paragraph_chunks = chunk_text_by_paragraph(paragraph_text)
            for chunk in paragraph_chunks:
                all_page_chunks.append(('paragraph', chunk))
            
            if not all_page_chunks:
                print(f"  -> Page {page_num + 1} has no valid content, skipping.")
                continue

            # --- STEP 4: Vectorize and Store All Chunks for the Page ---
            print(f"  -> Found {len(all_page_chunks)} total chunks on page {page_num + 1}.")
            for chunk_id, (content_type, chunk_content) in enumerate(all_page_chunks):
                chunk_counter += 1
                vector = embedding_model.encode(chunk_content)
                cur.execute(f"""
                    INSERT INTO {table_name} (file_name, page_number, chunk_id, content_type, content, content_vector)
                    VALUES (%s, %s, %s, %s, %s, %s);
                """, (file_name, page_num + 1, chunk_id + 1, content_type, chunk_content, vector))

        print("Committing all changes to the database...")
        conn.commit()
        return "Successfully processed and vectorized the PDF with table support."

    except Exception as e:
        error_message = f"An unexpected error occurred: {e}"
        print(error_message)
        if conn: conn.rollback()
        return error_message
    finally:
        if conn:
            cur.close()
            conn.close()
            print("Database connection closed.")


# Standalone testing block
if __name__ == '__main__':
    pdf_file = 'wages_nalco.pdf'
    if os.path.exists(pdf_file):
        message = extract_and_vectorize_pdf(pdf_file)
        print(message)
    else:
        print(f"Place a file named '{pdf_file}' in the directory to test.")