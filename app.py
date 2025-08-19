import os
from flask import Flask, render_template, request,url_for,jsonify
from werkzeug.utils import secure_filename

from core_logic import extract_and_vectorize_pdf
#from qa_logic import answer_question
from flask import send_from_directory
from qa_logic_dotproduct import answer_question
#from qa_logic_sample import get_text_from_db, generate_response
#from qa_logic_llamacpp import answer_question



UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'pdf'}

app = Flask(__name__)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['SECRET_KEY'] = 'secret-key'

def allowed_file(filename):
    """Checks if the file is a PDF."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
  return render_template('index.html')

@app.route('/qanda')
def qanda():
    """Renders the Q&A page (QandA.html)."""
    return render_template('QandA.html')

@app.route('/uploads/<path:filename>')
def uploaded_file(filename):
    """Serves a file from the upload directory."""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/upload', methods=['post'])
def file_upload():
  if 'file' not in request.files:
    return jsonify({'error':'No file in the request!'})
  
  file = request.files['file']

  if file.filename =='':
    return jsonify({'error':'No file is uploaded. Please apload a pdf file!'})
  
  if file and allowed_file(file.filename): 
    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(file_path)
    #return jsonify({'message': f'File "{filename}" uploaded successfully!'})
    print(f"File '{filename}' saved to '{file_path}'")

        # 2. Call your core logic function to process the saved file
    print(f"Processing '{filename}'...")
    result_message = extract_and_vectorize_pdf(file_path)
    print(f"Processing finished. Result: {result_message}")

        # 3. Return the result from your core logic as a JSON response
    if "error" in result_message.lower():
             return jsonify({'error': result_message}), 500
    else:
             return jsonify({'message': result_message , 'filename':filename})

  return jsonify({'error': 'Invalid file type. Only PDFs are allowed.'}), 400



# --- NEW ROUTE FOR QUESTION ANSWERING ---
@app.route('/ask', methods=['POST'])
def ask():
    data = request.get_json()
    if not data or 'question' not in data or 'filename' not in data:
        return jsonify({'error': 'Missing question or filename in request.'}), 400

    question = data['question']
    filename = data['filename']
    
    print(f"Received question for '{filename}': '{question}'")

    try:
        # Call the function from qa_logic.py
        answer = answer_question(question, filename)
        return jsonify({'answer': answer})
    except Exception as e:
        print(f"Error during question answering: {e}")
        return jsonify({'error': 'Failed to get an answer from the model.'}), 500

if __name__ == '__main__':
    # Ensure the upload folder exists
    if not os.path.exists(UPLOAD_FOLDER):
        os.makedirs(UPLOAD_FOLDER)

