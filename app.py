import os
import tempfile
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import docx2txt
import PyPDF2
from sentence_transformers import SentenceTransformer, util

# Initialize Flask app
app = Flask(__name__, template_folder='templates')
CORS(app)  # enable CORS for frontend requests

# Load the semantic model
model = SentenceTransformer('all-MiniLM-L6-v2')

# --- Helpers to extract text ---
def extract_text_pdf(file_path):
    text = ""
    with open(file_path, 'rb') as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            text += page.extract_text() + "\n"
    return text

def extract_text_docx(file_path):
    return docx2txt.process(file_path)

@app.route('/')
def home():
    return render_template('matcher.html')    

# --- Resume checker ---
def check_resume_against_jd(resume_text, job_description, threshold=0.5, top_n=5):
    paragraphs = [p.strip() for p in resume_text.split("\n") if p.strip()]
    jd_embedding = model.encode(job_description, convert_to_tensor=True)
    para_embeddings = model.encode(paragraphs, convert_to_tensor=True)

    similarities = util.cos_sim(jd_embedding, para_embeddings)[0]
    scores = similarities.cpu().tolist()

    # best score for decision
    max_score = max(scores) if scores else 0.0
    is_match = max_score >= threshold

    # top paragraphs with scores
    top_idxs = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_n]
    top_paragraphs = [{"text": paragraphs[i], "score": scores[i]} for i in top_idxs]

    return max_score, is_match, top_paragraphs

# --- API route ---
@app.route('/match', methods=['POST'])
def match_resumes():
    job_description = request.form.get('job_description', '')
    threshold = float(request.form.get('threshold', 0.55))
    files = request.files.getlist('files')

    results = []
    for file in files:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            file.save(tmp.name)
            fname = file.filename

            if fname.endswith('.pdf'):
                text = extract_text_pdf(tmp.name)
            elif fname.endswith('.docx'):
                text = extract_text_docx(tmp.name)
            else:
                text = ""

            if text.strip():
                score, match, top_paras = check_resume_against_jd(text, job_description, threshold)
                results.append({
                    "filename": fname,
                    "similarity_score": score,
                    "match": match,
                    "top_paragraphs": top_paras
                })

        os.unlink(tmp.name)

    return jsonify({"threshold": threshold, "results": results})

# --- Run server ---
if __name__ == '__main__':
    app.run(debug=True)
