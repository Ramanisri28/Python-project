import re
import PyPDF2
from flask import Flask, render_template, request, jsonify
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer
from sumy.summarizers.lex_rank import LexRankSummarizer
import nltk

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024

def preprocess(text):
    return re.sub(r'\s+', ' ', text).strip()[:3000]

def extract_pdf_text(file):
    reader = PyPDF2.PdfReader(file)
    return " ".join(page.extract_text() or "" for page in reader.pages)

def summarize_text(text, num_sentences=4):
    parser = PlaintextParser.from_string(text, Tokenizer("english"))
    summarizer = LsaSummarizer()
    sentences = summarizer(parser.document, num_sentences)
    return " ".join(str(s) for s in sentences)

def get_key_points(text, num_points=5):
    parser = PlaintextParser.from_string(text, Tokenizer("english"))
    summarizer = LexRankSummarizer()
    sentences = summarizer(parser.document, num_points)
    return [str(s) for s in sentences]

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/summarize', methods=['POST'])
def summarize():
    text = ""

    if 'pdf_file' in request.files and request.files['pdf_file'].filename:
        f = request.files['pdf_file']
        if not f.filename.endswith('.pdf'):
            return jsonify({'error': 'Only PDF files are supported.'}), 400
        text = extract_pdf_text(f)
    else:
        text = request.form.get('input_text', '').strip()

    if not text:
        return jsonify({'error': 'No input provided. Please enter text or upload a PDF.'}), 400

    clean_text = preprocess(text)

    if len(clean_text.split()) < 30:
        return jsonify({'error': 'Text is too short to summarize. Please provide more content.'}), 400

    summary = summarize_text(clean_text)
    key_points = get_key_points(clean_text)

    return jsonify({
        'original': clean_text[:500] + ('...' if len(clean_text) > 500 else ''),
        'summary': summary,
        'key_points': key_points
    })

if __name__ == '__main__':
    app.run(debug=True)
