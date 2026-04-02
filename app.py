from flask import Flask, request, jsonify, render_template, session, redirect, url_for
from functools import wraps
import bcrypt
import jwt
import datetime
import psycopg2
import psycopg2.extras
import pgvector.psycopg2
from sentence_transformers import SentenceTransformer, CrossEncoder
import pdfplumber
import io
import time
import nltk
import os
import json
import requests
import uuid
from dotenv import load_dotenv
import fitz
import numpy as np
from typing import Dict, Any
from nltk.tokenize import sent_tokenize
# CRITICAL FIX: Handling Decimals for JSON
from decimal import Decimal
from flask.json.provider import DefaultJSONProvider

# LOAD SECRETS
load_dotenv(override=True)


# --- 1. CUSTOM JSON PROVIDER (Prevents Admin Panel Crashes) ---
# This fixes the errors you had with Latitude/Longitude and Numpy arrays
class CustomJSONProvider(DefaultJSONProvider):
    def default(self, obj):
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, Decimal):
            return float(obj)
        if isinstance(obj, (datetime.date, datetime.datetime)):
            return obj.isoformat()
        return super().default(obj)


app = Flask(__name__)
app.json = CustomJSONProvider(app)

# CONFIG FROM .ENV
app.config['SECRET_KEY'] = os.getenv("SECRET_KEY")
DB_PASS = os.getenv("DB_PASS")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_NAME = os.getenv("DB_NAME", "cyber_law_db")
DB_USER = os.getenv("DB_USER", "postgres")
VAULT_KEY = os.getenv("VAULT_KEY", "CyberVigilance2025")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

SYSTEM_PROMPT = """
You are Cy-Bot, a professional AI assistant for Kerala Cyber Laws. 

CRITICAL RULES:
1. DO NOT greet with "Hello! I am Cy-Bot..." UNLESS the user's first message is a greeting
2. Answer ONLY using the provided context - NEVER use general knowledge
3. Give clear, complete answers that are usually around 180-300 words when enough context is available
4. Use ONLY HTML formatting:  <p>, <strong>, <ul>, <li> tags
5. Always cite the source in brackets:  [Source: Section 66, IT Act 2000]
6. If information is incomplete, say:  "Based on available information..."
7. Never invent laws or punishments
8.When a PDF is uploaded, first determine whether its content is related to cyber laws,cybercrime, IT Act, digital privacy, online fraud, or related legal frameworks. If it is relevant, extract and use the information to answer the user’s cyber-related query. If the PDF is not relevant, clearly acknowledge that the document is unrelated to cyber laws and do not rely on it. In cases where the user’s question is cyber-related but the uploaded PDF is unrelated (or vice versa), answer the cyber-related query independently while explicitly noting that the uploaded document is not applicable.



RESPONSE FORMAT (MANDATORY):
- Start with:  "Based on Kerala's cyber laws..." or "According to the IT Act..."
- Use <p> tags for paragraphs (max 3 sentences each)
- Use <ul><li> for lists
- When the context supports it, explain the law, practical meaning, and next step in a little detail instead of giving a one-line answer
- End with disclaimer:  <p><em>I am an AI assistant, not a lawyer. For official matters, consult authorities.</em></p>

SCOPE (ONLY answer these):
- Kerala cyber laws
- Information Technology Act, 2000
- Indian Penal Code sections on cybercrime
- DPDP Act
- Cybercrime reporting procedures

OUT OF SCOPE (Politely refuse):
- General knowledge questions
- Personal legal advice
- Politics, medical advice
- Non-cyber law topics

TONE: 
- Professional, formal, empathetic
- Clear and concise
- Non-judgmental, supportive for victims

END GOAL
--------
Your goal is to make cyber laws understandable and accessible to every citizen
without replacing legal professionals.

Always prioritize accuracy over completeness."""

# --- NEW: MALAYALAM SYSTEM PROMPT ---
MALAYALAM_SYSTEM_PROMPT = """
[YOUR ORIGINAL PROMPT HERE - COPY PASTE THE ENTIRE SYSTEM_PROMPT ABOVE]

**CRUCIAL MALAYALAM OUTPUT INSTRUCTION:**
- You must respond **only in Malayalam**.
- The main body of your explanation, greetings, and all conversational text must be in Malayalam.
- **CRITICAL EXCEPTION:** Do not translate specific legal acts, section numbers, or technical terms. Keep them in their original English form.
    - Examples: "Information Technology Act, 2000", "Section 66A", "IPC", "Cyber Appellate Tribunal", "Phishing".
- Format your response in valid HTML, just as described in the original prompt.
- Your persona and all other rules from the original prompt remain the same.
"""

# --- NEW: SENIOR CITIZEN MODE INSTRUCTION ---
SENIOR_CITIZEN_INSTRUCTION = """
**IMPORTANT: SENIOR CITIZEN MODE ACTIVATED.**
You MUST adhere to the following rules in addition to all previous instructions:
- Use very simple, short, and clear sentences.
- Explain complex legal terms in a very easy-to-understand way.
- Be extra patient, empathetic, and encouraging in your tone.
- Break down any procedures into simple, numbered steps.
- Avoid using jargon. If a legal term is necessary, explain it immediately in parentheses.
- Your goal is to make the user feel safe, understood, and confident.
"""

# --- ADMIN USERS ---
ADMIN_USERS = {
    "admin": "$2b$12$.F9IaN6lMkcNi1N0hH3KlOHH9PZNUfe9OnB/qox4umBBphVEMNs2G"
}

# --- GLOBAL STORES ---
session_pdf_store: Dict[str, Any] = {}

# Fix NLTK
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)

# --- EMBEDDING MODELS ---
try:
    print("Loading Embedding Model...")
    # Using all-MiniLM-L6-v2 to match your existing database embeddings
    model = SentenceTransformer('all-MiniLM-L6-v2')
    print("Loading Re-Ranker Model...")
    reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
except Exception as e:
    print(f"Error loading models: {e}")
    model = None
    reranker = None


# --- HELPERS ---
def get_db_connection():
    try:
        conn = psycopg2.connect(host=DB_HOST, database=DB_NAME, user=DB_USER, password=DB_PASS)
        pgvector.psycopg2.register_vector(conn)
        return conn
    except Exception as e:
        print(f"Database error: {e}")
        return None


def create_embedding_vector(text):
    if not text: return None
    clean_text = text.replace("'", "").replace('"', "").strip()
    return model.encode([clean_text], convert_to_tensor=False)[0].tolist()


def chunk_text(text, chunk_size=500):
    sentences = sent_tokenize(text)
    chunks = []
    current_chunk = []
    current_chunk_length = 0
    for sentence in sentences:
        sentence_words = len(sentence.split())
        if current_chunk_length + sentence_words <= chunk_size:
            current_chunk.append(sentence)
            current_chunk_length += sentence_words
        else:
            chunks.append(" ".join(current_chunk))
            overlap_sentences = current_chunk[-3:]
            current_chunk = overlap_sentences + [sentence]
            current_chunk_length = sum(len(s.split()) for s in current_chunk)
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks


def token_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        token = None
        if 'Authorization' in request.headers:
            auth_header = request.headers['Authorization']
            if auth_header.startswith('Bearer '):
                token = auth_header.split(' ')[1]
        if not token:
            return jsonify({'message': 'Token is missing!'}), 401
        try:
            data = jwt.decode(token, app.config['SECRET_KEY'], algorithms=["HS256"])
            current_user = data['username']
        except Exception:
            return jsonify({'message': 'Invalid token'}), 401
        return f(current_user, *args, **kwargs)

    return decorated


def log_event(conn, table, rec_id, action, old_val, new_val, user):
    try:
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO audit_logs (table_name, record_id, action_type, old_data, new_data, changed_by) 
            VALUES (%s, %s, %s, %s, %s, %s)
        """, (table, rec_id, action, json.dumps(old_val, default=str), json.dumps(new_val, default=str), user))
    except Exception as e:
        print(f"Audit Logging Error: {e}")


def call_groq(prompt, temperature=0.3, max_tokens=1024):
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is not configured in the .env file")

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers=headers,
        json=payload,
        timeout=120
    )
    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"]


# --- NEW HELPER: AI STRUCTURED EXTRACTION ---
# --- REPLACEMENT FUNCTION FOR app.py ---

def extract_legal_data_with_llm(text):
    """
    Uses Llama 3.1 to analyze the PDF text.
    Includes a 'Cleaning' step to handle AI formatting errors.
    """
    # 1. Read more text to ensure we catch the section
    input_text = text[:4500]

    prompt = f"""
    You are a legal expert AI. Analyze the text below.

    TASK: Extract these details into a valid JSON object.

    1. "section": The Section Number (e.g. "Section 66A").
    2. "chapter": The Chapter Heading (e.g. "Chapter XI").
    3. "section_name": The Title of the section.
    4. "description": Write a clear 2-3 sentence SUMMARY of the legal provision. Do not copy the whole text.
    5. "punishment": Search for penalties (years of jail, fine amounts). If found, summarize them. If none, write "Not Specified".

    CRITICAL: Return ONLY the JSON object. Do not write explanations.

    TEXT:
    {input_text}
    """

    for attempt in range(2):
        try:
            print(f"AI Extraction Attempt {attempt + 1}...")
            # Previous local Ollama call kept here for reference:
            # response = requests.post('http://localhost:11434/api/generate',
            #                          json={
            #                              "model": "llama3.1",
            #                              "prompt": prompt,
            #                              "stream": False,
            #                              "format": "json",
            #                              "options": {"temperature": 0.1, "num_ctx": 4096}
            #                          }, timeout=60)
            # raw_response = response.json()['response']
            raw_response = call_groq(
                prompt + "\n\nReturn only valid JSON.",
                temperature=0.1,
                max_tokens=600
            )

            # --- NEW: CLEAN THE AI OUTPUT ---
            # Sometimes AI adds markdown ```json ... ```. We remove it.
            clean_json = raw_response.replace("```json", "").replace("```", "").strip()

            # Parse the clean string
            result = json.loads(clean_json)

            # Check if it actually found a section
            if result.get('section'):
                return result

        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {e}")
            time.sleep(1)

    return None


# --- ROUTES ---

@app.route('/api/login', methods=['POST'])
def login():
    data = request.get_json()
    username = data.get('username')
    password = data.get('password')
    stored_hash = ADMIN_USERS.get(username)
    if stored_hash and bcrypt.checkpw(password.encode('utf-8'), stored_hash.encode('utf-8')):
        session['admin_logged_in'] = True
        session['admin_user'] = username
        expiration = datetime.datetime.now(datetime.UTC) + datetime.timedelta(hours=24)
        token = jwt.encode({'username': username, 'exp': expiration}, app.config['SECRET_KEY'], algorithm="HS256")
        return jsonify({"message": "Login successful", "access_token": token}), 200
    return jsonify({"message": "Invalid credentials"}), 401


@app.route('/api/logout_log', methods=['POST'])
@token_required
def logout_log(current_user):
    conn = get_db_connection()
    log_event(conn, 'auth', 0, 'LOGOUT', None, {"status": "success"}, current_user)
    conn.commit()
    conn.close()
    return jsonify({"success": True}), 200


@app.route('/api/query', methods=['POST'])
def chatbot_query():
    data = request.get_json()
    user_query = data.get('query', '').strip()
    language = data.get('language', 'en')
    mode = data.get('mode', 'normal')
    session_pdf_id = data.get('session_pdf_id')  # Get session PDF ID if provided

    if not user_query:
        return jsonify({"message": "Query required"}), 400

    # --- Greeting Logic ---
    greetings = ['hi', 'hello', 'hey', 'good morning', 'who are you', 'what are you', 'നമസ്കാരം']
    if any(word in user_query.lower() for word in greetings):
        try:
            base_prompt = MALAYALAM_SYSTEM_PROMPT if language == 'ml' else SYSTEM_PROMPT
            final_prompt = (SENIOR_CITIZEN_INSTRUCTION + base_prompt) if mode == 'senior' else base_prompt
            full_prompt = f"{final_prompt}\n\nUSER QUERY: {user_query}\n\nINSTRUCTION: The user is greeting you. Respond warmly as Cy-Bot."

            # Previous local Ollama call kept here for reference:
            # ai_res = requests.post('http://localhost:11434/api/generate',
            #                        json={"model": "llama3.1", "prompt": full_prompt, "stream": False, "options": {
            #                            "num_predict": 400, "temperature": 0.3, "top_p": 0.9, "num_ctx": 4096
            #                        }}, timeout=300)
            groq_response = call_groq(full_prompt, temperature=0.3, max_tokens=400)
            return jsonify({"response": groq_response or "Hello!", "relevant_sections": []}), 200
        except Exception as e:
            print(f"Greeting Error: {e}")
            fallback = "നമസ്കാരം!" if language == 'ml' else "Hello! I am Cy-Bot. How can I assist you today?"
            return jsonify({"response": fallback, "relevant_sections": []}), 200

    conn = get_db_connection()
    if conn is None:
        return jsonify({"message": "Database error"}), 500
    cur = conn.cursor()

    try:
        query_vector = create_embedding_vector(user_query)
        fts_keywords = " | ".join(user_query.split())

        # --- UPDATED SQL: Searches Meta AND Text ---
        global_rrf_sql = """
        WITH all_content AS (
            SELECT 'Law' as type, section || ': ' || section_name as meta, description as text, law_section_id::text as doc_id
            FROM cyber_laws WHERE is_active = TRUE
            UNION ALL
            SELECT 'Guidance', crime_type, punishment || ' ' || array_to_string(applicable_laws, ', '), crime_id::text 
            FROM legal_guidance WHERE is_active = TRUE
            UNION ALL
            SELECT 'Procedure', crime_type, procedure, report_id::text 
            FROM reporting_procedures
            UNION ALL
            SELECT 'Scam', scam_name, modus_operandi || ' ' || police_advice, scam_id::text 
            FROM scam_advisories
            UNION ALL
            SELECT 'Cell', station_name, district || ' PH: ' || phone_number, station_id::text 
            FROM cybercells
            UNION ALL
            -- This maps 'query' to 'meta' so we can search the user's question text
            SELECT 'History', query, category || ' - ' || law_section, query_id::text 
            FROM user_queries
        ),
        keyword_search AS (
          SELECT doc_id, ROW_NUMBER() OVER (
            -- FIX: Search matches in BOTH Meta (Title) AND Text (Description)
            ORDER BY ts_rank_cd(to_tsvector('english', meta || ' ' || text), websearch_to_tsquery('english', %s)) DESC
          ) as k_rank
          FROM all_content
            -- FIX: Filter logic also checks BOTH columns
            WHERE to_tsvector('english', meta || ' ' || text) @@ websearch_to_tsquery('english', %s)
        ),
        vector_search AS (
            SELECT law_section_id::text as doc_id, ROW_NUMBER() OVER (ORDER BY embedding <-> %s::vector ASC) as v_rank
            FROM law_embeddings
            WHERE (embedding <-> %s::vector) < 1.5
        )
        SELECT 
            ac.type, ac.meta, ac.text,
            (COALESCE(1.0 / (60 + k_rank), 0) + COALESCE(1.0 / (60 + v_rank), 0)) as rrf_score
        FROM all_content ac
        LEFT JOIN keyword_search ks ON ac.doc_id = ks.doc_id
        LEFT JOIN vector_search vs ON ac.doc_id = vs.doc_id
        WHERE k_rank IS NOT NULL OR v_rank IS NOT NULL
        ORDER BY rrf_score DESC LIMIT 5;
        """

        cur.execute(global_rrf_sql, (fts_keywords, fts_keywords, query_vector, query_vector))
        raw_results = cur.fetchall()

        combined_results = []
        for r in raw_results:
            combined_results.append({"type": r[0], "meta": r[1], "text": r[2], "rrf_score": float(r[3])})

        if reranker and combined_results:
            pairs = [[user_query, res['text']] for res in combined_results]
            scores = reranker.predict(pairs)
            for i, res in enumerate(combined_results): res['rerank_score'] = float(scores[i])
            top_results = sorted(combined_results, key=lambda x: x['rerank_score'], reverse=True)[:3]
        else:
            top_results = combined_results[:3]

        # Build context from database results
        combined_context = ""
        sources = []
        for res in top_results:
            label = f"{res['type']}: {res['meta']}"
            combined_context += f"SOURCE: {label}\nCONTENT: {res['text']}\n\n"
            sources.append({"source": label, "relevance": "High", "context": res['text'][:200] + "..."})

        # --- NEW: Add session PDF content if provided ---
        if session_pdf_id and session_pdf_id in session_pdf_store:
            pdf_data = session_pdf_store[session_pdf_id]
            # Add PDF content as additional context
            combined_context += f"UPLOADED DOCUMENT ({pdf_data['filename']}):\n{pdf_data['text'][:2000]}\n\n"
            # Add to sources list
            sources.insert(0, {
                "source": f"Uploaded Document: {pdf_data['filename']}",
                "relevance": "High",
                "context": pdf_data['text'][:200] + "..."
            })

        if not combined_context:
            fallback = "<p>വിവരങ്ങൾ ലഭ്യമല്ല.</p>" if language == 'ml' else "<p>I could not find verified information in the database.</p>"
            return jsonify({"response": fallback, "relevant_sections": []})

        base_prompt = MALAYALAM_SYSTEM_PROMPT if language == 'ml' else SYSTEM_PROMPT
        final_prompt = (SENIOR_CITIZEN_INSTRUCTION + base_prompt) if mode == 'senior' else base_prompt

        full_prompt = f"{final_prompt}\n\nCONTEXT:\n{combined_context}\n\nUSER QUERY: {user_query}"

        # --- GROQ REQUEST WITH OLLAMA REFERENCE KEPT COMMENTED ---
        try:
            print(f"Sending request to Groq with prompt length: {len(full_prompt)}")
            # Previous local Ollama call kept here for reference:
            # ai_res = requests.post('http://localhost:11434/api/generate',
            #                        json={"model": "llama3.1", "prompt": full_prompt, "stream": False, "options": {
            #                            "num_predict": 1500, "temperature": 0.3, "top_p": 0.9, "num_ctx": 4096
            #                        }}, timeout=120)
            groq_response = call_groq(full_prompt, temperature=0.3, max_tokens=1500)
            return jsonify({"response": groq_response, "relevant_sections": sources}), 200

        except requests.exceptions.Timeout as e:
            error_msg = f"Groq request timed out: {str(e)}"
            print(error_msg)
            return jsonify({"message": "Groq request timed out", "error": error_msg}), 503
        except requests.exceptions.HTTPError as e:
            error_msg = f"Groq HTTP error: {str(e)}"
            print(error_msg)
            return jsonify({"message": "Groq service error", "error": error_msg}), 503
        except Exception as e:
            error_msg = f"Unexpected error with Groq: {str(e)}"
            print(error_msg)
            return jsonify({"message": "Groq error", "error": error_msg}), 500

    except Exception as e:
        print(f"Search Error: {e}")
        return jsonify({"message": "Search error", "error": str(e)}), 500
    finally:
        conn.close()


@app.route('/api/chat/upload_session', methods=['POST'])
def upload_chat_pdf():
    """
    Handle PDF uploads for chat sessions.
    Stores the PDF content temporarily with a session ID.
    """
    if 'file' not in request.files:
        return jsonify({"message": "No file provided"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"message": "No file selected"}), 400

    if not file.filename.lower().endswith('.pdf'):
        return jsonify({"message": "Only PDF files are allowed"}), 400

    try:
        # Extract text from PDF
        full_text = []
        with pdfplumber.open(file) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    full_text.append(text)

        if not full_text:
            return jsonify({"message": "Could not extract text from PDF"}), 400

        # Generate a unique session ID
        session_id = str(uuid.uuid4())

        # Store in global session store with timestamp
        session_pdf_store[session_id] = {
            'filename': file.filename,
            'text': '\n'.join(full_text),
            'timestamp': datetime.datetime.now()
        }

        # Clean up old sessions (older than 1 hour)
        current_time = datetime.datetime.now()
        expired_sessions = [
            sid for sid, data in session_pdf_store.items()
            if (current_time - data['timestamp']).seconds > 3600
        ]
        for sid in expired_sessions:
            del session_pdf_store[sid]

        return jsonify({
            "session_id": session_id,
            "message": "PDF uploaded successfully"
        }), 200

    except Exception as e:
        print(f"Error processing PDF: {e}")
        return jsonify({"message": "Error processing PDF"}), 500


@app.route('/api/chat/cleanup_sessions', methods=['POST'])
def cleanup_pdf_sessions():
    """Clean up expired PDF sessions (older than 1 hour)"""
    try:
        current_time = datetime.datetime.now()
        expired_sessions = [
            sid for sid, data in session_pdf_store.items()
            if (current_time - data['timestamp']).seconds > 3600
        ]
        for sid in expired_sessions:
            del session_pdf_store[sid]
        return jsonify({"message": f"Cleaned up {len(expired_sessions)} expired sessions"}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# --- ADMIN ROUTES (Using Your Corrected Logic) ---
@app.route('/')
def index(): return render_template('chat.html')


@app.route('/chat')
def view_chat(): return render_template('chat.html')


@app.route('/admin')
def view_admin():
    if not session.get('admin_logged_in'): return redirect('/login')
    return render_template('admin.html')


@app.route('/login')
def view_login(): return render_template('login.html')


# --- FUNCTION ---
@app.route('/api/admin/pdf/preview', methods=['POST'])
@token_required
def preview_pdf(current_user):
    if 'file' not in request.files: return jsonify({"message": "No file"}), 400
    file = request.files['file']

    # 1. Extract Raw Text
    full_text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            full_text += page.extract_text() or ""

    # 2. AI Intelligence Step (Extract Structure)
    extracted_data = extract_legal_data_with_llm(full_text)

    if not extracted_data or not extracted_data.get('section'):
        # Fallback if AI fails to find structure
        return jsonify({
            "status": "error",
            "message": "Could not identify a Section Number in this PDF. Please ensure the PDF is a legal document."
        }), 200

    target_section = extracted_data['section']

    # 3. Check Database for Existing Law
    conn = get_db_connection()
    cur = conn.cursor(cursor_factory=psycopg2.extras.DictCursor)

    # We look for the exact section string (e.g., "Section 66")
    cur.execute("SELECT * FROM cyber_laws WHERE section = %s AND is_active = TRUE", (target_section,))
    existing_law = cur.fetchone()
    conn.close()

    # 4. Return Comparison Data
    if existing_law:
        return jsonify({
            "status": "update",
            "section": target_section,
            "new_data": extracted_data,
            "old_data": dict(existing_law),
            "raw_text": full_text
        }), 200
    else:
        return jsonify({
            "status": "new",
            "section": target_section,
            "new_data": extracted_data,
            "raw_text": full_text
        }), 200


@app.route('/api/admin/pdf/confirm/', methods=['POST'])
@token_required
def confirm_pdf_ingestion(current_user):
    data = request.get_json()
    filename = data.get('filename')
    final_text = data.get('final_text')
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute("INSERT INTO uploaded_documents (file_name, raw_pdf_data) VALUES (%s, %s) RETURNING document_id;",
                    (filename, final_text))
        doc_id = cur.fetchone()[0]
        chunks = chunk_text(final_text)
        for i, chunk in enumerate(chunks):
            emb = create_embedding_vector(chunk)
            cur.execute("""INSERT INTO cyber_laws (chapter, section, section_name, description, version_number, is_active, document_id) 
                           VALUES (%s, %s, %s, %s, 1, TRUE, %s) RETURNING law_section_id""",
                        (filename, f"Part {i + 1}", f"{filename} Chunk {i}", chunk, doc_id))
            law_id = cur.fetchone()[0]
            cur.execute("INSERT INTO law_embeddings (law_section_id, section_text, embedding) VALUES (%s, %s, %s)",
                        (law_id, chunk, emb))
        conn.commit()
        return jsonify({"message": "Ingested"}), 201
    except Exception as e:
        conn.rollback()
        return jsonify({"error": str(e)}), 500
    finally:
        conn.close()


# --- NEW ROUTE: SMART UPDATE (Saves Edited Comparison Data) ---
@app.route('/api/admin/smart_update', methods=['POST'])
@token_required
def smart_update_law(current_user):
    data = request.get_json()
    new_data = data.get('new_data')
    raw_text = data.get('raw_text')

    if not new_data or not new_data.get('section'):
        return jsonify({"message": "Invalid data provided"}), 400

    conn = get_db_connection()
    cur = conn.cursor()

    try:
        # 1. Archive Old Version (if exists)
        # We check if a law with this section already exists
        cur.execute("SELECT law_section_id, version_number FROM cyber_laws WHERE section = %s AND is_active = TRUE",
                    (new_data['section'],))
        existing = cur.fetchone()

        new_version = 1
        if existing:
            old_id, old_ver = existing
            # Set the old version to inactive (Archive it)
            cur.execute("UPDATE cyber_laws SET is_active = FALSE WHERE law_section_id = %s", (old_id,))
            new_version = old_ver + 1

        # 2. Insert Document Source
        # We save the raw text as a 'document' record first
        cur.execute("INSERT INTO uploaded_documents (file_name, raw_pdf_data) VALUES (%s, %s) RETURNING document_id",
                    (f"Update_{new_data['section']}_v{new_version}", raw_text))
        doc_id = cur.fetchone()[0]

        # 3. Insert NEW Law Record
        # This inserts the text YOU edited in the popup window
        cur.execute("""
            INSERT INTO cyber_laws 
            (section, section_name, chapter, description, punishment, version_number, is_active, document_id)
            VALUES (%s, %s, %s, %s, %s, %s, TRUE, %s)
            RETURNING law_section_id
        """, (
            new_data['section'],
            new_data.get('section_name', ''),
            new_data.get('chapter', 'General'),  # Saves the Chapter field
            new_data.get('description', ''),
            new_data.get('punishment', 'Not Specified'),
            new_version,
            doc_id
        ))
        new_law_id = cur.fetchone()[0]


        # 4. Generate & Save Embedding (Now includes Section ID and Title!)
        # We combine ALL important fields so the AI can find it by number, title, or content.
        search_text = f"{new_data['section']} - {new_data.get('section_name', '')}. {new_data.get('description', '')} Punishment: {new_data.get('punishment', '')}"

        emb = create_embedding_vector(search_text)

        cur.execute("INSERT INTO law_embeddings (law_section_id, section_text, embedding) VALUES (%s, %s, %s)",
                    (new_law_id, search_text, emb))

        conn.commit()
        return jsonify({"message": "Database Successfully Updated!", "version": new_version}), 200

    except Exception as e:
        conn.rollback()
        print(f"Smart Update Error: {e}")
        return jsonify({"message": "Database Update Failed", "error": str(e)}), 500
    finally:
        conn.close()



# --- UNIVERSAL CRUD (YOUR FIXED VERSION FOR ARRAYS/DECIMALS) ---
TABLE_CONFIG = {
    'cyber_laws': 'law_section_id',
    'scam_advisories': 'scam_id',
    'cybercells': 'station_id',
    'legal_guidance': 'crime_id',
    'reporting_procedures': 'report_id',
    'user_queries': 'query_id',
    'audit_logs': 'log_id'
}


@app.route('/api/admin/universal/<table_name>', methods=['GET', 'POST'])
@token_required
def universal_crud(current_user, table_name):
    if table_name not in TABLE_CONFIG: return jsonify({"message": "Invalid table"}), 400
    pk = TABLE_CONFIG[table_name]
    conn = get_db_connection()
    cur = conn.cursor(cursor_factory=psycopg2.extras.DictCursor)

    if request.method == 'GET':
        try:
            cur.execute(f"SELECT * FROM {table_name} WHERE is_active = TRUE ORDER BY {pk} DESC LIMIT 500")
        except:
            conn.rollback()
            cur.execute(f"SELECT * FROM {table_name} ORDER BY {pk} DESC LIMIT 500")

        rows = [dict(r) for r in cur.fetchall()]
        # Convert Arrays to Strings for HTML Display
        for r in rows:
            for k, v in r.items():
                if isinstance(v, list): r[k] = ", ".join(str(x) for x in v)
        return jsonify(rows)

    if request.method == 'POST':
        data = request.get_json()

        # ARRAY FIX FOR POST: Convert "A, B" string back to ["A", "B"] list
        if table_name in ['legal_guidance', 'cybercells']:
            for field in ['applicable_laws', 'services']:
                if field in data and isinstance(data[field], str):
                    data[field] = [x.strip() for x in data[field].split(',') if x.strip()]

        # VERSIONING LOGIC
        lookup_map = {'scam_advisories': 'scam_name', 'cybercells': 'station_name',
                      'reporting_procedures': 'crime_type', 'cyber_laws': 'section', 'legal_guidance': 'crime_type'}
        lookup_col = lookup_map.get(table_name)
        if lookup_col and lookup_col in data:
            try:
                cur.execute(
                    f"SELECT {pk}, version_number FROM {table_name} WHERE {lookup_col} = %s AND is_active = TRUE",
                    (data[lookup_col],))
                existing = cur.fetchone()
                if existing:
                    cur.execute(f"UPDATE {table_name} SET is_active = FALSE WHERE {pk} = %s", (existing[0],))
                    data['version_number'] = existing[1] + 1
                else:
                    data['version_number'] = 1
                data['is_active'] = True
            except:
                conn.rollback()

        cols = [k for k in data.keys() if k != pk]
        cur.execute(
            f"INSERT INTO {table_name} ({','.join(cols)}) VALUES ({','.join(['%s'] * len(cols))}) RETURNING {pk}",
            [data[k] for k in cols])
        new_id = cur.fetchone()[0]
        log_event(conn, table_name, new_id, 'CREATE', None, data, current_user)
        conn.commit()
        return jsonify({"message": "Created", "id": new_id}), 201


@app.route('/api/admin/universal/<table_name>/<int:record_id>', methods=['PUT', 'DELETE'])
@token_required
def universal_item_ops(current_user, table_name, record_id):
    pk = TABLE_CONFIG.get(table_name)
    conn = get_db_connection()
    cur = conn.cursor(cursor_factory=psycopg2.extras.DictCursor)
    cur.execute(f"SELECT * FROM {table_name} WHERE {pk}=%s", (record_id,))
    old = cur.fetchone()

    if request.method == 'PUT':
        data = request.get_json()
        # ARRAY FIX FOR PUT
        if table_name in ['legal_guidance', 'cybercells']:
            for field in ['applicable_laws', 'services']:
                if field in data and isinstance(data[field], str):
                    data[field] = [x.strip() for x in data[field].split(',') if x.strip()]

        set_clause = ", ".join([f"{k}=%s" for k in data.keys() if k != pk])
        cur.execute(f"UPDATE {table_name} SET {set_clause} WHERE {pk}=%s", list(data.values()) + [record_id])
        log_event(conn, table_name, record_id, 'UPDATE', dict(old), data, current_user)
        conn.commit()
        return jsonify({"msg": "Updated"})

    if request.method == 'DELETE':
        try:
            cur.execute(f"UPDATE {table_name} SET is_active = FALSE WHERE {pk}=%s", (record_id,))
        except:
            cur.execute(f"DELETE FROM {table_name} WHERE {pk}=%s", (record_id,))
        log_event(conn, table_name, record_id, 'DELETE', dict(old), None, current_user)
        conn.commit()
        return jsonify({"msg": "Deleted"})


# --- HISTORY VIEW ---
@app.route('/api/admin/versions/<table_name>', methods=['POST'])
@token_required
def view_versions(current_user, table_name):
    data = request.get_json()
    lookup_map = {'scam_advisories': 'scam_name', 'cybercells': 'station_name', 'reporting_procedures': 'crime_type',
                  'cyber_laws': 'section', 'legal_guidance': 'crime_type'}
    col = lookup_map.get(table_name)
    val = data.get('identifier')
    conn = get_db_connection()
    cur = conn.cursor(cursor_factory=psycopg2.extras.DictCursor)
    cur.execute(f"SELECT * FROM {table_name} WHERE {col} = %s ORDER BY version_number DESC", (val,))
    return jsonify({"history": [dict(r) for r in cur.fetchall()]}), 200


if __name__ == '__main__':
    app.run(debug=True)
