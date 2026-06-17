from flask import Flask, request, jsonify, send_from_directory
from groq import Groq
from dotenv import load_dotenv
import os
import json
import re
from pathlib import Path

# ─── Load environment variables from .env ──────────────────────────────────────
load_dotenv()

# ─── PDF Support ───────────────────────────────────────────────────────────────
try:
    import pypdfium2 as pdfium
    PDF_SUPPORT = True
    USE_FITZ = False
except ImportError:
    try:
        import fitz  # type: ignore[import-untyped]  # PyMuPDF: installed as 'pymupdf', imported as 'fitz'
        PDF_SUPPORT = True
        USE_FITZ = True
    except ImportError:
        PDF_SUPPORT = False
        USE_FITZ = False

app = Flask(__name__, static_folder="static")

# ─── Configuration (loaded from .env) ────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise EnvironmentError(
        "GROQ_API_KEY is not set. "
        "Copy .env.example → .env and add your key from https://console.groq.com"
    )

MODEL  = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
client = Groq(api_key=GROQ_API_KEY)

# ─── Load Fine-tuned Model ─────────────────────────────────────────────────────
from transformers import T5ForConditionalGeneration, T5Tokenizer

FINETUNED_PATH = "./finetuned_model"
try:
    print("Loading fine-tuned model...")
    ft_tokenizer = T5Tokenizer.from_pretrained(FINETUNED_PATH)
    ft_model     = T5ForConditionalGeneration.from_pretrained(FINETUNED_PATH)
    FT_AVAILABLE = True
    print("[OK] Fine-tuned model loaded!")
except Exception as e:
    FT_AVAILABLE = False
    print(f"[WARN] Fine-tuned model not found: {e}")

# ─── RAG knowledge base (in-memory) ────────────────────────────────────────────
knowledge_base = []

def chunk_text(text, chunk_size=500):
    words  = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - 50):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks

def simple_retrieval(query, top_k=3):
    if not knowledge_base:
        return []
    query_words = set(query.lower().split())
    scored = []
    for chunk in knowledge_base:
        score = len(query_words & set(chunk.lower().split()))
        scored.append((score, chunk))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for s, c in scored[:top_k] if s > 0]

# ─── Groq wrapper ──────────────────────────────────────────────────────────────
def groq_chat(system_prompt, user_message, max_tokens=1024):
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_message},
            ],
            max_tokens=max_tokens,
            temperature=0.7,
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Groq API Error: {str(e)}"

# ─── Fine-tuned model wrapper ──────────────────────────────────────────────────
def finetuned_answer(context, question):
    prompt  = f"Answer the question based on the context: {context}\nQuestion: {question}"
    inputs  = ft_tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
    outputs = ft_model.generate(**inputs, max_length=128)
    return ft_tokenizer.decode(outputs[0], skip_special_tokens=True)

# ─── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory(".", "index.html")

# ── 1. Question Answering (Groq) ───────────────────────────────────────────────
@app.route("/api/qa", methods=["POST"])
def question_answering():
    try:
        data     = request.get_json(force=True)
        question = data.get("question", "").strip()
        subject  = data.get("subject", "General")
        if not question:
            return jsonify({"error": "No question provided"}), 400
        system = (
            f"You are an expert {subject} tutor. "
            "Answer student questions clearly and concisely. "
            "Break down complex concepts with examples. "
            "Keep answers educational and easy to understand."
        )
        answer = groq_chat(system, question)
        return jsonify({"answer": answer, "model": "LLaMA 3.3 (Groq)"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── 2. Fine-tuned Model Q&A ────────────────────────────────────────────────────
@app.route("/api/ft-qa", methods=["POST"])
def finetuned_qa():
    try:
        data     = request.get_json(force=True)
        context  = data.get("context", "").strip()
        question = data.get("question", "").strip()
        if not FT_AVAILABLE:
            return jsonify({"error": "Fine-tuned model not loaded. Run finetune.py first."}), 500
        if not question:
            return jsonify({"error": "No question provided"}), 400
        if not context:
            return jsonify({"error": "No context provided"}), 400
        answer = finetuned_answer(context, question)
        return jsonify({"answer": answer, "model": "Fine-tuned Flan-T5"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── 3. Summarization (Groq) ────────────────────────────────────────────────────
@app.route("/api/summarize", methods=["POST"])
def summarize():
    try:
        data  = request.get_json(force=True)
        text  = data.get("text", "").strip()
        level = data.get("level", "intermediate")
        if not text:
            return jsonify({"error": "No text provided"}), 400
        system = (
            "You are an expert at summarizing educational content. "
            f"Create a clear, structured summary suitable for a {level} student. "
            "Use bullet points for key concepts. Highlight the most important ideas."
        )
        summary = groq_chat(system, f"Please summarize the following lecture notes:\n\n{text}")
        return jsonify({"summary": summary})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── 4. Quiz Generation (Groq) ──────────────────────────────────────────────────
@app.route("/api/quiz", methods=["POST"])
def generate_quiz():
    try:
        data       = request.get_json(force=True)
        topic      = data.get("topic", "").strip()
        count      = int(data.get("count", 5))
        difficulty = data.get("difficulty", "medium")
        if not topic:
            return jsonify({"error": "No topic provided"}), 400
        system = (
            "You are a quiz generator. Always respond with ONLY valid JSON — "
            "no markdown, no explanation, no code fences. "
            'Format exactly: {"questions":[{"question":"...","options":["A) ...","B) ...","C) ...","D) ..."],"answer":"A","explanation":"..."}]}'
        )
        prompt = f"Generate {count} {difficulty} multiple-choice questions about: {topic}"
        raw    = groq_chat(system, prompt, max_tokens=2048)
        raw    = re.sub(r"```json|```", "", raw).strip()
        try:
            quiz = json.loads(raw)
        except Exception:
            match = re.search(r'\{.*\}', raw, re.DOTALL)
            if match:
                quiz = json.loads(match.group())
            else:
                quiz = {"questions": [], "error": "Could not parse quiz. Try again.", "raw": raw}
        return jsonify(quiz)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── 5. RAG Chatbot (Groq + Retrieval) ─────────────────────────────────────────
@app.route("/api/rag-chat", methods=["POST"])
def rag_chat():
    try:
        data  = request.get_json(force=True)
        query = data.get("query", "").strip()
        if not query:
            return jsonify({"error": "No query provided"}), 400
        context_chunks = simple_retrieval(query)
        if context_chunks:
            context = "\n\n---\n\n".join(context_chunks)
            system  = (
                "You are an intelligent tutor. Answer questions using the provided document context.\n"
                "If the answer is in the context, use it. Otherwise use your general knowledge and say so.\n\n"
                f"CONTEXT FROM UPLOADED DOCUMENTS:\n{context}"
            )
        else:
            system = (
                "You are an intelligent tutor. "
                "No documents uploaded yet — answer from general knowledge."
            )
        answer = groq_chat(system, query)
        return jsonify({
            "answer":       answer,
            "source_used":  len(context_chunks) > 0,
            "chunks_found": len(context_chunks),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── 6. Upload PDF ──────────────────────────────────────────────────────────────
@app.route("/api/upload-pdf", methods=["POST"])
def upload_pdf():
    global knowledge_base
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400
        file = request.files["file"]
        if not file.filename.lower().endswith(".pdf"):
            return jsonify({"error": "Only PDF files are supported"}), 400
        if not PDF_SUPPORT:
            return jsonify({"error": "PDF support not installed. Run: pip install pypdfium2"}), 500
        upload_dir = Path("uploads")
        upload_dir.mkdir(exist_ok=True)
        path = upload_dir / file.filename
        file.save(str(path))
        text = ""
        if USE_FITZ:
            import fitz as mupdf
            doc  = mupdf.open(str(path))
            text = "\n".join(page.get_text() for page in doc)
        else:
            doc  = pdfium.PdfDocument(str(path))
            text = "\n".join(doc[i].get_textpage().get_text_range() for i in range(len(doc)))
        chunks = chunk_text(text)
        knowledge_base.extend(chunks)
        return jsonify({
            "message":      f"PDF processed! Added {len(chunks)} chunks.",
            "total_chunks": len(knowledge_base),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── 7. Upload plain text ───────────────────────────────────────────────────────
@app.route("/api/upload-text", methods=["POST"])
def upload_text():
    global knowledge_base
    try:
        data = request.get_json(force=True)
        text = data.get("text", "").strip()
        if not text:
            return jsonify({"error": "No text provided"}), 400
        chunks = chunk_text(text)
        knowledge_base.extend(chunks)
        return jsonify({
            "message":      f"Text added! {len(chunks)} chunks stored.",
            "total_chunks": len(knowledge_base),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── 8. KB status / clear ──────────────────────────────────────────────────────
@app.route("/api/kb-status", methods=["GET"])
def kb_status():
    return jsonify({
        "chunks":       len(knowledge_base),
        "has_docs":     len(knowledge_base) > 0,
        "ft_available": FT_AVAILABLE,
    })

@app.route("/api/clear-kb", methods=["POST"])
def clear_kb():
    global knowledge_base
    knowledge_base = []
    return jsonify({"message": "Knowledge base cleared."})

# ─── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port  = int(os.getenv("FLASK_PORT",  5000))
    debug = os.getenv("FLASK_DEBUG", "True").lower() == "true"
    print(f"\n[OK] EduMind is running at http://localhost:{port}\n")
    app.run(debug=debug, port=port)