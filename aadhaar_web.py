import streamlit as st
import re
import os
import json
import io
import hashlib
from typing import List, Dict
from datetime import datetime
from dotenv import load_dotenv
from pinecone import Pinecone, Vector
from sentence_transformers import SentenceTransformer

load_dotenv()

st.set_page_config(page_title="Aadhaar Assistant", page_icon="🪪", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
html, body, [class*="css"] { font-family: 'Sora', sans-serif; }
.stApp { background: #f5f7fc; color: #1a1f2e; }
.block-container { padding-top: 1.5rem !important; padding-bottom: 1rem !important; }
.card { background: #ffffff; border: 1px solid #dde3f0; border-radius: 12px; padding: 18px 20px; margin-bottom: 14px; box-shadow: 0 1px 4px rgba(0,0,0,0.05); }
.card:hover { border-color: #1d5fc4; box-shadow: 0 2px 10px rgba(29,95,196,0.10); }
.card-title { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 1px; color: #1d5fc4; margin-bottom: 6px; font-weight: 600; }
.chat-user { display: flex; justify-content: flex-end; margin-bottom: 14px; }
.chat-bot  { display: flex; justify-content: flex-start; margin-bottom: 14px; }
.bubble-user { background: #1d5fc4; border: none; color: #ffffff; border-radius: 16px 16px 4px 16px; padding: 12px 16px; max-width: 100%; display: inline-block; font-size: 0.88rem; line-height: 1.55; box-shadow: 0 2px 8px rgba(29,95,196,0.18); white-space: pre-wrap; word-break: break-word; }
.bubble-bot  { background: #ffffff; border: 1px solid #dde3f0; color: #1a1f2e; border-radius: 16px 16px 16px 4px; padding: 12px 16px; max-width: 75%; font-size: 0.88rem; line-height: 1.65; box-shadow: 0 1px 4px rgba(0,0,0,0.06); }
.bubble-label { font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.8px; margin-bottom: 5px; font-family: 'JetBrains Mono', monospace; }
.label-user { color: #1d5fc4; text-align: right; }
.label-bot  { color: #1a9e63; }
.source-tag { display: inline-block; background: #e8f0fe; border: 1px solid #b6d0f7; border-radius: 6px; padding: 2px 8px; font-size: 0.68rem; color: #1d5fc4; font-family: 'JetBrains Mono', monospace; margin: 4px 4px 0 0; }
.faq-item { background: #ffffff; border: 1px solid #dde3f0; border-left: 3px solid #1d5fc4; border-radius: 0 10px 10px 0; padding: 12px 16px; margin-bottom: 10px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }
.faq-question { font-size: 0.85rem; font-weight: 600; color: #1a1f2e; margin-bottom: 6px; }
.faq-answer  { font-size: 0.78rem; color: #4a5a78; line-height: 1.5; }
.faq-meta    { font-size: 0.68rem; color: #8494b0; font-family: 'JetBrains Mono', monospace; margin-top: 6px; }
.stButton > button { background: #1d5fc4 !important; color: #ffffff !important; border: none !important; border-radius: 8px !important; font-family: 'Sora', sans-serif !important; font-size: 0.78rem !important; font-weight: 600 !important; padding: 6px 12px !important; transition: all 0.2s !important; box-shadow: 0 1px 4px rgba(29,95,196,0.18) !important; }
.stButton > button:hover { background: #1549a0 !important; box-shadow: 0 3px 12px rgba(29,95,196,0.28) !important; }
.stTextInput > div > div > input, .stTextArea > div > div > textarea { background: #ffffff !important; border: 1px solid #c8d4e8 !important; border-radius: 8px !important; color: #1a1f2e !important; font-family: 'Sora', sans-serif !important; font-size: 0.85rem !important; }
.stTextInput > div > div > input:focus, .stTextArea > div > div > textarea:focus { border-color: #1d5fc4 !important; box-shadow: 0 0 0 2px rgba(29,95,196,0.12) !important; }
.stTabs [data-baseweb="tab-list"] { background: #edf1f8; border-radius: 10px; padding: 4px; gap: 4px; border: 1px solid #dde3f0; }
.stTabs [data-baseweb="tab"] { background: transparent !important; color: #6a7a9a !important; border-radius: 7px !important; font-family: 'Sora', sans-serif !important; font-size: 0.82rem !important; font-weight: 500 !important; padding: 6px 16px !important; }
.stTabs [aria-selected="true"] { background: #ffffff !important; color: #1d5fc4 !important; font-weight: 600 !important; box-shadow: 0 1px 4px rgba(0,0,0,0.08) !important; }
hr { border-color: #dde3f0 !important; }
[data-testid="metric-container"] { background: #ffffff; border: 1px solid #dde3f0; border-radius: 12px; padding: 14px 18px; box-shadow: 0 1px 4px rgba(0,0,0,0.05); }
[data-testid="metric-container"] [data-testid="stMetricValue"] { color: #1a1f2e !important; }
[data-testid="metric-container"] [data-testid="stMetricLabel"] { color: #5a6a88 !important; }
.stSelectbox > div > div { background: #ffffff !important; border: 1px solid #c8d4e8 !important; border-radius: 8px !important; color: #1a1f2e !important; }
[data-testid="stFileUploader"] { background: #ffffff; border: 1px dashed #b6d0f7; border-radius: 10px; padding: 8px; }
.streamlit-expanderHeader { background: #ffffff !important; border: 1px solid #dde3f0 !important; border-radius: 8px !important; color: #1a1f2e !important; }
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: #f5f7fc; }
::-webkit-scrollbar-thumb { background: #c8d4e8; border-radius: 3px; }
header[data-testid="stHeader"] { display: none !important; }
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
[data-testid="stToolbar"] { display: none !important; }
.empty-state { text-align: center; padding: 48px 24px; color: #9aaac0; }
.empty-state .icon { font-size: 2.5rem; margin-bottom: 10px; }
.empty-state .msg { font-size: 0.9rem; }
[data-testid="stAlert"] { border-radius: 8px !important; }
[data-testid="stSidebar"] { display: none !important; }
[data-testid="collapsedControl"] { display: none !important; }
</style>
""", unsafe_allow_html=True)

# ── Constants ──────────────────────────────────────────────────────────────────
PINECONE_API_KEY    = os.getenv("PINECONE_API_KEY", "")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "aadhaar-index")
PINECONE_HOST       = os.getenv("PINECONE_HOST", "aadhaar-index-js2sjxr.svc.aped-4627-b74a.pinecone.io")
EMBED_MODEL         = "paraphrase-multilingual-MiniLM-L12-v2"
ADMIN_PASSWORD      = hashlib.sha256(os.getenv("ADMIN_PASSWORD", "admin123").encode()).hexdigest()
FAQ_BACKUP_FILE     = "./admin_added_faqs.json"
GEN_MODEL_ID        = "llama-3.1-8b-instant"
GROQ_API_URL        = "https://api.groq.com/openai/v1/chat/completions"
HF_API_TIMEOUT      = 30


# ── Pinecone + Embedding Model ─────────────────────────────────────────────────
@st.cache_resource
def get_embedding_model():
    return SentenceTransformer(EMBED_MODEL)


@st.cache_resource
def get_pinecone_index():
    pc = Pinecone(api_key=PINECONE_API_KEY)
    return pc.Index(PINECONE_INDEX_NAME, host=PINECONE_HOST)


def embed_texts(texts: List[str]) -> List[List[float]]:
    return get_embedding_model().encode(texts).tolist()


def embed_query(query: str) -> List[float]:
    return get_embedding_model().encode([query]).tolist()[0]


# ── Groq API ───────────────────────────────────────────────────────────────────
def call_hf_api(prompt: str, hf_token: str) -> str:
    import requests
    headers = {"Authorization": f"Bearer {hf_token}", "Content-Type": "application/json"}
    payload = {
        "model": GEN_MODEL_ID,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1500,
        "temperature": 0.7,
    }
    try:
        resp = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=HF_API_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        if "choices" in data and data["choices"]:
            return data["choices"][0]["message"]["content"].strip()
        if isinstance(data, dict) and "error" in data:
            raise ValueError(data["error"])
        return ""
    except requests.exceptions.Timeout:
        raise TimeoutError("Groq API request timed out.")
    except requests.exceptions.ConnectionError:
        raise ConnectionError("Failed to connect to Groq API.")
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"Groq API error: {str(e)}")


# ── PDF / DOCX Extraction ──────────────────────────────────────────────────────
def extract_text_pdfplumber(pdf_bytes: bytes) -> str:
    try:
        import pdfplumber
    except ImportError:
        raise ImportError("pdfplumber not installed. Run: pip install pdfplumber")
    text_parts = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page_num, page in enumerate(pdf.pages, 1):
            page_text = page.extract_text()
            if page_text and page_text.strip():
                text_parts.append(f"[Page {page_num}]\n{page_text.strip()}")
    return "\n\n".join(text_parts)


def extract_text_ocr(pdf_bytes: bytes, dpi: int = 300) -> str:
    try:
        import pytesseract
        from pdf2image import convert_from_bytes
    except ImportError:
        raise ImportError("Run: pip install pytesseract pdf2image Pillow")
    images = convert_from_bytes(pdf_bytes, dpi=dpi)
    text_parts = []
    for page_num, img in enumerate(images, 1):
        page_text = pytesseract.image_to_string(img, lang="eng")
        if page_text.strip():
            text_parts.append(f"[Page {page_num}]\n{page_text.strip()}")
    return "\n\n".join(text_parts)


def extract_text_docx(docx_bytes: bytes) -> str:
    try:
        from docx import Document
    except ImportError:
        raise ImportError("Run: pip install python-docx")
    doc = Document(io.BytesIO(docx_bytes))
    text_parts = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            text_parts.append(text)
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                text_parts.append(row_text)
    return "\n\n".join(text_parts)


# ── FAQ Format Converter ───────────────────────────────────────────────────────
FAQ_FORMAT_PROMPT_TEMPLATE = """You are an expert FAQ formatter for the UIDAI Aadhaar knowledge base.

Convert the raw extracted text below into a structured FAQ file following EXACTLY this format:

================================================================================
SECTION: <Section Name Here>
================================================================================

1. <Question text here>

ANSWER:
<Answer text here>

--------------------------------------------------------------------------------

Rules:
- Group related questions under meaningful SECTION headers
- Each FAQ must have a numbered question and an ANSWER block
- Keep answers faithful to the source text
- Do NOT include any preamble or commentary — output ONLY the formatted FAQ text

Raw extracted text:
---
{raw_text}
---

Output the formatted FAQ text now:"""


def convert_pdf_text_to_faq_format(raw_text: str, hf_token: str) -> str:
    import requests
    MAX_CHUNK = 3500
    segments, current, current_len = [], [], 0
    for word in raw_text.split():
        current.append(word)
        current_len += len(word) + 1
        if current_len >= MAX_CHUNK:
            segments.append(" ".join(current))
            current, current_len = [], 0
    if current:
        segments.append(" ".join(current))

    all_faq_parts = []
    headers = {"Authorization": f"Bearer {hf_token}", "Content-Type": "application/json"}
    for i, segment in enumerate(segments):
        payload = {
            "model": GEN_MODEL_ID,
            "messages": [{"role": "user", "content": FAQ_FORMAT_PROMPT_TEMPLATE.format(raw_text=segment)}],
            "max_tokens": 1500, "temperature": 0.3,
        }
        try:
            resp = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            if "choices" in data and data["choices"]:
                part = data["choices"][0]["message"]["content"].strip()
                if part:
                    all_faq_parts.append(part)
        except requests.exceptions.Timeout:
            raise TimeoutError(f"Groq timed out on segment {i+1}/{len(segments)}.")
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"Groq API error on segment {i+1}: {str(e)}")
    return "\n\n".join(all_faq_parts)


# ── Pinecone Stats ─────────────────────────────────────────────────────────────
def get_collection_stats() -> int:
    try:
        stats = get_pinecone_index().describe_index_stats()
        return stats.get("total_vector_count", 0)
    except Exception:
        return 0


# ── FAQ Parsing ────────────────────────────────────────────────────────────────
def parse_faq_file(content: str) -> List[Dict]:
    faqs = []
    sections = re.split(r'={80}\r?\nSECTION: (.*?)\r?\n={80}', content)
    for i in range(1, len(sections), 2):
        if i + 1 >= len(sections):
            break
        section_name    = sections[i].strip()
        section_content = sections[i + 1]
        for faq_item in re.split(r'-{80}', section_content):
            faq_item = faq_item.strip()
            if not faq_item or len(faq_item) < 10:
                continue
            match = re.match(r'(\d+)\.\s+(.*?)\r?\n\r?\nANSWER:\r?\n(.*)', faq_item, re.DOTALL)
            if not match:
                match = re.match(r'(\d+)\.\s+(.*?)\r?\nANSWER:\r?\n(.*)', faq_item, re.DOTALL)
            if not match:
                match = re.match(r'(\d+)\.\s+(.*?)\r?\n\r?\n(.*)', faq_item, re.DOTALL)
            if match:
                q, a = match.group(2).strip(), match.group(3).strip()
                if len(q) >= 5 and len(a) >= 5:
                    faqs.append({'section': section_name, 'question': q, 'answer': a,
                                 'faq_number': int(match.group(1))})
    return faqs


def _flush_combined(chunks, current_chunk, section, chunk_id):
    text = "\n\n---\n\n".join([f"Question: {f['question']}\n\nAnswer: {f['answer']}" for f in current_chunk])
    chunks.append({
        'id': f"faq_combined_{chunk_id}_{int(datetime.now().timestamp())}",
        'text': text,
        'metadata': {'section': section, 'num_faqs': len(current_chunk),
                     'questions': str([f['question'] for f in current_chunk]),
                     'type': 'faq_combined', 'source': 'UIDAI'}
    })


def load_and_store_faqs(content: str, chunk_strategy: str = "single") -> int:
    faqs   = parse_faq_file(content)
    index  = get_pinecone_index()
    chunks = []

    existing_hashes = set()
    if os.path.exists(FAQ_BACKUP_FILE):
        try:
            backup = json.load(open(FAQ_BACKUP_FILE))
            for entry in backup:
                q = str(entry.get("question", ""))
                if q:
                    existing_hashes.add(hashlib.md5(q.strip().lower().encode()).hexdigest())
        except Exception:
            pass

    skipped, deduped_faqs = 0, []
    for faq in faqs:
        faq_hash = hashlib.md5(faq['question'].strip().lower().encode()).hexdigest()
        if faq_hash in existing_hashes:
            skipped += 1
        else:
            existing_hashes.add(faq_hash)
            deduped_faqs.append(faq)

    if skipped > 0:
        st.info(f"ℹ️ Skipped **{skipped}** duplicate FAQ(s).")

    faqs = deduped_faqs
    if not faqs:
        return 0

    if chunk_strategy == "single":
        for idx, faq in enumerate(faqs):
            chunks.append({
                'id': f"faq_{idx}_{int(datetime.now().timestamp())}",
                'text': f"Question: {faq['question']}\n\nAnswer: {faq['answer']}",
                'metadata': {'section': faq['section'], 'question': faq['question'],
                             'faq_number': faq['faq_number'], 'type': 'faq', 'source': 'UIDAI'}
            })
    else:
        current_section, current_chunk, chunk_id = None, [], 0
        for faq in faqs:
            if current_section != faq['section']:
                if current_chunk:
                    _flush_combined(chunks, current_chunk, current_section, chunk_id); chunk_id += 1
                current_section, current_chunk = faq['section'], [faq]
            else:
                current_chunk.append(faq)
                if len(current_chunk) >= 3:
                    _flush_combined(chunks, current_chunk, current_section, chunk_id); chunk_id += 1; current_chunk = []
        if current_chunk:
            _flush_combined(chunks, current_chunk, current_section, chunk_id)

    for i in range(0, len(chunks), 100):
        batch  = chunks[i:i + 100]
        texts  = [c['text'] for c in batch]
        embeds = embed_texts(texts)
        vectors = [
            Vector(id=c['id'], values=embeds[j], metadata={**c['metadata'], "text": c['text']})
            for j, c in enumerate(batch)
        ]
        index.upsert(vectors=vectors)

    return len(faqs)


# ── Retrieval ──────────────────────────────────────────────────────────────────
def retrieve_context(query: str, n_results: int = 4) -> List[Dict]:
    try:
        index   = get_pinecone_index()
        q_emb   = embed_query(query)
        result  = index.query(vector=q_emb, top_k=n_results, include_metadata=True)
        matches = getattr(result, 'matches', []) or []
        return [
            {
                'text': match.metadata.get('text', ''),
                'metadata': {k: v for k, v in match.metadata.items() if k != 'text'},
                'distance': 1 - match.score
            }
            for match in matches
        ]
    except Exception:
        return []


# ── Generation ─────────────────────────────────────────────────────────────────
def generate_answer(query: str, context_chunks: List[Dict]) -> str:
    if not context_chunks:
        return "I couldn't find relevant information. Please try rephrasing or contact UIDAI at 1947."
    hf_token = str(st.session_state.get("hf_token", "")).strip()
    if not hf_token:
        return "⚠️ Groq API key not found. Please set GROQ_API_KEY in your .env file and restart the app."
    context_text = "\n\n".join([c['text'] for c in context_chunks[:3]])
    if len(context_text) > 2000:
        context_text = context_text[:2000]
    prompt = (
        "You are a helpful, conversational Aadhaar assistant. "
        "Answer the user question clearly and naturally using the FAQ context below. "
        "Where relevant, mention that the user can visit the official UIDAI portal (uidai.gov.in) "
        "or myAadhaar (myaadhaar.uidai.gov.in) to perform the action online. "
        "If the context doesn't cover the question, say so honestly and offer general guidance.\n\n"
        f"Context from UIDAI FAQs:\n{context_text}\n\nQuestion: {query}"
    )
    try:
        answer = call_hf_api(prompt, hf_token)
        return answer if len(answer) >= 5 else _fallback_answer(context_chunks)
    except TimeoutError:
        return "⏳ Groq API request timed out. Please try again."
    except ConnectionError:
        return "🌐 Connection error. Please check your internet."
    except Exception as e:
        err = str(e)
        if "401" in err or "Unauthorized" in err:
            return "⚠️ Invalid Groq API key."
        if "429" in err or "rate" in err.lower():
            return "⚠️ Rate limit reached. Please wait and try again."
        return _fallback_answer(context_chunks)


def _fallback_answer(context_chunks: List[Dict]) -> str:
    best = str(context_chunks[0]['text'])
    return best.split("Answer:", 1)[1].strip() if "Answer:" in best else best.strip()


# ── UIDAI Official Links ───────────────────────────────────────────────────────
UIDAI_LINKS = [
    (["update", "address", "correction", "change", "demographics", "name", "gender", "email", "update history"], "Update Aadhaar Online", "https://myaadhaar.uidai.gov.in/"),
    (["document update", "upload document", "proof of address"], "Document Update", "https://myaadhaar.uidai.gov.in/du/en"),
    (["update status", "check update", "urn", "srn", "how long update"], "Check Aadhaar Update Status", "https://myaadhaar.uidai.gov.in/CheckAadhaarStatus/en"),
    (["update center", "enrolment center", "seva kendra", "office", "visit"], "Find Enrolment / Update Centre", "https://appointments.uidai.gov.in/easearch.aspx"),
    (["dob", "date of birth", "age proof"], "Date of Birth Update FAQ", "https://uidai.gov.in/en/contact-support/have-any-question/1017-english-uk/faqs/enrolment-update/date-of-birth-update-in-aadhaar.html"),
    (["mobile number update", "change mobile", "new mobile"], "Update Demographics (incl. Mobile)", "https://myaadhaar.uidai.gov.in/"),
    (["download", "e-aadhaar", "eaadhaar", "pdf aadhaar", "soft copy"], "Download e-Aadhaar", "https://myaadhaar.uidai.gov.in/genricDownloadAadhaar/en"),
    (["appointment", "book", "schedule", "slot", "walk in"], "Book an Appointment", "https://bookappointment.uidai.gov.in/"),
    (["enroll", "enrollment", "new aadhaar", "first time", "apply aadhaar"], "Aadhaar Enrolment Process FAQ", "https://uidai.gov.in/en/contact-support/have-any-question/296-english-uk/faqs/enrolment-update/aadhaar-enrolment-process.html"),
    (["pvc", "plastic card", "order card", "reprint", "wallet card"], "Order Aadhaar PVC Card", "https://myaadhaar.uidai.gov.in"),
    (["pvc status", "card status", "order status"], "Check PVC Card Status", "https://myaadhaar.uidai.gov.in/checkStatus/en"),
    (["map", "locate center", "bhuvan", "gis"], "Locate Enrolment Centre on Map", "https://bhuvan.nrsc.gov.in/aadhaar/"),
    (["verify", "check valid", "authentic", "genuine"], "Verify an Aadhaar Number", "https://myaadhaar.uidai.gov.in/verifyAadhaar"),
    (["verify email", "verify mobile", "linked mobile", "check mobile"], "Verify Email / Mobile Number", "https://myaadhaar.uidai.gov.in/verify-email-mobile/en"),
    (["lost", "forgot", "retrieve", "find aadhaar", "eid", "uid number"], "Retrieve Lost EID / UID", "https://myaadhaar.uidai.gov.in/retrieve-eid-uid/en"),
    (["virtual id", "vid", "16 digit", "generate vid"], "Virtual ID (VID) Generator", "https://myaadhaar.uidai.gov.in/genericGenerateOrRetriveVID/en"),
    (["offline kyc", "paperless", "xml", "ekyc", "offline verification"], "Aadhaar Paperless Offline e-KYC", "https://myaadhaar.uidai.gov.in/offline-ekyc"),
    (["bank seeding", "bank link", "dbt", "linked bank", "account seeding"], "Bank Seeding Status", "https://myaadhaar.uidai.gov.in/"),
    (["validity", "check aadhaar", "active aadhaar", "valid or not"], "Check Aadhaar Validity", "https://myaadhaar.uidai.gov.in/check-aadhaar-validity/en"),
    (["lock biometric", "unlock biometric", "fingerprint lock", "iris lock"], "Lock / Unlock Biometrics", "https://myaadhaar.uidai.gov.in/"),
    (["lock aadhaar", "unlock aadhaar", "aadhaar lock", "uid lock"], "Aadhaar Lock & Unlock Service", "https://myaadhaar.uidai.gov.in/lock-unlock-aadhaar/en"),
    (["authentication history", "auth history", "who used", "usage history"], "Aadhaar Authentication History", "https://myaadhaar.uidai.gov.in/"),
    (["sms service", "sms aadhaar", "1947 sms", "text message"], "Aadhaar Services on SMS", "https://uidai.gov.in/en/my-aadhaar/avail-aadhaar-services/aadhaar-services-on-sms.html"),
    (["grievance", "complaint", "feedback", "issue", "problem", "not working"], "Grievance & Feedback", "https://myaadhaar.uidai.gov.in/grievance-feedback/en"),
    (["grievance status", "complaint status", "feedback status"], "Check Grievance / Feedback Status", "https://myaadhaar.uidai.gov.in/grievance-feedback-status/en"),
    (["file complaint", "raise complaint", "lodge complaint"], "File a Complaint", "https://myaadhaar.uidai.gov.in/file-complaint"),
    (["helpline", "contact", "call", "support", "1947", "toll free", "phone"], "UIDAI Helpline (1947) & Contact", "https://uidai.gov.in/en/contact-support.html"),
    (["maadhaar", "m-aadhaar", "app", "mobile app", "android", "ios", "pehchaan"], "Download Aadhaar App", "https://pehchaan.uidai.gov.in/app/download"),
    (["nri", "overseas", "foreign", "abroad", "non resident"], "NRI & Aadhaar FAQ", "https://uidai.gov.in/en/contact-support/have-any-question/291-english-uk/faqs/your-aadhaar/nri-aadhaar.html"),
    (["child", "minor", "baal aadhaar", "blue aadhaar", "children enrol"], "Enrolling Children FAQ", "https://uidai.gov.in/en/contact-support/have-any-question/299-english-uk/faqs/enrolment-update/enrolling-children.html"),
    (["pan", "link pan", "income tax", "pan aadhaar link"], "PAN & Aadhaar FAQ", "https://uidai.gov.in/en/contact-support/have-any-question/292-english-uk/faqs/your-aadhaar/pan-aadhaar.html"),
    (["biometric update", "mbu", "mandatory biometric", "fingerprint update"], "Mandatory Biometric Update FAQ", "https://uidai.gov.in/en/contact-support/have-any-question/1462-english-uk/faqs/enrolment-update/mandatory-biometric-update.html"),
    (["aeps", "aadhaar payment", "banking", "atm withdrawal", "micro atm"], "AePS (Aadhaar Payment) FAQ", "https://uidai.gov.in/en/contact-support/have-any-question/309-english-uk/faqs/direct-benefit-transfer-dbt/about-dbt.html"),
    (["differently abled", "disabled", "exception", "special case"], "Enrolling Differently-Abled FAQ", "https://uidai.gov.in/en/contact-support/have-any-question/1137-english-uk/faqs/enrolment-update/enrolling-differently-abled.html"),
    (["charges", "fee", "cost", "how much", "price"], "Enrolment & Update Charges", "https://uidai.gov.in/en/contact-support/have-any-question/1443-english-uk/faqs/enrolment-update/aadhaar-enrolment-update-charges.html"),
    (["qr code", "scan", "qr reader"], "QR Code Reader Info", "https://uidai.gov.in/en/ecosystem/authentication-devices-documents/qr-code-reader.html"),
    (["security", "privacy", "data safe", "information safe", "hack"], "Security in UIDAI System FAQ", "https://uidai.gov.in/en/contact-support/have-any-question/287-english-uk/faqs/your-aadhaar/security-in-uidai-system.html"),
    (["all services", "services list", "what can i do", "available services"], "All Aadhaar Services", "https://uidai.gov.in/en/my-aadhaar/avail-aadhaar-services.html"),
]
UIDAI_HOME = ("UIDAI Official Website", "https://uidai.gov.in")
MY_AADHAAR = ("myAadhaar Portal", "https://myaadhaar.uidai.gov.in")


def get_relevant_links(text: str) -> List[Dict]:
    text_lower = text.lower()
    matched, seen_urls = [], set()
    for keywords, label, url in UIDAI_LINKS:
        if any(kw in text_lower for kw in keywords) and url not in seen_urls:
            matched.append({"label": label, "url": url}); seen_urls.add(url)
    if not matched:
        matched.append({"label": MY_AADHAAR[0], "url": MY_AADHAAR[1]})
        matched.append({"label": UIDAI_HOME[0], "url": UIDAI_HOME[1]})
    return matched[:5]


def format_answer_with_links(answer: str, query: str) -> tuple[str, str]:
    url_pattern   = re.compile(r'(https?://[^\s<>"\']+)')
    answer_linked = url_pattern.sub(
        lambda m: f'<a href="{m.group(1)}" target="_blank" style="color:#1d5fc4;text-decoration:underline;">{m.group(1)}</a>', answer)
    links      = get_relevant_links(query + " " + answer)
    links_html = "".join(
        f'<a href="{l["url"]}" target="_blank" style="display:inline-flex;align-items:center;gap:5px;'
        f'background:#e8f0fe;border:1px solid #b6d0f7;border-radius:6px;padding:4px 10px;'
        f'font-size:0.7rem;color:#1d5fc4;font-family:JetBrains Mono,monospace;margin:3px 4px 0 0;text-decoration:none;">🔗 {l["label"]}</a>'
        for l in links)
    return answer_linked, f'<div style="margin-top:10px;border-top:1px solid #dde3f0;padding-top:8px;"><div style="font-size:0.65rem;color:#8494b0;text-transform:uppercase;letter-spacing:0.8px;margin-bottom:4px;font-family:JetBrains Mono,monospace;">Official Links</div>{links_html}</div>'


# ── Admin helpers ──────────────────────────────────────────────────────────────
def add_single_faq(section: str, question: str, answer: str) -> str:
    index  = get_pinecone_index()
    faq_id = f"admin_{hashlib.md5(question.encode()).hexdigest()[:8]}_{int(datetime.now().timestamp())}"
    text   = f"Question: {question}\n\nAnswer: {answer}"
    embeds = embed_texts([text])
    index.upsert(vectors=[Vector(id=faq_id, values=embeds[0],
        metadata={'section': section, 'question': question, 'faq_number': 0,
                  'type': 'faq_admin', 'source': 'Admin', 'text': text})])
    try:
        backup = json.load(open(FAQ_BACKUP_FILE)) if os.path.exists(FAQ_BACKUP_FILE) else []
    except (json.JSONDecodeError, IOError):
        backup = []
    backup.append({'id': faq_id, 'section': section, 'question': question,
                   'answer': answer, 'added_at': datetime.now().isoformat()})
    try:
        with open(FAQ_BACKUP_FILE, 'w') as f:
            json.dump(backup, f, indent=2)
    except IOError as e:
        print(f"Warning: {e}")
    return faq_id


def delete_faq_by_id(faq_id: str):
    try:
        get_pinecone_index().delete(ids=[faq_id])
    except Exception as e:
        print(f"Warning: {e}")
    if os.path.exists(FAQ_BACKUP_FILE):
        try:
            backup = json.load(open(FAQ_BACKUP_FILE))
            with open(FAQ_BACKUP_FILE, 'w') as f:
                json.dump([b for b in backup if b['id'] != faq_id], f, indent=2)
        except Exception as e:
            print(f"Warning: {e}")


def update_faq_by_id(faq_id: str, section: str, question: str, answer: str):
    index = get_pinecone_index()
    try:
        index.delete(ids=[faq_id])
    except Exception as e:
        print(f"Warning: {e}")
    text   = f"Question: {question}\n\nAnswer: {answer}"
    embeds = embed_texts([text])
    index.upsert(vectors=[Vector(id=faq_id, values=embeds[0],
        metadata={'section': section, 'question': question, 'faq_number': 0,
                  'type': 'faq_admin', 'source': 'Admin', 'text': text})])
    if os.path.exists(FAQ_BACKUP_FILE):
        try:
            backup = json.load(open(FAQ_BACKUP_FILE))
            for entry in backup:
                if entry['id'] == faq_id:
                    entry.update({'section': section, 'question': question,
                                  'answer': answer, 'updated_at': datetime.now().isoformat()}); break
            with open(FAQ_BACKUP_FILE, 'w') as f:
                json.dump(backup, f, indent=2)
        except Exception as e:
            print(f"Warning: {e}")


def get_admin_faqs() -> List[Dict]:
    if not os.path.exists(FAQ_BACKUP_FILE):
        return []
    try:
        with open(FAQ_BACKUP_FILE, 'r') as f:
            return json.load(f)
    except Exception:
        return []


def search_faqs(query: str, n: int = 10) -> List[Dict]:
    try:
        index   = get_pinecone_index()
        q_emb   = embed_query(query)
        result  = index.query(vector=q_emb, top_k=n, include_metadata=True)
        matches = getattr(result, 'matches', []) or []
        return [
            {
                'text': match.metadata.get('text', ''),
                'metadata': {k: v for k, v in match.metadata.items() if k != 'text'},
                'distance': 1 - match.score
            }
            for match in matches
        ]
    except Exception:
        return []


def wipe_collection():
    try:
        get_pinecone_index().delete(delete_all=True)
    except Exception as e:
        print(f"Warning: {e}")
    if os.path.exists(FAQ_BACKUP_FILE):
        os.remove(FAQ_BACKUP_FILE)


# ── Session state ──────────────────────────────────────────────────────────────
if "role"                    not in st.session_state: st.session_state.role                    = None
if "chat_history"            not in st.session_state: st.session_state.chat_history            = []
if "model_ready"             not in st.session_state: st.session_state.model_ready             = False
if "hf_token"                not in st.session_state: st.session_state.hf_token                = os.getenv("GROQ_API_KEY", "").strip()
if "show_admin_login"        not in st.session_state: st.session_state.show_admin_login        = False
if "show_switch_admin_login" not in st.session_state: st.session_state.show_switch_admin_login = False

st.session_state.hf_token = os.getenv("GROQ_API_KEY", "").strip()


# ── Landing page ───────────────────────────────────────────────────────────────
if st.session_state.role is None:
    st.markdown("""
    <div style="text-align:center; padding:32px 0 8px 0;">
        <div style="font-size:2.2rem; font-weight:700; color:#1a1f2e; letter-spacing:-1px;">Aadhaar AI Assistant</div>
        <div style="font-size:0.95rem; color:#5a6a88; margin-top:8px; max-width:480px; margin-left:auto; margin-right:auto;">Your intelligent guide to Aadhaar</div>
    </div>""", unsafe_allow_html=True)

    st.markdown("""<div style="text-align:center; font-size:0.75rem; color:#8494b0; text-transform:uppercase;
                letter-spacing:1px; margin: 20px 0 12px 0; font-family:'JetBrains Mono',monospace;">
                Select your role to continue</div>""", unsafe_allow_html=True)

    left, col_user, col_admin, right = st.columns([2, 3, 3, 2])
    with col_user:
        st.markdown("""<div style="background:#ffffff; border:1px solid #96ddb8; border-top:3px solid #1a9e63;
                    border-radius:12px; padding:24px 20px; text-align:center; margin-bottom:8px;">
                    <div style="font-size:2rem; margin-bottom:8px;">👤</div>
                    <div style="font-size:1rem; font-weight:700; color:#1a1f2e; margin-bottom:6px;">User</div>
                    <div style="font-size:0.75rem; color:#4a5a78; line-height:1.5;">Ask questions about Aadhaar enrollment, updates, authentication and more.</div>
                    </div>""", unsafe_allow_html=True)
        if st.button("Enter as User →", key="btn_user", use_container_width=True):
            st.session_state.role = "user"; st.rerun()

    with col_admin:
        st.markdown("""<div style="background:#ffffff; border:1px solid #b6d0f7; border-top:3px solid #1d5fc4;
                    border-radius:12px; padding:24px 20px; text-align:center; margin-bottom:8px;">
                    <div style="font-size:2rem; margin-bottom:8px;">🛡️</div>
                    <div style="font-size:1rem; font-weight:700; color:#1a1f2e; margin-bottom:6px;">Admin</div>
                    <div style="font-size:0.75rem; color:#4a5a78; line-height:1.5;">Manage the knowledge base, upload FAQ files, add or delete entries.</div>
                    </div>""", unsafe_allow_html=True)
        if st.button("Enter as Admin →", key="btn_admin", use_container_width=True):
            st.session_state.show_admin_login = True; st.rerun()

    if st.session_state.show_admin_login:
        _, login_col, _ = st.columns([2, 6, 2])
        with login_col:
            st.markdown("""<div style="background:#0d1220; border:1px solid #2a3f70; border-radius:12px; padding:20px 24px; margin-top:4px;">
                <div style="font-size:0.75rem; text-transform:uppercase; letter-spacing:1px; color:#4f8ef7; font-family:'JetBrains Mono',monospace; margin-bottom:12px;">🔐 Admin Login</div>""", unsafe_allow_html=True)
            pwd = st.text_input("Password", type="password", placeholder="Enter admin password", key="landing_pwd")
            lc1, lc2 = st.columns(2)
            with lc1:
                if st.button("Login", use_container_width=True, key="landing_login"):
                    if hashlib.sha256(pwd.encode()).hexdigest() == ADMIN_PASSWORD:
                        st.session_state.role = "admin"; st.session_state.show_admin_login = False; st.rerun()
                    else:
                        st.error("Wrong password")
            with lc2:
                if st.button("Cancel", use_container_width=True, key="landing_cancel"):
                    st.session_state.show_admin_login = False; st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    for col, icon, title, desc in zip([c1, c2, c3], ["💬", "🔍", "🛡️"],
            ["Smart Chat", "RAG Search", "Admin Panel"],
            ["Ask any Aadhaar question in plain language",
             "Answers grounded in the official UIDAI FAQ database",
             "Manage knowledge base, add FAQs, upload documents"]):
        with col:
            st.markdown(f"""<div class="card" style="text-align:center; padding:18px 14px;">
                <div style="font-size:1.6rem; margin-bottom:6px">{icon}</div>
                <div style="font-weight:600; color:#1a1f2e; margin-bottom:4px; font-size:0.9rem;">{title}</div>
                <div style="font-size:0.75rem; color:#5a6a88;">{desc}</div></div>""", unsafe_allow_html=True)
    st.stop()


# ── User chat view ─────────────────────────────────────────────────────────────
if st.session_state.role == "user":
    has_chat = bool(st.session_state.chat_history)
    show_dlg = st.session_state.show_switch_admin_login

    _t, _btns = st.columns([6, 4], vertical_alignment="center")
    with _t:
        st.markdown("""<div style="padding: 4px 0;">
            <div style="font-size:1.4rem; font-weight:700; color:#1a1f2e; letter-spacing:-0.5px; line-height:1.2;">Aadhaar Assistant</div>
            <div style="font-size:0.78rem; color:#5a6a88; margin-top:2px;">Ask anything about Aadhaar — enrollment, updates, authentication and more.</div>
            </div>""", unsafe_allow_html=True)
    with _btns:
        if has_chat and not show_dlg:
            _, c1, c2 = st.columns([2, 1, 1])
            with c1:
                if st.button("🏠 Home", key="user_go_home"):
                    st.session_state.role = None; st.session_state.chat_history = []
                    st.session_state.show_admin_login = False; st.session_state.show_switch_admin_login = False; st.rerun()
            with c2:
                if st.button("🗑 Clear", key="user_clear_top"):
                    st.session_state.chat_history = []; st.rerun()
        else:
            _, c1 = st.columns([3, 1])
            with c1:
                if st.button("🏠 Home", key="user_go_home"):
                    st.session_state.role = None; st.session_state.chat_history = []
                    st.session_state.show_admin_login = False; st.session_state.show_switch_admin_login = False; st.rerun()
    st.divider()

    if st.session_state.show_switch_admin_login:
        _, dlg_col, _ = st.columns([2, 6, 2])
        with dlg_col:
            st.markdown("""<div style="background:#0d1220; border:1px solid #2a3f70; border-radius:12px; padding:20px 24px; margin-bottom:16px;">
                <div style="font-size:0.75rem; text-transform:uppercase; letter-spacing:1px; color:#4f8ef7; font-family:'JetBrains Mono',monospace; margin-bottom:12px;">🔐 Switch to Admin — Enter Password</div>""", unsafe_allow_html=True)
            switch_pwd = st.text_input("Admin Password", type="password", placeholder="Enter admin password", key="switch_admin_pwd")
            sc1, sc2 = st.columns(2)
            with sc1:
                if st.button("Login", use_container_width=True, key="switch_admin_login_btn"):
                    if hashlib.sha256(switch_pwd.encode()).hexdigest() == ADMIN_PASSWORD:
                        st.session_state.role = "admin"; st.session_state.show_switch_admin_login = False; st.rerun()
                    else:
                        st.error("Wrong password")
            with sc2:
                if st.button("↩ Back", use_container_width=True, key="switch_admin_back_btn"):
                    st.session_state.show_switch_admin_login = False; st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)
    else:
        if not st.session_state.chat_history:
            st.markdown('<div style="color:#5a6a88; font-size:0.78rem; margin-bottom:8px; text-transform:uppercase; letter-spacing:0.8px;">Try asking...</div>', unsafe_allow_html=True)
            suggestions = ["Update my address?", "What is a Virtual ID?", "Lock my biometrics?", "Enrollment documents?", "How does AePS work?"]
            cols = st.columns(len(suggestions))
            for i, (col, sug) in enumerate(zip(cols, suggestions)):
                with col:
                    if st.button(sug, key=f"sug_{i}", use_container_width=True):
                        st.session_state.chat_history.append({"role": "user", "content": sug})
                        with st.spinner("Searching + generating answer..."):
                            ctx = retrieve_context(sug)
                            ans = generate_answer(sug, ctx)
                        ans_linked, links_html = format_answer_with_links(ans, sug)
                        st.session_state.chat_history.append({"role": "assistant", "content": ans_linked,
                            "links_html": links_html, "sources": [c['metadata'].get('section', '') for c in ctx[:2]]})
                        st.rerun()

        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(f"""<div class="chat-user"><div style="max-width:70%; text-align:right;">
                    <div class="bubble-label label-user">You</div>
                    <div class="bubble-user" style="white-space:pre-wrap; word-break:break-word;">{msg["content"]}</div>
                    </div></div>""", unsafe_allow_html=True)
            else:
                sources_html = "".join(f'<span class="source-tag">📂 {s}</span>' for s in msg.get("sources", []) if s)
                links_html   = msg.get("links_html", "")
                st.markdown(f"""<div class="chat-bot"><div>
                    <div class="bubble-label label-bot">Aadhaar AI</div>
                    <div class="bubble-bot">{msg["content"].replace(chr(10), "<br>")}{links_html}</div>
                    <div style="margin-top:6px">{sources_html}</div>
                    </div></div>""", unsafe_allow_html=True)

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        with st.form("chat_form", clear_on_submit=True):
            c1, c2 = st.columns([6, 1])
            with c1:
                user_input = st.text_input("Message", placeholder="Ask your Aadhaar question here...", label_visibility="collapsed")
            with c2:
                submitted = st.form_submit_button("Send ➤", use_container_width=True)

        if submitted and str(user_input).strip():
            st.session_state.chat_history.append({"role": "user", "content": str(user_input).strip()})
            with st.spinner("Searching knowledge base + generating answer..."):
                ctx = retrieve_context(str(user_input).strip())
                ans = generate_answer(str(user_input).strip(), ctx)
            ans_linked, links_html = format_answer_with_links(ans, str(user_input).strip())
            st.session_state.chat_history.append({"role": "assistant", "content": ans_linked,
                "links_html": links_html, "sources": [c['metadata'].get('section', '') for c in ctx[:2]]})
            st.rerun()


# ── Admin view ─────────────────────────────────────────────────────────────────
elif st.session_state.role == "admin":
    _t, _btns = st.columns([6, 4], vertical_alignment="center")
    with _t:
        st.markdown("""<div style="padding: 4px 0;">
            <div style="font-size:1.4rem; font-weight:700; color:#1a1f2e; letter-spacing:-0.5px; line-height:1.2;">Admin Panel</div>
            <div style="font-size:0.78rem; color:#5a6a88; margin-top:2px;">Manage the UIDAI knowledge base — upload documents, add FAQs, and monitor the system.</div>
            </div>""", unsafe_allow_html=True)
    with _btns:
        _, c1 = st.columns([3, 1])
        with c1:
            if st.button("🏠 Home", key="admin_go_home"):
                st.session_state.role = None; st.session_state.chat_history = []
                st.session_state.show_admin_login = False; st.rerun()
    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs(["📊  Overview", "📁  Update Knowledge Base", "✏️  Add / Delete FAQ", "🔍  Search & Browse"])

    # ── TAB 1: Overview ───────────────────────────────────────────────────────
    with tab1:
        doc_count, admin_faqs = get_collection_stats(), get_admin_faqs()
        c1, c2, c3 = st.columns(3)
        with c1: st.metric("Total Vectors", doc_count)
        with c2: st.metric("Admin-Added FAQs", len(admin_faqs))
        with c3: st.metric("Index", PINECONE_INDEX_NAME)
        st.divider()
        st.markdown("**Recent Admin-Added FAQs**")
        if admin_faqs:
            for faq in reversed(admin_faqs[-5:]):
                st.markdown(f'<div class="faq-item"><div class="faq-question">Q: {faq["question"]}</div>'
                            f'<div class="faq-answer">A: {faq["answer"][:180]}{"..." if len(faq["answer"])>180 else ""}</div>'
                            f'<div class="faq-meta">📂 {faq["section"]} | 🕐 {faq["added_at"][:16]} | ID: {faq["id"]}</div></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="empty-state"><div class="icon">📭</div><div class="msg">No admin-added FAQs yet.</div></div>', unsafe_allow_html=True)
        st.divider()
        st.markdown("**Danger Zone**")
        with st.expander("⚠️ Reset / Wipe Knowledge Base"):
            st.warning("This will permanently delete ALL vectors from Pinecone.")
            confirm = st.text_input("Type RESET to confirm:", placeholder="RESET")
            if st.button("🗑️ Wipe Collection"):
                if confirm == "RESET":
                    wipe_collection(); st.success("✔ Pinecone index wiped."); st.rerun()
                else:
                    st.error("Type RESET to confirm.")

    # ── TAB 2: Update Knowledge Base ──────────────────────────────────────────
    with tab2:
        file_type = st.radio("Select file type:", options=["📄  TXT File", "📑  PDF File", "📝  DOCX File"],
                             horizontal=True, label_visibility="collapsed")
        st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)

        # ── TXT ───────────────────────────────────────────────────────────────
        if file_type == "📄  TXT File":
            uploaded = st.file_uploader("Choose a .txt FAQ file", type=["txt"])
            if uploaded:
                try:
                    uploaded.seek(0)
                    content_text = uploaded.read().decode("utf-8", errors="replace")
                    preview = content_text[:800].replace("<", "&lt;").replace(">", "&gt;")
                    st.markdown(f"""<div class="card"><div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                        <div class="card-title">File Preview</div>
                        <span style="font-size:0.7rem;color:#1a9e63;font-family:JetBrains Mono,monospace;background:#e6f9f0;border:1px solid #96ddb8;border-radius:5px;padding:2px 8px;">📄 TXT</span></div>
                        <div style="font-family:JetBrains Mono,monospace;font-size:0.75rem;color:#4a5a78;white-space:pre-wrap;max-height:200px;overflow-y:auto;">{preview}{'...' if len(content_text) > 800 else ''}</div></div>""", unsafe_allow_html=True)
                    st.markdown(f'<div style="font-size:0.78rem;color:#5a6a88;margin-bottom:12px;">📊 Total characters: <span style="color:#1d5fc4;font-family:JetBrains Mono,monospace;">{len(content_text):,}</span></div>', unsafe_allow_html=True)
                    c1, c2 = st.columns(2)
                    with c1: strategy = st.selectbox("Chunking Strategy", ["single", "combined"])
                    with c2: replace  = st.checkbox("Replace existing collection before uploading", value=False)
                    if st.button("⬆️ Upload & Index", use_container_width=True):
                        if replace: wipe_collection()
                        with st.spinner("Parsing FAQ file and indexing into Pinecone..."):
                            try:
                                n = load_and_store_faqs(content_text, chunk_strategy=strategy)
                                if n > 0:
                                    st.success(f"✔ Successfully indexed **{n}** FAQs from `{uploaded.name}`!")
                                else:
                                    st.warning("⚠️ No FAQs detected. Please check the file format.")
                            except Exception as e:
                                st.error(f"Error: {e}")
                except Exception as e:
                    st.error(f"Error reading file: {e}")

        # ── DOCX ──────────────────────────────────────────────────────────────
        elif file_type == "📝  DOCX File":
            st.markdown("**Upload Word Document to Knowledge Base**")
            docx_file = st.file_uploader("Choose a .docx Word file", type=["docx"], key="docx_uploader")
            if docx_file:
                docx_bytes = docx_file.read()
                st.markdown(f"""<div class="card" style="margin-top:10px;"><div style="display:flex;justify-content:space-between;align-items:center;">
                    <div><div class="card-title">Selected File</div>
                    <div style="font-size:0.9rem;font-weight:600;color:#1a1f2e;">{docx_file.name}</div>
                    <div style="font-size:0.75rem;color:#7a8aaa;margin-top:2px;">{len(docx_bytes)/1024:.1f} KB · Word Document</div></div>
                    <div style="font-size:2rem;">📝</div></div></div>""", unsafe_allow_html=True)

                for k in ["docx_raw_text", "docx_faq_text", "docx_last_file"]:
                    if k not in st.session_state: st.session_state[k] = ""
                if st.session_state.docx_last_file != docx_file.name:
                    st.session_state.docx_raw_text = ""; st.session_state.docx_faq_text = ""
                    st.session_state.docx_last_file = docx_file.name

                st.markdown("---")
                st.markdown("**Step 1 — Extract Raw Text from DOCX**")
                if st.button("📤 Extract Text", use_container_width=True, key="docx_extract_btn"):
                    with st.spinner("Extracting text..."):
                        try:
                            raw = extract_text_docx(docx_bytes)
                            if not raw.strip():
                                st.warning("⚠️ No text could be extracted.")
                            else:
                                st.session_state.docx_raw_text = raw
                                st.success(f"✔ Extracted {len(raw):,} characters")
                        except Exception as e:
                            st.error(f"Extraction error: {e}")

                if st.session_state.docx_raw_text:
                    preview_raw = st.session_state.docx_raw_text[:1200].replace("<", "&lt;").replace(">", "&gt;")
                    st.markdown(f"""<div class="card"><div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                        <div class="card-title">Extracted Raw Text Preview</div>
                        <span style="font-size:0.7rem;color:#1d5fc4;font-family:JetBrains Mono,monospace;background:#e8f0fe;border:1px solid #b6d0f7;border-radius:5px;padding:2px 8px;">{len(st.session_state.docx_raw_text):,} chars</span></div>
                        <div style="font-family:JetBrains Mono,monospace;font-size:0.74rem;color:#4a5a78;white-space:pre-wrap;max-height:220px;overflow-y:auto;">{preview_raw}{'...' if len(st.session_state.docx_raw_text) > 1200 else ''}</div></div>""", unsafe_allow_html=True)
                    st.markdown("---")
                    st.markdown("**Step 2 — Convert to FAQ Format using Groq AI**")
                    hf_tok = str(st.session_state.get("hf_token", "")).strip()
                    if not hf_tok:
                        st.warning("⚠️ GROQ_API_KEY not found in .env file.")
                    else:
                        if st.button("🤖 Convert to FAQ Format", use_container_width=True, key="docx_convert_btn"):
                            with st.spinner("Sending to Groq AI…"):
                                try:
                                    faq_text = convert_pdf_text_to_faq_format(st.session_state.docx_raw_text, hf_tok)
                                    if faq_text.strip():
                                        st.session_state.docx_faq_text = faq_text; st.success("✔ Conversion complete!")
                                    else:
                                        st.warning("⚠️ Groq returned an empty response.")
                                except Exception as e:
                                    st.error(f"Conversion error: {e}")

                if st.session_state.docx_faq_text:
                    preview_faq = st.session_state.docx_faq_text[:2000].replace("<", "&lt;").replace(">", "&gt;")
                    st.markdown(f"""<div class="card"><div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                        <div class="card-title">FAQ Format Preview</div>
                        <span style="font-size:0.7rem;color:#1a9e63;font-family:JetBrains Mono,monospace;background:#e6f9f0;border:1px solid #96ddb8;border-radius:5px;padding:2px 8px;">✔ FORMATTED</span></div>
                        <div style="font-family:JetBrains Mono,monospace;font-size:0.74rem;color:#4a5a78;white-space:pre-wrap;max-height:280px;overflow-y:auto;">{preview_faq}{'...' if len(st.session_state.docx_faq_text) > 2000 else ''}</div></div>""", unsafe_allow_html=True)
                    st.markdown("---")
                    st.markdown("**Step 3 — Index into Knowledge Base**")
                    d1, d2 = st.columns(2)
                    with d1: docx_strategy = st.selectbox("Chunking Strategy", ["single", "combined"], key="docx_chunk_strategy")
                    with d2: docx_replace  = st.checkbox("Replace existing collection", value=False, key="docx_replace")
                    if st.button("⬆️ Index FAQ into Knowledge Base", use_container_width=True, key="docx_index_btn"):
                        if docx_replace: wipe_collection()
                        with st.spinner("Indexing into Pinecone..."):
                            try:
                                n = load_and_store_faqs(st.session_state.docx_faq_text, chunk_strategy=docx_strategy)
                                if n > 0:
                                    st.success(f"✔ Successfully indexed **{n}** FAQs!")
                                    st.session_state.docx_raw_text = ""; st.session_state.docx_faq_text = ""
                                    st.session_state.docx_last_file = ""; st.rerun()
                                else:
                                    st.warning("⚠️ No FAQs detected.")
                            except Exception as e:
                                st.error(f"Indexing error: {e}")

        # ── PDF ───────────────────────────────────────────────────────────────
        else:
            st.markdown('<div style="font-size:0.83rem;font-weight:600;color:#1a1f2e;margin-bottom:6px;">Extraction Method</div>', unsafe_allow_html=True)
            ocr_mode = st.radio("Extraction method:", options=["📝  Without OCR  (digital / rich-text PDF)", "🔍  With OCR  (scanned / image-based PDF)"])
            use_ocr  = ocr_mode.startswith("🔍")
            pdf_file = st.file_uploader("Choose a PDF file", type=["pdf"], key="pdf_uploader")

            if pdf_file:
                pdf_bytes = pdf_file.read()
                st.markdown(f"""<div class="card" style="margin-top:10px;"><div style="display:flex;justify-content:space-between;align-items:center;">
                    <div><div class="card-title">Selected File</div>
                    <div style="font-size:0.9rem;font-weight:600;color:#1a1f2e;">{pdf_file.name}</div>
                    <div style="font-size:0.75rem;color:#7a8aaa;margin-top:2px;">{len(pdf_bytes)/1024:.1f} KB · {"OCR mode" if use_ocr else "Digital mode"}</div></div>
                    <div style="font-size:2rem;">{'🔍' if use_ocr else '📝'}</div></div></div>""", unsafe_allow_html=True)

                for k in ["pdf_raw_text", "pdf_faq_text", "pdf_last_file"]:
                    if k not in st.session_state: st.session_state[k] = ""
                if st.session_state.pdf_last_file != pdf_file.name:
                    st.session_state.pdf_raw_text = ""; st.session_state.pdf_faq_text = ""
                    st.session_state.pdf_last_file = pdf_file.name

                st.markdown("---")
                st.markdown("**Step 1 — Extract Raw Text from PDF**")
                if st.button("📤 Extract Text", use_container_width=True, key="pdf_extract_btn"):
                    with st.spinner(f"Extracting {'with OCR' if use_ocr else 'from digital PDF'}..."):
                        try:
                            raw = extract_text_ocr(pdf_bytes) if use_ocr else extract_text_pdfplumber(pdf_bytes)
                            if not raw.strip():
                                st.warning("⚠️ No text could be extracted.")
                            else:
                                st.session_state.pdf_raw_text = raw
                                st.success(f"✔ Extracted {len(raw):,} characters")
                        except Exception as e:
                            st.error(f"Extraction error: {e}")

                if st.session_state.pdf_raw_text:
                    preview_raw = st.session_state.pdf_raw_text[:1200].replace("<", "&lt;").replace(">", "&gt;")
                    st.markdown(f"""<div class="card"><div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                        <div class="card-title">Extracted Raw Text Preview</div>
                        <span style="font-size:0.7rem;color:#1d5fc4;font-family:JetBrains Mono,monospace;background:#e8f0fe;border:1px solid #b6d0f7;border-radius:5px;padding:2px 8px;">{len(st.session_state.pdf_raw_text):,} chars</span></div>
                        <div style="font-family:JetBrains Mono,monospace;font-size:0.74rem;color:#4a5a78;white-space:pre-wrap;max-height:220px;overflow-y:auto;">{preview_raw}{'...' if len(st.session_state.pdf_raw_text) > 1200 else ''}</div></div>""", unsafe_allow_html=True)
                    st.markdown("---")
                    st.markdown("**Step 2 — Convert to FAQ Format using Groq AI**")
                    hf_tok = str(st.session_state.get("hf_token", "")).strip()
                    if not hf_tok:
                        st.warning("⚠️ GROQ_API_KEY not found in .env file.")
                    else:
                        if st.button("🤖 Convert to FAQ Format", use_container_width=True, key="pdf_convert_btn"):
                            with st.spinner("Sending to Groq AI…"):
                                try:
                                    faq_text = convert_pdf_text_to_faq_format(st.session_state.pdf_raw_text, hf_tok)
                                    if faq_text.strip():
                                        st.session_state.pdf_faq_text = faq_text; st.success("✔ Conversion complete!")
                                    else:
                                        st.warning("⚠️ Groq returned an empty response.")
                                except Exception as e:
                                    st.error(f"Conversion error: {e}")

                if st.session_state.pdf_faq_text:
                    preview_faq = st.session_state.pdf_faq_text[:2000].replace("<", "&lt;").replace(">", "&gt;")
                    st.markdown(f"""<div class="card"><div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                        <div class="card-title">FAQ Format Preview</div>
                        <span style="font-size:0.7rem;color:#1a9e63;font-family:JetBrains Mono,monospace;background:#e6f9f0;border:1px solid #96ddb8;border-radius:5px;padding:2px 8px;">✔ FORMATTED</span></div>
                        <div style="font-family:JetBrains Mono,monospace;font-size:0.74rem;color:#4a5a78;white-space:pre-wrap;max-height:280px;overflow-y:auto;">{preview_faq}{'...' if len(st.session_state.pdf_faq_text) > 2000 else ''}</div></div>""", unsafe_allow_html=True)
                    st.markdown("---")
                    st.markdown("**Step 3 — Index into Knowledge Base**")
                    p1, p2 = st.columns(2)
                    with p1: pdf_strategy = st.selectbox("Chunking Strategy", ["single", "combined"], key="pdf_chunk_strategy")
                    with p2: pdf_replace  = st.checkbox("Replace existing collection", value=False, key="pdf_replace")
                    if st.button("⬆️ Index FAQ into Knowledge Base", use_container_width=True, key="pdf_index_btn"):
                        if pdf_replace: wipe_collection()
                        with st.spinner("Indexing into Pinecone..."):
                            try:
                                n = load_and_store_faqs(st.session_state.pdf_faq_text, chunk_strategy=pdf_strategy)
                                if n > 0:
                                    st.success(f"✔ Successfully indexed **{n}** FAQs!")
                                    st.session_state.pdf_raw_text = ""; st.session_state.pdf_faq_text = ""
                                    st.session_state.pdf_last_file = ""; st.rerun()
                                else:
                                    st.warning("⚠️ No FAQs detected.")
                            except Exception as e:
                                st.error(f"Indexing error: {e}")

    # ── TAB 3: Add / Edit / Delete FAQ ────────────────────────────────────────
    with tab3:
        for k, v in [("edit_search_results", []), ("edit_faq_id", ""), ("edit_section", ""),
                     ("edit_question", ""), ("edit_answer", ""), ("del_search_results", []), ("del_selected_id", "")]:
            if k not in st.session_state: st.session_state[k] = v

        faq_mode = st.radio("FAQ action:", options=["➕  Add FAQ", "✏️  Edit FAQ", "🗑️  Delete FAQ"],
                            horizontal=True, label_visibility="collapsed")
        st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)

        # ADD
        if faq_mode == "➕  Add FAQ":
            _, form_col, _ = st.columns([1, 4, 1])
            with form_col:
                st.markdown('<div class="card" style="margin-bottom:16px;"><div class="card-title">Add a New FAQ</div><div style="font-size:0.78rem;color:#5a6a88;">Fill in the fields below and click Add.</div></div>', unsafe_allow_html=True)
                with st.form("add_faq_form"):
                    section  = st.text_input("Section / Category", placeholder="e.g. Aadhaar Update")
                    question = st.text_input("Question", placeholder="e.g. Can I update my mobile number online?")
                    answer   = st.text_area("Answer", height=200, placeholder="Enter the full answer here...")
                    if st.form_submit_button("➕ Add to Knowledge Base", use_container_width=True):
                        if section and question and answer:
                            fid = add_single_faq(str(section).strip(), str(question).strip(), str(answer).strip())
                            st.success(f"✔ FAQ added! ID: `{fid}`"); st.rerun()
                        else:
                            st.error("All three fields are required.")

        # EDIT
        elif faq_mode == "✏️  Edit FAQ":
            _, form_col, _ = st.columns([1, 4, 1])
            with form_col:
                st.markdown('<div class="card" style="margin-bottom:16px;"><div class="card-title">Edit an Existing FAQ</div><div style="font-size:0.78rem;color:#5a6a88;">Search, select, load and save.</div></div>', unsafe_allow_html=True)
                s1, s2 = st.columns([5, 1])
                with s1:
                    edit_query = st.text_input("Search FAQ to edit", placeholder="e.g. Virtual ID, update address…", key="edit_search_input", label_visibility="collapsed")
                with s2:
                    search_clicked = st.button("🔍 Search", use_container_width=True, key="edit_search_btn")

                if search_clicked and str(edit_query).strip():
                    try:
                        results = search_faqs(str(edit_query).strip(), n=8)
                        hits = []
                        for r in results:
                            doc, meta = r['text'], r['metadata']
                            q_text = str(meta.get("question") or doc.split("\n")[0].replace("Question:", "").strip())
                            a_text = doc.split("Answer:", 1)[1].strip() if "Answer:" in doc else ""
                            hits.append({"id": meta.get("id", f"unknown_{len(hits)}"), "label": q_text[:90],
                                         "section": str(meta.get("section", "")), "question": q_text,
                                         "answer": a_text, "source": str(meta.get("source", "UIDAI"))})
                        st.session_state.edit_search_results = hits; st.session_state.edit_faq_id = ""
                    except Exception as e:
                        st.error(f"Search error: {e}")

                if st.session_state.edit_search_results:
                    EDIT_PLACEHOLDER = "— Select a FAQ to edit —"
                    options = {f"{r['label']}  ·  [{r['source']} | {r['section']}]": r for r in st.session_state.edit_search_results}
                    r1, r2, r3 = st.columns([5, 1, 1])
                    with r1: selected_label = st.selectbox("Select FAQ", [EDIT_PLACEHOLDER] + list(options.keys()), key="edit_select", label_visibility="collapsed")
                    with r2: clear_edit = st.button("✖ Clear", use_container_width=True, key="edit_clear_btn")
                    with r3: load_clicked = st.button("📂 Load", use_container_width=True, key="edit_load_btn", disabled=(selected_label == EDIT_PLACEHOLDER))

                    if clear_edit:
                        for k in ["edit_search_results", "edit_faq_id", "edit_section", "edit_question", "edit_answer"]:
                            st.session_state[k] = [] if k == "edit_search_results" else ""
                        st.rerun()

                    if selected_label != EDIT_PLACEHOLDER:
                        pf = options[selected_label]
                        st.markdown(f"""<div class="card" style="margin-top:10px;border-left:3px solid #1d5fc4;">
                            <div style="font-size:0.7rem;color:#1d5fc4;font-family:JetBrains Mono,monospace;margin-bottom:6px;">👁 PREVIEW — click Load to edit</div>
                            <div style="font-size:0.88rem;font-weight:600;color:#1a1f2e;margin-bottom:4px;">Q: {pf['label']}</div>
                            <div style="font-size:0.78rem;color:#4a5a78;margin-bottom:6px;">{pf['answer'][:220]}{'…' if len(pf['answer']) > 220 else ''}</div>
                            <div style="font-size:0.7rem;color:#8494b0;font-family:JetBrains Mono,monospace;">📂 {pf['section']} · Source: {pf['source']}</div></div>""", unsafe_allow_html=True)
                    else:
                        st.info("Select a FAQ above to preview, then click Load.")

                    if load_clicked and selected_label != EDIT_PLACEHOLDER:
                        sel = options[selected_label]
                        st.session_state.edit_faq_id = sel["id"]; st.session_state.edit_section = sel["section"]
                        st.session_state.edit_question = sel["question"]; st.session_state.edit_answer = sel["answer"]
                        st.rerun()

                if st.session_state.edit_faq_id:
                    st.markdown(f'<div style="font-size:0.7rem;color:#1a9e63;font-family:JetBrains Mono,monospace;background:#e6f9f0;border:1px solid #96ddb8;border-radius:6px;padding:4px 10px;margin:10px 0 12px 0;display:inline-block;">✔ Loaded — ID: {st.session_state.edit_faq_id[:28]}…</div>', unsafe_allow_html=True)
                    with st.form("edit_faq_form"):
                        new_section  = st.text_input("Section / Category", value=st.session_state.edit_section,  key="edit_sec_field")
                        new_question = st.text_input("Question",            value=st.session_state.edit_question, key="edit_q_field")
                        new_answer   = st.text_area("Answer", height=200,   value=st.session_state.edit_answer,   key="edit_a_field")
                        b1, b2 = st.columns(2)
                        with b1:
                            if st.form_submit_button("💾 Save Changes", use_container_width=True):
                                if new_section and new_question and new_answer:
                                    try:
                                        update_faq_by_id(st.session_state.edit_faq_id, str(new_section).strip(),
                                                         str(new_question).strip(), str(new_answer).strip())
                                        st.success("✔ FAQ updated!")
                                        st.session_state.edit_faq_id = ""; st.session_state.edit_search_results = []; st.rerun()
                                    except Exception as e:
                                        st.error(f"Update error: {e}")
                                else:
                                    st.error("All fields are required.")
                        with b2:
                            if st.form_submit_button("✕ Cancel", use_container_width=True):
                                st.session_state.edit_faq_id = ""; st.session_state.edit_search_results = []; st.rerun()

        # DELETE
        else:
            _, form_col, _ = st.columns([1, 4, 1])
            with form_col:
                st.markdown('<div class="card" style="margin-bottom:16px;"><div class="card-title">Delete a FAQ</div><div style="font-size:0.78rem;color:#5a6a88;">Search, select and confirm deletion.</div></div>', unsafe_allow_html=True)
                d1, d2 = st.columns([5, 1])
                with d1:
                    del_query = st.text_input("Search FAQs to delete", placeholder="e.g. update address, enrollment…", key="del_search_input", label_visibility="collapsed")
                with d2:
                    if st.button("🔍 Search", use_container_width=True, key="del_search_btn"):
                        if str(del_query).strip():
                            try:
                                results = search_faqs(str(del_query).strip(), n=8)
                                hits = []
                                for r in results:
                                    doc, meta = r['text'], r['metadata']
                                    q_text = str(meta.get("question") or doc.split("\n")[0].replace("Question:", "").strip())
                                    hits.append({"id": meta.get("id", f"unknown_{len(hits)}"), "label": q_text[:90],
                                                 "section": str(meta.get("section", "?")), "source": str(meta.get("source", "UIDAI"))})
                                st.session_state.del_search_results = hits
                            except Exception as e:
                                st.error(f"Search error: {e}")
                        else:
                            st.warning("Enter a search term first.")

                if st.session_state.del_search_results:
                    PLACEHOLDER = "— Select a FAQ to delete —"
                    options     = {f"{r['label']}  ·  [{r['source']} | {r['section']}]": r["id"] for r in st.session_state.del_search_results}
                    all_options = [PLACEHOLDER] + list(options.keys())
                    prev_id     = st.session_state.del_selected_id
                    prev_label  = next((lbl for lbl, fid in options.items() if fid == prev_id), None)
                    default_idx = all_options.index(prev_label) if prev_label and prev_label in all_options else 0

                    e1, e2, e3 = st.columns([5, 1, 1])
                    with e1: selected_label = st.selectbox("Select FAQ to delete", all_options, index=default_idx, key="del_select", label_visibility="collapsed")
                    with e2: clear_clicked  = st.button("✖ Clear", use_container_width=True, key="del_clear_btn")
                    with e3: delete_clicked = st.button("🗑️ Delete", use_container_width=True, key="del_confirm_btn", disabled=(selected_label == PLACEHOLDER))

                    if clear_clicked:
                        st.session_state.del_selected_id = ""; st.session_state.del_search_results = []; st.rerun()
                    if selected_label != PLACEHOLDER:
                        st.session_state.del_selected_id = str(options[selected_label])
                    if delete_clicked and selected_label != PLACEHOLDER:
                        try:
                            delete_faq_by_id(str(options[selected_label]))
                            st.session_state.del_search_results = []; st.session_state.del_selected_id = ""
                            st.success("✔ Deleted."); st.rerun()
                        except Exception as e:
                            st.error(f"Delete error: {e}")

                    if selected_label != PLACEHOLDER:
                        selected_id  = str(options[selected_label])
                        selected_hit = next((r for r in st.session_state.del_search_results if r["id"] == selected_id), None)
                        if selected_hit:
                            st.markdown(f"""<div class="card" style="margin-top:12px;border-left:3px solid #e53e3e;">
                                <div style="font-size:0.7rem;color:#e53e3e;font-family:JetBrains Mono,monospace;margin-bottom:6px;">⚠ SELECTED FOR DELETION</div>
                                <div style="font-size:0.88rem;font-weight:600;color:#1a1f2e;margin-bottom:4px;">{selected_hit['label']}</div>
                                <div style="font-size:0.7rem;color:#8494b0;font-family:JetBrains Mono,monospace;">📂 {selected_hit['section']} · Source: {selected_hit['source']}</div></div>""", unsafe_allow_html=True)
                    else:
                        st.info("Select a FAQ above to preview before deleting.")

    # ── TAB 4: Search & Browse ────────────────────────────────────────────────
    with tab4:
        st.markdown("**Search the Knowledge Base**")
        search_q = st.text_input("Search query", placeholder="e.g. update address documents required")
        if st.button("🔍 Search", use_container_width=True) and str(search_q).strip():
            results = search_faqs(str(search_q).strip(), n=8)
            if results:
                st.markdown(f"**{len(results)} results found:**")
                for r in results:
                    meta      = r['metadata']
                    relevance = max(0, round((1 - r['distance']) * 100, 1))
                    ans_text  = r['text'].split("Answer:", 1)[1].strip()[:260] if "Answer:" in r['text'] else r['text'][:260]
                    st.markdown(f'<div class="faq-item"><div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">'
                                f'<div class="faq-question">Q: {meta.get("question","N/A")}</div>'
                                f'<span style="font-size:0.7rem;color:#1a9e63;font-family:JetBrains Mono,monospace;background:#e6f9f0;border:1px solid #96ddb8;border-radius:5px;padding:2px 8px;">{relevance}% match</span></div>'
                                f'<div class="faq-answer">{ans_text}...</div>'
                                f'<div class="faq-meta">📂 {meta.get("section","?")} | Source: {meta.get("source","?")} | Type: {meta.get("type","?")}</div></div>', unsafe_allow_html=True)
            else:
                st.info("No results found. Try a different query.")