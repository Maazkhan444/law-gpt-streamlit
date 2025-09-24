# pyright: reportPrivateImportUsage=false
"""
Law GPT — Streamlit + Gemini (server-side, uses pypdf)
- Upload PDF, extract text with pypdf
- Send to Gemini via google-generativeai SDK
- Display analysis and allow simple follow-up Q&A
"""

import os
import json
import textwrap
import streamlit as st
from pypdf import PdfReader
import google.generativeai as genai
from dotenv import load_dotenv

# Load .env if present
load_dotenv()

# --- CONFIG ---
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    # will still let UI render so you can set key and then run analysis
    st.warning("Environment variable GEMINI_API_KEY not set. Set it before analyzing.")
# Configure SDK
genai.configure(api_key=API_KEY)

# Choose model (change if you have access to another one)
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

# -------------------------
# Helpers
# -------------------------
def extract_text_from_pdf_file(uploaded_file) -> str:
    try:
        reader = PdfReader(uploaded_file)
        parts = []
        for p in reader.pages:
            parts.append(p.extract_text() or "")
        return "\n\n".join(parts).strip()
    except Exception as e:
        return ""

def call_gemini(prompt: str, model_name: str = MODEL_NAME) -> str:
    # Using google-generativeai SDK's GenerativeModel
    model = genai.GenerativeModel(model_name)
    response = model.generate_content(prompt)
    # response.text is typical property (SDK returns .text or nested candidates)
    try:
        return response.text
    except Exception:
        try:
            # fallback: convert whole object
            return json.dumps(response.to_dict(), indent=2)
        except Exception:
            return str(response)

def build_analysis_prompt(case_text: str) -> str:
    return textwrap.dedent(f"""
    You are a professional legal assistant. Analyze the case text below and return a concise structured answer.

    1) Provide a short "Key facts" summary (2-5 sentences).
    2) List "Legal issues" (bullet or comma separated).
    3) Summarize the "Arguments" from each side (short).
    4) Provide "Decision/Outcome".
    5) Provide "Important notes" or missing info.

    Case text:
    {case_text}
    """)

# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title="Law GPT", layout="wide")
st.title("⚖️ Law GPT — Streamlit + Gemini")

with st.sidebar:
    st.header("Settings")
    st.write("Model:", MODEL_NAME)
    st.write("API key loaded from `GEMINI_API_KEY`")

uploaded = st.file_uploader("Upload case PDF", type=["pdf"])
case_text = ""

if uploaded:
    st.info("Extracting text from PDF (server-side)...")
    case_text = extract_text_from_pdf_file(uploaded)
    if not case_text:
        st.error("Could not extract text from PDF. Try a different file.")
    else:
        st.success(f"Extracted {len(case_text)} characters.")
        with st.expander("Preview (first 1000 chars)"):
            st.write(case_text[:1000] + ("..." if len(case_text) > 1000 else ""))

# ANALYZE
if st.button("Analyze Case (Gemini)"):
    if not API_KEY:
        st.error("GEMINI_API_KEY not set. Set it in environment or in a .env file.")
    elif not case_text:
        st.warning("Upload a PDF first.")
    else:
        prompt = build_analysis_prompt(case_text[:30000])  # trim long text to safe size
        with st.spinner("Calling Gemini..."):
            result = call_gemini(prompt)
        st.subheader("Analysis")
        st.write(result)
        # store for follow-ups
        st.session_state["last_analysis"] = result
        st.session_state["case_text"] = case_text

st.markdown("---")
st.header("Chat / Follow-up on last analysis")
if "last_analysis" not in st.session_state:
    st.info("Run an analysis first to enable follow-ups.")
else:
    question = st.text_input("Ask a follow-up question about the case")
    if st.button("Ask Follow-up"):
        if not question.strip():
            st.warning("Please type a question.")
        else:
            # Build prompt using last analysis as context
            context = st.session_state.get("last_analysis", "")
            chat_prompt = textwrap.dedent(f"""
            You are a legal assistant. Use the analysis below to answer the user's question.

            Analysis:
            {context}

            Question: {question}

            Provide a concise helpful answer.
            """)
            with st.spinner("Getting answer..."):
                ans = call_gemini(chat_prompt)
            st.subheader("Answer")
            st.write(ans)

st.caption("Prototype — not legal advice. Verify outputs against original documents.")
