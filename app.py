import os
from typing import TypedDict, Dict, Any

from dotenv import load_dotenv
from flask import Flask, request, jsonify, render_template
from pypdf import PdfReader

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END

load_dotenv()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
LOCAL_MODEL = "gemma4:e4b"
UPLOAD_FOLDER = "input"
ALLOWED_EXTENSIONS = {"pdf"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload cap

# ---------------------------------------------------------------------------
# Models / vector store (initialized once at startup)
# ---------------------------------------------------------------------------
embeddings = OllamaEmbeddings(model="nomic-embed-text")
llm = ChatOllama(model=LOCAL_MODEL, temperature=0.1)

vector_store = Chroma(
    persist_directory="./ats_knowledge_base",
    embedding_function=embeddings,
    collection_name="domain_guides",
)

# ---------------------------------------------------------------------------
# LangGraph state + nodes
# ---------------------------------------------------------------------------
class ATSState(TypedDict):
    resume_text: str
    job_description: str
    domain: str
    retrieved_context: str
    final_report: str


def classify_domain_node(state: ATSState) -> Dict[str, Any]:
    """Node 1: Classify the job description into one of the available domains."""
    available_domains = []
    if os.path.exists("./data"):
        available_domains = [
            f.replace(".txt", "").lower()
            for f in os.listdir("./data")
            if f.endswith(".txt")
        ]
    if not available_domains:
        available_domains = ["cyber_security", "data_analysist", "software_engineering"]

    template = """
    Analyze the following Job Description and classify it into exactly one of these domains:
    {domain_list}.
    Respond with ONLY the lowercase domain name string from that list, nothing else.

    JOB DESCRIPTION:
    {job_description}
    """
    prompt = PromptTemplate.from_template(template)
    classification_chain = prompt | llm | StrOutputParser()

    predicted_domain = classification_chain.invoke(
        {
            "job_description": state["job_description"],
            "domain_list": str(available_domains),
        }
    )
    clean_domain = predicted_domain.strip().lower().replace("'", "").replace('"', "")
    return {"domain": clean_domain}


def retrieve_context_node(state: ATSState) -> Dict[str, Any]:
    """Node 2: Retrieve domain-specific guidance from Chroma."""
    retriever = vector_store.as_retriever(
        search_kwargs={"k": 1, "filter": {"domain": state["domain"]}}
    )
    retrieved_docs = retriever.invoke(state["job_description"])
    context = "\n".join(doc.page_content for doc in retrieved_docs)
    return {"retrieved_context": context}


def generate_report_node(state: ATSState) -> Dict[str, Any]:
    """Node 3: Generate the final ATS report."""
    template = """
    You are an expert ATS (Applicant Tracking System) reviewer. Analyze the candidate's resume
    strictly using the Job Description and the retrieved Domain Guidelines.
    Provide a precise, direct, and constructive review in plain human language.
    Do not include introduction text or sign-offs. Start directly with the score.

    JOB DESCRIPTION:
    {job_description}

    USER RESUME:
    {resume_text}

    VERIFIED DOMAIN REVIEWS & KEYWORDS (Retrieved Context):
    {retrieved_context}

    OUTPUT FORMAT REQUIREMENT:
    ### ATS Score: [Insert Score here out of 100]

    ### Key Flaws & Missing Information
    - [List specific missing details or keywords based on the domain guide]

    ### Step-by-Step Required Changes
    - [List exact, actionable formatting or content changes needed]
    """
    prompt = PromptTemplate.from_template(template)
    analysis_chain = prompt | llm | StrOutputParser()

    report = analysis_chain.invoke(
        {
            "job_description": state["job_description"],
            "resume_text": state["resume_text"],
            "retrieved_context": state["retrieved_context"],
        }
    )
    return {"final_report": report}


workflow = StateGraph(ATSState)
workflow.add_node("classify_domain", classify_domain_node)
workflow.add_node("retrieve_context", retrieve_context_node)
workflow.add_node("generate_report", generate_report_node)
workflow.set_entry_point("classify_domain")
workflow.add_edge("classify_domain", "retrieve_context")
workflow.add_edge("retrieve_context", "generate_report")
workflow.add_edge("generate_report", END)

ats_app = workflow.compile()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def extract_pdf_text(filepath: str) -> str:
    reader = PdfReader(filepath)
    text = ""
    for page in reader.pages:
        text += (page.extract_text() or "") + "\n"
    return text.strip()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    """
    Single endpoint: accepts a multipart form with:
      - 'resume': PDF file
      - 'description': job description text
    Returns JSON with the ATS report.
    """
    if "resume" not in request.files:
        return jsonify({"error": "No resume file uploaded."}), 400

    file = request.files["resume"]
    description = (request.form.get("description") or "").strip()

    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type. Please upload a PDF."}), 400

    if not description:
        return jsonify({"error": "Please provide a job description."}), 400

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    try:
        resume_text = extract_pdf_text(filepath)
        if not resume_text:
            return jsonify({"error": "Could not extract text from the PDF."}), 400

        user_inputs = {
            "resume_text": resume_text,
            "job_description": description,
        }
        output = ats_app.invoke(user_inputs)

        return jsonify({"report": output["final_report"]})

    except Exception as e:
        return jsonify({"error": f"Analysis failed: {str(e)}"}), 500

    finally:
        if os.path.exists(filepath):
            os.remove(filepath)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)
