# heyy_GPT — AI-Powered ATS Resume Analyzer

An AI-powered resume analysis tool that evaluates a resume against a specific job description using locally running Large Language Models (LLMs), domain-specific guidance, and Retrieval-Augmented Generation (RAG).

The application extracts text from PDF resumes, identifies the relevant job domain, retrieves supporting resume guidance from a ChromaDB vector store, and generates an AI-based ATS-style evaluation report.

## Features

- **PDF Resume Upload:** Upload a resume in PDF format for analysis.
- **Job Description Matching:** Analyze the resume against a job description provided by the user.
- **Domain Classification:** Use an LLM to classify the job description into a relevant professional domain.
- **RAG-Based Context Retrieval:** Retrieve domain-specific resume guidance from a ChromaDB vector database.
- **AI-Powered Evaluation:** Generate an estimated ATS-style score out of 100.
- **Resume Improvement Suggestions:** Identify potential weaknesses, missing information, and relevant keywords.
- **Local LLM Processing:** Use Ollama to run the language model and embedding model locally.
- **Temporary File Handling:** Uploaded resume files are deleted after processing.

## How It Works

The application uses a three-stage LangGraph workflow.

```mermaid
flowchart TD
    A[Upload PDF Resume] --> B[Extract Resume Text]
    C[Enter Job Description] --> D[Domain Classification]
    B --> E[Combine Resume and Job Description]
    D --> F[Retrieve Domain-Specific Guidance]
    E --> G[Generate ATS Analysis]
    F --> G
    G --> H[ATS-Style Score]
    G --> I[Missing Information and Keywords]
    G --> J[Recommended Resume Changes]
```

### Workflow Explanation

**1. Resume Text Extraction**

The application accepts PDF files and extracts their textual content using `pypdf`.

**2. Job Domain Classification**

The job description is passed to the locally running LLM, which classifies it into one of the available domains.

**3. Context Retrieval**

The application retrieves domain-specific resume guidance from ChromaDB using the job description as the retrieval query.

**4. AI-Based Resume Evaluation**

The extracted resume text, job description, and retrieved context are passed to the LLM through a LangChain prompt.

**5. Report Generation**

The application generates a report containing:

- Estimated ATS score out of 100
- Key flaws and missing information
- Missing or relevant keywords
- Step-by-step recommendations for improving the resume

## Technology Stack

| Component | Technology |
|---|---|
| Backend | Python, Flask |
| Frontend | HTML, CSS, JavaScript |
| LLM | Gemma 4 (via Ollama) |
| Embedding Model | nomic-embed-text |
| LLM Integration | LangChain |
| Workflow Orchestration | LangGraph |
| Vector Database | ChromaDB |
| PDF Processing | pypdf |

## Project Structure

```text
resume_builder/
│
├── app.py
├── main.py
├── requirements.txt
│
├── templates/
│   └── index.html
│
├── data/
│   ├── cyber_security.txt
│   ├── data_analytics.txt
│   ├── full_stack_developer.txt
│   ├── gen_ai.txt
│   └── machine_learning.txt
│
├── ats_knowledge_base/
│   └── ChromaDB persistent storage
│
├── input/
│   └── Temporary uploaded resumes
│
└── README.md
```

## Getting Started

### Prerequisites

Make sure you have the following installed:

- Python 3.10 or later
- [Ollama](https://ollama.com/)
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
```

Navigate to the project directory:

```bash
cd resume_builder
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Set Up Ollama

Start Ollama and download the required models:

```bash
ollama pull gemma4:e4b
```

```bash
ollama pull nomic-embed-text
```

The application uses:

- `gemma4:e4b` for domain classification and resume analysis.
- `nomic-embed-text` for embedding-based retrieval.

Ensure Ollama is running before launching the application.

### 5. Run the Application

```bash
python app.py
```

Open your browser and navigate to:

```text
http://localhost:8080
```

## Usage

1. Open the application in your browser.
2. Upload your resume in PDF format.
3. Paste the job description for the role you are targeting.
4. Click **Analyze Resume**.
5. Wait for the AI analysis to complete.
6. Review the generated report and recommended improvements.

## Domain Knowledge Base

The project includes domain-specific resume guidance stored in text files.

Currently supported domains:

- Generative AI
- Machine Learning
- Data Analytics
- Full-Stack Development
- Cybersecurity

These documents provide contextual information for the RAG pipeline.

The ChromaDB collection used by the application is named `domain_guides`.

**Note:** The application expects the existing ChromaDB collection to be available in `ats_knowledge_base/`. The current repository version does not include a separate knowledge-base ingestion script.

## Limitations

- Only PDF resumes are accepted.
- The application has a 10 MB upload limit.
- Resume text extraction depends on the PDF containing machine-readable text. Scanned PDFs may require OCR support.
- Domain classification depends on the LLM's prediction.
- The quality of the analysis depends on the retrieved domain guidance and the language model's output.
- The ATS score is an AI-generated estimate, not an actual score from a company's recruitment system.
- The current domain knowledge base covers only the included professional categories.
- The application requires Ollama and the specified local models to be available.

## Privacy

The application is designed for local LLM inference through Ollama.

Uploaded PDF files are temporarily saved for processing and deleted after the analysis request finishes.

However, this should not be interpreted as a complete security guarantee. The application has not been independently security-audited, and local deployment, file handling, and logging should be reviewed before using sensitive resumes.

## Future Improvements

Potential areas for further development:

- Improve domain classification accuracy.
- Add support for DOCX resumes.
- Introduce OCR for scanned PDF resumes.
- Improve retrieval using multiple relevant knowledge-base chunks.
- Add more professional domains and updated resume guidelines.
- Develop a more structured scoring methodology.
- Provide keyword matching and section-level analysis.
- Add resume comparison and revision tracking.
- Improve input validation and application security.

## Disclaimer

This project is intended as an AI-assisted resume review tool for educational and experimental purposes.

It does not guarantee ATS compatibility, interview shortlisting, or employment. Its generated score should be treated as guidance rather than an authoritative recruitment assessment.

## Author

**Nikhil Vijai**

GitHub: [Nikhilvijai](https://github.com/Nikhilvijai)
