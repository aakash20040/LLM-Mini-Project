# Chat with PDF — Roll No. 31

Upload a PDF, ask a question, and get an answer grounded in the document with source page numbers.

## Workflow

1. `PyPDFLoader` extracts the PDF pages and page metadata.
2. `RecursiveCharacterTextSplitter` creates chunks of 1,000 characters with 150 characters of overlap.
3. `OpenAIEmbeddings` embeds the chunks and stores them in FAISS.
4. FAISS retrieves the three most relevant chunks for each question.
5. `ChatOpenAI` answers from those excerpts and cites their page numbers. Retrieved excerpts are also shown under **Source pages**.

## Setup

Requires Python 3.10 or newer and an OpenAI API key.

```powershell
cd C:\Users\Aakash\Downloads\Chat_with_PDF
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Put your API key in `.env`:

```text
OPENAI_API_KEY=your_openai_api_key_here
```

Run the app:

```powershell
streamlit run app.py
```

The key is used for OpenAI embeddings and chat completions. Scanned image-only PDFs need OCR before their text can be searched; this app follows the specified text-extraction workflow.
