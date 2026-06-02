# Research Paper Recommendation & Summarization System

A Streamlit application that helps researchers discover related papers via Google Scholar and summarize research papers from uploaded PDFs.

## Features

- Search Google Scholar for research papers using a query.
- Recommend and rank papers based on similarity using sentence embeddings.
- Generate quick summaries for recommended papers.
- Upload a PDF research paper and generate a chunked summary.

## Files

- `app.py` — main Streamlit application.
- `requirements.txt` — Python dependencies.
- `models/` — optional folder for storing models or related artifacts.

## Requirements

- Python 3.8+ recommended
- `pip` package manager

## Installation

1. Create a Python virtual environment (recommended):

```bash
python -m venv venv
```

2. Activate the virtual environment:

- Windows PowerShell:
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```
- Windows Command Prompt:
  ```cmd
  .\venv\Scripts\activate.bat
  ```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the App

Start the Streamlit app with:

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal.

## Usage

- Use the first tab to search Google Scholar for a research topic, fetch paper results, and view recommendations.
- Use the second tab to upload a PDF and generate a summarized overview of the paper.

## Notes

- The app uses `scholarly` for Google Scholar search results.
- PDF text extraction is handled by `PyMuPDF` (`fitz`).
- Summarization uses the Hugging Face `transformers` pipeline with `facebook/bart-large-cnn`.
- If a GPU is available, the summarizer will use it automatically via PyTorch.

## Troubleshooting

- If `streamlit` is not installed, ensure dependencies installed correctly:
  ```bash
  pip install streamlit
  ```
- If Google Scholar access is blocked or rate-limited, results may not load.
- Large PDFs may take time to process and summarize.
