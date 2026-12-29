# URL Content Summarizer

A Python and Streamlit project that turns public web articles and available YouTube captions into concise, readable summaries. It uses LangChain to structure the model request and Groq for inference.

## Run locally

```bash
python -m venv .venv
# Activate the virtual environment for your OS
pip install -r requirements.txt
streamlit run app.py
```

Enter a Groq API key in the sidebar or set `GROQ_API_KEY` locally. Paste a public article or YouTube URL, then generate a summary. The default model is `llama-3.1-8b-instant`; `GROQ_MODEL` can override it.

## How it works

1. Validate the URL and identify whether it points to YouTube.
2. Extract webpage text or available English/Hindi captions.
3. Pass a bounded amount of source text to a LangChain/Groq model.
4. Display the summary and offer a text download.

Limitations: inaccessible pages, redirects, missing captions, JavaScript-only content and provider limits may prevent extraction. Long content is truncated transparently. Summaries can contain errors; verify important facts against the source.

This is a local portfolio application, not an internet-facing URL-fetching service. Public hosting requires robust network egress restrictions and additional abuse protection. Source text is sent to Groq; never submit confidential data or commit API keys.
