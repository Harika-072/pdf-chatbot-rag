# PDF Chatbot using RAG

A chatbot that answers questions from an uploaded PDF using Retrieval-Augmented Generation (RAG).

## Tech Stack
- Python
- Streamlit
- PyPDF
- Scikit-learn (TF-IDF + Cosine Similarity)
- Google Gemini API

## How it Works
1. Upload a PDF
2. Text is extracted and split into chunks
3. TF-IDF finds the most relevant chunks for the question
4. Gemini generates an answer using only those chunks

## Run Locally
pip install streamlit pypdf scikit-learn google-genai
streamlit run app.py
