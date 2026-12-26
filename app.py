import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai

st.title("PDF Chatbot using RAG")

api_key = st.sidebar.text_input("Gemini API Key", type="password")
pdf = st.file_uploader("Upload PDF", type="pdf")

if pdf and api_key:
    reader = PdfReader(pdf)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""

    chunks = [text[i:i+500] for i in range(0, len(text), 500)]
    st.success(f"PDF loaded. Total chunks: {len(chunks)}")

    question = st.text_input("Ask a question")

    if question:
        vectorizer = TfidfVectorizer()
        vectors = vectorizer.fit_transform(chunks + [question])
        scores = cosine_similarity(vectors[-1], vectors[:-1])[0]
        top = scores.argsort()[-3:][::-1]
        context = "\n".join([chunks[i] for i in top])

        client = genai.Client(api_key=api_key)
        prompt = f"Answer using only this PDF content:\n{context}\n\nQuestion: {question}"
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )
        st.write("**Answer:**")
        st.write(response.text)