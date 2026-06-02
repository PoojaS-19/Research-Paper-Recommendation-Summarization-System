# app.py
import fitz  # For PDF text extraction
import streamlit as st
from scholarly import scholarly
from sentence_transformers import SentenceTransformer
import numpy as np
from numpy.linalg import norm

from transformers import pipeline
import torch

# ✅ Configure Streamlit
st.set_page_config(page_title="Google Scholar Paper Recommender", layout="wide")

st.title("📚 Research Paper Recommendation & Summarization")

tab1, tab2 = st.tabs(["🔍 Recommend via Google Scholar", "📄 Summarize Uploaded PDF"])

# ✅ Load summarizer model once (cached)
@st.cache_resource
def load_summarizer():
    return pipeline("summarization", model="facebook/bart-large-cnn", device=0 if torch.cuda.is_available() else -1)

summarizer = load_summarizer()


# ✅ Load the model
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

# ✅ Fetch Google Scholar papers using `scholarly`
def fetch_google_scholar(query, max_results=5):
    search_results = scholarly.search_pubs(query)
    papers = []
    count = 0

    while count < max_results:
        try:
            result = next(search_results)
            title = result.get("bib", {}).get("title", "")
            abstract = result.get("bib", {}).get("abstract", "")
            url = result.get("pub_url", "")

            if not title:
                continue

            papers.append({
                "title": title,
                "summary": abstract if abstract else "",
                "link": url if url else "#"
            })
            count += 1
        except StopIteration:
            break
        except Exception as e:
            st.error(f"Error fetching from Google Scholar: {e}")
            break

    return papers

# ✅ Recommend similar papers using cosine similarity
def recommend_from_google(query, papers):
    query_embedding = model.encode([query])[0]
    contents = [p["title"] + ". " + p["summary"] for p in papers]
    paper_embeddings = model.encode(contents)

    similarities = [np.dot(query_embedding, emb) / (norm(query_embedding) * norm(emb))
                    for emb in paper_embeddings]

    ranked = sorted(zip(papers, similarities), key=lambda x: x[1], reverse=True)
    return ranked
#to generate summary
def generate_summary(text):
    try:
        summary = summarizer(
            text,
            max_length=1000,  # 🔼 Increase for longer summaries
            min_length=100,   # Optional: ensure at least a few lines
            do_sample=False
        )
        return summary[0]['summary_text']
    except Exception as e:
        return f"Error generating summary: {e}"



with tab1:
    st.subheader("🔍 Search and Recommend Papers")
    user_input = st.text_area("Enter your research query:")
    max_results = st.slider("Number of papers to fetch", min_value=3, max_value=10, value=5)

    if st.button("🔎 Recommend"):
        if user_input.strip():
            with st.spinner("Fetching papers from Google Scholar..."):
                papers = fetch_google_scholar(user_input, max_results)
                if not papers:
                    st.warning("No papers found or fetch blocked by Google.")
                else:
                    recommendations = recommend_from_google(user_input, papers)
                    st.success("Top Recommendations:")
                    for i, (paper, score) in enumerate(recommendations):
                        st.markdown(f"### {i + 1}. [{paper['title']}]({paper['link']})")
                        st.markdown(f"**Similarity Score:** `{score:.4f}`")

                        abstract = paper['summary'] if paper['summary'] else "_No abstract available._"
                        st.write(abstract)

                        if i < 5:
                            summary_input = paper['summary']
                            if not summary_input or len(summary_input.split()) < 20:
                                summary_input = paper['title']

                            with st.spinner("Generating summary..."):
                                summary = generate_summary(summary_input)
                                st.markdown(f"🧠 **Auto-Summary:** {summary}")
                        st.markdown("---")
        else:
            st.warning("Please enter something to search for.")

with tab2:
    st.subheader("📄 Summarize Full Research Paper (PDF Upload)")

    uploaded_pdf = st.file_uploader("Upload a research paper PDF", type="pdf")

    if uploaded_pdf is not None:
        with open("temp_paper.pdf", "wb") as f:
            f.write(uploaded_pdf.read())

        def extract_text_from_pdf(pdf_path):
            text = ""
            with fitz.open(pdf_path) as doc:
                for page in doc:
                    text += page.get_text()
            return text

        def chunk_text(text, max_tokens=1000):
            words = text.split()
            for i in range(0, len(words), max_tokens):
                yield " ".join(words[i:i + max_tokens])

        with st.spinner("Extracting text from PDF..."):
            full_text = extract_text_from_pdf("temp_paper.pdf")

        with st.spinner("Summarizing in chunks..."):
            summaries = []
            for i, chunk in enumerate(chunk_text(full_text, max_tokens=250)):
                if len(chunk.split()) < 50:
                    continue
                st.info(f"Summarizing chunk {i+1}")
                summary = generate_summary(chunk)
                summaries.append(summary)

        full_summary = "\n\n".join(summaries)
        total_words = len(full_summary.split())

        st.subheader("🧠 Full Summary from Uploaded Paper:")
        st.write(full_summary)
        st.markdown(f"**Total Summary Length:** `{total_words}` words")

        # Final summarization pass
        # Final summarization pass
        with st.spinner("Generating Final Summary..."):
            try:
                if len(full_summary.split()) < 100:
                    st.warning("⚠️ Not enough content for final summarization. Try uploading a longer or clearer PDF.")
                else:
                    trimmed_summary = " ".join(full_summary.split()[:1500])

                    # Debug info
                    st.markdown("### 🧪 Final Summary Debug Info")
                    st.write(f"Final Summary Input Word Count: `{len(trimmed_summary.split())}`")
                    st.code(trimmed_summary[:500] + "...", language="text")

                    final_summary = generate_summary(trimmed_summary)

                    st.subheader("🧠 Final Summarized Overview:")
                    st.write(final_summary)
                    st.markdown(f"**Length:** `{len(final_summary.split())}` words")
            except Exception as e:
                st.error(f"Final summarization failed: {e}")
