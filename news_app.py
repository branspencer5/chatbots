import streamlit as st
import ollama
import chromadb
from newsapi import NewsApiClient
import os
from dotenv import load_dotenv

# -----------------------------------------------
# STEP 1: Add your NewsAPI key here
# -----------------------------------------------
# Load environment variables from .env file
load_dotenv()

# Get the API key from the .env file
NEWS_API_KEY = os.getenv("NEWS_API_KEY")

# -----------------------------------------------
# STEP 2: Define your topics
# -----------------------------------------------
TOPICS = [
    "artificial intelligence technology",
    "finance stocks market",
    "cloud computing",
    "cryptocurrency",
    "world news",
    "sports"
]

# -----------------------------------------------
# STEP 3: Fetch news articles from NewsAPI
# -----------------------------------------------
def fetch_news(api_key, topics):
    newsapi = NewsApiClient(api_key=api_key)
    all_articles = []

    for topic in topics:
        response = newsapi.get_everything(
            q=topic,
            language='en',
            sort_by='publishedAt',
            page_size=5
        )
        articles = response.get('articles', [])
        for article in articles:
            if article.get('content') and article.get('title'):
                all_articles.append({
                    'title': article['title'],
                    'content': article['content'],
                    'url': article['url'],
                    'topic': topic
                })

    return all_articles

# -----------------------------------------------
# STEP 4: Split text into smaller overlapping chunks
# -----------------------------------------------
def chunk_text(text, chunk_size=500, overlap=50):
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = ' '.join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap

    return chunks

# -----------------------------------------------
# STEP 5: Set up ChromaDB (our vector database)
# -----------------------------------------------
def setup_vectordb(articles):
    client = chromadb.Client()
    collection = client.get_or_create_collection(name="news_articles")

    for i, article in enumerate(articles):
        full_text = f"{article['title']}. {article['content']}"
        chunks = chunk_text(full_text)

        for j, chunk in enumerate(chunks):
            collection.add(
                documents=[chunk],
                ids=[f"article_{i}_chunk_{j}"],
                metadatas=[{
                    "title": article['title'],
                    "url": article['url'],
                    "topic": article['topic'],
                    "chunk": j
                }]
            )

    return collection

# -----------------------------------------------
# STEP 6: Search the vector DB for relevant chunks
# -----------------------------------------------
def search_news(collection, query):
    results = collection.query(
        query_texts=[query],
        n_results=5
    )

    relevant_text = ' '.join(results['documents'][0])
    sources = list(set([
        meta['title'] for meta in results['metadatas'][0]
    ]))

    return relevant_text, sources

# -----------------------------------------------
# STEP 7: Ask Ollama a question using the context
# -----------------------------------------------
def ask_question(collection, question):
    context, sources = search_news(collection, question)

    response = ollama.chat(
        model='llama3.1:8b',
        messages=[
            {
                'role': 'user',
                'content': f'''Use the following news articles to answer the question.

News Content:
{context}

Question: {question}

Answer clearly and concisely based only on the news content provided.'''
            }
        ]
    )

    return response['message']['content'], sources

# -----------------------------------------------
# STEP 8: Streamlit UI
# -----------------------------------------------

# Set the page title and icon
st.set_page_config(page_title="News Chatbot", page_icon="📰")

# App title and description
st.title("📰 News Digest Chatbot")
st.write("Ask me anything about the latest news in AI, finance, cloud, crypto, sports, and more!")

# Load news into ChromaDB only once per session
# st.session_state keeps data alive between interactions
if "collection" not in st.session_state:
    with st.spinner("Fetching latest news... please wait ⏳"):
        articles = fetch_news(NEWS_API_KEY, TOPICS)
        st.session_state.collection = setup_vectordb(articles)
    st.success(f"✅ Loaded {len(articles)} articles!")

# Keep track of chat history so the conversation stays on screen
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display all previous messages in the chat
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# Chat input box at the bottom of the screen
if question := st.chat_input("Ask a question about the news..."):

    # Show the user's question in the chat
    with st.chat_message("user"):
        st.write(question)

    # Save the user's question to chat history
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    # Get the answer from Ollama
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer, sources = ask_question(st.session_state.collection, question)

        # Display the answer
        st.write(answer)

        # Display the sources
        st.markdown("**📰 Sources:**")
        for source in sources:
            st.write(f"- {source}")

    # Save the answer to chat history
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })