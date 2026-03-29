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
# The bot will pull latest news for each topic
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
    # Initialize the NewsAPI client with your key
    newsapi = NewsApiClient(api_key=api_key)
    
    all_articles = []
    
    for topic in topics:
        print(f"📰 Fetching news for: {topic}")
        
        # Fetch the latest articles for each topic
        response = newsapi.get_everything(
            q=topic,           # Search query
            language='en',     # English articles only
            sort_by='publishedAt',  # Latest articles first
            page_size=5        # Get 5 articles per topic
        )
        
        # Extract the articles from the response
        articles = response.get('articles', [])
        
        for article in articles:
            # Only add articles that have content
            if article.get('content') and article.get('title'):
                all_articles.append({
                    'title': article['title'],
                    'content': article['content'],
                    'url': article['url'],
                    'topic': topic
                })
        
        print(f"✅ Found {len(articles)} articles for: {topic}\n")
    
    return all_articles

# -----------------------------------------------
# STEP 4: Split text into smaller overlapping chunks
# This helps ChromaDB find more accurate results
# -----------------------------------------------
def chunk_text(text, chunk_size=500, overlap=50):
    words = text.split()      # Split the text into individual words
    chunks = []               # List to store our chunks
    start = 0                 # Start at the beginning of the text
    
    while start < len(words):
        # Grab a chunk of words based on chunk_size
        end = start + chunk_size
        chunk = ' '.join(words[start:end])
        chunks.append(chunk)
        
        # Move forward but overlap slightly so we don't miss context
        # at the boundary between chunks
        start += chunk_size - overlap
    
    return chunks

# -----------------------------------------------
# STEP 5: Set up ChromaDB (our vector database)
# -----------------------------------------------
def setup_vectordb(articles):
    # Create a local ChromaDB client to store article data
    client = chromadb.Client()
    
    # Create a collection to store our news articles
    collection = client.get_or_create_collection(name="news_articles")
    
    print("Storing articles in database...\n")
    
    for i, article in enumerate(articles):
        # Combine title and content for better search results
        full_text = f"{article['title']}. {article['content']}"
        
        # Split the text into smaller chunks
        chunks = chunk_text(full_text)
        
        # Store each chunk separately in ChromaDB
        for j, chunk in enumerate(chunks):
            collection.add(
                documents=[chunk],                          # One chunk of text
                ids=[f"article_{i}_chunk_{j}"],             # Unique ID for each chunk
                metadatas=[{                                # Store metadata
                    "title": article['title'],
                    "url": article['url'],
                    "topic": article['topic'],
                    "chunk": j
                }]
            )
    
    print(f"✅ Stored {len(articles)} articles in database!\n")
    
    return collection

# -----------------------------------------------
# STEP 6: Search the vector DB for relevant chunks
# -----------------------------------------------
def search_news(collection, query):
    # Search ChromaDB for the most relevant chunks
    results = collection.query(
        query_texts=[query],  # What we're searching for
        n_results=5           # Return top 5 most relevant chunks
    )
    
    # Extract and combine the relevant text chunks
    relevant_text = ' '.join(results['documents'][0])
    
    # Also get the sources so we can show where the info came from
    sources = list(set([
        meta['title'] for meta in results['metadatas'][0]
    ]))
    
    return relevant_text, sources

# -----------------------------------------------
# STEP 7: Ask Ollama a question using the context
# -----------------------------------------------
def ask_question(collection, question):
    # Find the most relevant chunks for the question
    context, sources = search_news(collection, question)
    
    # Send the context + question to Ollama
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
    
    answer = response['message']['content']
    
    # Show the sources at the end of the answer
    print(f"\n🤖 Answer: {answer}")
    print(f"\n📰 Sources: {', '.join(sources)}\n")

# -----------------------------------------------
# MAIN: Fetch news and start Q&A
# -----------------------------------------------
def main():
    print("🌍 Fetching latest news...\n")
    
    # Fetch news articles from NewsAPI
    articles = fetch_news(NEWS_API_KEY, TOPICS)
    
    if not articles:
        print("⚠️ No articles found! Check your API key.")
        return
    
    # Store articles in ChromaDB
    collection = setup_vectordb(articles)
    
    # Let the user know news is ready
    print("✅ News loaded! You can now ask questions.")
    print("Type 'quit' to exit.\n")
    
    while True:
        # Get the user's question
        question = input("Your question: ")
        
        # Exit if the user types quit
        if question.lower() == 'quit':
            print("Goodbye!")
            break
        
        # Get and print the answer
        ask_question(collection, question)
        print("-" * 60)

# Run the program
if __name__ == "__main__":
    main()