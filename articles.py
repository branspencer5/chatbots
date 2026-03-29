import requests
from bs4 import BeautifulSoup
import ollama
import chromadb
import pypdf
import io

# -----------------------------------------------
# STEP 1: Define your article URLs
# (Can be webpages or direct PDF links)
# -----------------------------------------------
URLS = [
    "https://www.investopedia.com/terms/t/technicalanalysis.asp",
    "https://img1.wsimg.com/blobby/go/dd49d1c8-e894-4cca-92f0-951458fa8eb8/downloads/%5BMcAllen%5DCharting%20and%20Technical%20Analysis(rasab.pdf?ver=1640301181814",
    "https://www.babson.edu/media/babson/assets/cutler-center/Introduciton-to-Technical-Analysis.pdf",
    "https://www.oanda.com/us-en/learn/technical-analysis/introduction-to-technical-analysis/",
    "https://trendspider.com/learning-center/technical-analysis-strategies/",
    "https://dfi.wa.gov/financial-education/information/basics-investing-stocks",
    "https://www.investopedia.com/articles/basics/06/invest1000.asp",
    "https://www.investopedia.com/terms/f/fundamentalanalysis.asp",
    "https://www.oanda.com/us-en/learn/fundamental-analysis/introduction-to-fundamental-analysis/"
]

# -----------------------------------------------
# STEP 2: Detect if a URL is a PDF or webpage
# -----------------------------------------------
def is_pdf(url):
    # Check if the URL ends with .pdf or contains .pdf in the path
    return '.pdf' in url.lower()

# -----------------------------------------------
# STEP 3: Extract text from a PDF URL
# -----------------------------------------------
def get_pdf_text(url):
    # Download the PDF file as raw bytes
    response = requests.get(url)
    
    # Load the PDF from memory (no need to save it to disk)
    pdf_reader = pypdf.PdfReader(io.BytesIO(response.content))
    
    # Extract text from every page and combine it
    text = ''
    for page in pdf_reader.pages:
        text += page.extract_text()
    
    return text
    
# -----------------------------------------------
# STEP 4: Extract text from a webpage URL
# -----------------------------------------------
def get_webpage_text(url):
    # Send a request to the URL and get the page content
    response = requests.get(url)
    
    # Parse the HTML content of the page
    soup = BeautifulSoup(response.text, 'html.parser')
    
    # Find all paragraph tags <p> — this is where article text usually lives
    paragraphs = soup.find_all('p')
    
    # Join all paragraphs into one big string of text
    text = ' '.join([p.get_text() for p in paragraphs])
    
    return text

# -----------------------------------------------
# STEP 5: Auto-detect URL type and extract text
# -----------------------------------------------
def get_text(url):
    if is_pdf(url):
        # Handle as PDF
        print(f"📄 Detected PDF: {url}")
        return get_pdf_text(url)
    else:
        # Handle as webpage
        print(f"🌐 Detected Webpage: {url}")
        return get_webpage_text(url)

# -----------------------------------------------
# STEP 6: Set up ChromaDB (our vector database)
# -----------------------------------------------
def setup_vectordb(urls):
    # Create a local ChromaDB client to store article data
    client = chromadb.Client()
    
    # Create a collection (like a table) to store our articles
    collection = client.get_or_create_collection(name="articles")
    
    print("Fetching and storing articles...\n")
    
    for i, url in enumerate(urls):
        # Fetch the text using the auto-detect function
        text = get_text(url)
        
        # Store the article in ChromaDB with a unique ID
        collection.add(
            documents=[text],        # The actual text content
            ids=[f"article_{i}"],    # Unique ID for each article
            metadatas=[{"url": url}] # Store the URL as metadata
        )
        print(f"✅ Stored source {i + 1}: {url}\n")
    
    return collection

# -----------------------------------------------
# STEP 7: Search the vector DB for relevant text
# -----------------------------------------------
def search_articles(collection, query):
    # Search ChromaDB for the most relevant content
    results = collection.query(
        query_texts=[query],  # What we're searching for
        n_results=2           # Return top 2 most relevant results
    )
    
    # Extract and combine the relevant text chunks
    relevant_text = ' '.join(results['documents'][0])
    
    return relevant_text

# -----------------------------------------------
# STEP 8: Ask Ollama a question using the context
# -----------------------------------------------
def ask_question(collection, question):
    # Find the most relevant text for the question
    context = search_articles(collection, question)
    
    # Send the context + question to Ollama
    response = ollama.chat(
        model='llama3.1:8b',
        messages=[
            {
                'role': 'user',
                'content': f'''Use the following content to answer the question.
                
Content:
{context}

Question: {question}

Answer clearly and concisely based only on the content provided.'''
            }
        ]
    )
    
    return response['message']['content']

# -----------------------------------------------
# MAIN: Load articles and start Q&A
# -----------------------------------------------
def main():
    # Load and store all articles into the vector database
    collection = setup_vectordb(URLS)
    
    # Let the user know articles are ready
    print("\n✅ All sources loaded! You can now ask questions.")
    print("Type 'quit' to exit.\n")
    
    while True:
        # Get the user's question
        question = input("Your question: ")
        
        # Exit if the user types quit
        if question.lower() == 'quit':
            print("Goodbye!")
            break
        
        # Get and print the answer
        answer = ask_question(collection, question)
        print(f"\n🤖 Answer: {answer}\n")
        print("-" * 60)

# Run the program
if __name__ == "__main__":
    main()