import ollama
import chromadb
from youtube_transcript_api import YouTubeTranscriptApi

# -----------------------------------------------
# STEP 1: Extract the YouTube video ID from a URL
# -----------------------------------------------
def get_video_id(url):
    # YouTube URLs look like: https://www.youtube.com/watch?v=VIDEO_ID
    # We need to extract just the VIDEO_ID part
    if "watch?v=" in url:
        return url.split("watch?v=")[-1].split("&")[0]
    # Handle shortened URLs like: https://youtu.be/VIDEO_ID
    elif "youtu.be/" in url:
        return url.split("youtu.be/")[-1].split("?")[0]
    else:
        raise ValueError("Invalid YouTube URL")

# -----------------------------------------------
# STEP 2: Fetch the transcript from a YouTube video
# -----------------------------------------------
def get_transcript(video_id):
    # Create an instance of the API
    ytt_api = YouTubeTranscriptApi()
    
    # Fetch the transcript using the new method
    fetched_transcript = ytt_api.fetch(video_id)
    
    # Combine all transcript chunks into one string
    text = ' '.join([chunk.text for chunk in fetched_transcript])
    
    return text

# -----------------------------------------------
# STEP 3: Split text into smaller overlapping chunks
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
# STEP 4: Set up ChromaDB (our vector database)
# -----------------------------------------------
def setup_vectordb(urls):
    # Create a local ChromaDB client to store transcript data
    client = chromadb.Client()
    
    # Create a collection to store our transcripts
    collection = client.get_or_create_collection(name="youtube_videos")
    
    print("Fetching and storing transcripts...\n")
    
    for i, url in enumerate(urls):
        # Extract the video ID from the URL
        video_id = get_video_id(url)
        
        # Get the full transcript for the video
        transcript = get_transcript(video_id)
        
        # Split the transcript into smaller chunks
        chunks = chunk_text(transcript)
        
        print(f"📄 Video {i + 1} split into {len(chunks)} chunks")
        
        # Store each chunk separately in ChromaDB
        for j, chunk in enumerate(chunks):
            collection.add(
                documents=[chunk],                      # One chunk of text
                ids=[f"video_{i}_chunk_{j}"],           # Unique ID for each chunk
                metadatas=[{"url": url, "chunk": j}]    # Store URL and chunk number
            )
        
        print(f"✅ Stored transcript {i + 1}: {url}\n")
    
    return collection

# -----------------------------------------------
# STEP 5: Search the vector DB for relevant chunks
# -----------------------------------------------
def search_transcripts(collection, query):
    # Search ChromaDB for the most relevant chunks
    # n_results is higher now since chunks are smaller
    results = collection.query(
        query_texts=[query],  # What we're searching for
        n_results=5           # Return top 5 most relevant chunks
    )
    
    # Extract and combine the relevant text chunks
    relevant_text = ' '.join(results['documents'][0])
    
    return relevant_text

# -----------------------------------------------
# STEP 6: Ask Ollama a question using the context
# -----------------------------------------------
def ask_question(collection, question):
    # Find the most relevant chunks for the question
    context = search_transcripts(collection, question)
    
    # Send the context + question to Ollama
    response = ollama.chat(
        model='llama3.1:8b',
        messages=[
            {
                'role': 'user',
                'content': f'''Use the following YouTube transcript to answer the question.
                
Transcript:
{context}

Question: {question}

Answer clearly and concisely based only on the transcript provided.'''
            }
        ]
    )
    
    return response['message']['content']

# -----------------------------------------------
# STEP 7: Define your YouTube URLs here
# -----------------------------------------------
URLS = [
    "https://www.youtube.com/watch?v=RyU1F6NkxBM", #AWS
    "https://www.youtube.com/watch?v=ZaA0kNm18pE&t=150s", #Cloud concepts
    "https://www.youtube.com/watch?v=si9tjcnxruU&t=2485s" #OCI
]

# -----------------------------------------------
# MAIN: Load transcripts and start Q&A
# -----------------------------------------------
def main():
    # Load and store all transcripts into the vector database
    collection = setup_vectordb(URLS)
    
    # Let the user know transcripts are ready
    print("\n✅ Videos loaded! You can now ask questions.")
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
