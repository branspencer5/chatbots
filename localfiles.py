import ollama
import chromadb
import pypdf
import docx
import io
import os

# -----------------------------------------------
# STEP 1: Define your local file paths here
# Add any files you want to chat with
# -----------------------------------------------
FILES = [
    # Examples:
    # "/Users/spencer/Desktop/resume.pdf"
    "/Users/spencer/Downloads/3930 2025 Spencer Portfolio Template.pdf"
    # "/Users/spencer/Desktop/notes.txt"
]

# -----------------------------------------------
# STEP 2: Extract text from a PDF file
# -----------------------------------------------
def get_pdf_text(filepath):
    # Open the PDF file and read its contents
    with open(filepath, 'rb') as f:
        pdf_reader = pypdf.PdfReader(f)
        
        # Extract text from every page and combine it
        text = ''
        for page in pdf_reader.pages:
            text += page.extract_text()
    
    return text

# -----------------------------------------------
# STEP 3: Extract text from a Word document
# -----------------------------------------------
def get_docx_text(filepath):
    # Open the Word document
    doc = docx.Document(filepath)
    
    # Extract text from every paragraph and combine it
    text = ' '.join([paragraph.text for paragraph in doc.paragraphs])
    
    return text

# -----------------------------------------------
# STEP 4: Extract text from a plain text file
# -----------------------------------------------
def get_txt_text(filepath):
    # Open and read the text file
    with open(filepath, 'r') as f:
        text = f.read()
    
    return text

# -----------------------------------------------
# STEP 5: Auto detect file type and extract text
# -----------------------------------------------
def get_text(filepath):
    # Get the file extension
    ext = os.path.splitext(filepath)[-1].lower()
    
    if ext == '.pdf':
        print(f"📄 Detected PDF: {filepath}")
        return get_pdf_text(filepath)
    elif ext == '.docx':
        print(f"📝 Detected Word Doc: {filepath}")
        return get_docx_text(filepath)
    elif ext == '.txt':
        print(f"📃 Detected Text File: {filepath}")
        return get_txt_text(filepath)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

# -----------------------------------------------
# STEP 6: Split text into smaller overlapping chunks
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
# STEP 7: Set up ChromaDB (our vector database)
# -----------------------------------------------
def setup_vectordb(files):
    # Create a local ChromaDB client to store file data
    client = chromadb.Client()
    
    # Create a collection to store our files
    collection = client.get_or_create_collection(name="local_files")
    
    print("Fetching and storing files...\n")
    
    for i, filepath in enumerate(files):
        # Extract text from the file
        text = get_text(filepath)
        
        # Split the text into smaller chunks
        chunks = chunk_text(text)
        
        print(f"📄 File {i + 1} split into {len(chunks)} chunks")
        
        # Store each chunk separately in ChromaDB
        for j, chunk in enumerate(chunks):
            collection.add(
                documents=[chunk],                          # One chunk of text
                ids=[f"file_{i}_chunk_{j}"],                # Unique ID for each chunk
                metadatas=[{"filepath": filepath, "chunk": j}] # Store filepath and chunk number
            )
        
        print(f"✅ Stored file {i + 1}: {filepath}\n")
    
    return collection

# -----------------------------------------------
# STEP 8: Search the vector DB for relevant chunks
# -----------------------------------------------
def search_files(collection, query):
    # Search ChromaDB for the most relevant chunks
    results = collection.query(
        query_texts=[query],  # What we're searching for
        n_results=5           # Return top 5 most relevant chunks
    )
    
    # Extract and combine the relevant text chunks
    relevant_text = ' '.join(results['documents'][0])
    
    return relevant_text

# -----------------------------------------------
# STEP 9: Ask Ollama a question using the context
# -----------------------------------------------
def ask_question(collection, question):
    # Find the most relevant chunks for the question
    context = search_files(collection, question)
    
    # Send the context + question to Ollama
    response = ollama.chat(
        model='llama3.1:8b',
        messages=[
            {
                'role': 'user',
                'content': f'''Use the following file content to answer the question.
                
Content:
{context}

Question: {question}

Answer clearly and concisely based only on the content provided.'''
            }
        ]
    )
    
    return response['message']['content']

# -----------------------------------------------
# MAIN: Load files and start Q&A
# -----------------------------------------------
def main():
    # Check if any files were added
    if not FILES:
        print("⚠️  No files added! Please add file paths to the FILES list at the top of the script.")
        return
    
    # Load and store all files into the vector database
    collection = setup_vectordb(FILES)
    
    # Let the user know files are ready
    print("\n✅ Files loaded! You can now ask questions.")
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