from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

def get_vectorstore(text):
    # Create the splitter as requested
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=0,
        separators=["\n"],
        keep_separator=True
    )
    
    # Split the text into chunks
    texts = text_splitter.split_text(text)
    
    # Create documents with metadata for each chunk
    documents = []
    char_position = 0
    
    for idx, chunk_text in enumerate(texts):
        # Calculate metadata for this chunk
        chunk_metadata = {
            "chunk_number": idx + 1,  # 1-indexed for readability
            "total_chunks": len(texts),
            "chunk_size": len(chunk_text),
            "start_char": char_position,
            "end_char": char_position + len(chunk_text),
            "chunk_index": idx  # 0-indexed for programmatic use
        }
        
        # Create document with metadata
        doc = Document(page_content=chunk_text, metadata=chunk_metadata)
        documents.append(doc)
        
        # Update character position for next chunk
        char_position += len(chunk_text)
    
    # Initialize embeddings
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # Create vector store from documents with metadata
    vector_db = Chroma.from_documents(documents, embeddings)
    
    return vector_db