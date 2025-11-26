import os
from dotenv import load_dotenv

load_dotenv()
import chainlit as cl
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from pypdf import PdfReader
from emb import get_vectorstore

# API Key configuration
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

if not OPENROUTER_API_KEY:
    raise ValueError("OPENROUTER_API_KEY environment variable is not set. Please set it to use the application.")

@cl.on_chat_start
async def on_chat_start():
    files = None
    
    # Wait for the user to upload a PDF file
    while files == None:
        files = await cl.AskFileMessage(
            content="Please upload a PDF file to begin!",
            accept=["application/pdf"],
            max_size_mb=20,
            timeout=180,
        ).send()

    file = files[0]
    
    msg = cl.Message(content=f"Processing `{file.name}`...")
    await msg.send()

    # Read the PDF file
    reader = PdfReader(file.path)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
        
    # Create vector store using the refactored emb.py
    vector_db = await cl.make_async(get_vectorstore)(text)
    
    # Create a retriever
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})
    
    # Store the retriever in the user session
    cl.user_session.set("retriever", retriever)
    
    msg.content = f"Processing `{file.name}` done. You can now ask questions!"
    await msg.update()

@cl.on_message
async def main(message: cl.Message):
    try:
        print(f"Received message: {message.content}")
        retriever = cl.user_session.get("retriever")
        
        if not retriever:
            await cl.Message(content="Please upload a PDF file first.").send()
            return

        # Retrieve context with metadata
        print("Retrieving documents...")
        docs = await cl.make_async(retriever.invoke)(message.content)
        print(f"Retrieved {len(docs)} documents")
        
        # Build context and extract metadata
        context_parts = []
        chunk_info = []
        
        for doc in docs:
            context_parts.append(doc.page_content)
            # Extract metadata if available
            metadata = doc.metadata
            if metadata:
                chunk_info.append(
                    f"Chunk {metadata.get('chunk_number', 'N/A')}/{metadata.get('total_chunks', 'N/A')} "
                    f"(chars {metadata.get('start_char', 'N/A')}-{metadata.get('end_char', 'N/A')}, "
                    f"size: {metadata.get('chunk_size', 'N/A')})"
                )
        
        context = "\n\n".join(context_parts)
        print(f"Context length: {len(context)}")
        print(f"Using chunks: {', '.join(chunk_info)}")
        
        # Initialize LLM
        llm = ChatOpenAI(
            model="openai/gpt-oss-20b:free",
            api_key=OPENROUTER_API_KEY,
            base_url="https://openrouter.ai/api/v1",
            temperature=0.7,
            streaming=True
        )
        
        # Construct system message with improved prompt
        system_prompt = f"""You are a helpful assistant that answers questions based STRICTLY on the provided PDF document context.

CONTEXT FROM PDF:
{context}

INSTRUCTIONS:
0. read the context above and answer the question based on it do summarize and analyze the context if someone ask about rate the pdf or its content or some thing like this use our openrouter api to rate the pdf or its content or to do such similar things
1. Answer questions ONLY using information from the context above
2. If the question cannot be answered using the context, politely respond: "I cannot answer this question as it's not covered in the uploaded PDF. Please ask questions related to the document content."
3. Provide concise, direct answers without mentioning phrases like "according to the document" or "the context states"
4. If you're unsure or the context is ambiguous, say so clearly
5. Never make up information or use knowledge outside the provided context

Remember: Stay strictly within the PDF content. Do not answer general knowledge questions."""
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=message.content)
        ]
        
        msg = cl.Message(content="")
        
        # Stream response
        print("Starting LLM stream...")
        async for chunk in llm.astream(messages):
            print(f"Chunk received: {chunk.content}")
            await msg.stream_token(chunk.content)
        
        print("LLM stream finished")
        await msg.send()
    except Exception as e:
        print(f"Error: {e}")
        await cl.Message(content=f"An error occurred: {str(e)}").send()