***

# DocQuery-AI

AI-Powered PDF Question Answering System

## Features

- Upload PDF documents to extract and analyze content  
- Perform text chunking and embedding for efficient context retrieval  
- Use vector database search with Chroma for relevant document chunks  
- Generate AI-based answers strictly grounded in the uploaded document content  
- Interactive chat interface built with Chainlit for real-time question answering  

## Requirements

- Python 3.8 or above  
- An OpenRouter API key (available at https://openrouter.ai)  

## Installation

1. Clone the repository:  
   `git clone https://github.com/amitshivhare7879/DocQuery-AI.git`  
   `cd DocQuery-AI`

2. (Optional) Create and activate a virtual environment:  
   - On Windows:  
     ```
     python -m venv venv
     venv\Scripts\activate
     ```
   - On macOS/Linux:  
     ```
     python3 -m venv venv
     source venv/bin/activate
     ```

3. Install dependencies:  
   `pip install -r requirements.txt`

4. Create a `.env` file in the project root and add your OpenRouter API key:  
   `OPENROUTER_API_KEY=your_api_key_here`

## Running the Application

Run the app using:  
`python app.py`

Open the Chainlit interface URL shown in the console, upload a PDF, and start asking questions based on the document.

## Notes

- Only PDF files are supported.  
- Answers are generated solely from the content of the uploaded PDF.  
- Ensure your OpenRouter API key is active and has access rights.

## License

This project is licensed under the MIT License.

***

Let me know if you want this in Markdown or any other format!