# RAG-Based Document Question Answering Application

## Project Overview

This project demonstrates a Retrieval-Augmented Generation (RAG) application built using Python, LangChain, Google Gemini, and ChromaDB.

The application retrieves relevant information from a document and uses a Large Language Model (LLM) to generate context-based answers to user questions.

## Technologies Used

- **Python** – Core programming language
- **LangChain** – RAG application development and workflow orchestration
- **Google Gemini 2.5 Flash** – Large Language Model for answer generation
- **Google Gemini Embeddings** – Text embedding generation
- **ChromaDB** – Vector database for storing and retrieving document embeddings
- **RecursiveCharacterTextSplitter** – Document chunking
- **Python-dotenv** – Environment variable management

## How RAG Works

The application follows these steps:

1. **Document Loading:** Loads the source document.
2. **Text Splitting:** Splits the document into smaller chunks.
3. **Embedding Generation:** Converts text chunks into vector embeddings.
4. **Vector Storage:** Stores embeddings in ChromaDB.
5. **Retrieval:** Retrieves relevant chunks based on the user's question.
6. **Answer Generation:** Google Gemini generates an answer using the retrieved context.

## Project Configuration

- Chunk Size: 500
- Chunk Overlap: 50
- Vector Database: ChromaDB
- Embedding Model: Google Gemini Embedding
- LLM: Gemini 2.5 Flash
- Chain Type: RetrievalQA (stuff)

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/MaaliniVadivelan/RAG-Document-Question-Answering.git
```

### 2. Navigate to the Project Folder

```bash
cd RAG-Document-Question-Answering
```

### 3. Install Dependencies

```bash
pip install langchain-text-splitters langchain-community langchain-classic langchain-google-genai chromadb python-dotenv
```

### 4. Configure Google API Key

Create a `.env` file in the project directory.

Add your Google API key:

```env
GOOGLE_API_KEY=your_google_api_key
```

Never upload your API key to GitHub.

### 5. Run the Application

```bash
python RAGdemp.py
```

## Project Structure

```text
RAG-Document-Question-Answering/
│
├── RAGdemp.py
├── .gitignore
└── README.md
```

## Learning Outcomes

- Understanding Retrieval-Augmented Generation (RAG).
- Working with LangChain components.
- Understanding text chunking and embeddings.
- Using ChromaDB as a vector database.
- Integrating Google Gemini with a Python application.

## Author

**Maalini Vadivelan**

GitHub: https://github.com/MaaliniVadivelan
