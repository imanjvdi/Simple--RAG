Simple-RAG

A Lightweight Retrieval-Augmented Generation (RAG) System Based on Gemini API

Project Overview

Simple-RAG is a lightweight and educational implementation of the Retrieval-Augmented Generation (RAG) architecture built on the Gemini API.
The goal of this project is to demonstrate how to design an intelligent document retrieval and answer generation system that can operate entirely on local environments without GPU dependency.

In this system, textual data such as PDF files are divided into smaller chunks and converted into numerical vectors.
Using the TF-IDF and Nearest Neighbors algorithm with cosine similarity, the most relevant text segments are retrieved and passed to the Gemini language model, which generates the final response.

Key Features

Fully operable in a local CPU-only environment

Uses Gemini API for natural language response generation

Supports both Persian and English texts

No dependency on heavy frameworks such as torch or chroma

Simple, readable, and modular Python code

Easy to extend and maintain

Project Structure

Simple-RAG
app/ → Core application modules
 ingest/ → Data preprocessing and text chunk embedding
 query/ → Query handling and Gemini integration
 store/ → Vector storage and similarity search
data/ → Input documents (PDF files)
rag_store/ → Indexed data (auto-generated)
.env → API key (should be ignored by Git)
requirements.txt → Python dependencies
README.md → Project documentation


Requirements

Python 3.10 or higher

Install dependencies using: pip install -r requirements.txt

Obtain your API key from Google AI Studio 

Create a .env file in the project root and add: GOOGLE_API_KEY=your_api_key_here

How to Run

Create and activate a virtual environment
python -m venv .venv
..venv\Scripts\Activate.ps1

Index PDF files
python -m app.ingest.ingest --input ./data --persist ./rag_store --chunk-size 700 --overlap 120

Ask questions and generate answers
python -m app.query.ask --question "Explain the main idea of the paper" --persist ./rag_store --k 5 --llm gemini

Core Idea

This project combines two essential components of modern AI systems:

Retrieval: Using TF-IDF and cosine similarity to retrieve the most relevant text chunks.

Generation: Utilizing Gemini’s large language model to generate coherent and natural responses.

This hybrid approach ensures that generated responses are grounded in actual data rather than relying solely on the model’s internal knowledge.

Results and Discussion

The Simple-RAG project successfully demonstrates that a reliable RAG pipeline can be implemented and executed even in resource-limited local environments.
Its modular and lightweight design makes it ideal for both educational and research-oriented use cases.

Future Improvements

Add a graphical user interface (GUI) using FastAPI or Streamlit

Integrate neural embedding models when GPU is available

Implement an answer evaluation module for performance measurement

Enable multi-document and multi-language support

License

This project is released under the MIT License, allowing free use for learning, research, and personal development.
