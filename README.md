# 🤖 SmartBot Enterprise: RAG Chatbot

**SmartBot Enterprise** is a production-grade Retrieval-Augmented Generation (RAG) chatbot designed for high accuracy and premium user experience. It leverages **Google Gemini 1.5 Pro** for reasoning and **Pinecone** for vector storage, orchestrated by **LangGraph**.

![Streamlit UI](https://streamlit.io/images/brand/streamlit-logo-secondary-colormark-darktext.png)

## ✨ Key Features

*   **Strict RAG Mode**: Eliminates hallucinations by strictly answering ONLY from your uploaded documents. If the answer isn't there, it simply says "I don't know."
*   **Fast Linear Workflow**: Optimized "Retrieve → Generate" flow for lightning-fast responses (3-5 seconds).
*   **Premium Enterprise UI**: A custom-styled **Streamlit** interface offering a "Light" or "Dark" high-contrast theme.
*   **Vector Search**: Uses `embedding-001` with Pinecone (768 dimensions) for semantic search.
*   **Chat Memory**: Remembers context from previous turns in the conversation.
*   **Synthetic Data Generation**: Built-in tool to generate 10,000+ mock records for performance testing.

---

## 🛠️ Tech Stack

*   **LLM**: Google Gemini 1.5 Pro
*   **Embeddings**: Google Generative AI Embeddings (`models/embedding-001`)
*   **Vector DB**: Pinecone (Serverless)
*   **Orchestration**: LangChain & LangGraph
*   **Frontend**: Streamlit
*   **Language**: Python 3.10+

---

## 🚀 Installation & Setup

### 1. Clone & Install Dependencies
```bash
# Install required packages
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Create a `.env` file in the root directory and add your API keys:
```ini
GOOGLE_API_KEY=your_google_gemini_key
PINECONE_API_KEY=your_pinecone_key
PINECONE_INDEX_NAME=graph-rag
```

---

## 🏃‍♂️ Usage Guide

### Option A: Premium Web Interface (Recommended)
Run the Streamlit app to launch the web UI.
```bash
streamlit run app.py
```
*   **Chat**: Type your questions in the chat interface.
*   **Ingest**: Use the Sidebar buttons to **Append Data** or do a **Clean Build** (Wipe DB & Re-ingest).
*   **Clear History**: Reset the conversation memory.

### Option B: Terminal CLI
Run the main script directly for testing or headless operation.
```bash
python main.py
```
Select **Option 1** to ingest documents from the `docs/` folder.

---

## 📂 Project Structure

*   **`main.py`**: The "Brain" of the application. Contains the LangGraph definition, Pinecone connection logic, and RAG chains.
*   **`app.py`**: The Streamlit frontend. Handles the UI styling, session state, and user interaction.
*   **`docs/`**: Directory where you put your `.txt` files for ingestion.
*   **`requirements.txt`**: List of Python libraries.

---

## � LangGraph Architecture

The core of SmartBot is built on **LangGraph**, enabling cyclical and adaptive workflows. While currently configured for speed (Linear Mode), the codebase includes nodes for a fully agentic "Self-Correcting" RAG system.

### Graph Nodes
1.  **`retrieve`**: Fetches the top-k relevant chunks from Pinecone.
2.  **`generate`**: Synthesizes the final answer using Gemini 2.5 Pro and the retrieved context.
3.  *(Advanced/Optional)* **`grade_documents`**: Evaluating retrieved docs for relevance.
4.  *(Advanced/Optional)* **`transform_query`**: Re-writing the user's question to improve search results.

### Visual Workflow (Current Fast Mode)
```mermaid
graph LR
    START --> Retrieve
    Retrieve --> Generate
    Generate --> END
```

### Self-Correcting Workflow (Agentic Capabilities)
The codebase also supports a self-correcting logic where the bot can loop back if the documents are irrelevant:
```mermaid
graph TD
    START --> Retrieve
    Retrieve --> Grade_Docs
    Grade_Docs -->|Relevant| Generate
    Grade_Docs -->|Irrelevant| Transform_Query
    Transform_Query --> Retrieve
    Generate --> Hallucination_Check
    Hallucination_Check -->|Pass| END
    Hallucination_Check -->|Fail| Generate
```

---

## �🧠 Logic Flow (Fast Mode)

To ensure speed while maintaining accuracy, the bot uses a optimized linear graph:

1.  **User Input** -> **Retrieve Node** (Pinecone Search)
2.  **Context** -> **Generate Node** (Gemini 1.5 Pro with "Strict" System Prompt)
3.  **Output** -> User

*Note: The system prompt explicitly forbids using internal knowledge to prevent hallucinations about people or facts not present in `docs/`.*
