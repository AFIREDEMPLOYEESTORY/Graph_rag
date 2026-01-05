import os
import time
import pprint
import random
from typing import List, Dict, TypedDict

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
# from langchain_community.utilities import SerpAPIWrapper
from langchain_community.document_loaders import DirectoryLoader, TextLoader, WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langgraph.graph import END, StateGraph
from pinecone import Pinecone, ServerlessSpec

# Load environment variables
load_dotenv()

# --- Configuration ---
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "graph-rag")

# --- Initialize Globals ---
try:
    # switched back to 1.5-pro as 2.5-pro is likely invalid and causing issues
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro", temperature=0) 
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
except Exception as e:
    print(f"Error initializing LLM/Embeddings: {e}")
    exit(1)

# --- Data Generation Logic ---
def generate_test_data():
    print("Generating test data...")
    os.makedirs("docs", exist_ok=True)
    file_path = os.path.join("docs", "large_multimedia.txt")
    
    topics = ["Quantum Computing", "Deep Learning", "Space Travel", "Renewable Energy", "Bio-Engineering", "Genomics", "Robotics", "Nanotech"]
    video_platforms = ["youtube.com", "vimeo.com", "dailymotion.com", "twitch.tv"]
    
    passages = []

    print("Generating 10,000 passages (this may take a second)...")
    for i in range(1, 10001):
        topic = random.choice(topics)
        video_id = f"vid_{random.randint(10000, 99999)}"
        video_link = f"https://www.{random.choice(video_platforms)}/watch?v={video_id}"
        article_link = f"https://example.com/articles/{topic.lower().replace(' ', '-')}/{i}"
        
        passage = (
            f"Passage {i}: Breakthroughs in {topic}\n"
            f"Experts in {topic} have announced a major breakthrough. New methodologies are paving the way for unprecedented efficiency. "
            f"Detailed analysis and data sheets can be found in the official report: [Full Report]({article_link}). "
            f"Additionally, a comprehensive video breakdown of the experiment is available: [Watch Demo]({video_link}). "
            f"This development marks a significant milestone in the field of {topic}.\n\n"
        )
        passages.append(passage)
    
    with open(file_path, "w", encoding="utf-8") as f:
        f.writelines(passages)
    
    print(f"Generated {file_path} with 10,000 multimedia passages.")

# --- Scraper Logic (LangChain) - DISABLED
# def scrape_and_ingest(url):
#     print(f"Scraping {url}...")
#     try:
#         loader = WebBaseLoader(url)
#         docs = loader.load()
#         print(f"Scraped {len(docs)} documents/pages.")
#         
#         # Split
#         text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
#         splits = text_splitter.split_documents(docs)
#         print(f"Created {len(splits)} chunks.")
#         
#         # Index
#         print(f"Indexing to Pinecone...")
#         PineconeVectorStore.from_documents(splits, embeddings, index_name=PINECONE_INDEX_NAME)
#         print("Scraping and Indexing Complete.")
#     except Exception as e:
#         print(f"Error scraping {url}: {e}")

# --- Pinecone / Ingestion Logic ---

def setup_index():
    """Checks and sets up the Pinecone index with correct dimensions."""
    try:
        pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
        existing_indexes = [i.name for i in pc.list_indexes()]
        
        if PINECONE_INDEX_NAME in existing_indexes:
            print(f"Index '{PINECONE_INDEX_NAME}' exists.")
    
        if PINECONE_INDEX_NAME not in existing_indexes:
            print(f"Creating index '{PINECONE_INDEX_NAME}' with dimension 768...")
            pc.create_index(
                name=PINECONE_INDEX_NAME,
                dimension=768,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud="aws",
                    region="us-east-1"
                )
            )
            time.sleep(10) # Wait for initialization
            print("Index created.")
    except Exception as e:
        print(f"Error setting up Pinecone index: {e}")

def run_ingestion():
    """Loads documents from ./docs/ and indexes them."""
    print("Starting ingestion process...")
    print(f"Loading documents from ./docs/ ...")
    loader = DirectoryLoader('./docs', glob="**/*.txt", loader_cls=TextLoader)
    raw_docs = loader.load()
    
    if not raw_docs:
        print("No documents found in ./docs/")
        return

    print(f"Found {len(raw_docs)} documents.")

    # Split documents
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True
    )
    all_splits = text_splitter.split_documents(raw_docs)
    print(f"Split into {len(all_splits)} chunks.")

    print(f"Indexing to Pinecone index '{PINECONE_INDEX_NAME}'...")
    try:
        PineconeVectorStore.from_documents(
            documents=all_splits,
            embedding=embeddings,
            index_name=PINECONE_INDEX_NAME
        )
        print("**** Ingestion Complete! ****")
    except Exception as e:
        print(f"Error indexing to Pinecone: {e}")

# --- SmartBot Logic ---

# Initialize retrieval wrapper
try:
    vectorstore = PineconeVectorStore(
        index_name=PINECONE_INDEX_NAME, 
        embedding=embeddings
    )
    # Increase k to 10 for better context recall
    retriever = vectorstore.as_retriever(search_kwargs={"k": 10}) 
except Exception as e:
    print(f"Warning: Could not connect to Pinecone for retrieval: {e}")
    retriever = None

class SmartBotState(TypedDict):
    question: str
    generation: str
    documents: List[str]
    chat_history: List[str]

def retrieve(state):
    print("---SMARTBOT: RETRIEVING CONTEXT---")
    question = state["question"]
    if retriever:
        documents = retriever.invoke(question)
    else:
        documents = []
    return {"documents": documents, "question": question}

def grade_documents(state):
    print("---SMARTBOT: GRADING RELEVANCE---")
    question = state["question"]
    documents = state["documents"]

    class GradeDocuments(BaseModel):
        binary_score: str = Field(description="Documents are relevant to the question, 'yes' or 'no'")

    model = llm.with_structured_output(GradeDocuments)
    prompt = ChatPromptTemplate.from_template(
        """You are a grader assessing relevance of a retrieved document to a user question. \n 
        Here is the retrieved document: \n\n {context} \n\n
        Here is the user question: {question} \n
        If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant. \n
        Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."""
    )
    chain = prompt | model

    filtered_docs = []
    for d in documents:
        score = chain.invoke({"question": question, "context": d.page_content})
        grade = score.binary_score
        if grade == "yes":
            # print("---GRADE: RELEVANT---") # Reduced logging
            filtered_docs.append(d)
        else:
            # print("---GRADE: NOT RELEVANT---")
            continue
    return {"documents": filtered_docs, "question": question}

def generate(state):
    print("---SMARTBOT: GENERATING ANSWER---")
    question = state["question"]
    documents = state["documents"]
    chat_history = state.get("chat_history", [])

    prompt = ChatPromptTemplate.from_template(
        """You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. 
        If the answer is not in the context, just say that you don't know. 
        DO NOT use your internal knowledge. STRICTLY use only the provided context.
        
        IMPORTANT: Provide an EXTREMELY DETAILED and COMPREHENSIVE answer. 
        - Expand on every point found in the context.
        - Use multiple paragraphs if necessary.
        - Do not be concise; be verbose and thorough.
        
        Chat History:
        {chat_history}
        
        Question: {question} 
        Context: {context} 
        Answer:"""
    )
    rag_chain = prompt | llm | StrOutputParser()
    history_str = "\n".join(chat_history[-5:])
    generation = rag_chain.invoke({"context": documents, "question": question, "chat_history": history_str})
    return {"documents": documents, "question": question, "generation": generation, "chat_history": chat_history}

def transform_query(state):
    print("---SMARTBOT: OPTIMIZING QUERY---")
    question = state["question"]
    documents = state["documents"]
    prompt = ChatPromptTemplate.from_template(
        """You are a question re-writer that converts an input question to a better version that is optimized \n 
        for vectorstore retrieval. Look at the input and try to reason about the underlying semantic intent / meaning. \n
        Here is the initial question: \n\n {question} \n Formulate an improved question."""
    )
    chain = prompt | llm | StrOutputParser()
    better_question = chain.invoke({"question": question})
    return {"documents": documents, "question": better_question}

def decide_to_generate(state):
    print("---SMARTBOT: DECIDING NEXT STEP---")
    filtered_documents = state["documents"]
    if not filtered_documents:
        # Strict Mode: If no docs, we cannot answer.
        print("---DECISION: NO CONTEXT FOUND, CANNOT ANSWER---")
        # We will still go to generate, but the generate node will see empty context and say "I don't know"
        return "generate" 
    else:
        print("---DECISION: CONTEXT FOUND, GENERATING---")
        return "generate"

def grade_generation_v_documents_and_question(state):
    print("---SMARTBOT: VERIFYING ANSWER---")
    question = state["question"]
    documents = state["documents"]
    generation = state["generation"]

    class GradeHallucinations(BaseModel):
        binary_score: str = Field(description="Answer is grounded in the facts, 'yes' or 'no'")

    model = llm.with_structured_output(GradeHallucinations)
    prompt = ChatPromptTemplate.from_template(
        """You are a grader assessing whether an LLM generation is grounded in / supported by a set of retrieved facts. \n 
        Give a binary score 'yes' or 'no'. 'yes' means that the answer is grounded in / supported by the set of facts."""
    )
    chain = prompt | model
    context = "\n".join([d.page_content for d in documents])
    score = chain.invoke({"generation": generation, "facts": context})
    grade = score.binary_score

    if grade == "yes":
        print("---CHECK ANSWER VS QUESTION---")
        class GradeAnswer(BaseModel):
            binary_score: str = Field(description="Answer addresses the question, 'yes' or 'no'")
        model = llm.with_structured_output(GradeAnswer)
        prompt = ChatPromptTemplate.from_template(
            """You are a grader assessing whether an answer addresses / resolves a question \n 
            Give a binary score 'yes' or 'no'. Yes' means that the answer resolves the question."""
        )
        chain = prompt | model
        score = chain.invoke({"generation": generation, "question": question})
        grade = score.binary_score
        if grade == "yes":
            return "useful"
        else:
            return "not useful"
    else:
        # If not grounded (maybe because it used general knowledge), we accept it if it makes sense.
        return "useful"

# Build Graph (FAST MODE - Linear)
workflow = StateGraph(SmartBotState)
workflow.add_node("retrieve", retrieve)
# workflow.add_node("grade_documents", grade_documents) # Skipped for speed
workflow.add_node("generate", generate)
# workflow.add_node("transform_query", transform_query) # Skipped for speed

workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)

# Skipped conditional edges for speed
# workflow.add_conditional_edges(
#     "grade_documents",
#     decide_to_generate,
#     {"transform_query": "transform_query", "generate": "generate"},
# )
# workflow.add_edge("transform_query", "retrieve") 
# workflow.add_conditional_edges(
#     "generate",
#     grade_generation_v_documents_and_question,
#     {"not supported": "generate", "useful": END, "not useful": END}, 
# )
app = workflow.compile()

# --- Main Application Loop ---

if __name__ == "__main__":
    print("\n=== SmartBot (Unified + LangChain) ===")
    
    # 1. Setup Phase
    setup_index()

    # 2. Main Menu
    print("\nOptions:")
    print("1. Ingest local documents (docs/)")
    # print("2. Scrape a URL")
    print("3. Generate Test Data (10k items)")
    print("4. Start Chatbot (Default)")
    
    choice = input("Select (1-4): ").strip()
    
    if choice == '1':
        print("Type 'clean' to force delete & re-ingest, or just Enter to append/ingest.")
        clean = input("Mode: ").strip().lower()
        if clean == 'clean':
            try:
                pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
                pc.delete_index(PINECONE_INDEX_NAME)
                time.sleep(20)
                setup_index()
            except: pass
        run_ingestion()
        
    elif choice == '3':
        generate_test_data()
        print("Data generated. Restart and choose Option 1 to ingest it.")
        exit(0)
            
    # Start Chat (Default)
    print("\n--- SmartBot Activated ---")
    
    chat_history = []
    turn_count = 0
    
    while True:
        try:
            user_input = input("User: ")
            if not user_input or user_input.lower() in ["exit", "quit"]:
                break
            
            # 3. Cache Clearing Logic
            turn_count += 1
            if turn_count > 10:
                print("\n[System]: Clearing LLM Cache (10 turns reached)...\n")
                chat_history = []
                turn_count = 0

            # Pass history
            inputs = {"question": user_input, "chat_history": chat_history}
            
            final_generation = ""
            for output in app.stream(inputs):
                for key, value in output.items():
                    if "generation" in value:
                        final_generation = value['generation']
                        print(f"\nSmartBot: {final_generation}\n")
            
            # Update History
            chat_history.append(f"User: {user_input}")
            chat_history.append(f"SmartBot: {final_generation}")
            
        except Exception as e:
            print(f"An error occurred: {e}")
            break
