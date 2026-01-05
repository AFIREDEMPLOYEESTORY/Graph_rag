import streamlit as st
import time
import os
from main import app, setup_index, run_ingestion, PINECONE_INDEX_NAME
from pinecone import Pinecone

# --- Page Config ---
st.set_page_config(
    page_title="SmartBot Enterprise",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom CSS for Premium Look ---
st.markdown("""
<style>
    /* --- Global Elements (Light Theme) --- */
    .stApp {
        background-color: #ffffff; /* Clean White */
        color: #1a1a1a; /* Almost Black for sharp text */
        font-family: 'Inter', sans-serif;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #f8f9fa; /* Light Grey */
        border-right: 1px solid #e0e0e0;
    }
    .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
        color: #1a1a1a !important;
    }

    /* --- Chat Interface --- */
    
    /* 1. Bot Message (Left) */
    .stChatMessage {
        background-color: #f0f2f6; /* Very light grey */
        border: 1px solid #e0e0e0;
        border-radius: 12px;
        box_shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    /* Bot Text */
    .stChatMessage .stMarkdown {
        color: #2c3e50 !important; /* Dark Blue-Grey */
        font-size: 16px !important;
        font-weight: 400;
        line-height: 1.6 !important;
    }
    
    /* 2. User Message (Right) */
    div[data-testid="stChatMessage"]:nth-child(even) {
        background-color: #ffffff;
    }
    .stChatMessage[data-testid="user-message"] {
        background-color: #2962ff !important; /* Premium Electric Blue */
        border: none;
        color: #ffffff !important;
        box_shadow: 0 4px 10px rgba(41, 98, 255, 0.3);
    }
    /* User Text */
    .stChatMessage[data-testid="user-message"] .stMarkdown {
        color: #ffffff !important;
    }
    
    /* --- Inputs and Buttons --- */
    
    /* Text Input Area */
    .stChatInputContainer textarea {
        background-color: #ffffff !important;
        color: #333333 !important;
        border: 2px solid #e0e0e0 !important;
        border-radius: 10px;
        box_shadow: 0 2px 5px rgba(0,0,0,0.05);
    }
    .stChatInputContainer textarea:focus {
        border-color: #2962ff !important;
    }
    
    /* Buttons */
    .stButton button {
        background: #2962ff;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 12px 24px;
        font-weight: 600;
        box_shadow: 0 4px 6px rgba(41, 98, 255, 0.2);
        width: 100%;
    }
    .stButton button:hover {
        background: #0039cb;
        transform: translateY(-1px);
    }
    
    /* Hide Default Header */
    header {visibility: hidden;}
    
</style>
""", unsafe_allow_html=True)

# --- Session State Management ---
if "messages" not in st.session_state:
    st.session_state.messages = []

if "ingestion_status" not in st.session_state:
    st.session_state.ingestion_status = "Ready"

if "chat_history_list" not in st.session_state:
    st.session_state.chat_history_list = [] # For the AI logic memory

# --- Sidebar Controls ---
with st.sidebar:
    st.title("🤖 SmartBot Pro")
    st.markdown("---")
    
    st.subheader("🔮 Knowledge Base")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🔄 Append Data"):
            with st.spinner("Ingesting new data..."):
                try:
                    run_ingestion()
                    st.success("Data Appended!")
                except Exception as e:
                    st.error(f"Error: {e}")

    with col2:
        if st.button("🧹 Clean Build"):
            with st.spinner("Rebuilding Database (Clean)..."):
                try:
                    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
                    try:
                        pc.delete_index(PINECONE_INDEX_NAME)
                    except: pass
                    time.sleep(5)
                    setup_index()
                    run_ingestion()
                    st.success("Database Rebuilt!")
                except Exception as e:
                    st.error(f"Error: {e}")
    
    st.markdown("---")
    st.subheader("⚙️ Settings")
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.session_state.chat_history_list = []
        st.success("Memory Cleared")

# --- Main Interface ---
st.title("SmartBot Professional Interface")
st.markdown("Ask questions about your documents in the knowledge base.")

# Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Input
if prompt := st.chat_input("Type your question here..."):
    # 1. Display User Message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Generate AI Response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        with st.spinner("Analyzing Knowledge Base..."):
            try:
                # Prepare Inputs for LangGraph
                inputs = {
                    "question": prompt, 
                    "chat_history": st.session_state.chat_history_list
                }
                
                # Run the Graph
                final_generation = "I apologize, I could not generate an answer."
                
                # We iterate stream to find the final generation
                for output in app.stream(inputs):
                    for key, value in output.items():
                        if "generation" in value:
                            final_generation = value['generation']
                
                # Display Result
                message_placeholder.markdown(final_generation)
                full_response = final_generation
                
                # Update Memory
                st.session_state.chat_history_list.append(f"User: {prompt}")
                st.session_state.chat_history_list.append(f"SmartBot: {final_generation}")
                
                # Trim Memory (Keep last 10 turns)
                if len(st.session_state.chat_history_list) > 20:
                    st.session_state.chat_history_list = st.session_state.chat_history_list[-20:]

            except Exception as e:
                full_response = f"Error: {str(e)}"
                message_placeholder.error(full_response)
    
    # 3. Append Assistant Message to History
    st.session_state.messages.append({"role": "assistant", "content": full_response})
