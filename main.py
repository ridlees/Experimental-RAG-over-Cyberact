import streamlit as st
import requests
import time
from streamlit_tree_select import tree_select
from engine import LegalEngine, build_tree_structure

st.set_page_config(page_title="EU Law Intelligence", layout="wide")

@st.cache_resource
def get_engine():
    eng = LegalEngine()
    eng.load_or_build()
    return eng

engine = get_engine()


@st.cache_data(show_spinner=False)
def get_analysis_data(query):
    res = engine.search(query, top_k=6)
    if not res:
        return None, None

    ctx = "\n\n".join([f"Source: {r['breadcrumb']}\n{r['parent_text']}" for r in res])
    
    prompt = f"""You are a Senior Legal Counsel specializing in EU Cybersecurity Law.
Your task is to provide a COMPREHENSIVE and DETAILED legal analysis based ONLY on the provided context.

Follow these rules strictly:
1. ANALYSIS DEPTH: For every requirement found, explain its legal purpose and how it relates to other parts of the provided context. 
2. CITATION: Cite the specific source for every claim using the [Breadcrumb].
3. STRUCTURE: Use a structured format: 
   - 'Executive Summary' (1 paragraph)
   - 'Detailed Legal Requirements' (the core analysis)
   - 'Definitions & Scope' (relevant terms)
4. EXPLICIT DETAIL: If the context mentions a procedure or a list, you must describe every item in that list in detail.
5. DEFINITIONS: Always include the full verbatim definition of terms like 'High-risk supplier' or 'Essential Entity' if present.
6. NO HALUCINATION: If the information is missing, state 'The provided documentation does not contain information regarding [X].'

First, write a short one paragraph summary with the most important part. TLDR we call it. Then, continue with your full answer.

CONTEXT:
{ctx}

QUESTION: {query}"""
    print(prompt)
    r = requests.post("http://localhost:11434/api/generate", json={
        "model": "llama3.1:8b-instruct-q4_K_M", 
        "prompt": prompt, 
        "stream": False, 
        "options":{
            "num_ctx": 32768,      
            "num_predict": 2048,
            "temperature": 0.2,    
            "num_thread": 8,
            "top_p": 0.9,          
            "repeat_penalty": 1.1 
        }
    })
    
    answer = r.json().get("response")
    return answer, res

with st.sidebar:
    st.header("Control Center")
    app_mode = st.radio("Select Mode", ["Search & Analyze", "Read Mode"])
    
    st.divider()

    if st.sidebar.button("Clear Current Search"):
        if "current_answer" in st.session_state:
            del st.session_state["current_answer"]
            del st.session_state["current_res"]
            del st.session_state["last_query"]
        st.rerun()
    
    if app_mode == "Search & Analyze":
        st.subheader("Document Navigator")
        if 'tree_data' not in st.session_state:
            st.session_state['tree_data'] = build_tree_structure(engine.records)
        nav = tree_select(st.session_state['tree_data'], expand_on_click=True)

if app_mode == "Search & Analyze":
    st.title("EU Legislative Research Engine")
    
    user_query = st.text_input("Search Regulation", key="query_input")

    if user_query:
        if "last_query" not in st.session_state or st.session_state["last_query"] != user_query:
            with st.status("⚖️ Legal Counsel Processing...", expanded=True) as status:
                st.write("Searching vector database...")
                answer, res = get_analysis_data(user_query)
                
                if answer:
                    st.session_state["current_answer"] = answer
                    st.session_state["current_res"] = res
                    st.session_state["last_query"] = user_query
                    status.update(label="Analysis Ready!", state="complete", expanded=False)
                else:
                    status.update(label="No relevant data found.", state="error")

    if "current_answer" in st.session_state:
        answer = st.session_state["current_answer"]
        res = st.session_state["current_res"]
        
        col1, col2 = st.columns([2, 1])
        with col1:
            st.markdown("### Analysis")
            st.write(answer)
        with col2:
            st.markdown("### Verified Sources")
            for r in res:
                with st.expander(f"Ref: {r['breadcrumb']}"):
                    st.write(r['text'])

else: 
    st.title("Full Document Reader")
    doc_list = sorted(list(engine.full_documents.keys()))
    if not doc_list:
        st.warning("No documents found. Please ensure PDFs are in the data folder and indexed.")
    else:
        selected_doc = st.selectbox("Select Document to Read", doc_list)
        
        st.markdown(f"## {selected_doc}")
        with st.container(height=800, border=True):
            content = engine.full_documents[selected_doc]
            st.markdown(content, unsafe_allow_html=True)
