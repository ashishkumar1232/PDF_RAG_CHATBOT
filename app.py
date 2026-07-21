'''
step 1 - loading the pdf file
step 2 - splitting the documents
step 3 - embedding the documents
step 4 - vectorstore to store
step 4 - chain everything
step 5 - streamlit app to make it

'''


import os
from dotenv import load_dotenv
load_dotenv()
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# loading the models and langchain tracking
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
os.environ['HF_TOKEN']=os.getenv('HF_TOKEN')
os.environ['LANGCHAIN_API_KEY']=os.getenv('LANGCHAIN_API_KEY')
os.environ['LANGCHAIN_TRACING_V2']='true'
os.environ['LANGCHAIN_PROJECT']=os.getenv('LANGCHAIN_PROJECT')

# loading the documents ----> PDF
pdf_load=PyPDFLoader('genai.pdf')
docs=pdf_load.load()
docs


# text splitter
text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
split=text_splitter.split_documents(docs)
split


# Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# loading the llm model
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=groq_api_key,
    temperature=0.5
)


# vectorstore
vectordb = Chroma.from_documents(
    documents=split,
    embedding=embeddings
)

# Convert VectorDB into Retriever
retriever = vectordb.as_retriever(
    search_type="similarity",
    search_kwargs={"k":3}
)

# prompt template
prompt = ChatPromptTemplate.from_template("""
You are a helpful AI assistant.

Answer the user's question only from the provided context.
If the answer is not available in the context, simply say:
"I don't know based on the provided document."

Context:
{context}

Question:
{question}
""")

# Output Parser
output_parser = StrOutputParser()

#Chaining Everything
chain = (
    {
        "context": retriever,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | output_parser
)

# streamlit answer
import streamlit as st

st.set_page_config(
    page_title="PDF Chatbot",
    page_icon="📄",
    layout="wide"
)

st.title("📄 PDF Chatbot")
st.write("Ask any question about your uploaded PDF.")

query = st.chat_input("Ask your question")
if query:
    st.chat_message("user").write(query)

    response = chain.invoke(query)

    st.chat_message("assistant").write(response)