import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_community.vectorstores import Chroma

from langchain.chains import RetrievalQA

load_dotenv()

# Load PDF
loader = PyPDFLoader("data/ibep1.pdf")
documents = loader.load()

# Split PDF
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

texts = text_splitter.split_documents(documents)

# Embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

# ChromaDB
vectorstore = Chroma.from_documents(
    texts,
    embeddings,
    persist_directory="chroma_db"
)

# Retriever
retriever = vectorstore.as_retriever()

# Gemini Model
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    max_output_tokens=100
)

# QA Chain
qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever
)

print("\nPDF Chatbot Ready!")
print("Type 'exit' to quit.\n")

while True:
    question = input("You: ")

    if question.lower() == "exit":
        break

    answer = qa.run(question)

    print("\nBot:", answer)
    print()