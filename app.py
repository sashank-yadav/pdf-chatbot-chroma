import os
import shutil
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

print(f"Pages loaded: {len(documents)}")
print("\nFirst 500 characters:")
print(documents[0].page_content[:500])

# Split PDF
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

texts = text_splitter.split_documents(documents)

print(f"\nChunks created: {len(texts)}")

# Delete old Chroma database
if os.path.exists("chroma_db"):
    shutil.rmtree("chroma_db")

# Embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

# Create Chroma DB
vectorstore = Chroma.from_documents(
    documents=texts,
    embedding=embeddings,
    persist_directory="chroma_db"
)

# Retriever
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 5}
)

# Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    max_output_tokens=2000
)
# QA Chain
qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True
)

print("\nPDF Chatbot Ready!")
print("Type 'exit' to quit.\n")

while True:
    question = input("You: ")

    if question.lower() == "exit":
        break

    result = qa.invoke({"query": question})

    print("\nBot:", result["result"])
    print()