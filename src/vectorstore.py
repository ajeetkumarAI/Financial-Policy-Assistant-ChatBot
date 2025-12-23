from langchain_community.vectorstores import Chroma

def create_vectorstore(chunks, embeddings, persist_directory="./chroma_db"):
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    return vectorstore