from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

from src.document_loaders import load_pdf
from src.chunking import chunk_documents
from src.embeddings import get_embeddings_model
from src.vectorstore import create_vectorstore
from src.llm_integration import get_llm

def build_rag_chain(pdf_path: str,use_prompt: bool = True, k: int = 10):

    #1. Load Documents
    documents = load_pdf(pdf_path)

    #2. Chunk Documents
    chunks = chunk_documents(documents)

    #3. Get Embeddings Model
    embeddings = get_embeddings_model()

    #4. Create Vectorstore
    vectorstore = create_vectorstore(chunks, embeddings)

    # 5. Get LLM
    llm = get_llm()

    # 6. Create RetrievalQA Chain
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": k})

    if use_prompt:
        prompt_template = """You are a financial policy assistant. Use the following context to answer the question at the end.
        
        Context:
        {context}
        
        Question:
        {question}
        
        Answer in a concise manner."""
        prompt = PromptTemplate(
            input_variables=["context", "question"],
            template=prompt_template
        )
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            chain_type_kwargs={"prompt": prompt}
        )
    else:
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=retriever
        )
    return qa_chain