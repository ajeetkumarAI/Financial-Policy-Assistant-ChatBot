from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
load_dotenv()
import os

def get_llm():
    llm = ChatOpenAI(
        model="gpt-5-nano-2025-08-07",    # gpt-4o-2024-08-06 
        temperature=0.0,
        top_p=1,
        max_tokens=1024,
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )
    return llm