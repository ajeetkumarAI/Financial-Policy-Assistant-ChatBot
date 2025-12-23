from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
load_dotenv()
import os

def get_embeddings_model(api_key: str):
    embeddings = OpenAIEmbeddings(model="text-embedding-3-large", openai_api_key=os.getenv("OPENAI_API_KEY"))
    return embeddings