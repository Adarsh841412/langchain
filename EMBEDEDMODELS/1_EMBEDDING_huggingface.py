from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv 
import os 
load_dotenv() 
api_key = os.getenv("HUGGING_FACE_API_KEY")
os.environ["HUGGING_FACE_API_KEY"]=os.getenv("HUGGING_FACE_API_KEY")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"token": api_key}
    
)

text = "India is a beautiful country"


docuemnts = [
    "Delhi is the capital of india",
    "Kolkata is the capital of west bengal",
    "Paris is the capital of france"
]

# vector = embeddings.embed_query(text)

# print(len(vector))      # vector size
# print(vector[:5])       # first 5 values


res =  embeddings.embed_documents(docuemnts)
print(str(res))