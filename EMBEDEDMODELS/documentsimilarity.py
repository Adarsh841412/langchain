from langchain_huggingface import HuggingFaceEmbeddings 
from dotenv import load_dotenv 
import os 
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np 


load_dotenv() 

api_key = api_key = os.getenv("HUGGING_FACE_API_KEY") 

embeddings = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"token": api_key}
)


documents = [
    "What is the capital of India?",
    "How does machine learning work?",
    "What is vectorization in NLP?",
    "Explain the concept of embeddings.",
    "What is the difference between AI and ML?"
]

query = input("Enter the input\n")

# * step1   we find document embedding 

doc_embedding = embeddings.embed_documents(documents) 


# * step2 we find embedding for query 

query_embedding = embeddings.embed_query(query)


# * now we use cosine similarity to find answer 


scores = cosine_similarity([query_embedding],doc_embedding)[0]  # cosine similarity ke andar jo bhi value pass honge wo 2d list honi cahiye and ye ek similarity scoree return krta hai in the form of 2d list 
index,score = sorted(list(enumerate(scores)),key=lambda x:x[1])[-1]

print(documents[index])
print("similarity score is",score)

