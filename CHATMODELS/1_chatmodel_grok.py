from langchain_groq import ChatGroq
from dotenv import load_dotenv 
load_dotenv() 
import os 
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

# * this is how we make chat models 

model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=2,
    max_retries=2,
    max_tokens=10
    
)

result = model.invoke("Write five line poem on crikcet?")
print(result.content)