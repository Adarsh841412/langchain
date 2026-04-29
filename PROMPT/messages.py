from langchain_core.messages import SystemMessage,HumanMessage,AIMessage 
from dotenv import load_dotenv 

load_dotenv()
from langchain_groq import ChatGroq 

model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=2,
    max_retries=2,
    max_tokens=10
    
)

messages = [
    SystemMessage(content = "Your are a helpful assistant"),
    HumanMessage(content= "Tell me about yourserlf")
]

result = model.invoke(messages)
messages.append(result) 
 
print(messages)