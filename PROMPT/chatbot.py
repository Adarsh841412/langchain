from langchain_groq import ChatGroq 
from langchain_core.prompts import PromptTemplate 
from langchain_core.messages import AIMessage,SystemMessage,HumanMessage 

from dotenv import load_dotenv 
load_dotenv() 

model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=2,
    max_retries=2,
    # max_tokens=10
    
)

chat_history = [
    SystemMessage(content = "you are a helpful ai assistant")
] 

while True:
    user_input = input("You:")
    chat_history.append(HumanMessage(content=user_input))
    if user_input == 'exit':
        break 

    result = model.invoke(chat_history) 
    chat_history.append(AIMessage(content=result.content))
    print("AI",result.content)  

print(chat_history)
