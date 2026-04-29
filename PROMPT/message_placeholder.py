from langchain_core.prompts import ChatPromptTemplate ,MessagesPlaceholder 
from langchain_core.messages import SystemMessage,HumanMessage,AIMessage 
# * chat template 

chat_template = ChatPromptTemplate([
    ('system',"You are a helpful customer support agent"),
    MessagesPlaceholder(variable_name='chat_history') ,  # sari chat history is placehodler mai rehegi
    ('human','{query}')
])

# *load chat history 
chat_history = []
with open('chat_history.txt','r') as f:
    chat_history.extend(f.readlines())


# * create prompt 

prompt = chat_template.invoke({'chat_history':chat_history,'query':'Where is my refund'})


# * now this prompt i send to llm 


