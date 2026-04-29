from langchain_core.messages import SystemMessage,HumanMessage,AIMessage 
from langchain_core.prompts import PromptTemplate 
from dotenv import load_dotenv 
from langchain_core.output_parsers import StrOutputParser #(it mostly use with chains )

load_dotenv()
from langchain_groq import ChatGroq 

model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=2,
    max_retries=2,
    
    
)

# * 1 prompt detailed report 



tempelate1 = PromptTemplate(
    template = "write a detailed report on {topic}",
    input_variables=['topic']
)



# * 2 prompt  summary 

template2 = PromptTemplate(
    template = 'write a 5 line summary on following text ./n {text}',
    input_variables=['topic']
)



parser = StrOutputParser() 


chain = tempelate1 | model | parser | template2 | model | parser 

res = chain.invoke({'topic':"blach hole "})
print(res)
