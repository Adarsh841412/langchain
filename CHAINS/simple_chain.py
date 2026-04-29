from langchain_groq import ChatGroq 
from dotenv import load_dotenv 
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv() 



prompt = PromptTemplate(
    template='Generate 5 intresting facts about {topic}',
    
)

model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.2
)

parser = StrOutputParser()   # it will parse str 

# * creation of chain 
chain = prompt | model | parser 
res=chain.invoke({"topic":"cricket"})
# print(res)


# * we can also visualize our chain 

chain.get_graph().print_ascii()