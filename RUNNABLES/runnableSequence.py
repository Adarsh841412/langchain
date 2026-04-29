from langchain_groq import ChatGroq 
from dotenv import load_dotenv 
load_dotenv() 
from langchain_core.prompts import PromptTemplate 
from langchain_core.output_parsers import StrOutputParser 
from langchain_core.runnables import RunnableSequence



prompt  = PromptTemplate(
    template="Write a joke about {topic}",
    input_variables=["topic"]
)

model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=2,
    max_retries=2,
    # max_tokens=10
    
)

parser = StrOutputParser() 

# * sequencailaparser 
chain = RunnableSequence(prompt,model,parser)

res = chain.invoke({"topic":"cat"})
print(res)

