from langchain_groq import ChatGroq 
from dotenv import load_dotenv 
from langchain_core.prompts import PromptTemplate 
from langchain_core.runnables import RunnableParallel ,RunnableSequence
from langchain_core.output_parsers import StrOutputParser

load_dotenv() 

prompt1 = PromptTemplate(
    template="create tweet of {topic}",
    input_variables=["topic"]
)

prompt2 = PromptTemplate(
    template="create an linkedin post over {topic}",
    input_variables=["topic"]
)

model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=2,
    max_retries=2,
    # max_tokens=10
    
)

parser = StrOutputParser() 

parallel_chain = RunnableParallel({
    'tweet':RunnableSequence(prompt1,model,parser),
    'linkedin':RunnableSequence(prompt2,model,parser)
})


result = parallel_chain.invoke({'topic':'AI'})
print(result)