from langchain_groq import ChatGroq 
from dotenv import load_dotenv 
from langchain_core.prompts import PromptTemplate 
from langchain_core.runnables import RunnableParallel ,RunnableSequence,RunnablePassthrough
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

prompt1 = PromptTemplate(
    template="Write a joke about {topic}",
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template = 'Explain following jokes {text}',
    input_variables=['text']
)


joke_gen_chain = RunnableSequence(prompt1,model,parser)

parallel_chain = RunnableParallel({
    'joke':RunnablePassthrough(),
    'explanation':RunnableSequence(prompt2,model,parser)
    })


final_chain = RunnableSequence(joke_gen_chain,parallel_chain)

res = final_chain.invoke({'topic':"cow"})
print(res)

print(final_chain.get_graph().print_ascii())