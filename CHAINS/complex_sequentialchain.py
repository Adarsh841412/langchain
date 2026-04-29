from langchain_groq import ChatGroq 
from dotenv import load_dotenv 
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


load_dotenv() 

prompt1  = PromptTemplate(
    template="Generate a detailed report on {topic}",
    input_variables=['topic']  # input_variables = wo placeholders (variables) jo tum template me use karte ho
)

prompt2 = PromptTemplate(
    template="Generate a five pointer summay from following {text}",
    input_variables=['text']
)


parser = StrOutputParser() 


model = ChatGroq(
    model="llama-3.1-8b-instant"

)


chain = prompt1 | model | parser | prompt2 | model | parser 

result = chain.invoke({"topic":'Unemployment in india'})
print(result)

chain.get_graph().print_ascii()
