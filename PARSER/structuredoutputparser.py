from langchain_core.messages import SystemMessage,HumanMessage,AIMessage 
from langchain_core.prompts import PromptTemplate 
from dotenv import load_dotenv 
from langchain.output_parsers import ResponseSchema, StructuredOutputParser

load_dotenv()
from langchain_groq import ChatGroq 



schema =[
    ResponseSchema(name='fact_1',description='Fact 1 about the topic'),
    ResponseSchema(name='fact_2',description='Fact 2 about the topic'),
    ResponseSchema(name='fact_3',description='Fact 3 about the topic'),  
]


parser = StructuredOutputParser() 


model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=2,
    max_retries=2,
    
    
)


template = PromptTemplate(
    template='Give 3 fact about {topic} \n {format_instruction}',
    input_variables=['topic'],
    partial_variables={"format_instructions":parser.get_format_instructions()}
)

prompt = template.format() 

res = model.invoke(prompt)

final_result  = parser.parse(res)
print(final_result)