from langchain_core.messages import SystemMessage,HumanMessage,AIMessage 
from langchain_core.prompts import PromptTemplate 
from dotenv import load_dotenv 
from langchain_core.output_parsers import StrOutputParser ,JsonOutputParser#(it mostly use with chains )

load_dotenv()
from langchain_groq import ChatGroq 

model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=2,
    max_retries=2,
    
    
)

parser = JsonOutputParser() 

template = PromptTemplate(
    template="Give me the name, age, city of a fictional person \n {format_instructions}",
    input_variables=[],
    partial_variables={'format_instructions': parser.get_format_instructions()}
)


# prompt = template.format()

# result = model.invoke(prompt)

# final_result = parser.parse(result.content)

# print(final_result)


# * we can also use chains 

chain = template | model | parser 

res = chain.invoke({}) 
print(res)


