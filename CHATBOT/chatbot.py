from pydantic import BaseModel,Field
from langchain_core.messages import HumanMessage ,SystemMessage,AIMessage
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from CHATBOT.validations import Movie
from langchain_core.output_parsers import PydanticOutputParser 
from langchain_core.output_parsers import PydanticOutputParser


from CHATBOT.model import model 

parser = PydanticOutputParser(pydantic_object=Movie)

prompt = ChatPromptTemplate([
    ('system', "You are a movie assistant. "
     "Answer only movie-related queries. "
     "If the question is not about movies, reply exactly: "
     "'I can only help with movie-related questions.'\n\n"
     "return only valid json not add anything extra "
     "{format_instructions}"),
     MessagesPlaceholder(variable_name="chat_history"),
     ('human',"{query}")
]
)


chain = prompt | model | parser 

chat_history = []

while True:

    user_input = input("Enter your query realated to movies :")
   
    if user_input == "exit":
        break 
    try :
        res = chain.invoke({"format_instructions":parser.get_format_instructions(),"query":user_input,"chat_history":chat_history})
        chat_history.append(HumanMessage(content=user_input))
        chat_history.append(AIMessage(content=res.model_dump_json()))
        print(res)

    except Exception as e:
        print(e)


print(chat_history)
