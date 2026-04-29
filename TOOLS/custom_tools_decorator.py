from langchain_core.tools import tool 


# * 

@tool 
def multiply(a,b)->int:
    """ Multiply two numbers """
    return a*b 



res = multiply.invoke({"a":3,"b":5})
# print(multiply.name)
# print(multiply.args)
# print(multiply.description)
# print(res)

# * when you sent this tool to model exactly this will go 
print(multiply.args_schema.model_json_schema())