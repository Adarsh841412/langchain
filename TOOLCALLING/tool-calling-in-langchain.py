from langchain_core.tools import StructuredTool
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, ToolMessage

load_dotenv()

model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    max_retries=2,
)

class MultiplyInput(BaseModel):
    a: int = Field(..., description="The first number to multiply")
    b: int = Field(..., description="The second number to multiply")

def multiply_func(a: int, b: int) -> int:
    return a * b

multiply_tool = StructuredTool.from_function(
    func=multiply_func,
    name="multiply",
    description="Multiply two numbers",
    args_schema=MultiplyInput
)

query = HumanMessage(content="What is 12 multiplied by 13?")
messages = [query]

llm_with_tools = model.bind_tools([multiply_tool])

result = llm_with_tools.invoke(messages)
# print("Model response:", result)
# print("Tool calls:", result.tool_calls)

# Step 1: extract args
tool_args = result.tool_calls[0]["args"]

# Step 2: execute tool
tool_result = multiply_tool.invoke(tool_args)
# print("Tool result:", tool_result)

# Step 3: create ToolMessage
tool_message = ToolMessage(
    content=str(tool_result),
    tool_call_id=result.tool_calls[0]["id"]
)

# Step 4: continue conversation
messages.append(result)
messages.append(tool_message)

final_result = llm_with_tools.invoke(messages)
print("Final answer:", final_result.content)