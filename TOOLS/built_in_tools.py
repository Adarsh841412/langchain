# ** DUCK DUCK GO SEARCH 

from langchain_community.tools import DuckDuckGoSearchRun 

search_tool = DuckDuckGoSearchRun() 
results = search_tool.invoke("ipl news of csk yesterday ")
print(results)

print(search_tool.name)
print(search_tool.args)
print(search_tool.description)



# * shell tool 

from langchain_community.tools import ShellTool 

shell_tool = ShellTool() 
results = shell_tool.invoke("ls")
print(results)

