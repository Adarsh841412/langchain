from abc import ABC,abstractmethod  


class Runnable(ABC):

    @abstractmethod
    def invoke(input_data):
        pass




import random 
class NakliLLm(Runnable):

    def __init__(self):
        print("LLM created")

    def predict(self,prompt):
        response_list = [
            'Delhi is the capital of India',
            'IPL is a cricket league'
            'Ai stands for artificial intelligence'
        ]    


        return {'response':random.choice(response_list)}
    
    def invoke(self,prompt):
        response_list = [
            'Delhi is the capital of India',
            'IPL is a cricket league'
            'Ai stands for artificial intelligence'
        ]    


        return {'response':random.choice(response_list)}
    






class NakliPromptTemplate(Runnable):
    def __init__(self,template,input_variables):
        self.template = template 
        self.input_variables = input_variables 

    def invoke(self,input_dict):
          return self.template.format(**input_dict)    
    
  

    def format(self,input_dict):
        # print(**input_dict)
        return self.template.format(**input_dict)    
    




template = NakliPromptTemplate(template = "Write a {length} poem about {topic}" , input_variables=['length','topic',])   
prompt = template.format({"topic":"india","length":"short"}) 



class NakliLLmChain:
    def __init__(self,llm,prompt):
        self.llm = llm 
        self.prompt = prompt 

    def run(self,input_dict):
        final_prompt = self.prompt.format(input_dict)
        result = self.llm.predict(final_prompt)  
        return result
    



# * now make one more class that chain two or more class together

class RunnableConnector(Runnable):
    def __init__(self,runnable_list):
        self.runnable_list = runnable_list 

    def invoke(self,input_data):

        for runnable in self.runnable_list:

            input_data = runnable.invoke(input_data)  
        return input_data         



class NakliParser(Runnable):
    def __init__(self):
        pass 

    def invoke(self,input_data):
        return input_data['response']


llm = NakliLLm()
template = NakliPromptTemplate(template = "Write a {length} poem about {topic}" , input_variables=['length','topic'])   
chain = RunnableConnector([template,llm,NakliParser()])

res = chain.invoke({"length":"long","topic":"india"})
print(res)