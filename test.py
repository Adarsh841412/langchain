class Person:
    def __init__(self,name):
        self.name = name 


p1 = Person("aadrsh")

def class_format(person):
    if isinstance(person,Person):
        return "all good "



import json 

with open('file.json','a') as f:
    json.dump(p1,f,default=class_format)

