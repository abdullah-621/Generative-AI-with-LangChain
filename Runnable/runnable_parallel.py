from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence, RunnableParallel

import os

os.environ['HF_HOME'] = 'D:/huggingface_cache'

llm = HuggingFacePipeline.from_model_id(
  model_id= 'TinyLlama/TinyLlama-1.1B-Chat-v1.0',
  task='text-generation',
  pipeline_kwargs=dict(
    temperature = .5,
    max_new_tokens=100
  )
)

model = ChatHuggingFace(llm=llm)
parser = StrOutputParser()

prompt1 = PromptTemplate(
  template="Write tweet about {topic}",
  input_variables=['topic']
)
prompt2 = PromptTemplate(
  template="Write linkedIn post about {topic}",
  input_variables=['topic']
)

chain = RunnableParallel({
  "tweet": RunnableSequence(prompt1, model, parser),
  "linkedIn": RunnableSequence(prompt2, model, parser)
})

output = chain.invoke({"topic" : "AI"})

def clean_output(text):
    return text.split("<|assistant|>")[-1].strip()

print("============= Tweet ============= \n ", clean_output(output['tweet']))
print("============= linkedIn Post ============= \n ", clean_output(output['linkedIn']))