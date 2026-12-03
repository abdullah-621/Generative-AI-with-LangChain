from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableLambda, RunnableBranch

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
  template="Write the detail report on {topic}",
  input_variables=['topic']
)
prompt2 = PromptTemplate(
  template="Summarize the following text - {text}",
  input_variables=['text']
)

report_gen_chain = prompt1 | model | parser

branch_chain = RunnableBranch(
  (lambda x: len(x.split()) > 500 , prompt2 | model | parser),
  RunnablePassthrough()
)

final_chain = report_gen_chain | branch_chain

print(final_chain.invoke({"topic":"AI"}))








