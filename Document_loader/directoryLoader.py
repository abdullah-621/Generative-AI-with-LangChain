from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

loader = DirectoryLoader(
  path="Book",
  glob='*.pdf',
  loader_cls=PyPDFLoader
)

# docs = loader.load()

# print(docs[9])

docs = loader.lazy_load()

for documents in docs:
  print(documents.metadata)