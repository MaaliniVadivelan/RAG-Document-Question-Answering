from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma

from langchain_classic.chains import RetrievalQA

import os

# load environment variables from .env file
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
os.environ["GOOGLE_API_KEY"] = api_key



# step 1: document load
print("\nStep 1: Document")
print("-"*50)
document = """ Neural Radiance Fields (NeRF) represent a cutting-edge technique in 3D computer graphics that uses neural networks to generate novel views of complex 3D scenes. 
Unlike traditional graphics pipelines that rely on explicit geometry and texture maps, 
NeRF models learn an implicit volumetric representation of a scene by optimizing a continuous function that maps spatial coordinates and viewing directions to color and volume density. 
This function is parameterized by a multilayer perceptron (MLP),
allowing the scene to be rendered with photorealistic detail and consistent lighting effects.

One of the core innovations in NeRF is the use of volumetric rendering, where a ray is cast from the camera into the scene and sampled at multiple depths. At each sample point,
the network predicts both the color and the density, and the final pixel color is computed as a weighted integration along the ray. This rendering technique enables the capture of complex visual phenomena like soft shadows, 
semi-transparency, and view-dependent reflections, 
which are difficult to model with traditional rasterization approaches."""
print("Document loaded. Length:",len(document), "charcters")
print("\npreview of the document:")
print(document[0:200],"...\n")

# step 2: chunking
print()

textsplitter=RecursiveCharacterTextSplitter(
 chunk_size=500,
 chunk_overlap=50,
 length_function=len,
 separators=["\n\n","\n", "."," "])
# these are chunk parameters passed to chunksplitter library
chunks = textsplitter.split_text(document)
print(f"Document has been split into {len(chunks)} chunks.")
print("\nExample chunks:")
for i, chunk in enumerate(chunks):
    print(f"\nchunk{i+1}:")
    print(chunk)
    print("-"*50)
#chunked every document
#total = 500
#200
#1=1-200
#2=200-400
#3=400-500
#after overlap
total = 500
200
1-1-200
2-150-350
3-300-500
#initilizing embeddings step 4
print("\nstep3:creating Embeddings")
print("_"*50)

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)
print("Google embedding model loaded")
print("Embedding modal loaded:", embeddings.model_name)
print("This model will convert text chunks into numerical vectors")
#step 5: vectordatabase
vectordb = Chroma.from_texts(
texts=chunks,
embedding=embeddings,
persist_directory="./chroma_db" )
# ./ - means present working directory

print("Vector store created with following details:")
print(f"-Number of texts:{len(chunks)}")
print(f"-Embedding dimension: {len(embeddings.embed_query('test'))}")
print(f"-Database location: ./chroma_db")

# similarity search
print("similaritysearch")
query = "What is NeRF?"
results = vectordb.similarity_search(query, k=2)
print(f"Query: {query}")
for i,doc in enumerate(results):
    print(f"\nResult{i+1}:")
    print(doc.page_content)
    print("-"*30)
#initialize up RAG pipeline
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.5
)
#setting jrag pipeline
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vectordb.as_retriever()
)
questions = [
    "What is Neural Radiance Fields (NeRF)?"
]
print("\nAsking questions")
for question in questions:
    print("\nQuestion:", question)
    try:
        answer = qa_chain.invoke({"query":question})
        print("Answer:", answer)
    except Exception as e:
        print("Error getting answer:",str(e))