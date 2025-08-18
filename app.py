from flask import Flask,render_template,jsonify,request
from src.helper import hugging_face_ebeddings
from langchain_pinecone import PineconeVectorStore
from langchain_groq import ChatGroq
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from src.prompt import *
import os
load_dotenv()

app=Flask(__name__)

API=os.environ.get("API")
GROQ_API_KEY=os.environ.get("GROQ_API_KEY")

os.environ['PINECONE_API_KEY']=API
os.environ['GROQ_API_KEY']=GROQ_API_KEY

embeddings=hugging_face_ebeddings()

index_name = "book-bot"

docsearch=PineconeVectorStore.from_existing_index(
    index_name=index_name,
    embedding=embeddings
)

retriever=docsearch.as_retriever(search_type='similarity',search_kwargs={"k":3})

llm=ChatGroq(
    temperature=1,
    model='llama-3.3-70b-versatile',
    api_key=os.getenv('GROQ_API_KEY')
)

res=ChatPromptTemplate.from_messages(
    [
        ('system',system_prompt),
        ('human','{input}'),
    ]
)

question_answer_chain=create_stuff_documents_chain(llm,res)
rag_chain=create_retrieval_chain(retriever,question_answer_chain)

@app.route("/")
def index():
    return render_template('chat.html')

@app.route("/get",methods=["GET","POST"])
def chat():
    msg=request.form['msg']
    input=msg
    response=rag_chain.invoke({"input":msg})
    return str(response['answer'])


if __name__=='__main__':
    app.run(host="0.0.0.0",port=8080,debug=True)