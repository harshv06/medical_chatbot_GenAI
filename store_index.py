from src.helper import load_pdf,text_split,hugging_face_ebeddings
from pinecone import Pinecone, ServerlessSpec
from pinecone.grpc import PineconeGRPC
from langchain_pinecone import PineconeVectorStore
from dotenv import load_dotenv
import os
load_dotenv()



API=os.environ.get('API')
os.environ['PINECONE_API_KEY']=API


extracted_data=load_pdf('./data')
split_text=text_split(extracted_data)
embeddings=hugging_face_ebeddings()

pc=Pinecone(api_key=os.environ.get('API'))

index_name = "book-bot"

pc.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(
            cloud='aws',
            region='us-east-1'
        )
    )

from langchain_pinecone import PineconeVectorStore

docsearch=PineconeVectorStore.from_documents(
    documents=split_text,
    index_name=index_name,
    embedding=embeddings
)