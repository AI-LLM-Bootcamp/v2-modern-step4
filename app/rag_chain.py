import os
from operator import itemgetter
from typing import TypedDict

from dotenv import load_dotenv
from langchain_community.vectorstores.pgvector import PGVector
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()

# Initialize embeddings with the modern model
embeddings = OpenAIEmbeddings(model='text-embedding-3-small')

# Connect to the vector store  
vector_store = PGVector(
    collection_name="collection164",
    connection_string="postgresql+psycopg://postgres@localhost:5432/database164",
    embedding_function=embeddings
)

# Define the prompt template
template = """
Answer given the following context:
{context}

Question: {question}
"""

ANSWER_PROMPT = ChatPromptTemplate.from_template(template)

# Initialize the LLM with modern model  
llm = ChatOpenAI(temperature=0, model='gpt-4o-mini', streaming=True)

# Define input type for the chain
class RagInput(TypedDict):
    question: str

# Create the enhanced RAG chain using RunnableParallel syntax
# This returns both answer and source documents (no StrOutputParser)
final_chain = (
    RunnableParallel(
        context=(itemgetter("question") | vector_store.as_retriever()),
        question=itemgetter("question")
    ) |
    RunnableParallel(
        answer=(ANSWER_PROMPT | llm),
        docs=itemgetter("context")
    )
).with_types(input_type=RagInput)