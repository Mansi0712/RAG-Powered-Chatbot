from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

#loading the document
data = PyPDFLoader('Airport Capacity.pdf')
pdf = data.load()
print(len(pdf))

# Split into chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = text_splitter.split_documents(pdf)

#creation of vectore store for storage of data 
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

vectorstore = Chroma.from_documents(
    documents=splits,
    collection_name="example_collection",
    embedding=embeddings,
    persist_directory="./chroma_db",  # Where to save data locally, remove if not necessary
)

#retrieval of stored data to answer the query

retriever = vectorstore.as_retriever(
    search_type = "mmr",
    search_kwargs = {
        "k" : 4,
        "fetch_k":10,
        "lambda_mult" :0.5
    }
)

#initialization of model
llm = init_chat_model("google_genai:gemini-2.5-flash-lite")

#prompt template 
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an AI assistant.

Use ONLY the provided pdf to answer the question.

If there is any quesion which answer is not present in the context,
say: "I could not find the answer in the document. and if there is any appreciation for your answers then you should behave like normal ai agent."
"""
        ),
        (
            "human",
            """Context:
{context}

Question:
{question}
"""
        )
    ]
)

print("Rag system created ")

print("press 0 to exit ")

while True:
    query = input("You : ")
    if query == "0":
        break 
    
    docs = retriever.invoke(query)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )
    
    final_prompt = prompt.invoke({
        "context" :context,
        "question": query
    })
    
    response = llm.invoke(final_prompt)

    print(f"\n AI: {response.content}")

