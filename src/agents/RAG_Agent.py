from dotenv import load_dotenv
import os
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage, ToolMessage
from operator import add as add_messages
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.tools import tool

load_dotenv()


llm = ChatOpenAI(
    model="openrouter/free",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    temperature=0 # I want to minimize hallucinations, so I set temperature to 0. it  makes the model more deterministic and focused on the most likely response
)

embeddings = OpenAIEmbeddings(
    model="liquid/lfm-2.5-embedding-350m:free",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    check_embedding_ctx_length=False,  # model advertises 512 tokens; splitter already keeps chunks well under
    chunk_size=16,  # send at most 16 texts per request — some OpenRouter free routes choke on larger batches
)

pdf_path = "Stock_Market_Performance_2024.pdf"

if not os.path.exists(pdf_path):
    raise FileNotFoundError(f"The file {pdf_path} does not exist. Please make sure the PDF file is in the correct path.")

pdf_loader = PyPDFLoader(pdf_path) # Load the PDF file

try:
    pages = pdf_loader.load() # Load the documents from the PDF
    print(f"Loaded {len(pages)} pages from the PDF.")
except Exception as e:
    print(f"Error loading PDF: {e}")
    raise

text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150) # Split the documents into chunks (kept safely under the 512-token embedding context)

pages_split = text_splitter.split_documents(pages) # Split the documents into chunks

# Drop any empty/whitespace-only chunks — OpenRouter's embedding endpoint rejects empty input
pages_split = [doc for doc in pages_split if doc.page_content and doc.page_content.strip()]
print(f"After filtering empty chunks: {len(pages_split)} chunks.")

persist_directory = r"C:\Users\ehamz\Desktop\LangGraph_Book\src\agents"
collection_name = "stock_market"

# If our collection does not exist in the directory, we create using the os command
if not os.path.exists(persist_directory):
    os.makedirs(persist_directory)


try:
    # Here we actually create the Chroma vector store and persist it to disk
    vectorstore = Chroma.from_documents(
        documents=pages_split,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_name=collection_name
    )

except Exception as e:
    print(f"Error creating Chroma vector store: {e}")
    raise

# Now we create our retriever
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5} # k is the number of similar documents we want to retrieve
)

@tool
def retriver_tool(query: str) -> str:
    """
    This tool searches and returns the information from the stock market performance 2024 document 
    
    """
    docs = retriever.invoke(query)
    if not docs:
        return "No relevant information found in the document."

    results = []
    for i, doc in enumerate(docs):
        results.append(f"Document {i+1}:\n{doc.page_content}\n")

    return "\n".join(results)

tools = [retriver_tool]

llm = llm.bind_tools(tools)

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

def should_continue(state: AgentState) :
    """Check if the last message contains tool calls"""
    result = state['messages'][-1]
    return hasattr(result, 'tool_calls') and len(result.tool_calls) > 0

system_prompt = """

You are an intelligent AI assistant that can help the user to retrieve information from the stock market performance 2024 document.
use the 'retriver_tool' to search and return the information from the document. If you need to lookup some information, you will call the 'retriver_tool' with the query you want to search for.
Please always cite the specific parts of the documents you use in your answers

"""

tools_dict = {our_tool.name: our_tool for our_tool in tools} # Creating a dictionary of tools for easy access

# LLM Agent function
def call_llm(state: AgentState):
    """Function to call the LLM with the current state"""
    messages = list(state["messages"])
    messages = [SystemMessage(content=system_prompt)] + messages
    message = llm.invoke(messages)
    return {"messages": [message]}

# Retriever Agent function
def take_action(state: AgentState):
    """Executes tool calls from the LLM's response"""
    tool_calls = state['messages'][-1].tool_calls
    results = []
    for t in tool_calls:
        print(f"Calling Tool: {t['name']} with query: {t['args'].get('query', 'No query provided')}")

        if not t['name'] in tools_dict: # Check if the tool name is in the tools dictionary
            print(f"Tool {t['name']} not found in tools_dict. Skipping this tool call.")
            result ="Incorrect tool name. Please check the tool name and try again."
        else:
            result = tools_dict[t['name']].invoke(t['args'].get('query','')) # Call the tool with the provided arguments
            print(f"Result length: {len(str(result))} characters") # Print the length of the result to avoid printing large outputs

        results.append(ToolMessage(tool_call_id=t['id'], name=t['name'], content=str(result)))

    print("Tools execution complete. Back to the model!")
    return {'messages': results}

graph = StateGraph(AgentState)
graph.add_node("llm", call_llm)
graph.add_node("retriever_agent", take_action)    

graph.add_conditional_edges(
    "llm",
    should_continue,
    {True: "retriever_agent", False: END}
)
graph.add_edge("retriever_agent", "llm")
graph.set_entry_point("llm")

rag_agent = graph.compile()

def running_agent():
    print("\n ====== RAG Agent is running! ====\n")

    while True:
        user_input = input("\nWhat is your question?: ")
        if user_input.lower() in ["exit", "quit"]:
            print("Exiting the RAG Agent. Goodbye!")
            break
        messages = [HumanMessage(content=user_input)]

        result = rag_agent.invoke({"messages": messages})

        print("\n ===== RAG Agent Response ====\n")
        print(result["messages"][-1].content)

if __name__ == "__main__":
    running_agent()