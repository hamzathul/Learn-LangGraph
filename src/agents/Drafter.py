import os
from typing import Annotated, Sequence, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage, ChatMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode

load_dotenv()

# This is the global variable to store document content
document_content = ""

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

@tool
def update(content: str) -> str:
    """Updates the document with the provided content"""
    global document_content
    document_content = content
    return f"Document updated with content: {content}"

@tool
def save(filename:str) -> str:
    """Saves the current document content to a file with the given filename

    Args:
        filename (str): name for the text file.
    """

    global document_content

    if not filename.endswith(".txt"):
        filename += ".txt"

    try:
        with open(filename, "w") as file:
            file.write(document_content)
        print(f"Document saved to {filename}")
        return f"Document saved to {filename}"
    except Exception as e:
        print(f"Error saving document: {e}")
        return f"Error saving document: {e}"

tools = [update, save]

model = ChatOpenAI(
    model="openrouter/free",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
).bind_tools(tools)

def our_agent(state: AgentState) -> AgentState:
    system_prompt = SystemMessage(content=f"""
        You are a drafter AI assistant. A helpful writing assistant that can help me draft documents. 
        You are going to help the user to update and save the document.

        - If the user wants to update the document, you will call the 'update' tool with the content they want to add.
        - If the user wants to save and finish the document, you will call the 'save' tool with the filename they want to save it.
        - make sure to always show the content of the current document state after modifications
        - The current document content is: {document_content}

""")

    if not state["messages"]:
        user_input = "I'm ready to help you update a document. What would you like to create?"
        user_message = HumanMessage(content=user_input)
    else:
        user_input = input("\nWhat would you like to do with the document? ")
        print(f"\n USER: {user_input}")
        user_message = HumanMessage(content=user_input)

    all_messages = [system_prompt] + list(state["messages"]) + [user_message]

    response = model.invoke(all_messages)

    print(f"\n AI: {response.content}")
    if hasattr(response, "tool_calls") and response.tool_calls:
        print(f"\n USING TOOLS: {[tc['name'] for tc in response.tool_calls]}")
    return {"messages": list(state["messages"]) + [user_message, response]}

def should_continue(state: AgentState) -> str:
    """Determine if we should continue or end the conversation"""

    messages = state["messages"]
    if not messages:
        return "continue"

    # Check the last message for tool calls
    for message in reversed(messages):
        # ... and check if this is a tool message resulting from save
        if(isinstance(message, ToolMessage) and "saved" in message.content.lower() and "document" in message.content.lower()):
            return "end"

    return "continue"

def print_messages(messages):
    """Function i made to print messages in a more readable format"""
    if not messages:
        return 

    for message in messages[-3:]:
        if(isinstance(message, ToolMessage)):
            print(f"\n TOOL: {message.content}")    


graph = StateGraph(AgentState)
graph.add_node("agent", our_agent)
graph.add_node("tools", ToolNode(tools=tools))

graph.set_entry_point("agent")
graph.add_edge("agent", "tools")
graph.add_conditional_edges("tools", should_continue, {"continue": "agent", "end": END})

app = graph.compile()

def run_document_agent():
    print("\n ==== DRAFTER AGENT ====")
    state = {"messages": []}
    for step in app.stream(state, stream_mode="values"):
        if "messages" in step:
            print_messages(step["messages"])

    print("\n ==== DRAFTER AGENT FINISHED ====")

if __name__ == "__main__":
    run_document_agent()