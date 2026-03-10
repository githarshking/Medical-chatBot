import sys
import os
from typing import Literal

# Ensure Python can find our custom folders
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from chatBot.state import AgentState
from chatBot.nodes import extract_medical_profile, retrieve_clinical_data, generate_whatsapp_response

# --- THE CORRECTED ROUTER ---
def route_intent(state: AgentState):
    """
    Returns a list of the exact nodes to execute next.
    Returning two nodes will run them simultaneously in parallel!
    """
    last_msg = state["messages"][-1].content.lower()
    personal_keywords = ["i have", "my condition", "diagnosed", "taking", "i am", "my sugar"]
    
    if any(k in last_msg for k in personal_keywords):
        print("🧭 ROUTER: Personal info detected. Triggering Extractor + Retriever.")
        # Fan-out: Run both of these nodes at the exact same time
        return ["profile_extractor", "clinical_retriever"]
        
    print("🧭 ROUTER: General question detected. Bypassing Memory Extractor.")
    # Single path: Just run the database search
    return ["clinical_retriever"]

def build_arogya_mitra_graph():
    """
    Constructs the Agentic Workflow for Arogya Mitra.
    """
    workflow = StateGraph(AgentState)

    # 1. Add our Nodes
    workflow.add_node("profile_extractor", extract_medical_profile)
    workflow.add_node("clinical_retriever", retrieve_clinical_data)
    workflow.add_node("response_generator", generate_whatsapp_response)

    # 2. Add Conditional Edges (The Fork in the Road)
    # By omitting the dictionary, LangGraph dynamically routes to whatever list the function returns!
    workflow.add_conditional_edges(
        START,
        route_intent
    )

    # 3. Both flows eventually meet at the Generator to write the reply
    workflow.add_edge("profile_extractor", "response_generator")
    workflow.add_edge("clinical_retriever", "response_generator")
    workflow.add_edge("response_generator", END)

    # 4. Add Memory
    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)

# --- THE TESTER ---
if __name__ == "__main__":
    app = build_arogya_mitra_graph()
    config = {"configurable": {"thread_id": "919876543210"}}
    
    print("\n🩺 Arogya Mitra: Advanced Routing Active!")
    print("Type 'exit' to quit.\n")
    
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            break
            
        for output in app.stream(
            {"messages": [("user", user_input)], "user_id": "919876543210"},
            config=config,
            stream_mode="values"
        ):
            if "messages" in output:
                last_msg = output["messages"][-1]
                if hasattr(last_msg, "content") and last_msg.type == "ai":
                    print(f"\nAI: {last_msg.content}\n")