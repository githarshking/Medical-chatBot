import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from chatBot.state import AgentState
from chatBot.nodes import (
    extract_medical_profile, retrieve_clinical_data, generate_whatsapp_response,
    triage_classifier_node, emergency_response_node, triage_reasoner_node
)

def route_triage(state: AgentState):
    """
    The Smart Router. Reads the JSON output from Agent 1 and routes traffic.
    """
    route = state.get("triage_classification", {}).get("route", "GENERAL")
    
    if route == "EMERGENCY":
        return "emergency_response"
    elif route == "TRIAGE":
        return "triage_reasoner"
    else:
        # Fan-out: Run RAG and Profile extraction simultaneously
        return ["profile_extractor", "clinical_retriever"]

def build_arogya_mitra_graph():
    """
    Constructs the Optimized 2-Agent Workflow for Arogya Mitra.
    """
    workflow = StateGraph(AgentState)

    # 1. Add all our Nodes
    workflow.add_node("triage_classifier", triage_classifier_node)
    workflow.add_node("emergency_response", emergency_response_node)
    workflow.add_node("triage_reasoner", triage_reasoner_node)
    workflow.add_node("profile_extractor", extract_medical_profile)
    workflow.add_node("clinical_retriever", retrieve_clinical_data)
    workflow.add_node("response_generator", generate_whatsapp_response)

    # 2. Graph Flow: Everyone starts at the Classifier tollbooth
    workflow.add_edge(START, "triage_classifier")

    # 3. The Router (The Fork in the Road)
    workflow.add_conditional_edges(
        "triage_classifier",
        route_triage,
        ["emergency_response", "triage_reasoner", "profile_extractor", "clinical_retriever"]
    )

    # 4. Route Terminations
    workflow.add_edge("emergency_response", END)
    workflow.add_edge("triage_reasoner", END) # In the future, this might loop back to user questions
    
    # 5. RAG General Path merges at the generator
    workflow.add_edge("profile_extractor", "response_generator")
    workflow.add_edge("clinical_retriever", "response_generator")
    workflow.add_edge("response_generator", END)

    # Add Memory
    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)

# --- THE TESTER ---
if __name__ == "__main__":
    app = build_arogya_mitra_graph()
    config = {"configurable": {"thread_id": "919876543210"}}
    
    print("\n🩺 Arogya Mitra: Smart Triage Active!")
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