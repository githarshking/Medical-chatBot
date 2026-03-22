import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from chatBot.state import AgentState
from chatBot.nodes import (
    extract_medical_profile, retrieve_clinical_data, generate_whatsapp_response,
    triage_classifier_node, emergency_response_node, triage_reasoner_node,
    clinic_finder_node, memory_manager_node, reminder_agent_node, onboarding_node
)

def route_start(state: AgentState):
    """Checks if the user sent a location pin before doing any LLM processing."""
    if state.get("location_data"):
        return "clinic_finder"
    return "triage_classifier"

def route_triage(state: AgentState):
    """
    The Smart Router. Reads the JSON output from Agent 1 and routes traffic.
    """
    route = state.get("triage_classification", {}).get("route", "GENERAL")
    
    if route == "EMERGENCY":
        return "emergency_response"
    elif route == "TRIAGE":
        return "triage_reasoner"
    elif route == "REMINDER":          
        return "reminder_agent"        
    elif route == "ONBOARDING":
        return "onboarding_node"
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
    workflow.add_node("clinic_finder", clinic_finder_node)
    workflow.add_node("reminder_agent", reminder_agent_node)
    workflow.add_node("onboarding_node", onboarding_node)
    workflow.add_node("memory_manager", memory_manager_node)

    # 2. START Routing (Fork at the very beginning)
    workflow.add_conditional_edges(START, route_start)

    # 3. The Router (The Fork in the Road)
    workflow.add_conditional_edges(
        "triage_classifier",
        route_triage,
        ["emergency_response", "triage_reasoner", "profile_extractor", "clinical_retriever", "reminder_agent", "onboarding_node"]
    )

    # 2. RAG Path merges at the generator
    workflow.add_edge("profile_extractor", "response_generator")
    workflow.add_edge("clinical_retriever", "response_generator")

    # 3. EVERYTHING routes to the memory manager before ending!
    workflow.add_edge("response_generator", "memory_manager")
    workflow.add_edge("emergency_response", "memory_manager")
    workflow.add_edge("triage_reasoner", "memory_manager")
    workflow.add_edge("clinic_finder", "memory_manager")
    workflow.add_edge("reminder_agent", "memory_manager")
    workflow.add_edge("onboarding_node", "memory_manager")
    
    # 4. The Manager cleans up, and then ends the graph
    workflow.add_edge("memory_manager", END)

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