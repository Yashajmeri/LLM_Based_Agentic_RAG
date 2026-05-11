"""Graph builder for LangGraph workflow"""

from langgraph.graph import StateGraph, END
from src.state.rag_state import RAGState
from src.node.nodes import RAGNodes

class GraphBuilder:
    """Builds and manages the LangGraph workflow"""
    
    def __init__(self, retriever, llm):
        """
        Initialize graph builder
        
        Args:
            retriever: Document retriever instance
            llm: Language model instance
        """
        self.nodes = RAGNodes(retriever, llm)
        self.graph = None
    
    def build(self):
        """
        Build the RAG workflow graph
        
        Returns:
            Compiled graph instance
        """
        # Create state graph
        builder = StateGraph(RAGState)

        # Nodes
        builder.add_node("retriever", self.nodes.retrieve_docs)
        builder.add_node("grader",    self.nodes.grade_docs)
        builder.add_node("rewriter",  self.nodes.rewrite_and_retrieve)
        builder.add_node("responder", self.nodes.generate_answer)

        # Entry and linear edges
        builder.set_entry_point("retriever")
        builder.add_edge("retriever", "grader")

        # Conditional branch: relevant → responder, not_relevant → rewriter
        builder.add_conditional_edges(
            "grader",
            lambda state: state.grade,
            {
                "relevant":     "responder",
                "not_relevant": "rewriter",
            },
        )

        # After rewriter always proceed to responder (max 1 retry — no edge back to grader)
        builder.add_edge("rewriter",  "responder")
        builder.add_edge("responder", END)

        # Compile graph
        self.graph = builder.compile()
        return self.graph
    
    def run(self, question: str) -> dict:
        """
        Run the RAG workflow
        
        Args:
            question: User question
            
        Returns:
            Final state with answer
        """
        if self.graph is None:
            self.build()
        
        initial_state = RAGState(question=question)
        return self.graph.invoke(initial_state)