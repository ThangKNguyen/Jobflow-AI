"""
BaseDecisionAgent: Common LLM decision-making infrastructure for all internal agents.
"""
import logging
from typing import Dict, Any, Optional
from abc import ABC, abstractmethod


class BaseDecisionAgent(ABC):
    """
    Base class for internal decision-making agents.
    
    Internal agents are NOT full uAgents - they are Python modules that use
    LLMs to make intelligent decisions within the Coordinator's workflow.
    """
    
    def __init__(self, name: str):
        """
        Initialize the agent.
        
        Args:
            name: Agent name (e.g., "fetcher", "quality")
        """
        self.name = name
        self.logger = logging.getLogger(f"agent.{name}")
        self.decision_history: list[Dict[str, Any]] = []
    
    @abstractmethod
    async def decide(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Make an LLM-driven decision based on context.
        
        This is the core method each agent must implement.
        
        Args:
            context: Dictionary with relevant context for decision-making
            
        Returns:
            Dictionary with:
                - decision: str (the decision made)
                - reasoning: str (why this decision was made)
                - confidence: float (0-1)
                - metadata: dict (any additional info)
        """
        pass
    
    def log_decision(self, decision: Dict[str, Any], context: Dict[str, Any]) -> None:
        """
        Log a decision for audit trail and transparency.
        
        Args:
            decision: The decision dict returned by decide()
            context: The context that led to this decision
        """
        entry = {
            "agent": self.name,
            "decision": decision.get("decision"),
            "reasoning": decision.get("reasoning"),
            "confidence": decision.get("confidence"),
            "context_summary": self._summarize_context(context),
        }
        
        self.decision_history.append(entry)
        self.logger.info(
            f"[{self.name.upper()}] Decision: {decision.get('decision')} "
            f"(confidence: {decision.get('confidence', 0):.2f}) "
            f"Reason: {decision.get('reasoning', 'N/A')}"
        )
    
    def _summarize_context(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create a concise summary of context for logging.
        
        Args:
            context: Full context dict
            
        Returns:
            Summarized context (without large text fields)
        """
        summary = {}
        for key, value in context.items():
            if isinstance(value, (str, int, float, bool)):
                if isinstance(value, str) and len(value) > 100:
                    summary[key] = f"{value[:97]}..."
                else:
                    summary[key] = value
            elif isinstance(value, list):
                summary[key] = f"list[{len(value)}]"
            elif isinstance(value, dict):
                summary[key] = f"dict[{len(value)} keys]"
            else:
                summary[key] = str(type(value))
        
        return summary
    
    def get_decision_history(self) -> list[Dict[str, Any]]:
        """
        Get all decisions made by this agent during the current run.
        
        Returns:
            List of decision entries
        """
        return self.decision_history.copy()
    
    def clear_history(self) -> None:
        """Clear decision history (for new run)."""
        self.decision_history = []

