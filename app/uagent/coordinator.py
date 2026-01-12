"""
Coordinator uAgent: Fetch.ai uAgent wrapper for JobFlow workflow.

This is the "outer shell" that receives user requests via Fetch.ai's Chat Protocol
and orchestrates the internal LangGraph workflow with multi-agent decision-making.

Architecture:
- User (ASI:One) → Coordinator uAgent (Chat Protocol)
- Coordinator → LangGraph Workflow (internal)
- LangGraph → Internal Agents (Fetcher, Quality, Scorer, Advisor)
- Results → User (via Chat Protocol)
"""
import os
import json
import logging
from typing import Dict, Any
from datetime import datetime, timezone
from uuid import uuid4

from uagents import Agent, Context, Model  # type: ignore
from uagents.setup import fund_agent_if_low  # type: ignore
from dotenv import load_dotenv

# Import LangGraph workflow
from app.graph.workflow import run_workflow
from app.graph.state import create_initial_state

load_dotenv()
logger = logging.getLogger(__name__)


# ============================================================================
# Message Models (Simplified Chat Protocol)
# ============================================================================

class ChatMessage(Model):
    """
    Simplified Chat Message for user requests.
    
    In production, you'd use the full Fetch.ai Chat Protocol:
    from uagents_core.contrib.protocols.chat import ChatMessage, ChatAcknowledgement
    
    For Phase 6 local testing, we use a simplified version.
    """
    message_id: str
    timestamp: str
    content: str  # JSON string with job search params


class ChatResponse(Model):
    """Response message with results."""
    request_id: str
    timestamp: str
    content: str  # JSON string with results
    success: bool
    error: str | None = None


# ============================================================================
# Coordinator Agent Creation
# ============================================================================

def create_coordinator_agent(
    name: str = "jobflow-coordinator",
    port: int = 8001,
    seed: str | None = None
) -> Agent:
    """
    Create the Coordinator uAgent.
    
    Args:
        name: Agent name
        port: Port for agent server
        seed: Optional seed for agent identity (for consistent address)
        
    Returns:
        Configured uAgent
    """
    # Create agent
    agent = Agent(
        name=name,
        port=port,
        seed=seed or "jobflow_coordinator_seed_phase6",
        endpoint=[f"http://localhost:{port}/submit"],
    )
    
    logger.info(f"✅ Created Coordinator uAgent: {agent.name} @ {agent.address}")
    
    # Fund agent on testnet (if needed)
    try:
        fund_agent_if_low(str(agent.wallet.address()))
    except Exception as e:
        logger.warning(f"Could not fund agent: {e}")
    
    
    # ========================================================================
    # Message Handlers
    # ========================================================================
    
    @agent.on_event("startup")
    async def on_startup(ctx: Context):
        """Agent startup event."""
        logger.info(f"🚀 Coordinator uAgent started!")
        logger.info(f"   Name: {agent.name}")
        logger.info(f"   Address: {agent.address}")
        logger.info(f"   Port: {port}")
        logger.info(f"   Ready to receive Chat Protocol messages for job search")
    
    
    @agent.on_message(model=ChatMessage)
    async def handle_job_search_request(ctx: Context, sender: str, msg: ChatMessage):
        """
        Handle incoming job search request via Chat Protocol.
        
        Args:
            ctx: Agent context
            sender: Sender address
            msg: ChatMessage with job search parameters
        """
        logger.info(f"📨 Received job search request from {sender[:10]}...")
        
        try:
            # Parse JSON content
            params = json.loads(msg.content)
            
            logger.info(f"   Parameters: {params}")
            
            # Validate required fields
            required = ["target_role", "track", "work_mode", "locations", "top_n"]
            missing = [f for f in required if f not in params]
            if missing:
                error_msg = f"Missing required fields: {missing}"
                logger.error(error_msg)
                
                # Send error response
                await ctx.send(
                    sender,
                    ChatResponse(
                        request_id=msg.message_id,
                        timestamp=datetime.now(timezone.utc).isoformat(),
                        content="",
                        success=False,
                        error=error_msg
                    )
                )
                return
            
            # Create initial state for LangGraph workflow
            initial_state = create_initial_state(
                target_role=params["target_role"],
                track=params["track"],
                work_mode=params["work_mode"],
                locations=params["locations"],
                top_n=params.get("top_n", 5),
                resume_text=params.get("resume_text")
            )
            
            # Run LangGraph workflow (with internal agents)
            logger.info(f"🔄 Running LangGraph workflow with internal agents...")
            final_state = await run_workflow(initial_state)
            
            # Check for errors
            if final_state.get("error"):
                error_msg = final_state["error"]
                logger.error(f"❌ Workflow error: {error_msg}")
                
                await ctx.send(
                    sender,
                    ChatResponse(
                        request_id=msg.message_id,
                        timestamp=datetime.now(timezone.utc).isoformat(),
                        content="",
                        success=False,
                        error=error_msg
                    )
                )
                return
            
            # Assemble response
            response_data = {
                "jobs": final_state["ranked_jobs"],
                "career_insights": final_state.get("career_insights", {}),
                "decision_log": final_state.get("decision_log", []),
                "summary": {
                    "fetched": final_state["fetched_count"],
                    "scraped": final_state["scraped_count"],
                    "shortlisted": final_state["shortlisted_count"],
                    "scored": final_state["scored_count"],
                    "final_results": len(final_state["ranked_jobs"])
                }
            }
            
            logger.info(f"✅ Workflow completed! Returning {len(final_state['ranked_jobs'])} jobs")
            logger.info(f"   Agent decisions logged: {len(final_state.get('decision_log', []))}")
            
            # Send success response
            await ctx.send(
                sender,
                ChatResponse(
                    request_id=msg.message_id,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    content=json.dumps(response_data, indent=2),
                    success=True,
                    error=None
                )
            )
            
        except json.JSONDecodeError as e:
            error_msg = f"Invalid JSON in request: {str(e)}"
            logger.error(error_msg)
            
            await ctx.send(
                sender,
                ChatResponse(
                    request_id=msg.message_id,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    content="",
                    success=False,
                    error=error_msg
                )
            )
            
        except Exception as e:
            error_msg = f"Unexpected error: {str(e)}"
            logger.error(f"❌ {error_msg}", exc_info=True)
            
            await ctx.send(
                sender,
                ChatResponse(
                    request_id=msg.message_id,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    content="",
                    success=False,
                    error=error_msg
                )
            )
    
    
    @agent.on_event("shutdown")
    async def on_shutdown(ctx: Context):
        """Agent shutdown event."""
        logger.info(f"👋 Coordinator uAgent shutting down")
    
    
    return agent


# ============================================================================
# Main Entry Point (for local testing)
# ============================================================================

if __name__ == "__main__":
    """
    Run Coordinator uAgent locally for testing.
    
    Usage:
        python -m app.uagent.coordinator
    """
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Create and run coordinator
    coordinator = create_coordinator_agent(
        name="jobflow-coordinator-local",
        port=8001
    )
    
    logger.info("\n" + "="*60)
    logger.info("JobFlow Coordinator uAgent - Phase 6 (Agentic Edition)")
    logger.info("="*60)
    logger.info(f"Agent Address: {coordinator.address}")
    logger.info(f"Listening on: http://localhost:8001")
    logger.info(f"\nSend Chat Protocol messages to test the workflow!")
    logger.info("="*60 + "\n")
    
    # Run the agent
    coordinator.run()

