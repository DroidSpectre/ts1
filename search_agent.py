# search_agent.py
import logging
from typing import Dict, List, Optional, Any, Set
from web_search import TavilySearchEngine
from llm_interface import LLMInterface
from config import MAX_RECURSIVE_SEARCHES, MAX_CONVERSATION_HISTORY

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SearchAgent:
    def __init__(self):
        try:
            self.search_engine = TavilySearchEngine()
            self.llm = LLMInterface()
            self.conversation_history: List[Dict[str, str]] = []
            self.used_urls: Set[str] = set()
            logger.info("SearchAgent initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize SearchAgent: {e}")
            raise
    
    def search_and_synthesize(self, question: str, **search_kwargs) -> Dict[str, Any]:
        """
        Main method to perform intelligent search and synthesis
        """
        logger.info(f"Processing question: {question}")
        
        context_parts = []
        search_iterations = []
        current_query = question
        total_credits_used = 0
        
        for iteration in range(MAX_RECURSIVE_SEARCHES):
            logger.info(f"Search iteration {iteration + 1}: {current_query}")
            
            # Perform search
            try:
                search_results = self.search_engine.search(current_query, **search_kwargs)
                
                # Track credits
                depth = search_kwargs.get('search_depth', 'basic')
                credits_used = 2 if depth == 'advanced' else 1
                total_credits_used += credits_used
                
            except Exception as e:
                logger.error(f"Search failed: {e}")
                break
            
            if not search_results.get("results"):
                logger.warning(f"No results for iteration {iteration + 1}")
                break
            
            # Process results and build context
            iteration_context = self._process_search_results(search_results)
            if iteration_context:
                context_parts.append(iteration_context)
                search_iterations.append({
                    "query": current_query,
                    "results_count": len(search_results.get("results", [])),
                    "tavily_answer": search_results.get("answer", ""),
                    "response_time": search_results.get("response_time", 0),
                    "credits_used": credits_used
                })
            
            # Generate initial answer
            full_context = "\n\n".join(context_parts)
            prompt = self.llm.create_search_prompt(question, full_context, self.conversation_history)
            answer = self.llm.generate_response(prompt)
            
            # Assess answer quality
            assessment = self.llm.assess_answer_quality(question, answer, full_context)
            
            logger.info(f"Answer assessment: {assessment}")
            
            # Decide if we need more information
            if not assessment["needs_more_info"] or assessment["completeness"] >= 7:
                logger.info("Answer quality sufficient, stopping search")
                break
            
            if assessment["suggested_query"]:
                current_query = assessment["suggested_query"]
                logger.info(f"Refining search with: {current_query}")
            else:
                logger.info("No refinement suggested, stopping search")
                break
        
        # Generate final response
        final_context = "\n\n".join(context_parts)
        final_prompt = self.llm.create_search_prompt(question, final_context, self.conversation_history)
        final_answer = self.llm.generate_response(final_prompt)
        
        # Update conversation history
        self._update_conversation_history(question, final_answer)
        
        return {
            "question": question,
            "answer": final_answer,
            "context": final_context,
            "search_iterations": search_iterations,
            "sources_used": len(self.used_urls),
            "total_iterations": len(search_iterations),
            "credits_used": total_credits_used
        }
    
    def _process_search_results(self, search_results: Dict[str, Any]) -> str:
        """
        Process and filter search results, avoiding duplicate sources
        """
        context_parts = []
        
        # Add Tavily's generated answer if available
        if search_results.get("answer"):
            context_parts.append(f"Quick Answer: {search_results['answer']}")
        
        # Process individual results
        for result in search_results.get("results", []):
            url = result.get("url", "")
            
            if url in self.used_urls:
                logger.info(f"Skipping duplicate URL: {url}")
                continue
            
            self.used_urls.add(url)
            
            title = result.get("title", "")
            content = self.search_engine.get_page_content(result)
            score = result.get("score", 0)
            
            if content:
                # Limit content length to avoid token overflow
                content_preview = content[:2000] + "..." if len(content) > 2000 else content
                source_info = f"Source: {title} ({url}) [Relevance: {score:.2f}]\nContent: {content_preview}\n"
                context_parts.append(source_info)
        
        return "\n\n".join(context_parts)
    
    def _update_conversation_history(self, question: str, answer: str):
        """
        Update conversation history with size limit
        """
        self.conversation_history.append({"role": "user", "content": question})
        self.conversation_history.append({"role": "assistant", "content": answer})
        
        # Keep only recent history
        if len(self.conversation_history) > MAX_CONVERSATION_HISTORY * 2:
            self.conversation_history = self.conversation_history[-MAX_CONVERSATION_HISTORY * 2:]
    
    def clear_session(self):
        """
        Clear session data for new conversation
        """
        self.conversation_history.clear()
        self.used_urls.clear()
        logger.info("Session cleared")
