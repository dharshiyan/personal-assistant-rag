
from dataclasses import asdict
from pathlib import Path

from app.preprocessing.text_cleaner import normalize_text
from app.preprocessing.tokenizer import tokenize

from app.query_understanding.query_router import QueryRouter

from app.retrieval.retriever import HybridRetriever
from app.retrieval.context_selector import ContextSelector

from app.answer_generation.answer_pipeline import AnswerPipeline

from app.handlers.system_utility import SystemUtility

from app.conversation.context_manager import ConversationContextManager
from app.conversation.reference_resolver import ReferenceResolver

from app.handlers.personal_info_handler import PersonalInfoHandler
from app.memory.personal_memory import PersonalMemory
from app.actions.task_store import TaskStore
from app.handlers.action_handler import ActionHandler

class PersonalAssistantPipeline:

    RULE_BASED_RESPONSES = {
        "GREETING": "Hello! How can I help you today?",
        "SMALL_TALK": "I'm doing well! What would you like help with?",
    }

    ROUTE_MESSAGES = {
        # "PERSONAL_RAG": (
        #     "Personal knowledge retrieval is not implemented yet."
        # ),
        # "ACTION_HANDLER": (
        #     "Action handling is not implemented yet."
        # ),
        "FALLBACK": (
            "I'm not sure how to handle that request. "
            "Could you rephrase it?"
        ),
    }

    def __init__(
        self,
        index_path: str | Path = "data/indexes/hybrid_index.joblib",
        router=None,
        retriever=None,
        context_selector=None,
        answer_pipeline=None,
        retrieval_top_k: int = 10,
        conversation_context=None,
        reference_resolver=None,
        conversation_db_path: str | Path | None = None,
        conversation_id: str = "default",
        personal_info_handler=None,
        personal_memory_db_path: str | Path = "data/personal_memory.db",
        action_handler=None,
    ):
        if (
            not isinstance(retrieval_top_k, int)
            or isinstance(retrieval_top_k, bool)
            or retrieval_top_k < 1
        ):
            raise ValueError("retrieval_top_k must be a positive integer")

        self.router = router if router is not None else QueryRouter()

        self.index_path = Path(index_path)
        self.retriever = retriever

        self.context_selector = (
            context_selector
            if context_selector is not None
            else ContextSelector()
        )

        self.answer_pipeline = (
            answer_pipeline
            if answer_pipeline is not None
            else AnswerPipeline()
        )

        # Module 7.2: System Utility
        self.system_utility = SystemUtility()

        # Module 8.1: Personal Info Handler
        self.personal_info_handler = (
            personal_info_handler
            if personal_info_handler is not None
            else PersonalInfoHandler(
                PersonalMemory(personal_memory_db_path)
            )
        )

        self.retrieval_top_k = retrieval_top_k


        # Module 7.3: Conversation Context
        self.conversation_context = (
            conversation_context
            if conversation_context is not None
            else ConversationContextManager(
                db_path=conversation_db_path,
                conversation_id=conversation_id,
            )
        )

        self.reference_resolver = (
            reference_resolver
            if reference_resolver is not None
            else ReferenceResolver()
        )
        # Module 8.2: Action Handler
        self.action_handler = (
            action_handler 
            if action_handler is not None 
            else ActionHandler()
        )

    def _get_retriever(self):
        """Load the retrieval index only when general RAG is needed."""
        if self.retriever is None:
            self.retriever = HybridRetriever(self.index_path)

        return self.retriever

    @staticmethod
    def _base_response(
        original_query: str,
        cleaned_query: str,
        tokens: list,
        analysis,
    ) -> dict:
        return {
            "original_query": original_query,
            "cleaned_query": cleaned_query,
            "tokens": tokens,
            "query_analysis": asdict(analysis),
        }


    def process_query(self, user_query: str) -> dict:
        """Process a query and persist only completed responses once."""

        result = self._process_query(user_query)

        answer = result.get("answer")
        status = result.get("status")

        persistable_statuses = {"success", "fallback"}

        if (
            status in persistable_statuses
            and isinstance(answer, str)
            and answer.strip()
        ):
            self.conversation_context.add_turn(
                user_query,
                answer,
            )

        return result


    def _process_query(self, user_query: str) -> dict:

        if not isinstance(user_query, str):
            raise TypeError("User query must be a string")

        if not user_query.strip():
            raise ValueError("User query cannot be empty")

        # Module 1: Input preprocessing
        cleaned_query = normalize_text(user_query)
        tokens = tokenize(cleaned_query)

        # Module 2: Query understanding and routing
        analysis = self.router.analyze(
            original_query=user_query,
            cleaned_query=cleaned_query,
        )

        response = self._base_response(
            user_query,
            cleaned_query,
            tokens,
            analysis,
        )

        # Module 7.3: Resolve conversation references
        resolved_query = self.reference_resolver.resolve(
            cleaned_query,
            self.conversation_context.get_current_topic(),
        )

        response["resolved_query"] = resolved_query

        route = analysis.route

        # A successfully resolved follow-up should use General RAG.
        if (
            resolved_query != cleaned_query
            and route in ("FALLBACK", "GENERAL_RAG")
        ):
            route = "GENERAL_RAG"


        # Route 1: Rule-based responses
        if route == "RULE_BASED":
            answer = self.RULE_BASED_RESPONSES.get(
                analysis.intent,
                "Hello! How can I help you?",
            )

            response.update({
                "status": "success",
                "answer": answer,
                "has_answer": True,
                "confidence": None,
                "sources": [],
                "retrieval_count": 0,
                "selected_context_count": 0,
            })

            return response

        # Route 2: General knowledge RAG
        if route == "GENERAL_RAG":

            # Module 4: Hybrid retrieval
            retrieval_results = self._get_retriever().search(
                resolved_query,
                top_k=self.retrieval_top_k,
            )

            # Module 5: Context selection
            selected_context = self.context_selector.select(
                resolved_query,
                retrieval_results,
            )

            # Module 6: Answer generation, confidence and sources
            pipeline_result = self.answer_pipeline.generate(
                resolved_query,
                selected_context,
            )

            answer = pipeline_result.answer_result.answer

            response.update({
                "status": "success",
                "answer": answer,
                "has_answer": pipeline_result.answer_result.has_answer,
                "confidence": asdict(
                    pipeline_result.confidence_result
                ),
                "sources": [
                    asdict(source)
                    for source in pipeline_result.sources
                ],
                "retrieval_count": len(retrieval_results),
                "selected_context_count": len(
                    selected_context.chunks
                ),
            })

            

            return response
        
        # Route 3: System Utility
        if route == "SYSTEM_UTILITY":

            answer = self.system_utility.process(cleaned_query)

            response.update({
                "status": "success",
                "answer": answer,
                "has_answer": True,
                "confidence": None,
                "sources": [],
                "retrieval_count": 0,
                "selected_context_count": 0,
            })

            return response
        
        if route == "ACTION_HANDLER":
            action_result = self.action_handler.process(user_query)
        
            response.update({
                "status": action_result["status"],
                "answer": action_result["answer"],
                "has_answer": action_result["has_answer"],
                "confidence": None,
                "sources": [],
                "retrieval_count": 0,
                "selected_context_count": 0,
                "action_operation": action_result["operation"],
                "action_task": action_result["task"],
                "action_tasks": action_result["tasks"],
            })
            return response
        

        # Route 4: Personal Information Handler

        if route == "PERSONAL_RAG":

            personal_result = self.personal_info_handler.process(
                user_query
            )

            personal_operation = personal_result["operation"]

            operation_mapping = {
                "retrieve_all": "profile",
                "retrieve_specific": "retrieved",
            }

            personal_operation = operation_mapping.get(
                personal_operation,
                personal_operation,
            )

            response.update({
                "status": personal_result["status"],
                "answer": personal_result["answer"],
                "has_answer": personal_result["has_answer"],
                "confidence": None,
                "sources": [],
                "retrieval_count": 0,
                "selected_context_count": 0,
                "personal_operation": personal_operation,
                "personal_field": personal_result["field"],
            })

            return response

        # Routes whose dedicated handlers are not built yet
        answer = self.ROUTE_MESSAGES.get(
            route,
            self.ROUTE_MESSAGES["FALLBACK"],
        )

        response.update({
            "status": (
                "fallback" if route == "FALLBACK"
                else "not_implemented"
            ),
            "answer": answer,
            "has_answer": False,
            "confidence": None,
            "sources": [],
            "retrieval_count": 0,
            "selected_context_count": 0,
        })

        return response


if __name__ == "__main__":

    assistant = PersonalAssistantPipeline(
        conversation_db_path="data/conversations.db",
        conversation_id="default",
    )

    print("Personal Assistant")
    print("Type 'exit' to quit.")

    while True:

        query = input("\nYou: ")

        if query.strip().lower() == "exit":
            break

        try:
            result = assistant.process_query(query)

            print("\nAssistant:")
            print(result["answer"])

            if result["sources"]:
                print("\nSources:")

                for source in result["sources"]:
                    print("-", source["filename"])

            if result["confidence"] is not None:
                print(
                    "\nConfidence:",
                    result["confidence"]["confidence_score"],
                )

        except (TypeError, ValueError, FileNotFoundError) as error:
            print(f"Input or configuration error: {error}")
