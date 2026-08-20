import os
from typing import List, Dict, Any, Optional, Tuple
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage
from core.config import settings


class LLMProviderFactory:
    """Factory and manager for LLM and Embedding providers (OpenAI & Gemini)."""

    @staticmethod
    def get_embeddings(
        provider: Optional[str] = None,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None
    ) -> Tuple[Embeddings, str]:
        """
        Instantiate Embeddings model for the given provider.
        Returns (Embeddings instance, model_name).
        """
        prov = (provider or settings.DEFAULT_PROVIDER).lower()

        if prov == "openai":
            key = api_key or settings.get_effective_openai_key()
            if not key:
                raise ValueError("OpenAI API Key is missing. Set OPENAI_API_KEY in your .env or environment.")
            
            from langchain_openai import OpenAIEmbeddings
            model = model_name or settings.OPENAI_EMBEDDING_MODEL
            return OpenAIEmbeddings(model=model, openai_api_key=key), model

        elif prov in ("gemini", "google"):
            key = api_key or settings.get_effective_gemini_key()
            if not key:
                raise ValueError("Gemini API Key is missing. Set GEMINI_API_KEY (or GEMINI_API) in your .env or environment.")
            
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
            model = model_name or settings.GEMINI_EMBEDDING_MODEL
            return GoogleGenerativeAIEmbeddings(model=model, google_api_key=key), model

        else:
            raise ValueError(f"Unsupported provider '{provider}'. Supported providers: 'openai', 'gemini'.")

    @staticmethod
    def get_chat_model(
        provider: Optional[str] = None,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.2
    ) -> Tuple[BaseChatModel, str]:
        """
        Instantiate Chat LLM for the given provider.
        Returns (BaseChatModel instance, model_name).
        """
        prov = (provider or settings.DEFAULT_PROVIDER).lower()

        if prov == "openai":
            key = api_key or settings.get_effective_openai_key()
            if not key:
                raise ValueError("OpenAI API Key is missing. Set OPENAI_API_KEY in your .env or environment.")
            
            from langchain_openai import ChatOpenAI
            model = model_name or settings.OPENAI_MODEL
            return ChatOpenAI(model=model, api_key=key, temperature=temperature), model

        elif prov in ("gemini", "google"):
            key = api_key or settings.get_effective_gemini_key()
            if not key:
                raise ValueError("Gemini API Key is missing. Set GEMINI_API_KEY (or GEMINI_API) in your .env or environment.")
            
            from langchain_google_genai import ChatGoogleGenerativeAI
            model = model_name or settings.GEMINI_MODEL
            if model.startswith("models/"):
                model = model.replace("models/", "", 1)
            return ChatGoogleGenerativeAI(model=model, google_api_key=key, temperature=temperature), model

        else:
            raise ValueError(f"Unsupported provider '{provider}'. Supported providers: 'openai', 'gemini'.")

    @staticmethod
    def estimate_tokens(text: str, model_name: str = "gpt-4o-mini") -> int:
        """Estimate token count for a given text snippet."""
        try:
            import tiktoken
            encoding = tiktoken.encoding_for_model(model_name)
            return len(encoding.encode(text))
        except Exception:
            # Fallback heuristic: roughly 4 chars per token
            return max(1, len(text) // 4)

    @staticmethod
    def format_qa_prompt(context_chunks: List[str], question: str) -> List[BaseMessage]:
        """Format grounded RAG prompt with system instructions."""
        system_content = (
            "You are xeniusDoc, an expert AI document assistant. "
            "Your task is to answer the user's question accurately and concisely based ONLY on the provided document excerpts. "
            "If the context does not contain the answer, truthfully state that the document does not provide enough information. "
            "Do not make up facts or extrapolate beyond the document contents. "
            "Cite relevant context or section details when helpful."
        )

        joined_context = "\n\n---\n\n".join(
            [f"[Excerpt {i+1}]:\n{chunk}" for i, chunk in enumerate(context_chunks)]
        )

        user_content = (
            f"Context from Document:\n{joined_context}\n\n"
            f"User Question: {question}\n\n"
            f"Answer:"
        )

        return [
            SystemMessage(content=system_content),
            HumanMessage(content=user_content)
        ]
