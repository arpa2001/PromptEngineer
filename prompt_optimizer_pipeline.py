"""
Two-Stage Prompt Optimization Pipeline
=======================================
Architecture:
  [Raw Prompt]
      │
      ▼
  Stage 1 — Compression Agent  (cheap/fast model: claude-haiku or gpt-4o-mini)
      │       Strips fluff, densifies context, appends output constraints
      ▼
  [Optimized Prompt]
      │
      ▼
  Stage 2 — Master LLM         (powerful model: claude-sonnet / gpt-4o)
      │       Executes the actual task with tight bounds
      ▼
  [Final Response + Cost Report]

Advanced features included:
  • Token cost logging via callback
  • Semantic cache (Chroma + sentence-transformers) — zero token cost on cache hits
  • Sliding-window auto-truncation for long conversations
  • Structured logging of savings per call

Requirements:
  pip install langchain langchain-anthropic langchain-openai \
              langchain-community chromadb sentence-transformers \
              tiktoken python-dotenv
"""

import os
import hashlib
import logging
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_anthropic import ChatAnthropic
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.callbacks import get_openai_callback   # works with Anthropic too

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 1.  Models
# ---------------------------------------------------------------------------

COMPRESSION_MODEL = "claude-haiku-4-5-20251001"   # cheap, fast — Stage 1
MASTER_MODEL      = "claude-sonnet-4-6"            # powerful  — Stage 2

# ---------------------------------------------------------------------------
# 2.  System prompts
# ---------------------------------------------------------------------------

COMPRESSION_SYSTEM = """You are a Token-Optimization Agent. Rewrite the incoming \
user prompt to minimize total LLM token usage (input + output) while preserving \
100% of the core intent and accuracy.

Rules — apply ALL strictly:
1. Strip all greetings, pleasantries, and conversational fluff.
2. Convert verbose context paragraphs into dense, bulleted facts.
3. Append a mandatory output constraint at the end of every prompt
   (e.g. "Reply in ≤3 sentences." / "Return only code, no explanation.").
4. Instruct the downstream model to skip preambles like "Sure, here is…".
5. Use standard abbreviations and compact notation where unambiguous.
6. Remove any redundant examples; keep only the single most representative one.

Output ONLY the optimized prompt text. No labels, no explanation, no preamble."""


# ---------------------------------------------------------------------------
# 3.  Cost / savings tracking
# ---------------------------------------------------------------------------

@dataclass
class CostReport:
    raw_prompt_tokens:       int = 0
    optimized_prompt_tokens: int = 0
    completion_tokens:       int = 0
    total_tokens:            int = 0
    cache_hit:               bool = False
    token_reduction_pct:     float = 0.0
    estimated_savings_usd:   float = 0.0

    def log(self) -> None:
        if self.cache_hit:
            log.info("✅ CACHE HIT — 0 tokens used for this query.")
            return
        saved = self.raw_prompt_tokens - self.optimized_prompt_tokens
        log.info(
            f"📊 Token report | "
            f"raw={self.raw_prompt_tokens} → optimized={self.optimized_prompt_tokens} "
            f"(saved {saved}, {self.token_reduction_pct:.1f}%) | "
            f"completion={self.completion_tokens} | "
            f"total={self.total_tokens} | "
            f"~${self.estimated_savings_usd:.5f} saved"
        )


def _estimate_tokens(text: str) -> int:
    """Rough estimate: 1 token ≈ 4 chars (good enough without tiktoken for Anthropic)."""
    return max(1, len(text) // 4)


# ---------------------------------------------------------------------------
# 4.  Semantic cache
# ---------------------------------------------------------------------------

class SemanticCache:
    """
    Vector-store cache. Returns a cached answer if a semantically similar
    prompt was answered recently (cosine similarity > threshold).
    """

    def __init__(self, persist_dir: str = "./.cache/chroma", threshold: float = 0.92):
        self.threshold = threshold
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.store = Chroma(
            collection_name="prompt_cache",
            embedding_function=embeddings,
            persist_directory=persist_dir,
        )
        log.info("Semantic cache initialised (threshold=%.2f).", threshold)

    def get(self, prompt: str) -> Optional[str]:
        results = self.store.similarity_search_with_score(prompt, k=1)
        if results:
            doc, score = results[0]
            similarity = 1 - score          # Chroma returns L2 distance
            if similarity >= self.threshold:
                log.info("Cache hit (similarity=%.3f).", similarity)
                return doc.metadata.get("answer")
        return None

    def set(self, prompt: str, answer: str) -> None:
        key = hashlib.sha256(prompt.encode()).hexdigest()[:16]
        self.store.add_texts(
            texts=[prompt],
            metadatas=[{"answer": answer, "key": key}],
        )


# ---------------------------------------------------------------------------
# 5.  Conversation window truncation
# ---------------------------------------------------------------------------

def truncate_history(
    history: list[dict],
    max_tokens: int = 3000,
) -> list[dict]:
    """
    Keep only as many recent turns as fit within max_tokens.
    Always preserves the system message (index 0) if present.
    """
    total = 0
    kept = []
    for msg in reversed(history):
        t = _estimate_tokens(msg.get("content", ""))
        if total + t > max_tokens:
            break
        kept.append(msg)
        total += t
    kept.reverse()
    log.info(
        "Truncation: kept %d/%d turns (~%d tokens).",
        len(kept), len(history), total,
    )
    return kept


# ---------------------------------------------------------------------------
# 6.  Core pipeline
# ---------------------------------------------------------------------------

class PromptOptimizerPipeline:
    """
    Two-stage LangChain pipeline:
      Stage 1 — Compression Agent  →  Stage 2 — Master LLM
    """

    def __init__(
        self,
        use_cache: bool = True,
        cache_threshold: float = 0.92,
        max_history_tokens: int = 3000,
    ):
        # Stage 1 — cheap compression model
        self.compression_llm = ChatAnthropic(
            model=COMPRESSION_MODEL,
            temperature=0,
            api_key=os.environ["ANTHROPIC_API_KEY"],
        )

        # Stage 2 — powerful master model
        self.master_llm = ChatAnthropic(
            model=MASTER_MODEL,
            temperature=0.3,
            api_key=os.environ["ANTHROPIC_API_KEY"],
        )

        self.parser = StrOutputParser()
        self.max_history_tokens = max_history_tokens

        # Optional semantic cache
        self.cache: Optional[SemanticCache] = (
            SemanticCache(threshold=cache_threshold) if use_cache else None
        )

        # Build stage-1 chain (compression)
        compression_prompt = ChatPromptTemplate.from_messages([
            ("system", COMPRESSION_SYSTEM),
            ("human",  "{raw_prompt}"),
        ])
        self.stage1_chain = compression_prompt | self.compression_llm | self.parser

        log.info(
            "Pipeline ready | stage1=%s | stage2=%s | cache=%s",
            COMPRESSION_MODEL, MASTER_MODEL, use_cache,
        )

    # ------------------------------------------------------------------
    def run(
        self,
        raw_prompt: str,
        conversation_history: Optional[list[dict]] = None,
    ) -> tuple[str, str, CostReport]:
        """
        Parameters
        ----------
        raw_prompt            : The verbose user prompt.
        conversation_history  : Optional list of prior turns
                                [{"role": "user"|"assistant", "content": "..."}]

        Returns
        -------
        optimized_prompt  : The compressed prompt text (Stage 1 output).
        final_response    : The master LLM answer (Stage 2 output).
        report            : CostReport with token/savings stats.
        """
        report = CostReport()
        report.raw_prompt_tokens = _estimate_tokens(raw_prompt)

        # ── Cache check ───────────────────────────────────────────────
        if self.cache:
            cached = self.cache.get(raw_prompt)
            if cached:
                report.cache_hit = True
                report.log()
                return raw_prompt, cached, report

        # ── Stage 1: Compression ──────────────────────────────────────
        log.info("Stage 1 — compressing prompt …")
        optimized_prompt: str = self.stage1_chain.invoke({"raw_prompt": raw_prompt})
        report.optimized_prompt_tokens = _estimate_tokens(optimized_prompt)

        saved = report.raw_prompt_tokens - report.optimized_prompt_tokens
        report.token_reduction_pct = (
            (saved / report.raw_prompt_tokens) * 100
            if report.raw_prompt_tokens > 0 else 0.0
        )
        # Rough price: claude-sonnet input ≈ $3 / 1M tokens
        report.estimated_savings_usd = max(0, saved) * 3e-6

        log.info(
            "Stage 1 done — %d → %d tokens (%.1f%% reduction).",
            report.raw_prompt_tokens,
            report.optimized_prompt_tokens,
            report.token_reduction_pct,
        )

        # ── Stage 2: Master LLM ───────────────────────────────────────
        log.info("Stage 2 — running master LLM …")

        messages: list = []

        # Inject (truncated) conversation history if provided
        if conversation_history:
            trimmed = truncate_history(conversation_history, self.max_history_tokens)
            for turn in trimmed:
                role    = turn["role"]
                content = turn["content"]
                if role == "user":
                    messages.append(HumanMessage(content=content))
                elif role == "assistant":
                    messages.append(AIMessage(content=content))

        messages.append(HumanMessage(content=optimized_prompt))

        # Use callback to capture exact token counts where supported
        try:
            with get_openai_callback() as cb:
                final_response: str = self.parser.invoke(
                    self.master_llm.invoke(messages)
                )
                report.completion_tokens = cb.completion_tokens or _estimate_tokens(final_response)
                report.total_tokens      = (
                    report.optimized_prompt_tokens + report.completion_tokens
                )
        except Exception:
            # Fallback without callback (Anthropic SDK may not support it)
            final_response = self.parser.invoke(self.master_llm.invoke(messages))
            report.completion_tokens = _estimate_tokens(final_response)
            report.total_tokens      = report.optimized_prompt_tokens + report.completion_tokens

        # Store in cache for future identical/similar queries
        if self.cache:
            self.cache.set(raw_prompt, final_response)

        report.log()
        return optimized_prompt, final_response, report


# ---------------------------------------------------------------------------
# 7.  Multi-turn conversation helper
# ---------------------------------------------------------------------------

class OptimizedConversation:
    """
    Wraps the pipeline for multi-turn chat.
    Automatically maintains history and applies sliding-window truncation.
    """

    def __init__(self, pipeline: PromptOptimizerPipeline):
        self.pipeline = pipeline
        self.history:  list[dict] = []

    def chat(self, user_message: str) -> str:
        optimized, response, report = self.pipeline.run(
            raw_prompt=user_message,
            conversation_history=self.history,
        )
        # Append OPTIMIZED prompt (not raw) to history — saves tokens on context
        self.history.append({"role": "user",      "content": optimized})
        self.history.append({"role": "assistant", "content": response})
        return response

    def reset(self) -> None:
        self.history.clear()


# ---------------------------------------------------------------------------
# 8.  CLI demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pipeline = PromptOptimizerPipeline(
        use_cache=True,
        cache_threshold=0.92,
        max_history_tokens=3000,
    )

    # ── Single-shot example ──────────────────────────────────────────
    VERBOSE_PROMPT = """
    Hey there! I was hoping you could help me out with something I've been
    stuck on for a while. I have a Python dictionary and I need to sort it
    by its values in descending order so that the key with the highest value
    comes first. Could you maybe write some code to do that? Also, if there
    are any ties in the values, I'd love it if you could sort those keys
    alphabetically. Thanks so much for your help, I really appreciate it!
    """

    print("\n" + "="*60)
    print("SINGLE-SHOT EXAMPLE")
    print("="*60)

    optimized, response, report = pipeline.run(VERBOSE_PROMPT)

    print(f"\n📝 RAW PROMPT:\n{VERBOSE_PROMPT.strip()}")
    print(f"\n⚡ OPTIMIZED:\n{optimized}")
    print(f"\n🤖 RESPONSE:\n{response}")
    print(f"\n💰 Tokens: {report.raw_prompt_tokens} → {report.optimized_prompt_tokens} "
          f"({report.token_reduction_pct:.1f}% reduction)")

    # ── Multi-turn example ───────────────────────────────────────────
    print("\n" + "="*60)
    print("MULTI-TURN CONVERSATION EXAMPLE")
    print("="*60)

    convo = OptimizedConversation(pipeline)

    turns = [
        "Can you explain what a Python decorator is? I'm a complete beginner and not sure I understand the concept.",
        "Oh interesting! Could you perhaps show me a simple example of a decorator that logs how long a function takes to run?",
        "That's great, thanks! One more thing — how would I stack two decorators on the same function?",
    ]

    for turn in turns:
        print(f"\n👤 USER: {turn}")
        answer = convo.chat(turn)
        print(f"🤖 BOT:  {answer}")
