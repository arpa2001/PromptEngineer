# PromptEngineer

A two-stage prompt optimization pipeline built with LangChain and Claude. A fast, low-cost model rewrites your prompt to be more compact, then a stronger model answers the rewritten version.

```
Raw prompt
    │
    ▼
Semantic cache ── hit ──► Cached response
    │ miss
    ▼
Stage 1: compression (claude-haiku-4-5-20251001)
    │
    ▼
Stage 2: answer      (claude-sonnet-4-6) ◄── trimmed conversation history
    │
    ▼
Response + token report
```

## Features

- **Prompt compression:** removes filler, condenses context and adds output-length constraints.
- **Semantic cache:** reuses answers for very similar prompts, using Chroma and `all-MiniLM-L6-v2` embeddings. A cache hit makes no API calls.
- **History truncation:** keeps the most recent turns that fit within a token budget.
- **Multi-turn chat:** `OptimizedConversation` stores history for you.
- **Token report:** logs the estimated reduction in prompt size for each call.

## Requirements

- Python 3.10 or newer
- An [Anthropic API key](https://console.anthropic.com/)

## Installation

```bash
git clone https://github.com/arpa2001/PromptEngineer.git
cd PromptEngineer

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
cp .env.example .env            # Windows: copy .env.example .env
```

Add your key to `.env`:

```
ANTHROPIC_API_KEY=your-key-here
```

## Usage

Run the demo, which has a single-prompt example and a three-turn conversation:

```bash
python prompt_optimizer_pipeline.py
```

The first run downloads the embedding model.

### Single prompt

```python
from prompt_optimizer_pipeline import PromptOptimizerPipeline

pipeline = PromptOptimizerPipeline()
optimized, response, report = pipeline.run(
    "Hey! Could you please write code to sort a dict by value, descending?"
)

print(optimized)
print(response)
print(f"{report.token_reduction_pct:.1f}% smaller prompt")
```

### Conversation

```python
from prompt_optimizer_pipeline import PromptOptimizerPipeline, OptimizedConversation

chat = OptimizedConversation(PromptOptimizerPipeline(use_cache=False))
print(chat.chat("What is a Python decorator?"))
print(chat.chat("Show me an example."))
chat.reset()
```

## Configuration

| Parameter | Default | Description |
|---|---|---|
| `use_cache` | `True` | Turns the semantic cache on or off |
| `cache_threshold` | `0.92` | Minimum score for a cache hit (`1 - Chroma distance`) |
| `max_history_tokens` | `3000` | Estimated token budget for conversation history |

To change models, edit `COMPRESSION_MODEL` and `MASTER_MODEL` in `prompt_optimizer_pipeline.py`. The compression instructions are in `COMPRESSION_SYSTEM`.

The cache is saved to `./.cache/chroma`, relative to the directory you run from. Delete that folder to clear it.

## Limitations

- **Savings are not net savings.** The report compares the raw and optimized prompt only. It leaves out the Stage 1 call (including its system prompt) and conversation history. For short prompts, the pipeline can cost more than calling the model directly.
- **Token counts are estimates**, based on about 4 characters per token. The dollar figure assumes $3 per million input tokens.
- **The cache ignores conversation history.** A follow-up such as "Show me an example" could return an answer from an unrelated conversation. Use `use_cache=False` for multi-turn chat.
- **Cache entries never expire.**
- **Compression sees only the current message**, and rewriting can drop details. Check the optimized prompt when accuracy matters.