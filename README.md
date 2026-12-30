# Sliding Window, Summary and Token Budget Management

## Week 5 – Day 3 – Second Half – Task 1

A Python-based LLM conversation-memory system implementing **token-aware sliding-window memory, automatic conversation summarisation, important-fact preservation, and token-budget validation**.

The project demonstrates how an LLM application can maintain useful context across longer conversations while keeping requests within configured token budgets.

---

## 1. Project Overview

Large Language Models (LLMs) have limited context windows. Sending an entire conversation history with every request increases token consumption and can eventually exceed the model's context limit.

This project addresses that challenge using three main techniques:

1. **Sliding window:** Keeps the system prompt, an optional conversation summary, and the newest complete conversation turns that fit the history budget.
2. **Conversation summarisation:** Summarises older conversation messages when the history exceeds the configured 2,000-token threshold.
3. **Token-budget management:** Checks system, history, context, output, and total token usage before LLM requests.

The main application runs a 20-turn conversation and verifies that important information from the beginning of the conversation survives summarisation.

## 2. Assignment Requirements

The implementation covers the following requirements:

- Preserve the system prompt when applying the sliding window.
- Retain recent complete conversation turns within the history token budget.
- Summarise older messages when conversation history exceeds 2,000 tokens.
- Configure system, history, context, and output token budgets.
- Check token usage before normal LLM requests and summarisation requests.
- Run a 20-turn conversation and display token counts before and after trimming.
- Preserve and verify important early facts, including a user's name and an order ID.
- Avoid duplicate summary messages.
- Handle oversized summaries and oversized latest turns safely.
- Handle empty or unsuccessful summarisation responses without silently discarding original conversation history.
- Roll back conversation state if a chat attempt fails.
- Verify the implementation with automated tests.

## 3. Project Structure

```text
Week5_Day3_SecondHalf-Task--1-Sliding-Window-Summary-and-Budget/
│
├── conversation/
│   ├── __init__.py
│   ├── config.py
│   ├── token_counter.py
│   ├── budget_manager.py
│   ├── llm_client.py
│   └── memory_manager.py
│
├── tests/
│   ├── __init__.py
│   ├── test_sliding_window.py
│   ├── test_summarization.py
│   └── test_budget.py
│
├── main.py
├── quick_verify.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

### File Responsibilities

| File | Responsibility |
|---|---|
| `conversation/config.py` | System prompt, provider settings, and token-budget configuration |
| `conversation/token_counter.py` | Token estimation for text and messages |
| `conversation/budget_manager.py` | Validation of configured token budgets |
| `conversation/llm_client.py` | LLM connection, chat requests, and summary requests |
| `conversation/memory_manager.py` | Conversation state, important facts, summarisation, and sliding window |
| `main.py` | Runs the 20-turn conversation |
| `quick_verify.py` | Exercises memory-management logic using a FakeLLM |
| `tests/test_budget.py` | Token-budget tests |
| `tests/test_sliding_window.py` | Sliding-window tests |
| `tests/test_summarization.py` | Summary, important-fact, and failure-handling tests |
| `.env.example` | Example environment configuration |
| `.gitignore` | Excludes local environment and generated files from Git |

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.14.10 | Main programming language used in the recorded test environment |
| Ollama | Local LLM execution |
| Qwen 2.5 1.5B | Local language model |
| OpenAI Python SDK | OpenAI-compatible API communication |
| tiktoken | Token estimation |
| pytest | Automated testing |
| python-dotenv | Environment-variable management |

## 5. Installation and Setup

### Step 1: Clone the repository

```powershell
git clone https://github.com/kalyanasundar66/Week5_Day3_SecondHalf-Task--1-Sliding-Window-Summary-and-Budget.git
```

Navigate into the project:

```powershell
cd Week5_Day3_SecondHalf-Task--1-Sliding-Window-Summary-and-Budget
```

### Step 2: Create and activate a virtual environment

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

### Step 3: Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Configure environment variables

Create a local `.env` file using `.env.example` as a reference.

Example:

```env
LLM_PROVIDER=ollama

OLLAMA_BASE_URL=http://localhost:11434/v1
OLLAMA_MODEL=qwen2.5:1.5b

GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

Use the variable names and supported provider options expected by your local `conversation/config.py` and `conversation/llm_client.py`.

**Security:** Do not commit your real `.env` file, API keys, or other credentials to GitHub. Ollama does not require a Groq API key when running locally.

### Step 5: Install and start Ollama

Install Ollama if it is not already installed. Pull the model:

```powershell
ollama pull qwen2.5:1.5b
```

Check installed models:

```powershell
ollama list
```

Start the Ollama server if it is not already running:

```powershell
ollama serve
```

If Ollama is already running in the background, do not start a second server instance.

## 6. Token-Budget Configuration

The configured budgets are:

| Component | Budget |
|---|---:|
| System prompt | 500 tokens |
| Conversation history | 3,000 tokens |
| Context | 2,000 tokens |
| Output | 1,000 tokens |
| **Total configured budget** | **6,500 tokens** |

Additional memory settings:

```python
SUMMARY_THRESHOLD = 2000
MAX_RECENT_TURNS = 5
SUMMARY_TARGET_TOKENS = 1000
```

- `SUMMARY_THRESHOLD` is the history-token threshold that triggers summarisation.
- `MAX_RECENT_TURNS` is the maximum number of recent complete turns considered for retention.
- `SUMMARY_TARGET_TOKENS` is the requested summary output-token limit.

**Token-counting limitation:** The project uses `tiktoken` to estimate token usage. These estimates may differ from the native tokenizer used by Qwen/Ollama. They are useful for consistent application-side budgeting, but should not be presented as exact provider-reported token counts.

## 7. Implementation Details

### 7.1 Token Counting

The `TokenCounter` class estimates token consumption for text and message lists. It is used to calculate conversation-history size and support budget checks before LLM requests.

### 7.2 Token-Aware Sliding Window

The sliding window rebuilds the active message list with:

1. The original system prompt.
2. The stored conversation summary, when available.
3. The newest complete conversation turns that fit the remaining history budget.

The implementation retains complete turns rather than arbitrarily splitting a user message from its assistant response.

If the latest complete turn is larger than the available history budget, the implementation raises a clear `ValueError`. It does not silently discard the latest request or send an over-budget history.

### 7.3 Conversation Summarisation

When actual conversation history exceeds the 2,000-token threshold, the memory manager identifies older messages that can be summarised while retaining recent active turns.

The summarisation process:

1. Separates existing summary content from normal history.
2. Identifies recent complete turns to retain.
3. Selects older messages for summarisation.
4. Includes the previous summary when one exists.
5. Includes extracted important facts in the summarisation input.
6. Splits input into chunks when necessary.
7. Checks the budget before each summary LLM call.
8. Combines and reduces chunk summaries when required.
9. Preserves important facts in the resulting summary.
10. Rebuilds active messages with the summary and retained recent turns.

**Latest-turn regression fix:** The newest complete user turn is retained as active history even when that turn alone exceeds the 2,000-token summarisation threshold. If the latest turn exceeds the actual history budget, summarisation fails clearly instead of moving the latest request into the summary and losing it as an active user message.

### 7.4 Important-Fact Extraction and Preservation

The memory manager extracts selected facts from explicit user statements, including:

- Names, for example, `My name is Arun`.
- Multi-word names, for example, `My name is Kalyana Sundar`.
- Order IDs, for example, `My order ID is 1001`.

These facts are retained separately and included in summarisation input. After summary generation, the memory manager checks whether each fact is present. Missing facts are appended to the summary.

Fact verification uses word-boundary matching. For example, `Arun` is not treated as present merely because `Varun` appears in the summary.

### 7.5 Duplicate-Summary Prevention

Existing summary messages are excluded from normal history when rebuilding or preparing messages. This prevents the same summary from being repeatedly included in conversation history or duplicated during finalisation.

### 7.6 Token-Budget Validation

The budget manager validates:

- System prompt tokens.
- Conversation-history tokens.
- Context tokens.
- Requested output tokens.
- Total configured token usage.

Budget checks are performed before normal chat calls and summarisation calls. Requests that exceed a configured limit are rejected rather than sent.

### 7.7 Oversized Summary Protection

The memory manager checks the summary against the history budget. If a generated summary, including preserved facts, exceeds that budget, it raises a clear error rather than silently retaining an oversized summary.

### 7.8 Summarisation Failure Handling and Rollback

An empty or failed summary does not replace the existing conversation state.

When message preparation requires summarisation and summarisation fails:

1. The memory manager reports the failure.
2. The original conversation history remains available.
3. Message preparation raises a `RuntimeError`.
4. The normal LLM chat request is not made.

The `chat()` method uses transactional rollback. If preparation, budget validation, or the LLM request fails, it restores the previous messages, summary, and important facts. This prevents partial state changes and duplicate user messages when the caller retries.

The `finalize()` method also uses transactional rollback. If the generated final summary fails validation or sliding-window processing raises an exception, it restores the previous messages, summary, and important facts rather than leaving partially updated memory.

## 8. Running the Application

Run the 20-turn conversation:

```powershell
python main.py
```

The conversation covers topics such as user identification and order ID, Python, machine learning, AI, supervised and unsupervised learning, neural networks, deep learning, NLP, LLMs, chatbots, prompt engineering, RAG, vector databases, embeddings, conversation memory, tokenisation, context windows, and sliding-window memory.

During execution, the application displays conversation responses, token usage, summarisation activity, sliding-window results, and final important-fact verification.

## 9. Recorded 20-Turn Ollama Execution

The following values are from a previously recorded execution in the project README. They are historical example output, not a claim that the current code was rerun during this README update.

### Environment

| Setting | Recorded value |
|---|---|
| Operating system | Windows |
| Python | 3.14.10 |
| LLM provider | Ollama |
| Model | `qwen2.5:1.5b` |
| Conversation | 20 turns |

### Recorded summarisation activity

At one point in the recorded execution:

```text
History tokens before summarisation: 2147
Summary threshold: 2000

Summarising older conversation...
Summary updated successfully.
```

The recorded final memory preparation showed:

```text
Token-aware sliding window applied.

Summary tokens: 842
Recent history tokens: 1829
Total history tokens: 2671
History budget: 3000
Recent messages retained: 8

Final conversation summary prepared.
Final summary token count: 837
```

The recorded important-fact verification was:

```text
User name (Arun): PASS
Order ID (1001): PASS
```

| Metric | Recorded result |
|---|---:|
| Conversation turns | 20 |
| Final history tokens | 2,671 |
| History budget | 3,000 |
| Remaining history budget | 329 |
| Recent messages retained | 8 |
| Name verification | PASS |
| Order ID verification | PASS |

The recorded conversation completed successfully, and the final estimated history count was within the configured history budget. Token counts are estimates from the configured token counter.

## 10. Quick Verification Using FakeLLM

The project includes `quick_verify.py` to exercise memory-management logic without connecting to Ollama or an external LLM service.

Run:

```powershell
python quick_verify.py
```

The quick verification exercises:

- Summary-threshold detection.
- Summary generation and storage.
- Sliding-window trimming.
- System-prompt preservation.
- Important-fact preservation.
- History-budget compliance.

The previously recorded FakeLLM run reported:

| Check | Recorded result |
|---|---|
| Summary generated | PASS |
| System prompt preserved | PASS |
| Name preserved | PASS |
| Order ID preserved | PASS |
| History within budget | PASS |
| **Total checks** | **5 passed, 0 failed** |

FakeLLM verification tests memory-management behaviour. It does not measure real LLM summary quality or replace execution with Ollama.

## 11. Automated Testing

Run the complete test suite:

```powershell
python -m pytest -v
```

### Latest verified test result

The latest complete test output supplied for this project reports:

```text
collected 26 items

26 passed in 2.65s
```

<details>
<summary>Test breakdown</summary>

| Test module | Tests passed |
|---|---:|
| `tests/test_budget.py` | 7 |
| `tests/test_sliding_window.py` | 6 |
| `tests/test_summarization.py` | 13 |
| **Total** | **26** |

</details>

### Test coverage

The test suite covers:

- Budget checks within and beyond configured limits.
- System, history, context, and output budget enforcement.
- Budget checks before normal LLM and summarisation calls.
- Sliding-window behaviour and system-prompt preservation.
- Duplicate-summary prevention.
- Oversized summary rejection.
- Oversized latest-turn rejection by the sliding window.
- Preservation of important facts during summarisation.
- Summary retention after applying the sliding window.
- Summary de-duplication during message rebuilding and finalisation.
- Multi-word name extraction.
- Exact word-boundary fact verification.
- Empty-summary handling without erasing conversation state.
- Failure handling when summarisation cannot be completed.
- Rollback of messages, summary, and extracted facts after a failed chat attempt.
- Retry behaviour without duplicate user messages.
- Preservation of an oversized latest turn during summarisation.
- Preparation continues when a single latest turn exceeds the summary threshold but remains within the history budget.
- Finalisation rolls back messages, summary, and important facts if sliding-window processing fails.

### Regression tests

`test_oversized_latest_turn_is_preserved_during_summarization` verifies the latest-turn preservation edge case fixed in `memory_manager.py`:

- The latest user turn exceeds the 2,000-token summary threshold.
- The latest turn still fits within the 3,000-token history budget.
- Older conversation content is summarised.
- The latest user message remains in active history.
- The latest user message is not absorbed into the summary or lost.

`test_prepare_messages_continues_when_latest_turn_exceeds_threshold` verifies that a single latest turn above the 2,000-token summary threshold but within the 3,000-token history budget does not cause a false summarisation failure when there are no older turns to summarise.

`test_finalize_rolls_back_state_when_sliding_window_fails` verifies that if finalisation fails during sliding-window processing, the previous messages, summary, and important facts are restored.

The updated summarisation test module was verified with 13 passing tests. The complete suite was subsequently verified with:

```text
collected 26 items

26 passed in 2.65s
```

### Run individual test modules

Budget tests:

```powershell
python -m pytest tests/test_budget.py -v
```

Sliding-window tests:

```powershell
python -m pytest tests/test_sliding_window.py -v
```

Summarisation tests:

```powershell
python -m pytest tests/test_summarization.py -v
```

Run the new regression test specifically:

```powershell
python -m pytest tests/test_summarization.py::test_oversized_latest_turn_is_preserved_during_summarization -v
```

## 12. Saving Terminal Output

Save the complete application output:

```powershell
python main.py *> run_output.txt
```

Open the output:

```powershell
notepad run_output.txt
```

Display the last 100 lines:

```powershell
Get-Content run_output.txt -Tail 100
```

This captures standard output and error output in the same file.

## 13. Key Features

- Token-aware sliding-window conversation memory.
- Automatic summarisation of older conversation history.
- Complete-turn retention.
- Preservation of the system prompt.
- Configurable system, history, context, and output budgets.
- Token estimation with `tiktoken`.
- Budget checks before LLM requests.
- Chunk-based summarisation.
- Summary reduction when combined summaries are too large.
- Duplicate-summary prevention.
- Name and order-ID extraction.
- Important-fact preservation and exact matching.
- Oversized-summary protection.
- Oversized latest-turn protection.
- Empty and failed summarisation handling.
- Original-state preservation after failed summarisation.
- Transactional rollback after failed chat attempts.
- Transactional rollback after failed finalisation.
- Retry safety without duplicate user messages.
- Final conversation summary generation.
- FakeLLM-based quick verification.
- Automated regression testing with pytest.
- Local LLM execution using Ollama.

## 14. Learning Outcomes

This project demonstrates practical implementation of:

1. LLM context-window limitations.
2. Sliding-window conversation memory.
3. Token-aware history trimming.
4. Conversation summarisation.
5. Chunk-based summary generation.
6. Token-budget validation before LLM calls.
7. Important-fact extraction and preservation.
8. Duplicate-summary prevention.
9. Oversized input and summary handling.
10. Failure-safe conversation state management.
11. Transactional rollback and retry safety for chat and finalisation.
12. Integration with an OpenAI-compatible local LLM API.
13. Automated testing and regression testing with pytest.
14. Verification of memory behaviour across a 20-turn conversation.

## 15. Conclusion

This project implements a conversation-memory system that combines sliding-window retention, automatic summarisation, important-fact preservation, and token-budget validation.

The implementation retains recent complete turns, protects the latest user request from being silently summarised away, and rejects requests that cannot fit within the configured history budget. It also handles summarisation failures without silently discarding the original conversation state.

The recorded 20-turn Ollama execution and FakeLLM quick verification demonstrate the intended memory-management workflow. The latest complete automated test run supplied for this project passed all **26 tests**, including regression tests for a latest turn that exceeds the summary threshold without exceeding the history budget, and rollback when finalisation fails.

**Project status:** Implementation and regression tests verified; 26 automated tests passed.

---

## Author

**Kalyana Sundar**

GitHub: [@kalyanasundar66](https://github.com/kalyanasundar66)

Repository: [Week 5 – Day 3 – Second Half – Task 1: Sliding Window, Summary and Budget](https://github.com/kalyanasundar66/Week5_Day3_SecondHalf-Task--1-Sliding-Window-Summary-and-Budget)

---

*Week 5 – Day 3 – Second Half – Task 1 | LLM Engineering Practice*
