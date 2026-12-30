# Sliding Window, Summary and Token Budget Management

## Week 5 – Day 3 – Second Half – Task 1

A Python-based LLM conversation memory management system implementing **sliding-window memory, automatic conversation summarisation, token counting, and token-budget validation**.

This project demonstrates how an AI application can maintain important conversation context while reducing token consumption and managing limited context windows.

---

## Project Overview

Large Language Models (LLMs) have limited context windows. As conversations become longer, sending the entire conversation history with every request increases token consumption and may exceed the model's context limit.

This project addresses that challenge through three main techniques:

1. **Sliding Window:** Preserves the system prompt, conversation summary, and most recent conversation messages.
2. **Conversation Summarisation:** Summarises older conversation messages when the history exceeds 2,000 tokens.
3. **Token Budget Management:** Checks token usage before every LLM request to ensure the request stays within configured limits.

The application supports a 20-turn conversation and verifies that important information from the beginning of the conversation survives summarisation.

---

## Assignment Requirements

The project implements the following requirements:

- Implement a sliding window that always preserves the system prompt.
- Retain the most recent conversation turns.
- Summarise older conversation messages when history exceeds 2,000 tokens.
- Configure token budgets:
  - System prompt: 500 tokens
  - Conversation history: 3,000 tokens
  - Context: 2,000 tokens
  - Output: 1,000 tokens
- Check token usage before every LLM call.
- Run a 20-turn conversation.
- Display token counts before and after trimming.
- Verify that an important early conversation fact survives summarisation.
- Preserve important facts such as user names and order IDs.
- Prevent duplicate summaries.
- Test sliding-window, summarisation, and budget-management functionality.

---

## Project Structure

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

### File Descriptions

| File | Responsibility |
|---|---|
| `config.py` | Stores LLM settings and token-budget configuration. |
| `token_counter.py` | Counts tokens in messages and conversation history. |
| `budget_manager.py` | Validates token consumption against configured limits. |
| `llm_client.py` | Connects to the LLM and generates responses and summaries. |
| `memory_manager.py` | Implements conversation memory, sliding window, and summarisation. |
| `main.py` | Runs the 20-turn conversation and verifies important facts. |
| `quick_verify.py` | Performs fast memory verification using FakeLLM without API calls. |
| `test_sliding_window.py` | Tests sliding-window behaviour and system prompt preservation. |
| `test_summarization.py` | Tests summary handling, fact preservation, and duplicate-summary prevention. |
| `test_budget.py` | Tests token-budget validation. |
| `.env.example` | Provides example environment configuration. |
| `.gitignore` | Excludes environment files and generated files from Git. |

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.14.10 | Main programming language |
| Ollama | Local LLM execution |
| Qwen 2.5 1.5B | Language model |
| OpenAI Python SDK | OpenAI-compatible API communication |
| tiktoken | Token counting |
| pytest | Automated testing |
| python-dotenv | Environment variable management |

---

## Installation and Setup

### 1. Clone the Repository

```powershell
git clone https://github.com/kalyanasundar66/Week5_Day3_SecondHalf-Task--1-Sliding-Window-Summary-and-Budget.git
```

Navigate to the project directory:

```powershell
cd Week5_Day3_SecondHalf-Task--1-Sliding-Window-Summary-and-Budget
```

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
```

Activate the virtual environment:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

Upgrade pip:

```powershell
python -m pip install --upgrade pip
```

Install the project dependencies:

```powershell
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a local `.env` file in the project root using `.env.example` as a reference.

Example configuration:

```env
LLM_PROVIDER=ollama

OLLAMA_BASE_URL=http://localhost:11434/v1
OLLAMA_MODEL=qwen2.5:1.5b

GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

**Note:** Ollama was used for the local execution. A Groq API key is required only when switching to the Groq provider.

Never commit your actual `.env` file or API keys to GitHub.

### 5. Install and Configure Ollama

Install Ollama if it is not already installed.

Download the required model:

```powershell
ollama pull qwen2.5:1.5b
```

Check the installed models:

```powershell
ollama list
```

Start Ollama if it is not already running:

```powershell
ollama serve
```

If Ollama is already running in the background, there is no need to start another server.

---

## Token Budget Configuration

The token budgets are defined in `conversation/config.py`.

| Component | Token Budget |
|---|---:|
| System prompt | 500 |
| Conversation history | 3,000 |
| Context | 2,000 |
| Output | 1,000 |
| **Total** | **6,500** |

### Additional Memory Settings

```python
SUMMARY_THRESHOLD = 2000
MAX_RECENT_TURNS = 5
SUMMARY_TARGET_TOKENS = 1000
```

### Configuration Explanation

- `SUMMARY_THRESHOLD`: Triggers summarisation when conversation history exceeds 2,000 tokens.
- `MAX_RECENT_TURNS`: Sets the maximum number of recent user-assistant turns to retain, subject to the history token budget.
- `SUMMARY_TARGET_TOKENS`: Configures the requested output-token limit for summary generation.

---

## Implementation

### 1. Token Counting

The `TokenCounter` class uses the `tiktoken` library to estimate token consumption.

Main responsibilities:

- Count tokens in text.
- Count tokens in individual messages.
- Calculate total conversation token usage.
- Monitor token consumption before LLM requests.

The token counter helps identify when conversation history needs to be summarised or trimmed.

**Implementation note:** `tiktoken` is used for token estimation. Its token counts may differ from the native tokenizer used by Qwen 2.5. Therefore, displayed values should be treated as estimates rather than exact Ollama token usage.

### 2. Sliding Window

The sliding-window implementation reduces the amount of conversation history sent to the LLM.

It preserves:

- The original system prompt.
- The generated conversation summary, when available.
- The most recent conversation messages that fit within the history budget.

The implementation uses both a recent-message limit and token-aware trimming.

Older conversation messages are removed from the active history after their relevant information has been incorporated into the summary.

### 3. Conversation Summarisation

When conversation history exceeds the configured 2,000-token threshold, the application attempts to summarise older conversation messages.

The process:

1. Identifies older conversation messages.
2. Divides messages into chunks when necessary.
3. Sends the chunks to the LLM for summarisation.
4. Updates the conversation summary.
5. Retains recent conversation messages.
6. Preserves important information such as names and order IDs where possible.

Chunk-based summarisation helps process longer conversation histories without sending all older messages in one summarisation request.

### 4. Duplicate Summary Prevention

The memory manager prevents previously generated summaries from being repeatedly added to normal conversation history.

It:

- Identifies existing summary messages.
- Excludes duplicate summaries when rebuilding messages.
- Prevents the previous summary from being included twice during finalisation.
- Keeps the system prompt and recent conversation messages intact.

A dedicated regression test verifies that the existing summary is passed to the final summarisation process only once.

### 5. Important Fact Preservation

The application extracts important information from user messages.

Currently, it supports:

- User names from explicit statements such as `My name is Arun`.
- Order IDs from statements such as `My order ID is 1001`.

The extracted facts are included during summarisation and checked after summary generation.

If an important fact is missing from the generated summary, the memory manager adds the verified fact back into the summary.

### 6. Token Budget Management

The budget manager checks token consumption before an LLM request.

It validates:

- System prompt budget.
- Conversation history budget.
- Context budget.
- Output budget.
- Total token budget.

If a configured budget is exceeded, the application raises a `BudgetExceededError` rather than proceeding with an over-budget call.

The sliding window and summarisation mechanisms help prepare the conversation before the next LLM request.

**Important:** History can temporarily grow after an assistant response is appended. The application trims and checks the messages again before the next LLM request.

---

## Running the Application

Execute the main application:

```powershell
python main.py
```

The application runs a 20-turn conversation covering the following topics:

1. User identification and order ID.
2. Python programming.
3. Machine learning engineering.
4. Artificial intelligence.
5. AI versus machine learning.
6. Supervised learning.
7. Unsupervised learning.
8. Neural networks.
9. Deep learning.
10. Natural language processing.
11. Large language models.
12. AI chatbots.
13. Prompt engineering.
14. Retrieval-Augmented Generation.
15. Vector databases.
16. Text embeddings.
17. Conversation memory.
18. Tokenisation and context windows.
19. Sliding-window memory.
20. Final conversation summary and memory verification.

---

## Real Ollama Execution Results

### Environment

| Configuration | Value |
|---|---|
| Operating System | Windows |
| Python Version | 3.14.10 |
| LLM Provider | Ollama |
| Model | qwen2.5:1.5b |
| Conversation Turns | 20 |

### Sliding Window and Summarisation

During the recorded execution, the application detected that conversation history exceeded the configured summarisation threshold.

Example execution output:

```text
History tokens before summarisation: 3170
Summary threshold: 2000

Summarising older conversation...
Summarising chunk 1/1...
Summary updated successfully.

Token-aware sliding window applied.
Summary tokens: 91
Recent history tokens: 2432
Total history tokens: 2523
History budget: 3000
Recent messages retained: 10
```

The number of retained messages varies according to the available token budget.

### Final Memory Verification

The recorded 20-turn execution successfully generated a final conversation summary.

Important information preserved:

```text
User name: Arun
Order ID: 1001
```

Final execution metrics:

| Metric | Recorded Result |
|---|---:|
| Total conversation turns | 20 |
| Final summary token count | 207 |
| Final history token count | 2,146 |
| Configured history budget | 3,000 |
| Remaining history budget | 854 |
| Recent history messages | 11 |
| User name verification | PASS |
| Order ID verification | PASS |

**Result:** The recorded 20-turn conversation completed successfully, and both important facts from the beginning of the conversation survived summarisation.

---

## Quick Verification Using FakeLLM

The project includes `quick_verify.py` to test conversation-memory functionality without connecting to Ollama or an external LLM API.

Run:

```powershell
python quick_verify.py
```

This script uses a simulated LLM response to verify:

- Summarisation threshold detection.
- Summary generation and storage.
- Sliding-window trimming.
- System prompt preservation.
- Important fact preservation.
- History token-budget compliance.

### Quick Verification Results

Actual execution output:

```text
1. TOKEN COUNT BEFORE SUMMARISATION
History tokens: 2092
Summary threshold: 2000

2. SUMMARISATION

Summarising older conversation...
Summarising chunk 1/2...
Summarising chunk 2/2...
Summary updated successfully.
Summary token count: 39
Summarisation successful: True

3. SLIDING WINDOW

Token-aware sliding window applied.
Summary tokens: 44
Recent history tokens: 605
Total history tokens: 649
History budget: 3000
Recent messages retained: 10

System prompt preserved: True
History tokens after trimming: 649

4. IMPORTANT FACT VERIFICATION

Name Arun preserved: True
Order ID 1001 preserved: True

5. FINAL RESULTS

Summary generated: PASS
System prompt preserved: PASS
Name preserved: PASS
Order ID preserved: PASS
History within budget: PASS

Total checks: 5
Passed: 5
Failed: 0

VERIFICATION COMPLETED
```

### Quick Verification Summary

| Metric | Result |
|---|---:|
| History before summarisation | 2,092 tokens |
| Summary threshold | 2,000 tokens |
| Summary generated | Yes |
| History after sliding window | 649 tokens |
| History budget | 3,000 tokens |
| Recent messages retained | 10 |
| Name preservation | PASS |
| Order ID preservation | PASS |
| Total checks | 5 |
| Passed | 5 |
| Failed | 0 |

**Note:** This is simulated verification using FakeLLM. It validates the memory-management logic but does not measure real LLM summary quality or replace the real Ollama execution.

---

## Automated Testing

The project uses `pytest` for automated testing.

Run the complete test suite:

```powershell
python -m pytest -v
```

### Final Test Results

Actual test execution:

```text
==================================================
test session starts
==================================================

tests/test_budget.py::test_budget_within_limit PASSED
tests/test_budget.py::test_system_budget_exceeded PASSED
tests/test_budget.py::test_output_budget_exceeded PASSED
tests/test_budget.py::test_context_budget_exceeded PASSED
tests/test_budget.py::test_history_budget_exceeded PASSED

tests/test_sliding_window.py::test_sliding_window PASSED
tests/test_sliding_window.py::test_system_prompt_preserved PASSED

tests/test_summarization.py::test_important_fact_survives_summary PASSED
tests/test_summarization.py::test_summary_preserved_in_messages PASSED
tests/test_summarization.py::test_rebuild_messages_includes_summary_only_once PASSED
tests/test_summarization.py::test_finalize_does_not_duplicate_existing_summary PASSED

==================================================
11 passed in 1.46s
==================================================
```

### Test Summary

| Test File | Tests | Result |
|---|---:|---|
| `test_budget.py` | 5 | 5 PASSED |
| `test_sliding_window.py` | 2 | 2 PASSED |
| `test_summarization.py` | 4 | 4 PASSED |
| **Total** | **11** | **11 PASSED** |

### Test Coverage

The automated tests verify:

1. Token budget validation within the configured limit.
2. System prompt budget enforcement.
3. Output budget enforcement.
4. Context budget enforcement.
5. Conversation history budget enforcement.
6. Sliding-window behaviour.
7. System prompt preservation.
8. Important fact preservation during summarisation.
9. Summary preservation after applying the sliding window.
10. Duplicate summary prevention during message rebuilding.
11. Duplicate summary prevention during finalisation.

**Result:** All 11 automated tests passed successfully.

---

## Saving Complete Terminal Output

To save the complete application output for later inspection:

```powershell
python main.py *> run_output.txt
```

Open the output file:

```powershell
notepad run_output.txt
```

To display only the final 100 lines:

```powershell
Get-Content run_output.txt -Tail 100
```

This captures both standard output and error output.

---

## Key Features

- Sliding-window conversation memory.
- Automatic summarisation of older conversation history.
- Token-aware history trimming.
- Preservation of the original system prompt.
- Configurable token budgets.
- Token counting using `tiktoken`.
- LLM-based conversation summarisation.
- Chunk-based summarisation.
- Duplicate summary prevention.
- Important fact extraction and preservation.
- Important fact verification.
- Final conversation memory generation.
- Fast FakeLLM verification without API calls.
- Automated testing with pytest.
- Local LLM execution using Ollama.

---

## Learning Outcomes

Through this project, the following concepts were implemented and demonstrated:

1. Understanding context-window limitations in LLM applications.
2. Implementing sliding-window conversation memory.
3. Reducing conversation history through summarisation.
4. Managing token budgets before LLM requests.
5. Maintaining important facts across long conversations.
6. Implementing chunk-based conversation summarisation.
7. Preventing duplicate summary content.
8. Integrating a local LLM through an OpenAI-compatible API.
9. Implementing regression tests for conversation memory.
10. Testing conversation-memory functionality using pytest.

---

## Conclusion

This project demonstrates how an LLM-based application can manage long conversations efficiently using sliding-window memory, automatic summarisation, and token-budget validation.

The recorded 20-turn Ollama conversation demonstrated summary generation and preservation of important information from the beginning of the conversation.

The implementation also prevents duplicate summaries and validates system, history, context, output, and total token budgets.

The quick FakeLLM verification passed all five checks, and the final automated test suite passed all 11 tests.

**Project Status: Completed Successfully**

---

## Author

**Kalyana Sundar**

GitHub: [@kalyanasundar66](https://github.com/kalyanasundar66)

Repository: [Week 5 – Day 3 – Second Half – Task 1: Sliding Window, Summary and Budget](https://github.com/kalyanasundar66/Week5_Day3_SecondHalf-Task--1-Sliding-Window-Summary-and-Budget)

---

*Week 5 – Day 3 – Second Half – Task 1 | LLM Engineering Practice*