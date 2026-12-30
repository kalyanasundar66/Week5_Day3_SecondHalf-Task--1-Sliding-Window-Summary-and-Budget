# Sliding Window, Summary and Token Budget Management

## Week 5 – Day 3 – Second Half – Task 1

A Python-based LLM conversation memory management system implementing **sliding-window memory, automatic conversation summarisation, token counting, and token-budget validation**.

This project demonstrates how an AI application can maintain important conversation context while reducing token consumption and managing limited context windows.

---

## 1. Project Overview

Large Language Models (LLMs) have limited context windows. As conversations become longer, sending the entire conversation history with every request increases token consumption and may exceed the model's context limit.

This project addresses that challenge through three main techniques:

1. **Sliding Window:** Preserves the system prompt, conversation summary, and most recent conversation messages.
2. **Conversation Summarisation:** Summarises older messages when conversation history exceeds 2,000 tokens.
3. **Token Budget Management:** Checks token usage before LLM requests to ensure configured limits are respected.

The application runs a 20-turn conversation and verifies that important information from the beginning of the conversation survives summarisation.

## 2. Assignment Requirements

The project implements the following requirements:

- Implement a sliding window that always preserves the system prompt.
- Retain the most recent conversation turns.
- Summarise older messages when history exceeds 2,000 tokens.
- Configure token budgets:
  - System prompt: 500 tokens.
  - Conversation history: 3,000 tokens.
  - Context: 2,000 tokens.
  - Output: 1,000 tokens.
- Check token usage before every LLM call.
- Run a 20-turn conversation.
- Display token counts before and after trimming.
- Verify that important early conversation facts survive summarisation.
- Preserve user names and order IDs.
- Prevent duplicate summaries.
- Handle oversized summaries safely.
- Handle unsuccessful or empty summarisation responses.
- Stop the LLM request if summarisation fails, without discarding original conversation history.
- Reject an oversized latest conversation turn when it cannot fit within the available history budget.
- Test sliding-window, summarisation, and budget-management functionality.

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

### File Descriptions

| File | Responsibility |
|---|---|
| `config.py` | LLM settings and token-budget configuration |
| `token_counter.py` | Token counting for messages and history |
| `budget_manager.py` | Token-budget validation |
| `llm_client.py` | LLM connection and response generation |
| `memory_manager.py` | Conversation memory, sliding window and summarisation |
| `main.py` | Runs the 20-turn conversation |
| `quick_verify.py` | Tests memory functionality using FakeLLM |
| `test_sliding_window.py` | Tests sliding-window behaviour |
| `test_summarization.py` | Tests summarisation and important-fact preservation |
| `test_budget.py` | Tests token-budget validation |
| `.env.example` | Example environment configuration |
| `.gitignore` | Excludes environment and generated files from Git |

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.14.10 | Main programming language |
| Ollama | Local LLM execution |
| Qwen 2.5 1.5B | Language model |
| OpenAI Python SDK | OpenAI-compatible API communication |
| tiktoken | Token counting |
| pytest | Automated testing |
| python-dotenv | Environment variable management |

## 5. Installation and Setup

### Step 1: Clone the Repository

```powershell
git clone https://github.com/kalyanasundar66/Week5_Day3_SecondHalf-Task--1-Sliding-Window-Summary-and-Budget.git
```

Navigate to the project directory:

```powershell
cd Week5_Day3_SecondHalf-Task--1-Sliding-Window-Summary-and-Budget
```

### Step 2: Create a Virtual Environment

```powershell
python -m venv .venv
```

Activate the environment:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

Upgrade pip:

```powershell
python -m pip install --upgrade pip
```

Install project dependencies:

```powershell
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

Create a local `.env` file using `.env.example` as a reference.

Example configuration:

```env
LLM_PROVIDER=ollama

OLLAMA_BASE_URL=http://localhost:11434/v1
OLLAMA_MODEL=qwen2.5:1.5b

GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

**Important:**

- Ollama was used for the recorded local execution.
- A Groq API key is required only when using the Groq provider.
- Never commit your actual `.env` file or API keys to GitHub.

### Step 5: Install and Configure Ollama

Install Ollama if it is not already installed.

Download the model:

```powershell
ollama pull qwen2.5:1.5b
```

Check installed models:

```powershell
ollama list
```

Start Ollama if it is not already running:

```powershell
ollama serve
```

If Ollama is already running in the background, there is no need to start another server.

## 6. Token Budget Configuration

The token budgets are defined in `conversation/config.py`.

| Component | Token Budget |
|---|---:|
| System prompt | 500 |
| Conversation history | 3,000 |
| Context | 2,000 |
| Output | 1,000 |
| **Total configured budget** | **6,500** |

### Additional Memory Settings

```python
SUMMARY_THRESHOLD = 2000
MAX_RECENT_TURNS = 5
SUMMARY_TARGET_TOKENS = 1000
```

### Configuration Explanation

- `SUMMARY_THRESHOLD`: Triggers summarisation when conversation history exceeds 2,000 tokens.
- `MAX_RECENT_TURNS`: Limits the number of recent conversation turns retained, subject to the token budget.
- `SUMMARY_TARGET_TOKENS`: Sets the requested output-token limit for summary generation.

**Token counting note:** The project uses `tiktoken` to estimate token consumption. Its estimates may differ from the native Qwen tokenizer. Therefore, displayed counts should not be treated as exact Ollama token usage.

## 7. Implementation

### 7.1 Token Counting

The `TokenCounter` class uses `tiktoken` to estimate token consumption.

Responsibilities:

- Count tokens in text.
- Count tokens in individual messages.
- Calculate total conversation token usage.
- Monitor token consumption before LLM requests.

Token counting helps identify when conversation history needs summarisation or trimming.

### 7.2 Sliding Window

The sliding-window implementation reduces the amount of conversation history sent to the LLM.

It preserves:

- The original system prompt.
- The generated conversation summary, when available.
- The most recent complete conversation turns that fit within the history budget.

The implementation uses both a recent-turn limit and token-aware trimming.

Older messages are removed from active history after their relevant information has been incorporated into the summary.

Complete conversation turns are retained rather than selecting individual messages in a way that could separate user messages from their corresponding assistant responses.

If the newest complete turn itself exceeds the available history budget, the implementation raises a `ValueError` instead of silently removing that turn or violating the budget.

### 7.3 Conversation Summarisation

When conversation history exceeds the configured 2,000-token threshold, the application attempts to summarise older conversation messages.

The process:

1. Identifies older conversation messages.
2. Divides messages into chunks when necessary.
3. Builds summarisation prompts.
4. Checks the token budget before each summarisation call.
5. Sends chunks to the LLM for summarisation.
6. Updates the conversation summary.
7. Retains recent conversation messages.
8. Preserves important information such as names and order IDs.

The implementation selects recent complete turns within the summary threshold, allowing older conversation information to be summarised while retaining recent context.

Chunk-based summarisation helps process longer conversation histories without sending all older messages in one request.

### 7.4 Duplicate Summary Prevention

The memory manager prevents previously generated summaries from being repeatedly added to normal conversation history.

It:

- Identifies existing summary messages.
- Excludes duplicate summaries when rebuilding messages.
- Prevents the previous summary from being included twice during finalisation.
- Keeps the system prompt and recent conversation messages intact.

Regression tests verify that the existing summary appears only once.

### 7.5 Important Fact Extraction and Preservation

The application extracts important information from user messages.

Currently supported:

- User names from explicit statements such as `My name is Arun`.
- Multi-word names such as `My name is Kalyana Sundar`.
- Order IDs from statements such as `My order ID is 1001`.

Extracted facts are included during summarisation and checked after summary generation.

If an important fact is missing from the generated summary, the memory manager adds the verified fact back into the summary.

Fact verification uses exact word-boundary matching to avoid false positives caused by partial-word matches. For example, the name `Arun` should not be considered present just because `Varun` appears in the summary.

### 7.6 Token Budget Management

The budget manager validates:

- System prompt budget.
- Conversation history budget.
- Context budget.
- Output budget.
- Total token budget.

Budget checks are performed before normal chat and summarisation calls.

If a configured budget is exceeded, the application raises a `BudgetExceededError` rather than proceeding with an over-budget request.

### 7.7 Oversized Summary Protection

The sliding-window implementation checks whether the summary itself exceeds the history budget.

If it does, the application raises a clear `ValueError` instead of silently proceeding with an oversized summary.

This avoids arbitrary truncation that could remove important facts.

### 7.8 Summarisation Failure Handling

The memory manager handles unsuccessful summarisation safely.

If the LLM returns an empty summary, the existing conversation and summary are preserved.

If summarisation fails when preparing conversation messages:

1. The application detects that summarisation was unsuccessful.
2. The original conversation history is preserved.
3. A clear `RuntimeError` is raised.
4. The LLM request is stopped rather than continuing with potentially excessive history.

The error message explains that summarisation failed and that the original conversation history has been preserved.

This prevents the application from silently sending an untrimmed conversation to the LLM when the required summarisation could not be completed.

A dedicated regression test verifies this failure-handling behaviour.

## 8. Running the Application

Run the main application:

```powershell
python main.py
```

The application executes a 20-turn conversation covering:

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

The application displays token usage, summary availability, sliding-window results, and important-fact verification throughout execution.

## 9. Real Ollama Execution Results

### Environment

| Configuration | Value |
|---|---|
| Operating System | Windows |
| Python Version | 3.14.10 |
| LLM Provider | Ollama |
| Model | qwen2.5:1.5b |
| Conversation Turns | 20 |

### Summarisation and Sliding Window

During the recorded 20-turn execution, conversation history repeatedly exceeded the 2,000-token summarisation threshold.

At Turn 20, the application reported:

```text
History tokens before summarisation: 2147
Summary threshold: 2000

Summarising older conversation...
Summary updated successfully.

Summary token count: 84
Recent history tokens: 1825
Total history tokens: 1914
History budget: 3000
```

The final memory preparation reported:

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

### Final Memory Verification

The 20-turn conversation completed successfully.

Important facts preserved:

```text
User name (Arun): PASS
Order ID (1001): PASS
```

Final execution metrics:

| Metric | Recorded Result |
|---|---:|
| Total conversation turns | 20 |
| Final summary token count | 837 |
| Final history token count | 2,671 |
| Configured history budget | 3,000 |
| Remaining history budget | 329 |
| Recent messages retained | 8 |
| User name verification | PASS |
| Order ID verification | PASS |
| Conversation completion | SUCCESS |

**Result:** The recorded 20-turn Ollama conversation completed successfully. Important information from the beginning of the conversation survived summarisation, and the final history remained within the configured 3,000-token budget.

**Note:** Token counts are estimates from the configured token counter. The final history count includes the stored summary and recent conversation history.

## 10. Quick Verification Using FakeLLM

The project includes `quick_verify.py` to test conversation-memory functionality without connecting to Ollama or an external LLM API.

Run:

```powershell
python quick_verify.py
```

This script verifies:

- Summarisation threshold detection.
- Summary generation and storage.
- Sliding-window trimming.
- System prompt preservation.
- Important fact preservation.
- History token-budget compliance.

### Recorded Quick Verification Results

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
History budget: 3000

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

**Note:** This is simulated verification using FakeLLM. It validates memory-management logic but does not measure real LLM summary quality or replace real Ollama execution.

## 11. Automated Testing

The project uses `pytest` for automated testing.

Run the complete test suite:

```powershell
python -m pytest -v
```

### Latest Test Results

The latest local test execution completed successfully.

```text
==================================================
collected 23 items

tests/test_budget.py
7 passed

tests/test_sliding_window.py
6 passed

tests/test_summarization.py
9 passed

==================================================
23 passed in 1.78s
==================================================
```

**Result: All 22 automated tests passed successfully.**

### Latest Test Summary

| Test File | Tests | Result |
|---|---:|---|
| `test_budget.py` | 7 | 7 PASSED |
| `test_sliding_window.py` | 6 | 6 PASSED |
| `test_summarization.py` | 10 | 10 PASSED |
| **Total** | **23** | **23 PASSED** |

### Test Coverage

The automated tests verify:

1. Token-budget validation within configured limits.
2. System prompt budget enforcement.
3. Output budget enforcement.
4. Context budget enforcement.
5. Conversation history budget enforcement.
6. Budget checking before normal LLM calls.
7. Budget checking before summarisation calls.
8. Sliding-window behaviour.
9. System prompt preservation.
10. Duplicate-summary prevention in the sliding window.
11. Oversized-summary rejection.
12. Oversized latest-turn rejection.
13. Important-fact preservation during summarisation.
14. Summary preservation after applying the sliding window.
15. Duplicate-summary prevention during message rebuilding.
16. Duplicate-summary prevention during finalisation.
17. Multi-word name extraction.
18. Exact-word fact verification.
19. Safe handling of empty summarisation responses.
20. Exact matching when preserving important facts.
21. Applying the sliding window when history is below the summarisation threshold.
22. Stopping message preparation when summarisation fails, while preserving the original conversation history.
23. Rolling back messages, summary and extracted facts after a failed chat attempt.
24. Preventing duplicate user messages when the same request is retried after summarisation failure.
25. Ensuring the normal LLM chat method is not called when message preparation fails.

### New Regression Tests

Two regression tests cover safe handling of summarisation failures.

**1. Preparation stops when summarisation fails**

`test_prepare_messages_stops_when_summarization_fails` verifies that the application raises a `RuntimeError` rather than proceeding with an LLM request when the conversation exceeds the summarisation threshold and summarisation fails.

**2. Chat rollback and retry safety**

`test_chat_rolls_back_failed_summarization_and_retry_does_not_duplicate_user_message` verifies that:

- The original messages are restored after failed summarisation.
- The previous summary and extracted facts are restored.
- The normal LLM chat method is not called after preparation fails.
- Retrying the same user message does not add a duplicate.
- The retry succeeds once summarisation preparation can proceed.

Latest test execution:

```text
tests/test_summarization.py::test_chat_rolls_back_failed_summarization_and_retry_does_not_duplicate_user_message PASSED

10 passed in 1.83s
```

### Individual Test Execution

Run budget tests:

```powershell
python -m pytest tests/test_budget.py -v
```

Run sliding-window tests:

```powershell
python -m pytest tests/test_sliding_window.py -v
```

Run summarisation tests:

```powershell
python -m pytest tests/test_summarization.py -v
```

Run the retry-safety regression test:

```powershell
python -m pytest tests/test_summarization.py::test_chat_rolls_back_failed_summarization_and_retry_does_not_duplicate_user_message -v
```

## 12. Saving Complete Terminal Output

To save the complete application output for later inspection:

```powershell
python main.py *> run_output.txt
```

Open the output file:

```powershell
notepad run_output.txt
```

To display the final 100 lines:

```powershell
Get-Content run_output.txt -Tail 100
```

This captures both standard output and error output.

## 13. Key Features

- Sliding-window conversation memory.
- Automatic summarisation of older conversation history.
- Token-aware history trimming.
- Complete conversation-turn retention.
- Preservation of the original system prompt.
- Configurable token budgets.
- Token counting using `tiktoken`.
- LLM-based conversation summarisation.
- Chunk-based summarisation.
- Dynamic selection of older turns for summarisation.
- Duplicate-summary prevention.
- Multi-word important-fact extraction.
- Important-fact preservation and verification.
- Exact word-boundary matching.
- Oversized-summary protection.
- Oversized latest-turn protection.
- Safe handling of empty summarisation responses.
- Safe handling of summarisation failures.
- Preservation of original history when summarisation fails.
- Prevention of LLM calls after unsuccessful message preparation.\n- Transactional rollback of conversation state after failed chat attempts.\n- Retry safety without duplicate user messages.
- Final conversation memory generation.
- Fast FakeLLM verification without API calls.
- Automated testing with pytest.
- Local LLM execution using Ollama.

## 14. Learning Outcomes

Through this project, the following concepts were implemented and demonstrated:

1. Understanding context-window limitations in LLM applications.
2. Implementing sliding-window conversation memory.
3. Reducing conversation history through summarisation.
4. Managing token budgets before LLM requests.
5. Maintaining important facts across long conversations.
6. Implementing chunk-based conversation summarisation.
7. Preventing duplicate summary content.
8. Handling oversized summaries and conversation turns.
9. Integrating a local LLM through an OpenAI-compatible API.
10. Implementing regression tests for conversation memory.
11. Testing memory-management functionality using pytest.
12. Verifying a 20-turn conversation using a real local LLM.
13. Handling summarisation failures without silently discarding conversation history.
14. Preventing unsafe LLM requests when message preparation fails.\n15. Restoring conversation state safely after failed chat attempts.\n16. Preventing duplicate user messages during retries.

## 15. Conclusion

This project demonstrates how an LLM-based application can manage long conversations efficiently using sliding-window memory, automatic summarisation, and token-budget validation.

The recorded 20-turn Ollama conversation demonstrated summary generation and preservation of important information from the beginning of the conversation.

The implementation also includes duplicate-summary prevention, oversized-summary protection, complete-turn handling, multi-word name extraction, exact-word fact verification, and safe handling of unsuccessful summarisation.

The FakeLLM quick verification passed all five checks.

The latest automated test suite passed all 23 tests, including the retry-safety regression test for failed summarisation.

**Project Status: Implementation, recorded 20-turn Ollama execution, quick FakeLLM verification, and 22 automated tests completed successfully.**

---

## Author

**Kalyana Sundar**

GitHub: [@kalyanasundar66](https://github.com/kalyanasundar66)

Repository: [Week 5 – Day 3 – Second Half – Task 1: Sliding Window, Summary and Budget](https://github.com/kalyanasundar66/Week5_Day3_SecondHalf-Task--1-Sliding-Window-Summary-and-Budget)

---

*Week 5 – Day 3 – Second Half – Task 1 | LLM Engineering Practice*