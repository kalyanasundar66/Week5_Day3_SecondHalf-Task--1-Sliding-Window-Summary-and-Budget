# Sliding Window, Summary and Token Budget Management

## Week 5 – Day 3 – Second Half – Task 1

A Python-based conversation memory management system that implements **sliding-window memory, automatic conversation summarisation, token counting, and token-budget validation** using an LLM.

The project demonstrates how an AI application can maintain important conversation context while reducing token consumption and managing limited context windows.

---

## Project Overview

Large Language Models (LLMs) have limited context windows. As conversations become longer, sending the complete conversation history with every request increases token consumption and may exceed the model's context limit.

This project addresses that problem through three main techniques:

1. **Sliding Window:** Retains the system prompt and the most recent conversation turns.
2. **Conversation Summarisation:** Summarises older conversation messages when the history exceeds a configured token threshold.
3. **Token Budget Management:** Checks token usage before every LLM request to ensure it stays within the configured limits.

The application runs a 20-turn conversation and verifies that important information from the beginning of the conversation survives summarisation.

---

## Assignment Requirements

The project implements the following requirements:

- Implement a sliding window that always preserves the system prompt.
- Retain only the most recent conversation turns.
- Summarise older conversation messages when history exceeds 2,000 tokens.
- Configure token budgets:
  - System prompt: 500 tokens
  - History: 3,000 tokens
  - Context: 2,000 tokens
  - Output: 1,000 tokens
- Check token usage before every LLM call.
- Run a 20-turn conversation.
- Display token counts before and after trimming.
- Verify that an important early conversation fact survives summarisation.

---

## Project Structure

```text
Sliding Window-Summary and Budget/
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
├── requirements.txt
├── .env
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
| `test_sliding_window.py` | Tests sliding-window behaviour and system prompt preservation. |
| `test_summarization.py` | Tests important fact preservation and summary handling. |
| `test_budget.py` | Tests token-budget validation. |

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
git clone https://github.com/kalyanasundar66/Week5_Day3_SecondHalf-Task-1-Sliding-Window-Summary-and-Budget.git
```

Navigate to the project directory:

```powershell
cd "Sliding Window-Summary and Budget"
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

```powershell
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root.

Example configuration:

```env
LLM_PROVIDER=ollama

OLLAMA_BASE_URL=http://localhost:11434/v1
OLLAMA_MODEL=qwen2.5:1.5b

GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

**Note:** Ollama is the provider used for the successful local execution. A Groq API key is only needed when switching to the Groq provider.

Never commit your actual `.env` file or API keys to GitHub.

### 5. Download the Ollama Model

Install Ollama if it is not already installed.

Pull the model:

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

If Ollama is already running in the background, you do not need to start another server.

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

Additional memory settings:

```python
SUMMARY_THRESHOLD = 2000
MAX_RECENT_TURNS = 5
SUMMARY_TARGET_TOKENS = 1000
```

### Explanation

- `SUMMARY_THRESHOLD`: Triggers summarisation when conversation history exceeds 2,000 tokens.
- `MAX_RECENT_TURNS`: Keeps the latest five conversation turns.
- `SUMMARY_TARGET_TOKENS`: Target size for generated summaries.

---

## Implementation

### 1. Token Counting

The `TokenCounter` class uses the `tiktoken` library to estimate token consumption.

Main responsibilities:

- Count tokens in text.
- Count tokens in individual messages.
- Calculate total conversation token usage.

The application uses token counts to monitor conversation size and prepare messages for LLM requests.

### 2. Sliding Window

The sliding-window implementation reduces the amount of conversation history sent to the LLM.

It preserves:

- The original system prompt.
- The generated conversation summary, when available.
- The five most recent conversation turns.

Older conversation messages are removed from the active history after their relevant information has been incorporated into the summary.

### 3. Conversation Summarisation

When conversation history exceeds 2,000 tokens, the application:

1. Identifies older conversation messages.
2. Sends those messages to the LLM for summarisation.
3. Preserves important information such as names and order IDs.
4. Stores the generated summary in conversation memory.
5. Retains the latest five conversation turns.

The summary is used as additional system context in subsequent LLM requests.

### 4. Token Budget Management

The budget manager checks token consumption before an LLM request.

It validates:

- System prompt budget.
- Conversation history budget.
- Context budget.
- Output budget.
- Total token budget.

If a configured budget is exceeded, the application rejects the request rather than proceeding with an over-budget call.

---

## Running the Application

Execute the main application:

```powershell
python main.py
```

The application runs a 20-turn conversation covering topics such as:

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

## Execution Results

### Environment

| Configuration | Value |
|---|---|
| Operating System | Windows |
| Python Version | 3.14.10 |
| LLM Provider | Ollama |
| Model | qwen2.5:1.5b |
| Conversation Turns | 20 |

### Sliding Window and Summarisation

During the execution, the application detected that the conversation history exceeded the configured 2,000-token threshold.

Example execution output:

```text
History tokens before summarisation: 2010
Summary threshold: 2000

Summarising older conversation...
Summarising chunk 1/1...
Summary updated successfully.

Sliding window applied.
Recent messages retained: 10
```

The application retained the system prompt, summary, and the latest five conversation turns.

### Final Conversation Summary

The application successfully generated a final summary containing important information from the conversation.

Important facts included:

```text
User name: Arun
Order ID: 1001

Learning Python programming.
Interested in becoming a machine learning engineer.
Interested in AI and its real-world applications.
```

### Important Fact Verification

```text
===============================================================
FINAL MEMORY VERIFICATION
===============================================================

Important Fact Verification:

User name (Arun): PASS
Order ID (1001): PASS

Final History Token Count:
1280 tokens

===============================================================
20-TURN CONVERSATION COMPLETED
===============================================================
```

**Result:** Both important facts from the beginning of the conversation survived the summarisation process.

---

## Automated Testing

The project uses `pytest` for automated testing.

Run the complete test suite:

```powershell
python -m pytest -v
```

### Test Results

```text
==================================================
test session starts
==================================================

tests/test_budget.py::test_budget_within_limit PASSED
tests/test_budget.py::test_system_budget_exceeded PASSED
tests/test_budget.py::test_output_budget_exceeded PASSED
tests/test_budget.py::test_context_budget_exceeded PASSED

tests/test_sliding_window.py::test_sliding_window PASSED
tests/test_sliding_window.py::test_system_prompt_preserved PASSED

tests/test_summarization.py::test_important_fact_survives_summary PASSED
tests/test_summarization.py::test_summary_preserved_in_messages PASSED

==================================================
8 passed in 1.36s
==================================================
```

### Test Summary

| Test File | Tests | Result |
|---|---:|---|
| `test_budget.py` | 4 | PASS |
| `test_sliding_window.py` | 2 | PASS |
| `test_summarization.py` | 2 | PASS |
| **Total** | **8** | **8 PASSED** |

All eight automated tests passed successfully.

---

## Key Features

- Sliding-window conversation memory.
- Automatic summarisation of older conversation history.
- Preservation of the system prompt.
- Configurable token budgets.
- Token counting using `tiktoken`.
- LLM-based conversation summarisation.
- Preservation of important facts.
- Final memory verification.
- Automated testing with pytest.
- Local LLM execution using Ollama.

---

## Learning Outcomes

Through this project, the following concepts were implemented and demonstrated:

1. Understanding context-window limitations in LLM applications.
2. Implementing sliding-window conversation memory.
3. Reducing token consumption through summarisation.
4. Managing token budgets before LLM requests.
5. Maintaining important facts across long conversations.
6. Integrating a local LLM through an OpenAI-compatible API.
7. Testing conversation-memory functionality using pytest.

---

## Conclusion

This project demonstrates how an LLM-based application can manage long conversations efficiently using sliding-window memory, automatic summarisation, and token-budget validation.

The application successfully completed a 20-turn conversation, generated summaries when the history exceeded the configured threshold, and preserved important information from the beginning of the conversation.

All eight automated tests passed successfully.

**Project Status: Completed Successfully**

---

## Author

**Kalyana Sundar**

GitHub: [@kalyanasundar66](https://github.com/kalyanasundar66)

Repository: [Week5 Day3 SecondHalf – Task 1: Sliding Window, Summary and Budget](https://github.com/kalyanasundar66/Week5_Day3_SecondHalf-Task-1-Sliding-Window-Summary-and-Budget)

---

*Week 5 – Day 3 – Second Half – Task 1 | LLM Engineering Practice*