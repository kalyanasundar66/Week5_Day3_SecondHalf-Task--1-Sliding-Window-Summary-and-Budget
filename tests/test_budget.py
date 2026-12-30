import pytest
from conversation.memory_manager import ConversationMemory
from conversation.token_counter import TokenCounter
from conversation.config import OUTPUT_BUDGET
from conversation.budget_manager import (
    BudgetManager,
    BudgetExceededError
)


def test_budget_within_limit():

    counter = TokenCounter()

    manager = BudgetManager(counter)

    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant."
        },
        {
            "role": "user",
            "content": "Hello"
        }
    ]

    result = manager.check_budget(
        messages,
        context="",
        output_tokens=500
    )

    assert result["total"] <= 6500

    assert result["remaining"] >= 0


def test_system_budget_exceeded():

    counter = TokenCounter()

    manager = BudgetManager(counter)

    messages = [
        {
            "role": "system",
            "content": "Important system instructions. " * 300
        }
    ]

    with pytest.raises(BudgetExceededError):

        manager.check_budget(
            messages,
            output_tokens=500
        )


def test_output_budget_exceeded():

    counter = TokenCounter()

    manager = BudgetManager(counter)

    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant."
        }
    ]

    with pytest.raises(BudgetExceededError):

        manager.check_budget(
            messages,
            output_tokens=1500
        )


def test_context_budget_exceeded():

    counter = TokenCounter()

    manager = BudgetManager(counter)

    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant."
        }
    ]

    with pytest.raises(BudgetExceededError):

        manager.check_budget(
            messages,
            context="Context information. " * 1000,
            output_tokens=500
        )
        
def test_history_budget_exceeded():

    from conversation.budget_manager import BudgetExceededError
    from conversation.config import HISTORY_BUDGET

    messages = [
        {
            "role": "system",
            "content": "System prompt"
        },
        {
            "role": "user",
            "content": "word " * (HISTORY_BUDGET * 2)
        }
    ]

    manager = BudgetManager(TokenCounter())

    with pytest.raises(BudgetExceededError):
        manager.check_budget(
            messages,
            context="",
            output_tokens=OUTPUT_BUDGET
        )
        
class BudgetCheckLLM:

    def chat(self, messages, max_tokens):
        return "Test response."

    def build_summary_messages(self, messages):
        return [
            {
                "role": "system",
                "content": "Summarise the conversation."
            },
            *messages
        ]

    def summarize(self, messages):
        return "Short conversation summary."


def test_chat_checks_budget_before_llm_call(monkeypatch):

    memory = ConversationMemory(BudgetCheckLLM())

    budget_calls = []

    original_check = memory.budget.check_budget

    def tracked_check(*args, **kwargs):
        budget_calls.append(True)
        return original_check(*args, **kwargs)

    monkeypatch.setattr(
        memory.budget,
        "check_budget",
        tracked_check
    )

    memory.chat("Hello")

    assert len(budget_calls) == 1


def test_summarization_checks_budget_before_llm_call(monkeypatch):

    memory = ConversationMemory(BudgetCheckLLM())

    budget_calls = []

    original_check = memory.budget.check_budget

    def tracked_check(*args, **kwargs):
        budget_calls.append(True)
        return original_check(*args, **kwargs)

    monkeypatch.setattr(
        memory.budget,
        "check_budget",
        tracked_check
    )

    memory.summarize_in_chunks([
        {
            "role": "user",
            "content": "Explain machine learning."
        }
    ])

    assert len(budget_calls) == 1