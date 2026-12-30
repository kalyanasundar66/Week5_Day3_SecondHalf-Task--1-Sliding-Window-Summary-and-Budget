import pytest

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