import pytest

from conversation.config import HISTORY_BUDGET, MAX_RECENT_TURNS
from conversation.memory_manager import ConversationMemory


class FakeLLM:

    def __init__(self):
        self.summary_calls = 0

    def chat(self, messages, max_tokens=1000):
        return "Test response"

    def summarize(self, messages):
        self.summary_calls += 1
        return "Name: Arun. Order ID: 1001."


def test_sliding_window():

    memory = ConversationMemory(FakeLLM())

    for i in range(10):
        memory.add_message(
            "user",
            f"Question {i}"
        )

        memory.add_message(
            "assistant",
            f"Answer {i}"
        )

    memory.sliding_window()

    history = memory.get_history()

    assert len(history) == 10
    assert history[0]["content"] == "Question 5"
    assert history[-1]["content"] == "Answer 9"


def test_system_prompt_preserved():

    memory = ConversationMemory(FakeLLM())

    memory.add_message(
        "user",
        "Hello"
    )

    memory.sliding_window()

    assert memory.messages[0]["role"] == "system"


def test_sliding_window_does_not_duplicate_summary():

    memory = ConversationMemory(FakeLLM())

    memory.summary = "Earlier conversation summary."

    # Simulate a summary already stored in history.
    memory.add_message(
        "assistant",
        memory.summary
    )

    memory.add_message(
        "user",
        "What did we discuss?"
    )

    memory.add_message(
        "assistant",
        "We discussed the earlier topic."
    )

    memory.sliding_window()

    # Summary should appear exactly once.
    summary_messages = [
        message
        for message in memory.messages
        if message.get("content") == memory.summary
    ]

    assert len(summary_messages) == 1

    # Recent conversation should remain available.
    assert memory.messages[-2]["content"] == "What did we discuss?"
    assert memory.messages[-1]["content"] == "We discussed the earlier topic."


def test_sliding_window_rejects_oversized_summary():

    memory = ConversationMemory(FakeLLM())

    # Create a summary larger than the configured history budget.
    memory.summary = "oversized " * (HISTORY_BUDGET + 100)

    with pytest.raises(
        ValueError,
        match="Conversation summary exceeds history budget"
    ):
        memory.sliding_window()


def test_sliding_window_rejects_oversized_latest_turn():

    memory = ConversationMemory(FakeLLM())

    # Add an ordinary conversation turn.
    memory.add_message(
        "user",
        "Hello"
    )

    memory.add_message(
        "assistant",
        "Hello! How can I help?"
    )

    # Add a latest turn that exceeds the history budget.
    memory.add_message(
        "user",
        "Explain this topic in detail. " * (HISTORY_BUDGET + 100)
    )

    memory.add_message(
        "assistant",
        "Here is the explanation."
    )

    with pytest.raises(
        ValueError,
        match="most recent conversation turn exceeds"
    ):
        memory.sliding_window()


def test_prepare_messages_applies_window_below_summary_threshold():

    memory = ConversationMemory(FakeLLM())

    # Add more turns than MAX_RECENT_TURNS, but keep the history short
    # enough that summarisation should not be triggered.
    for i in range(MAX_RECENT_TURNS + 2):
        memory.add_message(
            "user",
            f"Question {i}"
        )

        memory.add_message(
            "assistant",
            f"Answer {i}"
        )

    prepared_messages = memory.prepare_messages()

    history = [
        message
        for message in prepared_messages
        if message["role"] != "system"
    ]

    # The sliding window must retain only the configured recent turns.
    assert len(history) == MAX_RECENT_TURNS * 2

    # The oldest two turns should have been removed.
    expected_first_turn = MAX_RECENT_TURNS + 2 - MAX_RECENT_TURNS
    assert history[0]["content"] == f"Question {expected_first_turn}"

    # The newest turn must remain intact.
    assert history[-2]["content"] == f"Question {MAX_RECENT_TURNS + 1}"
    assert history[-1]["content"] == f"Answer {MAX_RECENT_TURNS + 1}"

    # No summary should be generated below the summary threshold.
    assert memory.summary == ""
    assert memory.llm.summary_calls == 0
