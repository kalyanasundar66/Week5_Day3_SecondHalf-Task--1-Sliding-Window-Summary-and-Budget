import pytest

from conversation.memory_manager import ConversationMemory

class FakeLLM:

    def chat(self, messages, max_tokens=1000):
        return "Test response"

    def build_summary_messages(self, messages):

        summary_prompt = """
You are a conversation memory assistant.
Summarise the supplied conversation accurately.
Preserve important factual details.
"""

        return [
            {
                "role": "system",
                "content": summary_prompt
            },
            {
                "role": "user",
                "content": str(messages)
            }
        ]

    def summarize(self, messages):
        return (
            "User name is Arun. "
            "Important order ID is 1001. "
            "User is learning AI and Python."
        )


def test_important_fact_survives_summary():

    memory = ConversationMemory(FakeLLM())

    memory.add_message(
        "user",
        "My name is Arun. My order ID is 1001."
    )

    memory.add_message(
        "assistant",
        "Hello Arun. I will help with order 1001."
    )

    # Add enough conversation history
    # to exceed the summary threshold.
    for i in range(100):

        memory.add_message(
            "user",
            f"Explain machine learning topic number {i}. "
            + ("Please explain this in detail. " * 15)
        )

        memory.add_message(
            "assistant",
            f"Machine learning explanation {i}. "
            + ("This is an example explanation. " * 15)
        )

    assert memory.history_token_count() > 2000

    memory.summarize_old_messages()

    assert "Arun" in memory.summary

    assert "1001" in memory.summary


def test_summary_preserved_in_messages():

    memory = ConversationMemory(FakeLLM())

    memory.summary = (
        "Name: Arun. Order ID: 1001."
    )

    memory.sliding_window()

    assert "Arun" in memory.messages[1]["content"]

    assert "1001" in memory.messages[1]["content"]
    
def test_rebuild_messages_includes_summary_only_once():

    memory = ConversationMemory(FakeLLM())

    memory.summary = (
        "User name: Arun\n"
        "Order ID: 1001"
    )

    # Simulate a summary already stored in conversation history.
    memory.add_message(
        "assistant",
        memory.summary
    )

    memory.add_message(
        "user",
        "What is my order status?"
    )

    memory.add_message(
        "assistant",
        "Let me check your order."
    )

    rebuilt = memory.rebuild_messages()

    # Find messages containing the summary.
    summary_messages = [
        message
        for message in rebuilt
        if (
            message["role"] == "assistant"
            and "User name: Arun" in message["content"]
            and "Order ID: 1001" in message["content"]
        )
    ]

    assert len(summary_messages) == 1

    # Verify system prompt remains first.
    assert rebuilt[0]["role"] == "system"

    # Verify recent conversation is preserved.
    assert rebuilt[-2]["content"] == "What is my order status?"
    assert rebuilt[-1]["content"] == "Let me check your order."
    

def test_finalize_does_not_duplicate_existing_summary():

    class RecordingFakeLLM(FakeLLM):

        def __init__(self):
            self.received_messages = []

        def summarize(self, messages):

            self.received_messages.extend(messages)

            return "Final conversation summary."

    fake_llm = RecordingFakeLLM()

    memory = ConversationMemory(fake_llm)

    existing_summary = (
        "User name: Arun\n"
        "Order ID: 1001"
    )

    memory.summary = existing_summary

    # Simulate the summary already stored in conversation history.
    memory.add_message(
        "assistant",
        existing_summary
    )

    memory.add_message(
        "user",
        "What is my order status?"
    )

    memory.add_message(
        "assistant",
        "Let me check your order."
    )

    # Finalise the conversation.
    memory.finalize()

    # Check how many times the existing summary was sent.
    received_text = "\n".join(
        message.get("content", "")
        for message in fake_llm.received_messages
    )

    assert received_text.count("User name: Arun") == 1
    assert received_text.count("Order ID: 1001") == 1

    assert memory.summary == "Final conversation summary."

def test_extract_multi_word_name():

    memory = ConversationMemory(FakeLLM())

    memory.add_message(
        "user",
        "My name is Kalyana Sundar and my order ID is 1001."
    )

    assert memory.important_facts["name"] == "Kalyana Sundar"
    assert memory.important_facts["order_id"] == "1001"

def test_verify_important_fact_uses_exact_word_boundary():

    memory = ConversationMemory(FakeLLM())

    memory.summary = "The user's name is Varun."

    assert memory.verify_important_fact("Varun") is True
    assert memory.verify_important_fact("Arun") is False
    assert memory.verify_important_fact("") is False
    
def test_empty_summary_does_not_erase_conversation():

    class EmptySummaryLLM(FakeLLM):

        def summarize(self, messages):
            return ""

    memory = ConversationMemory(EmptySummaryLLM())

    # Add enough messages to exceed the summary threshold.
    memory.add_message(
        "user",
        "My name is Kalyana Sundar and my order ID is 1001."
    )

    for i in range(100):

        memory.add_message(
            "user",
            f"Explain machine learning topic {i}. "
            + ("Please explain this in detail. " * 15)
        )

        memory.add_message(
            "assistant",
            f"Machine learning explanation {i}. "
            + ("This is an example explanation. " * 15)
        )

    original_messages = [
        message.copy()
        for message in memory.messages
    ]

    original_summary = memory.summary

    # Empty LLM response should not erase existing messages.
    result = memory.summarize_old_messages()

    assert result is False
    assert memory.messages == original_messages
    assert memory.summary == original_summary

    # Important facts should still be available.
    assert memory.important_facts["name"] == "Kalyana Sundar"
    assert memory.important_facts["order_id"] == "1001"
    
def test_preserve_important_facts_uses_exact_matching():

    memory = ConversationMemory(FakeLLM())

    memory.important_facts["name"] = "Arun"
    memory.summary = "The user's name is Varun."

    memory.preserve_important_facts()

    assert "User name: Arun" in memory.summary
def test_prepare_messages_stops_when_summarization_fails():
    """Ensure failed summarisation stops the LLM request."""

    memory = ConversationMemory(FakeLLM())

    memory.summarize_old_messages = lambda: False

    memory.split_summary_and_history = lambda: [
        {"role": "user", "content": "My name is Arun"}
    ]

    memory.counter.count_messages = lambda messages: 2500

    with pytest.raises(RuntimeError, match="Conversation summarisation failed"):
        memory.prepare_messages()


def test_chat_rolls_back_failed_summarization_and_retry_does_not_duplicate_user_message():
    """A failed preparation must not store the user message or call the LLM."""

    class RecordingFakeLLM(FakeLLM):
        def __init__(self):
            self.chat_calls = 0

        def chat(self, messages, max_tokens=1000):
            self.chat_calls += 1
            return "Retry succeeded."

    fake_llm = RecordingFakeLLM()
    memory = ConversationMemory(fake_llm)

    memory.add_message("user", "Existing conversation context.")
    original_messages = [
        message.copy()
        for message in memory.messages
    ]
    original_summary = memory.summary
    original_facts = memory.important_facts.copy()

    # Force the summary threshold to be exceeded and make summarisation fail.
    original_count_messages = memory.counter.count_messages
    memory.counter.count_messages = lambda messages: 2500
    memory.summarize_old_messages = lambda: False

    with pytest.raises(
        RuntimeError,
        match="Conversation summarisation failed"
    ):
        memory.chat("Please retry this request.")

    # The failed attempt must restore the complete prior memory state.
    assert memory.messages == original_messages
    assert memory.summary == original_summary
    assert memory.important_facts == original_facts

    # The normal LLM request must not run after failed preparation.
    assert fake_llm.chat_calls == 0

    # Restore real token counting and retry the same user message.
    memory.counter.count_messages = original_count_messages
    answer = memory.chat("Please retry this request.")

    assert answer == "Retry succeeded."
    assert fake_llm.chat_calls == 1

    # The retried user message must appear exactly once.
    matching_user_messages = [
        message
        for message in memory.messages
        if (
            message.get("role") == "user"
            and message.get("content") == "Please retry this request."
        )
    ]
    assert len(matching_user_messages) == 1


def test_oversized_latest_turn_is_preserved_during_summarization():
    """Older turns may be summarised, but the latest user turn stays active."""
    from conversation.config import HISTORY_BUDGET, SUMMARY_THRESHOLD

    memory = ConversationMemory(FakeLLM())

    # Add an earlier complete turn that should be eligible for summarisation.
    memory.add_message("user", "Earlier conversation: remember project context.")
    memory.add_message(
        "assistant",
        "The earlier project context has been recorded.",
    )

    # Build a latest user turn that exceeds the summary threshold but still
    # fits the history budget. This reproduces the edge case that previously
    # allowed the latest turn to be included in the old-message summary.
    latest_content = "latest request detail " * 700
    latest_message = {"role": "user", "content": latest_content}

    while (
        memory.counter.count_messages([latest_message]) <= SUMMARY_THRESHOLD
    ):
        latest_content += " latest request detail"
        latest_message = {"role": "user", "content": latest_content}

    latest_turn_tokens = memory.counter.count_messages([latest_message])
    assert latest_turn_tokens > SUMMARY_THRESHOLD
    assert latest_turn_tokens <= HISTORY_BUDGET

    memory.add_message("user", latest_content)

    # The full history is above the threshold, so older content must be
    # summarised while the oversized latest user turn remains untouched.
    assert memory.history_token_count() > SUMMARY_THRESHOLD
    result = memory.summarize_old_messages()

    assert result is True
    assert memory.summary
    assert latest_content not in memory.summary

    latest_user_messages = [
        message
        for message in memory.messages
        if (
            message.get("role") == "user"
            and message.get("content") == latest_content
        )
    ]
    assert len(latest_user_messages) == 1

def test_prepare_messages_continues_when_latest_turn_exceeds_threshold():
    """A single oversized-but-valid latest turn needs no summarisation."""
    from conversation.config import HISTORY_BUDGET, SUMMARY_THRESHOLD

    memory = ConversationMemory(FakeLLM())

    # Increase the message gradually to avoid exceeding HISTORY_BUDGET.
    content = ""

    while memory.counter.count_messages([
        {"role": "user", "content": content}
    ]) <= SUMMARY_THRESHOLD:
        content += " memory"

    latest_tokens = memory.counter.count_messages([
        {"role": "user", "content": content}
    ])

    assert SUMMARY_THRESHOLD < latest_tokens <= HISTORY_BUDGET

    memory.add_message("user", content)

    prepared = memory.prepare_messages()

    # The latest user request must remain in active history.
    assert prepared[-1]["role"] == "user"
    assert prepared[-1]["content"] == content

    # No summary should be generated because there are no older turns.
    assert memory.summary == ""


def test_finalize_rolls_back_state_when_sliding_window_fails():
    """Failed finalisation must restore all previous memory state."""

    memory = ConversationMemory(FakeLLM())

    memory.summary = "Previous summary: User name is Arun."
    memory.important_facts = {
        "name": "Arun",
        "order_id": "1001",
    }

    memory.add_message("user", "What is the status of my order?")
    memory.add_message("assistant", "I can help check your order.")

    original_messages = [
        message.copy()
        for message in memory.messages
    ]
    original_summary = memory.summary
    original_facts = memory.important_facts.copy()

    # Force sliding_window() to fail after the new summary is generated.
    def failing_sliding_window():
        raise ValueError("Simulated sliding-window failure")

    memory.sliding_window = failing_sliding_window

    with pytest.raises(
        ValueError,
        match="Simulated sliding-window failure"
    ):
        memory.finalize()

    # Verify complete rollback.
    assert memory.messages == original_messages
    assert memory.summary == original_summary
    assert memory.important_facts == original_facts