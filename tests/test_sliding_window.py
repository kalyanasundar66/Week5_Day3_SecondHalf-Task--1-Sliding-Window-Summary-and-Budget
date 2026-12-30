from conversation.memory_manager import ConversationMemory


class FakeLLM:

    def chat(self, messages, max_tokens=1000):
        return "Test response"

    def summarize(self, messages):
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