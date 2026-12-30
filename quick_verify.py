
from conversation.memory_manager import ConversationMemory
from conversation.config import (
    SUMMARY_THRESHOLD,
    HISTORY_BUDGET,
    SYSTEM_PROMPT,
)


class FakeLLM:
    """Simulates an LLM without making API calls."""

    def build_summary_messages(self, messages):
        conversation = "\n".join(
            f"{message['role']}: {message['content']}"
            for message in messages
        )

        return [
            {
                "role": "system",
                "content": "Summarise the conversation."
            },
            {
                "role": "user",
                "content": conversation
            }
        ]

    def summarize(self, messages):
        return (
            "The conversation discussed machine learning, "
            "customer support and previous questions."
        )

    def chat(self, messages, max_tokens=None):
        return "This is a simulated response."


def main():

    print("=" * 55)
    print("QUICK CONVERSATION MEMORY VERIFICATION")
    print("=" * 55)

    memory = ConversationMemory(FakeLLM())

    # Add important facts.
    memory.add_message(
        "user",
        "My name is Arun. My order ID is 1001."
    )

    memory.add_message(
        "assistant",
        "Hello Arun. I can help with order 1001."
    )

    # Add conversation history until threshold is exceeded.
    i = 0

    while memory.history_token_count() <= SUMMARY_THRESHOLD:

        memory.add_message(
            "user",
            f"Explain machine learning topic {i}. "
            + ("Please explain this in detail. " * 8)
        )

        memory.add_message(
            "assistant",
            f"Machine learning explanation {i}. "
            + ("This is an example explanation. " * 8)
        )

        i += 1

    print("\n1. TOKEN COUNT BEFORE SUMMARISATION")
    print("History tokens:", memory.history_token_count())
    print("Summary threshold:", SUMMARY_THRESHOLD)

    # Summarise older messages.
    print("\n2. SUMMARISATION")

    result = memory.summarize_old_messages()

    print("Summarisation successful:", result)

    # Apply sliding window.
    print("\n3. SLIDING WINDOW")

    memory.sliding_window()

    print("System prompt preserved:",
          memory.messages[0]["content"] == SYSTEM_PROMPT)

    print("History tokens after trimming:",
          memory.history_token_count())

    print("History budget:", HISTORY_BUDGET)

    # Verify important facts.
    print("\n4. IMPORTANT FACT VERIFICATION")

    name_ok = memory.verify_important_fact("Arun")
    order_ok = memory.verify_important_fact("1001")

    print("Name Arun preserved:", name_ok)
    print("Order ID 1001 preserved:", order_ok)

    # Final results.
    print("\n5. FINAL RESULTS")

    checks = {
        "Summary generated": bool(memory.summary),
        "System prompt preserved":
            memory.messages[0]["content"] == SYSTEM_PROMPT,
        "Name preserved": name_ok,
        "Order ID preserved": order_ok,
        "History within budget":
            memory.history_token_count() <= HISTORY_BUDGET,
    }

    for check, passed in checks.items():
        print(f"{check}: {'PASS' if passed else 'FAIL'}")

    print("\nTotal checks:", len(checks))
    print("Passed:", sum(checks.values()))
    print("Failed:", len(checks) - sum(checks.values()))

    print("\n" + "=" * 55)
    print("VERIFICATION COMPLETED")
    print("=" * 55)


if __name__ == "__main__":
    main()
