
from conversation.llm_client import LLMClient
from conversation.memory_manager import ConversationMemory


def main():

    print("=" * 65, flush=True)

    print(
        "SLIDING WINDOW, SUMMARY AND BUDGET",
        flush=True
    )

    print("=" * 65, flush=True)

    # Initialize LLM
    llm = LLMClient()

    # Initialize conversation memory
    memory = ConversationMemory(llm)

    # -----------------------------------------
    # 20 CONVERSATION QUESTIONS
    # -----------------------------------------

    questions = [

        "My name is Arun and my order ID is 1001. "
        "Please remember these important details.",

        "I am learning Python programming. Explain Python "
        "and its applications with practical examples.",

        "I want to become a machine learning engineer. "
        "Explain the skills and technologies required.",

        "Explain artificial intelligence in detail with "
        "real-world applications and examples.",

        "What is the difference between AI and machine "
        "learning? Explain with examples.",

        "Explain supervised learning, including algorithms "
        "and practical applications.",

        "What is unsupervised learning? Explain clustering "
        "and dimensionality reduction.",

        "Explain neural networks and their working principles "
        "with practical examples.",

        "What is deep learning? Explain CNN, RNN and "
        "transformer architectures.",

        "Explain natural language processing and its "
        "applications in business.",

        "What is a large language model? Explain how "
        "LLMs are trained and used.",

        "Explain how an AI chatbot works and how it "
        "maintains conversation history.",

        "What is prompt engineering? Explain techniques "
        "for improving LLM responses.",

        "Explain retrieval augmented generation and "
        "how RAG applications work.",

        "What is a vector database? Explain embeddings, "
        "similarity search and indexing.",

        "Explain text embeddings and their importance "
        "in semantic search applications.",

        "What is conversation memory? Explain short-term "
        "and long-term memory in AI applications.",

        "Explain tokenisation, token counting and "
        "context window limitations.",

        "What is a sliding window? Explain how it reduces "
        "conversation history and token consumption.",

        "Summarise our discussion and tell me what "
        "important information you remember about me."

    ]

    print(
        "\nTotal conversation turns:",
        len(questions),
        flush=True
    )

    print(
        "\nStarting conversation...\n",
        flush=True
    )

    # -----------------------------------------
    # RUN 20-TURN CONVERSATION
    # -----------------------------------------

    for turn, question in enumerate(
        questions,
        start=1
    ):

        print(
            "\n" + "=" * 65,
            flush=True
        )

        print(
            f"TURN {turn}/{len(questions)}",
            flush=True
        )

        print(
            "=" * 65,
            flush=True
        )

        # Token count before processing
        before = memory.history_token_count()

        print(
            f"\nHistory before trimming: {before} tokens",
            flush=True
        )

        print(
            "\nUser:",
            question,
            flush=True
        )

        # Get LLM response
        try:

            answer = memory.chat(question)

        except Exception as error:

            print(
                f"\nTurn {turn} failed: {error}",
                flush=True
            )

            print(
                "Stopping conversation.",
                flush=True
            )

            return

        print(
            "\nAssistant:",
            answer,
            flush=True
        )

        # Token count after processing
        after = memory.history_token_count()

        print(
            f"\nHistory after processing: {after} tokens",
            flush=True
        )

        # Summarisation status
        if memory.summary:

            print(
                "\nConversation summary: Available",
                flush=True
            )

        else:

            print(
                "\nConversation summary: Not generated yet",
                flush=True
            )

    # -----------------------------------------
    # FINALISE MEMORY
    # -----------------------------------------

    memory.finalize()

    # -----------------------------------------
    # FINAL MEMORY VERIFICATION
    # -----------------------------------------

    print(
        "\n" + "=" * 65,
        flush=True
    )

    print(
        "FINAL MEMORY VERIFICATION",
        flush=True
    )

    print(
        "=" * 65,
        flush=True
    )

    print(
        "\nConversation Summary:",
        flush=True
    )

    print(
        memory.summary,
        flush=True
    )

    # Verify important facts
    name_found = memory.verify_important_fact(
        "Arun"
    )

    order_found = memory.verify_important_fact(
        "1001"
    )

    print(
        "\nImportant Fact Verification:",
        flush=True
    )

    print(
        f"User name (Arun): "
        f"{'PASS' if name_found else 'FAIL'}",
        flush=True
    )

    print(
        f"Order ID (1001): "
        f"{'PASS' if order_found else 'FAIL'}",
        flush=True
    )

    print(
        "\nFinal History Token Count:",
        flush=True
    )

    print(
        memory.history_token_count(),
        "tokens",
        flush=True
    )

    # Display final memory
    memory.display_memory()

    print(
        "\n" + "=" * 65,
        flush=True
    )

    print(
        "20-TURN CONVERSATION COMPLETED",
        flush=True
    )

    print(
        "=" * 65,
        flush=True
    )


if __name__ == "__main__":

    main()
