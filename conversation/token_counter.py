
import tiktoken


class TokenCounter:

    def __init__(self, model="gpt-4o"):

        try:
            self.encoder = tiktoken.encoding_for_model(model)

        except KeyError:
            self.encoder = tiktoken.get_encoding(
                "cl100k_base"
            )

    def count_text(self, text):

        return len(
            self.encoder.encode(str(text))
        )

    def count_messages(self, messages):

        total = 0

        for message in messages:

            total += self.count_text(
                message.get("role", "")
            )

            total += self.count_text(
                message.get("content", "")
            )

            # Approximate message formatting overhead.
            total += 4

        return total

    def count_conversation(self, messages):

        return self.count_messages(messages)
