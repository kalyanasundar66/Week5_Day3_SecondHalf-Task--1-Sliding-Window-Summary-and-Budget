
from openai import OpenAI

from conversation.config import (
    LLM_PROVIDER,
    GROQ_API_KEY,
    GROQ_MODEL,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OUTPUT_BUDGET,
    SUMMARY_TARGET_TOKENS
)

class LLMClient:

    def __init__(self):

        if LLM_PROVIDER == "ollama":

            self.client = OpenAI(
                api_key="ollama",
                base_url=OLLAMA_BASE_URL
            )

            self.model = OLLAMA_MODEL

        elif LLM_PROVIDER == "groq":

            if not GROQ_API_KEY:
                raise ValueError(
                    "GROQ_API_KEY missing in .env"
                )

            self.client = OpenAI(
                api_key=GROQ_API_KEY,
                base_url="https://api.groq.com/openai/v1"
            )

            self.model = GROQ_MODEL

        else:
            raise ValueError(
                f"Unsupported LLM provider: {LLM_PROVIDER}"
            )

        print("\nLLM connection configured.", flush=True)
        print(f"Provider: {LLM_PROVIDER}", flush=True)
        print(f"Model: {self.model}", flush=True)

    # -----------------------------------------
    # CHAT COMPLETION
    # -----------------------------------------

    def chat(self, messages, max_tokens=OUTPUT_BUDGET):

        try:

            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=min(max_tokens, OUTPUT_BUDGET),
                temperature=0.1
            )

            return (
                response.choices[0].message.content or ""
            )

        except Exception as error:

            print(
                "\nLLM Chat Error:",
                error,
                flush=True
            )

            raise

    # -----------------------------------------
    # SUMMARISATION
    # -----------------------------------------

    
    # -----------------------------------------
    # BUILD SUMMARISATION MESSAGES
    # -----------------------------------------

    def build_summary_messages(self, messages):

        summary_prompt = """
You are a conversation memory assistant.

Summarise the supplied conversation accurately.

Preserve:
1. User name
2. Order IDs
3. Dates
4. Important facts
5. User preferences
6. Decisions
7. Unresolved questions

Rules:
- Remove repetitive information.
- Never invent information.
- Do not create fictional names or order IDs.
- Do not insert placeholders.
- Do not write "None specified" unless explicitly stated.
- Keep the summary concise.
- Preserve important factual details.

Return only the factual summary.
"""

        summary_messages = [
            {
                "role": "system",
                "content": summary_prompt
            },
            {
                "role": "user",
                "content": str(messages)
            }
        ]

        return summary_messages

    # -----------------------------------------
    # SUMMARISATION
    # -----------------------------------------

    def summarize(self, messages):

        summary_messages = self.build_summary_messages(messages)

        try:

            response = self.client.chat.completions.create(
                model=self.model,
                messages=summary_messages,
                max_tokens=SUMMARY_TARGET_TOKENS,
                temperature=0.1
            )

            return (
                response.choices[0].message.content or ""
            )

        except Exception as error:

            print(
                "\nSummarisation Error:",
                error,
                flush=True
            )

            raise
