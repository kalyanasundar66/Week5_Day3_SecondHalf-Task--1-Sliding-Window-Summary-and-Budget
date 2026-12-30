import re

from conversation.config import (
    SYSTEM_PROMPT,
    SUMMARY_THRESHOLD,
    MAX_RECENT_TURNS,
    SUMMARY_TARGET_TOKENS,
    OUTPUT_BUDGET,
    HISTORY_BUDGET,
)

from conversation.token_counter import TokenCounter
from conversation.budget_manager import BudgetManager


class ConversationMemory:

    def __init__(self, llm):

        self.llm = llm

        self.counter = TokenCounter()
        self.budget = BudgetManager(self.counter)

        self.messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            }
        ]

        self.summary = ""
        self.important_facts = {}

    # --------------------------------------------------
    # ADD MESSAGE
    # --------------------------------------------------

    def add_message(self, role, content):

        self.messages.append({
            "role": role,
            "content": str(content)
        })

        if role == "user":
            self.extract_important_facts(content)

    # --------------------------------------------------
    # GET CONVERSATION HISTORY
    # --------------------------------------------------

    def get_history(self):

        return [
            message
            for message in self.messages
            if message.get("role") != "system"
        ]

    # --------------------------------------------------
    # COUNT HISTORY TOKENS
    # --------------------------------------------------

    def history_token_count(self):

        return self.counter.count_messages(
            self.get_history()
        )

    # --------------------------------------------------
    # EXTRACT IMPORTANT FACTS
    # --------------------------------------------------

    def extract_important_facts(self, text):

        text = str(text)

        # Extract name only from explicit name statements.
        name_pattern = (
            r"\bmy name is\s+"
            r"([A-Za-z][A-Za-z'-]*"
            r"(?:\s+[A-Za-z][A-Za-z'-]*){0,3}?)"
            r"(?=\s+(?:and|but|my|i|order|email|phone)\b|[.,;!?]|$)"
        )

        name_match = re.search(
            name_pattern,
            text,
            re.IGNORECASE
        )

        if name_match:

            self.important_facts["name"] = (
                name_match.group(1).strip()
            )

        # Extract order ID.
        order_patterns = [
            r"\border\s*(?:id|number)\s*(?:is|:)?\s*#?(\d+)",
            r"\border\s*#\s*(\d+)"
        ]

        for pattern in order_patterns:

            order_match = re.search(
                pattern,
                text,
                re.IGNORECASE
            )

            if order_match:

                self.important_facts["order_id"] = (
                    order_match.group(1)
                )

                break

    # --------------------------------------------------
    # GET VERIFIED FACTS
    # --------------------------------------------------

    def get_verified_facts(self):

        facts = []

        name = self.important_facts.get("name")
        order_id = self.important_facts.get("order_id")

        if name:

            facts.append(
                f"User name: {name}"
            )

        if order_id:

            facts.append(
                f"Order ID: {order_id}"
            )

        if not facts:
            return ""

        return (
            "Verified user facts:\n"
            + "\n".join(facts)
        )

    # --------------------------------------------------
    # SPLIT SUMMARY AND HISTORY
    # --------------------------------------------------

    def split_summary_and_history(self):

        summary_contents = set()

        if self.summary:
            summary_contents = {
                self.summary,
                "Summary of earlier conversation:\n" + self.summary
            }

        history = [
            message
            for message in self.get_history()
            if not (
                message.get("role") == "assistant"
                and message.get("content", "") in summary_contents
            )
        ]

        return history

    # --------------------------------------------------
    # GET RECENT MESSAGES
    # --------------------------------------------------

    def get_recent_messages(self, messages=None):

        if messages is None:
            messages = self.get_history()

        recent_count = MAX_RECENT_TURNS * 2

        return messages[-recent_count:]

    # --------------------------------------------------
    # REBUILD MESSAGES
    # --------------------------------------------------

    def rebuild_messages(self):

        rebuilt = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            }
        ]

        if self.summary:

            rebuilt.append({
                "role": "assistant",
                "content": (
                    "Summary of earlier conversation:\n"
                    + self.summary
                )
            })

        # Identify both possible formats of the stored summary.
        summary_contents = set()

        if self.summary:
            summary_contents = {
                self.summary,
                "Summary of earlier conversation:\n" + self.summary
            }

        # Remove any existing summary from normal history.
        history = [
            message
            for message in self.get_history()
            if not (
                message.get("role") == "assistant"
                and message.get("content", "") in summary_contents
            )
        ]

        rebuilt.extend(history)

        return rebuilt

    # --------------------------------------------------
    # TOKEN-AWARE SLIDING WINDOW
    # --------------------------------------------------

    def sliding_window(self):

        # Get conversation history without the system prompt.
        history = self.get_history()

        # Remove any previously stored summary from normal history.
        summary_contents = set()

        if self.summary:
            summary_contents = {
                self.summary,
                "Summary of earlier conversation:\n" + self.summary
            }

        history = [
            message
            for message in history
            if not (
                message.get("role") == "assistant"
                and message.get("content", "") in summary_contents
            )
        ]

        # Count the current summary separately.
        summary_message = []

        if self.summary:
            summary_message = [
                {
                    "role": "assistant",
                    "content": self.summary
                }
            ]

        summary_tokens = self.counter.count_messages(
            summary_message
        )

        # Never allow the summary alone to exceed the history budget.
        if summary_tokens > HISTORY_BUDGET:

            raise ValueError(
                f"Conversation summary exceeds history budget. "
                f"Summary tokens: {summary_tokens}, "
                f"History budget: {HISTORY_BUDGET}. "
                "The summary must be shortened before continuing."
            )

        remaining_budget = HISTORY_BUDGET - summary_tokens

        # Select the most recent messages that fit.
        recent_messages = []
        used_tokens = 0

        recent_limit = MAX_RECENT_TURNS * 2

        candidate_messages = history[-recent_limit:]

        for message in reversed(candidate_messages):

            message_tokens = self.counter.count_messages(
                [message]
            )

            if used_tokens + message_tokens > remaining_budget:
                break

            recent_messages.append(message)
            used_tokens += message_tokens

        recent_messages.reverse()

        # Rebuild the conversation.
        self.messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            }
        ]

        if self.summary:
            self.messages.append({
                "role": "assistant",
                "content": self.summary
            })

        self.messages.extend(recent_messages)

        total_history_tokens = summary_tokens + used_tokens

        print("\nToken-aware sliding window applied.", flush=True)
        print(f"Summary tokens: {summary_tokens}", flush=True)
        print(f"Recent history tokens: {used_tokens}", flush=True)
        print(f"Total history tokens: {total_history_tokens}", flush=True)
        print(f"History budget: {HISTORY_BUDGET}", flush=True)
        print(f"Recent messages retained: {len(recent_messages)}", flush=True)

    # --------------------------------------------------
    # SUMMARISE OLD MESSAGES
    # --------------------------------------------------

    def summarize_old_messages(self, force=False):

        # Get conversation history.
        history = self.get_history()

        # Exclude any previously stored summary from normal history.
        summary_contents = set()

        if self.summary:
            summary_contents = {
                self.summary,
                "Summary of earlier conversation:\n" + self.summary
            }

        history = [
            message
            for message in history
            if not (
                message.get("role") == "assistant"
                and message.get("content", "") in summary_contents
            )
        ]

        # Count only actual conversation history.
        history_tokens = self.counter.count_messages(
            history
        )

        print(
            f"\nHistory tokens before summarisation: "
            f"{history_tokens}",
            flush=True
        )

        print(
            f"Summary threshold: {SUMMARY_THRESHOLD}",
            flush=True
        )

        if (
            not force
            and history_tokens <= SUMMARY_THRESHOLD
        ):

            print(
                "Summary threshold not reached.",
                flush=True
            )

            return False

        recent_messages = self.get_recent_messages(
            history
        )

        recent_count = len(recent_messages)

        old_messages = (
            history[:-recent_count]
            if recent_count
            else history
        )

        if not old_messages:

            print(
                "No older messages available for summarisation.",
                flush=True
            )

            return False

        print(
            "\nSummarising older conversation...",
            flush=True
        )

        summarisation_input = []

        # Include previous summary.
        if self.summary:

            summarisation_input.append({
                "role": "assistant",
                "content": self.summary
            })

        summarisation_input.extend(
            old_messages
        )

        # Include verified important facts.
        facts = self.get_verified_facts()

        if facts:

            summarisation_input.append({
                "role": "user",
                "content": facts
            })

        new_summary = self.summarize_in_chunks(
            summarisation_input
        )

        if new_summary and new_summary.strip():

            self.summary = new_summary.strip()

            self.preserve_important_facts()

            self.messages = [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "assistant",
                    "content": self.summary
                }
            ]

            self.messages.extend(
                recent_messages
            )

            print(
                "Summary updated successfully.",
                flush=True
            )

            print(
                "Summary token count:",
                self.counter.count_text(self.summary),
                flush=True
            )

            return True

        print(
            "Summary generation returned empty content.",
            flush=True
        )

        return False

    # --------------------------------------------------
    # SUMMARISE IN CHUNKS
    # --------------------------------------------------

    def summarize_in_chunks(self, messages):

        if not messages:
            return ""

        chunk_limit = 1500

        chunks = []
        current_chunk = []
        current_tokens = 0

        for message in messages:

            message_tokens = self.counter.count_messages(
                [message]
            )

            if (
                current_chunk
                and current_tokens + message_tokens > chunk_limit
            ):

                chunks.append(current_chunk)

                current_chunk = []
                current_tokens = 0

            current_chunk.append(message)

            current_tokens += message_tokens

        if current_chunk:
            chunks.append(current_chunk)

        summaries = []

        for index, chunk in enumerate(
            chunks,
            start=1
        ):

            print(
                f"Summarising chunk {index}/{len(chunks)}...",
                flush=True
            )

            # Build the exact messages sent to the LLM.
            summary_messages = self.llm.build_summary_messages(
                chunk
            )

            # Check budget before every summarisation call.
            self.budget.check_budget(
                summary_messages,
                context="",
                output_tokens=SUMMARY_TARGET_TOKENS
            )

            chunk_summary = self.llm.summarize(
                chunk
            )

            if not chunk_summary or not chunk_summary.strip():
                print(
                    f"Chunk {index} returned an empty summary. "
                    "Keeping the existing conversation memory.",
                    flush=True
                )
                return ""

            summaries.append(chunk_summary.strip())

        return "\n\n".join(summaries)

    # --------------------------------------------------
    # PRESERVE IMPORTANT FACTS
    # --------------------------------------------------

   
    def preserve_important_facts(self):
        """Preserve important facts using exact word/phrase matching."""

        name = self.important_facts.get("name")
        order_id = self.important_facts.get("order_id")

        missing_facts = []

        if name and not self.verify_important_fact(name):
            missing_facts.append(f"User name: {name}")

        if order_id and not self.verify_important_fact(order_id):
            missing_facts.append(f"Order ID: {order_id}")

        if missing_facts:
            self.summary = (
                self.summary.rstrip()
                + "\n\nVerified user facts:\n"
                + "\n".join(missing_facts)
            )


    # --------------------------------------------------
    # PREPARE MESSAGES FOR LLM
    # --------------------------------------------------

    def prepare_messages(self):

        history_tokens = self.history_token_count()

        if history_tokens > SUMMARY_THRESHOLD:

            self.summarize_old_messages()

            if self.summary:

                self.sliding_window()

            # Sliding window already rebuilds the messages.
            return self.messages

        return self.rebuild_messages()

    # --------------------------------------------------
    # CHAT
    # --------------------------------------------------

    def chat(self, user_message):

        # Store user message.
        self.add_message(
            "user",
            user_message
        )

        # Prepare system prompt, summary and history.
        messages = self.prepare_messages()

        # Check budget before every normal LLM call.
        budget_info = self.budget.check_budget(
            messages,
            context="",
            output_tokens=OUTPUT_BUDGET
        )

        print(
            "\nToken Budget:",
            flush=True
        )

        print(
            budget_info,
            flush=True
        )

        # Generate response.
        answer = self.llm.chat(
            messages,
            max_tokens=OUTPUT_BUDGET
        )

        # Store assistant response.
        self.add_message(
            "assistant",
            answer
        )

        return answer

    # --------------------------------------------------
    # FINALISE CONVERSATION MEMORY
    # --------------------------------------------------

    def finalize(self):

        print(
            "\nFinalising conversation memory...",
            flush=True
        )

        history = self.split_summary_and_history()

        final_input = []

        # Include previous summary.
        if self.summary:

            final_input.append({
                "role": "assistant",
                "content": self.summary
            })

        # Include remaining conversation.
        final_input.extend(history)

        # Include verified facts.
        facts = self.get_verified_facts()

        if facts:

            final_input.append({
                "role": "user",
                "content": facts
            })

        if final_input:

            final_summary = self.summarize_in_chunks(
                final_input
            )

            if final_summary and final_summary.strip():

                self.summary = final_summary.strip()

        # Ensure important facts survive summarisation.
        self.preserve_important_facts()

        # Apply sliding window.
        self.sliding_window()

        print(
            "\nFinal conversation summary prepared.",
            flush=True
        )

        print(
            "Final summary token count:",
            self.counter.count_text(self.summary),
            flush=True
        )

        return self.summary

    # --------------------------------------------------
    # VERIFY IMPORTANT FACT
    # --------------------------------------------------

    def verify_important_fact(self, fact):
        """
        Verify that an important fact exists
        as a complete word or phrase in the summary.
        """

        fact = str(fact).strip().lower()
        summary_text = str(self.summary).lower()

        if not fact:
            return False

        pattern = (
            r"(?<!\w)"
            + re.escape(fact)
            + r"(?!\w)"
        )

        return bool(
            re.search(pattern, summary_text)
        )

    # --------------------------------------------------
    # DISPLAY MEMORY
    # --------------------------------------------------

    def display_memory(self):

        print(
            "\n" + "=" * 65,
            flush=True
        )

        print(
            "CONVERSATION MEMORY",
            flush=True
        )

        print(
            "=" * 65,
            flush=True
        )

        print(
            "\nSummary:",
            flush=True
        )

        print(
            self.summary or "No summary available.",
            flush=True
        )

        print(
            "\nImportant Facts:",
            flush=True
        )

        print(
            self.get_verified_facts()
            or "No important facts found.",
            flush=True
        )

        print(
            "\nRecent History Messages:",
            len(self.get_history()),
            flush=True
        )

        print(
            "\nHistory Token Count:",
            self.history_token_count(),
            flush=True
        )