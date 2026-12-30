import re
from copy import deepcopy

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
        """Append one message and extract facts from user messages."""
        if not isinstance(role, str) or not role.strip():
            raise ValueError("Message role must be a non-empty string.")

        if content is None:
            raise ValueError("Message content cannot be None.")

        normalized_role = role.strip().lower()
        self.messages.append({
            "role": normalized_role,
            "content": str(content)
        })

        if normalized_role == "user":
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
            r"\border\s*(?:id|number)\s*(?:is|:)?\s*#?([A-Za-z0-9-]+)",
            r"\border\s*#\s*([A-Za-z0-9-]+)"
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

    def get_recent_turns(self, messages=None):
        """Return the last configured number of complete user turns."""
        if messages is None:
            messages = self.get_history()

        turns = []
        current_turn = []
        preamble = []

        for message in messages:
            role = message.get("role")

            if role == "user":
                if current_turn:
                    turns.append(current_turn)
                current_turn = preamble + [message]
                preamble = []
            elif current_turn:
                current_turn.append(message)
            else:
                preamble.append(message)

        if current_turn:
            turns.append(current_turn)
        elif preamble:
            # Preserve assistant/tool messages when no user turn exists.
            turns.append(preamble)

        if MAX_RECENT_TURNS <= 0:
            return []

        return turns[-MAX_RECENT_TURNS:]

    def get_recent_messages(self, messages=None):
        """
        Return messages belonging to the last N complete turns.
        """

        recent_turns = self.get_recent_turns(messages)

        return [
            message
            for turn in recent_turns
            for message in turn
        ]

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
        """Keep the newest complete turns within the history token budget."""
        history = self.split_summary_and_history()

        summary_message = []
        if self.summary:
            summary_message = [{"role": "assistant", "content": self.summary}]

        summary_tokens = self.counter.count_messages(summary_message)
        if summary_tokens > HISTORY_BUDGET:
            raise ValueError(
                "Conversation summary exceeds history budget. "
                f"Summary tokens: {summary_tokens}; "
                f"history budget: {HISTORY_BUDGET}. "
                "Shorten the summary before continuing."
            )

        remaining_budget = HISTORY_BUDGET - summary_tokens
        candidate_turns = self.get_recent_turns(history)
        selected_turns = []
        used_tokens = 0

        # Add newest turns first, but never split a user turn.
        for turn_messages in reversed(candidate_turns):
            turn_tokens = self.counter.count_messages(turn_messages)

            if used_tokens + turn_tokens > remaining_budget:
                if not selected_turns:
                    raise ValueError(
                        "The most recent conversation turn exceeds the "
                        "available history budget. "
                        f"Turn tokens: {turn_tokens}; "
                        f"available budget: {remaining_budget}. "
                        "Shorten the latest turn before continuing."
                    )
                break

            selected_turns.append(turn_messages)
            used_tokens += turn_tokens

        selected_turns.reverse()
        recent_messages = [
            message
            for turn in selected_turns
            for message in turn
        ]

        rebuilt = [{"role": "system", "content": SYSTEM_PROMPT}]
        if self.summary:
            rebuilt.append({"role": "assistant", "content": self.summary})
        rebuilt.extend(recent_messages)
        self.messages = rebuilt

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
        """
        Summarise older conversation turns while always preserving the newest
        complete user turn as active conversation history.

        The newest turn is never moved into the summary just because it alone
        exceeds SUMMARY_THRESHOLD. If that turn cannot fit HISTORY_BUDGET,
        fail clearly rather than silently dropping the user's latest request.
        """
        history = self.split_summary_and_history()
        history_tokens = self.counter.count_messages(history)

        print(
            f"\\nHistory tokens before summarisation: {history_tokens}",
            flush=True,
        )
        print(f"Summary threshold: {SUMMARY_THRESHOLD}", flush=True)

        if not force and history_tokens <= SUMMARY_THRESHOLD:
            print("Summary threshold not reached.", flush=True)
            return False

        if not history:
            print("No conversation history available to summarise.", flush=True)
            return False

        # Always retain the newest complete user turn as active history.
        turns = self.get_recent_turns(history)
        if not turns:
            raise ValueError(
                "No complete recent conversation turn is available. "
                "Check MAX_RECENT_TURNS and the conversation message roles."
            )

        latest_turn = turns[-1]
        latest_turn_tokens = self.counter.count_messages(latest_turn)

        if latest_turn_tokens > HISTORY_BUDGET:
            raise ValueError(
                "The latest conversation turn exceeds the history budget and "
                "cannot safely be sent to the LLM. "
                f"Turn tokens: {latest_turn_tokens}; "
                f"history budget: {HISTORY_BUDGET}. "
                "Shorten the latest user message and try again."
            )

        # Keep the latest turn unconditionally. Add earlier turns only while
        # the retained history remains within the summary threshold.
        selected_turns = [latest_turn]
        retained_tokens = latest_turn_tokens

        for turn_messages in reversed(turns[:-1]):
            turn_tokens = self.counter.count_messages(turn_messages)
            if retained_tokens + turn_tokens > SUMMARY_THRESHOLD:
                break
            selected_turns.append(turn_messages)
            retained_tokens += turn_tokens

        selected_turns.reverse()
        recent_messages = [
            message
            for turn_messages in selected_turns
            for message in turn_messages
        ]

        recent_count = len(recent_messages)
        old_messages = history[:-recent_count] if recent_count else history

        if not old_messages:
            # Nothing needs summarising. This is a successful no-op, not a
            # summarisation failure: the latest turn remains in active history
            # and sliding_window() will still enforce HISTORY_BUDGET.
            print(
                "No older messages available for summarisation; "
                "the latest turn remains in active history.",
                flush=True,
            )
            return True

        print("\\nSummarising older conversation...", flush=True)

        summarisation_input = []
        if self.summary:
            summarisation_input.append({
                "role": "assistant",
                "content": self.summary,
            })
        summarisation_input.extend(old_messages)

        facts = self.get_verified_facts()
        if facts:
            summarisation_input.append({
                "role": "user",
                "content": facts,
            })

        new_summary = self.summarize_in_chunks(summarisation_input)
        if not new_summary or not new_summary.strip():
            print(
                "Summary generation returned empty content; "
                "the original conversation history is preserved.",
                flush=True,
            )
            return False

        # Commit only after a valid summary has been generated.
        previous_summary = self.summary
        self.summary = new_summary.strip()
        self.preserve_important_facts()

        summary_tokens = self.counter.count_messages([{
            "role": "assistant",
            "content": self.summary,
        }])
        if summary_tokens > HISTORY_BUDGET:
            self.summary = previous_summary
            raise ValueError(
                "The generated summary, including preserved facts, exceeds "
                "the history budget. Original summary and history preserved. "
                f"Summary tokens: {summary_tokens}; "
                f"history budget: {HISTORY_BUDGET}."
            )

        self.messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "assistant", "content": self.summary},
            *recent_messages,
        ]

        print("Summary updated successfully.", flush=True)
        print(
            "Summary token count:",
            self.counter.count_text(self.summary),
            flush=True,
        )
        print(
            "Recent active-turn token count:",
            latest_turn_tokens,
            flush=True,
        )
        return True

    # --------------------------------------------------
    # SUMMARISE IN CHUNKS
    # --------------------------------------------------

    def summarize_in_chunks(self, messages):
        """Summarise messages in budget-checked chunks and cap final size."""
        if not messages:
            return ""

        chunk_limit = 1500

        def make_chunks(items):
            chunks = []
            current_chunk = []
            current_tokens = 0

            for message in items:
                message_tokens = self.counter.count_messages([message])
                if current_chunk and current_tokens + message_tokens > chunk_limit:
                    chunks.append(current_chunk)
                    current_chunk = []
                    current_tokens = 0

                current_chunk.append(message)
                current_tokens += message_tokens

            if current_chunk:
                chunks.append(current_chunk)
            return chunks

        def summarise_batch(batch, label):
            summary_messages = self.llm.build_summary_messages(batch)
            self.budget.check_budget(
                summary_messages,
                context="",
                output_tokens=SUMMARY_TARGET_TOKENS
            )
            result = self.llm.summarize(batch)
            if not isinstance(result, str) or not result.strip():
                raise ValueError(f"{label} returned an empty summary.")
            return result.strip()

        try:
            chunks = make_chunks(messages)
            summaries = []

            for index, chunk in enumerate(chunks, start=1):
                print(
                    f"Summarising chunk {index}/{len(chunks)}...",
                    flush=True
                )
                summaries.append(summarise_batch(chunk, f"Chunk {index}"))

            combined = "\n\n".join(summaries).strip()

            # Multiple chunk summaries can exceed the history budget.
            # Reduce them in additional passes, with a hard stop to avoid
            # infinite loops if the model repeatedly produces long output.
            for reduction_pass in range(1, 4):
                if self.counter.count_text(combined) <= HISTORY_BUDGET:
                    return combined

                reduction_messages = [{
                    "role": "user",
                    "content": (
                        "Combine and compress the following summaries into "
                        "one concise, accurate summary. Preserve names, IDs, "
                        "decisions, dates, and unresolved actions.\n\n"
                        + combined
                    )
                }]
                print(
                    f"Reducing combined summary (pass {reduction_pass})...",
                    flush=True
                )
                combined = summarise_batch(
                    reduction_messages,
                    f"Summary reduction pass {reduction_pass}"
                )

            if self.counter.count_text(combined) > HISTORY_BUDGET:
                raise ValueError(
                    "Generated summary still exceeds the history budget "
                    "after three reduction passes."
                )

            return combined

        except Exception as exc:
            print(f"Summary generation failed: {exc}", flush=True)
            return ""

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
        """Summarise old turns when needed, then enforce the sliding window."""
        actual_history = self.split_summary_and_history()
        history_tokens = self.counter.count_messages(actual_history)

        print(
            f"\nActual conversation history tokens: {history_tokens}",
            flush=True
        )

        if history_tokens > SUMMARY_THRESHOLD:
            summary_updated = self.summarize_old_messages()

            if not summary_updated:
                raise RuntimeError(
                    "Conversation summarisation failed. "
                    "The original conversation history has been preserved. "
                    "LLM request was stopped to prevent context loss."
                )

        # Apply the sliding window before every LLM request.
        tokens_before_window = self.counter.count_messages(
            self.split_summary_and_history()
        )
        self.sliding_window()
        tokens_after_window = self.counter.count_messages(
            self.split_summary_and_history()
        )

        print(
            f"History tokens before sliding window: {tokens_before_window}",
            flush=True
        )
        print(
            f"History tokens after sliding window: {tokens_after_window}",
            flush=True
        )

        return self.messages

    # --------------------------------------------------
    # CHAT
    # --------------------------------------------------

    def chat(self, user_message):
        """
        Add a user message, prepare a budget-safe prompt, and call the LLM.

        The operation is transactional: if preparation, budget validation, or
        the LLM call fails, restore the previous memory state. This prevents
        duplicate user messages and partial summaries when the caller retries.
        """
        if user_message is None or not str(user_message).strip():
            raise ValueError("User message cannot be empty.")

        # Snapshot all mutable memory state before making changes.
        previous_messages = deepcopy(self.messages)
        previous_summary = self.summary
        previous_facts = self.important_facts.copy()

        try:
            self.add_message("user", str(user_message))

            # Prepare system prompt, summary and recent history.
            messages = self.prepare_messages()

            # Check every budget before making the normal LLM request.
            budget_info = self.budget.check_budget(
                messages,
                context="",
                output_tokens=OUTPUT_BUDGET
            )

            print("\nToken Budget:", flush=True)
            print(budget_info, flush=True)

            # Generate response only after all preparation and budget checks.
            answer = self.llm.chat(
                messages,
                max_tokens=OUTPUT_BUDGET
            )

            if answer is None or not str(answer).strip():
                raise ValueError("The LLM returned an empty response.")

            answer = str(answer)
            self.add_message("assistant", answer)
            return answer

        except Exception:
            # Restore the complete pre-call state. A retry will not duplicate
            # the user message or retain a partially updated summary/fact set.
            self.messages = previous_messages
            self.summary = previous_summary
            self.important_facts = previous_facts
            raise

    # --------------------------------------------------
    # FINALISE CONVERSATION MEMORY
    # --------------------------------------------------

    def finalize(self):
        """Create a final compact summary without losing history on failure."""
        print("\nFinalising conversation memory...", flush=True)

        history = self.split_summary_and_history()
        final_input = []

        if self.summary:
            final_input.append({"role": "assistant", "content": self.summary})
        final_input.extend(history)

        facts = self.get_verified_facts()
        if facts:
            final_input.append({"role": "user", "content": facts})

        final_summary = self.summarize_in_chunks(final_input) if final_input else ""

        if final_summary and final_summary.strip():
            # Finalisation is transactional. If summary validation or the
            # sliding window fails, restore every mutable memory field.
            previous_messages = deepcopy(self.messages)
            previous_summary = self.summary
            previous_facts = self.important_facts.copy()

            try:
                self.summary = final_summary.strip()
                self.preserve_important_facts()

                summary_tokens = self.counter.count_messages([{
                    "role": "assistant",
                    "content": self.summary,
                }])
                if summary_tokens > HISTORY_BUDGET:
                    raise ValueError(
                        "Final summary exceeds the history budget. "
                        f"Summary tokens: {summary_tokens}; "
                        f"history budget: {HISTORY_BUDGET}."
                    )

                self.sliding_window()

            except Exception:
                self.messages = previous_messages
                self.summary = previous_summary
                self.important_facts = previous_facts
                raise
        else:
            print(
                "Final summary was not updated; original conversation "
                "history has been preserved.",
                flush=True
            )

        print("\nFinal conversation summary prepared.", flush=True)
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