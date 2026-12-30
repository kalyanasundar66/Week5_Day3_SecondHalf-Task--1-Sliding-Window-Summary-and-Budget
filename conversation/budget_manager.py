from conversation.config import (
    SYSTEM_BUDGET,
    HISTORY_BUDGET,
    CONTEXT_BUDGET,
    OUTPUT_BUDGET,
    TOTAL_BUDGET
)


class BudgetExceededError(Exception):
    pass


class BudgetManager:

    def __init__(self, counter):
        self.counter = counter

    def check_budget(
        self,
        messages,
        context="",
        output_tokens=OUTPUT_BUDGET
    ):

        system_messages = [
            m for m in messages
            if m["role"] == "system"
        ]

        history_messages = [
            m for m in messages
            if m["role"] != "system"
        ]

        system_tokens = self.counter.count_messages(
            system_messages
        )

        history_tokens = self.counter.count_messages(
            history_messages
        )

        context_tokens = self.counter.count_text(
            context
        )

        if system_tokens > SYSTEM_BUDGET:
            raise BudgetExceededError(
                f"System budget exceeded: {system_tokens}"
            )

        if history_tokens > HISTORY_BUDGET:
            raise BudgetExceededError(
                f"History budget exceeded: {history_tokens}"
            )

        if context_tokens > CONTEXT_BUDGET:
            raise BudgetExceededError(
                f"Context budget exceeded: {context_tokens}"
            )

        if output_tokens > OUTPUT_BUDGET:
            raise BudgetExceededError(
                f"Output budget exceeded: {output_tokens}"
            )

        total = (
            system_tokens
            + history_tokens
            + context_tokens
            + output_tokens
        )

        if total > TOTAL_BUDGET:
            raise BudgetExceededError(
                f"Total token budget exceeded: {total}"
            )

        return {
            "system": system_tokens,
            "history": history_tokens,
            "context": context_tokens,
            "output": output_tokens,
            "total": total,
            "remaining": TOTAL_BUDGET - total
        }