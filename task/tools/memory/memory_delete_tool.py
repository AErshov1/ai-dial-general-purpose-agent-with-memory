from typing import Any

from task.tools.base import BaseTool
from task.tools.memory.memory_store import LongTermMemoryStore
from task.tools.models import ToolCallParams


class DeleteMemoryTool(BaseTool):
    """
    Tool for deleting all long-term memories about the user.

    This permanently removes all stored memories from the system.
    Use with caution - this action cannot be undone.
    """

    def __init__(self, memory_store: LongTermMemoryStore):
        self.memory_store = memory_store

    @property
    def name(self) -> str:
        return "memory_delete"

    @property
    def description(self) -> str:
        return (
            "Delete all long-term memories about the user. "
            "This permanently removes all stored information including preferences, "
            "personal details, goals, and context from previous conversations. "
            "Use only when the user explicitly requests to delete their memories. "
            "This action cannot be undone."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {},
            "required": []
        }

    async def _execute(self, tool_call_params: ToolCallParams) -> str:
        print(f"{'-'*80}\nTOOL CALL: {self.name}\n")
        result = await self.memory_store.delete_all_memories(
            api_key=tool_call_params.api_key,
        )
        tool_call_params.stage.append_content(result)
        print(f"=> {result}\n{'-'*80}")
        return result
