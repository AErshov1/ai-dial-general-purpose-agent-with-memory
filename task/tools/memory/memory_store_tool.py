import json
from typing import Any

from task.tools.base import BaseTool
from task.tools.memory.memory_store import LongTermMemoryStore
from task.tools.models import ToolCallParams

_TOOL_DESCRIPTION = """
    Tool for storing long-term memories about the user.

    The orchestration LLM should extract important, novel facts about the user
    and store them using this tool. Examples:
    - User preferences (likes Python, prefers morning meetings)
    - Personal information (lives in Paris, works at Google)
    - Goals and plans (learning Spanish, traveling to Japan)
    - Important context (has a cat named Mittens)
    """


class StoreMemoryTool(BaseTool):
    """
    Tool for storing long-term memories about the user.

    The orchestration LLM should extract important, novel facts about the user
    and store them using this tool. Examples:
    - User preferences (likes Python, prefers morning meetings)
    - Personal information (lives in Paris, works at Google)
    - Goals and plans (learning Spanish, traveling to Japan)
    - Important context (has a cat named Mittens)
    """

    def __init__(self, memory_store: LongTermMemoryStore):
        self.memory_store = memory_store

    @property
    def name(self) -> str:
        return "memory_store"

    @property
    def description(self) -> str:
        return _TOOL_DESCRIPTION

    @property
    def parameters(self) -> dict[str, Any]:
        #  - content is string, description: "The memory content to store. Should be a clear, concise fact about the user.", required
        #  - category is string, description: "Category of the info (e.g., 'preferences', 'personal_info', 'goals', 'plans', 'context')", default is 'general' required
        #  - importance is number, description: "Importance score between 0 and 1. Higher means more important to remember.", minimum is 0, maximum is 1, default is 0.5
        #  - topics is array of strings, description: "Related topics or tags for the memory", default is empty array
        return {
            'type': 'object',
            "properties": {
                "content": {
                    "type": "string",
                    "description":  "The memory content to store. Should be a clear, reliable, informative, concise fact about the user."
                },
                "category": {
                    "type": "string",
                    "description": "Category of the info (e.g., 'preferences', 'personal_info', 'goals', 'plans', 'context')"
                },
                "importance": {
                    "type": "number",
                    "description": "Importance score between 0 and 1. Higher means more important to remember."
                },
                "topics": {
                    "type": "array",
                    "description": "Related topics or tags for the memory",
                    "items": {
                        "type": "string",
                        "uniqueItems": True
                    }
                }
            },
            "required": ["content", "category", "importance"]
        }

    async def _execute(self, tool_call_params: ToolCallParams) -> str:
        # 1. Load arguments with `json`
        # 2. Get `content` from arguments
        # 3. Get `category` from arguments
        # 4. Get `importance` from arguments, default is 0.5
        # 5. Get `topics` from arguments, default is empty array
        # 6. Call `memory_store` `add_memory` (we will implement logic in `memory_store` later)
        # 7. Add result to stage
        # 8. Return result
        arguments = json.loads(tool_call_params.tool_call.function.arguments)
        print(f"{'-'*80}\nTOOL CALL: {self.name}\n\n{arguments}\n")

        content = arguments['content']
        category = arguments['category']
        importance = arguments['importance']
        topics = arguments.get('topics', [])
        result = await self.memory_store.add_memory(
            api_key=tool_call_params.api_key,
            category=category,
            content=content,
            importance=importance,
            topics=topics
        )
        print(f"=> {result}\n{'-'*80}")
