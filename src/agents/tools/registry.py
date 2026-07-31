from agents.tools import BaseTool
from agents.tools import ToolDefinition


class ToolRegistry:
    #makes the registry immutable after construction
    def __init__(self, *tools: BaseTool):
        self._tools: dict[str, BaseTool] = {}

        for tool in tools:
            self.register(tool)


    def register(self, tool: BaseTool) -> None:
        if tool.name in self._tools:
            raise ValueError(
                f"Tool '{tool.name}' is already registered."
            )

        self._tools[tool.name] = tool
    

    def get(self, name: str) -> BaseTool:
        try:
            return self._tools[name]
        except KeyError as e:
            raise ValueError(
                f"Unknown tool '{name}'."
            ) from e
    
    def has(self, name: str) -> bool:
        return name in self._tools
    
    def tool_definitions(self) -> tuple[ToolDefinition, ...]:
        return tuple(
            ToolDefinition(
                name=tool.name,
                description=tool.description,
            )
            for tool in self._tools.values()
        )
        
    def __iter__(self):
        return iter(self._tools.values())
    
    def __len__(self):
        return len(self._tools)