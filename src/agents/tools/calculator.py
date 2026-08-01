import ast
import operator

from .base import BaseTool
from .base import ToolDefinition
from typing import Any


class CalculatorTool(BaseTool):
    """A tool for evaluating arithmetic expressions."""

    _OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
        ast.FloorDiv: operator.floordiv,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    @property
    def name(self) -> str:
        return "calculator"

    @property
    def description(self) -> str:
        return (
            "Evaluates arithmetic expressions. "
            "Supports +, -, *, /, //, %, ** and parentheses."
        )
    
    @property
    def definition(self):

        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Arithmetic expression."
                    }
                },
                "required": ["query"],
            },
        )

    def invoke(
        self,
        kwargs: dict[str, Any],
    ) -> str:

        query = kwargs.get("query")

        if query is None:
            raise ValueError(
                "Missing required argument 'query'."
            )

        if not isinstance(query, str):
            raise TypeError(
                "'query' must be a string."
            )

        try:
            result = eval(
                query,
                {"__builtins__": {}},
                {},
            )
        except Exception as e:
            raise ValueError(
                f"Invalid expression: {query}"
            ) from e

        return str(result)

    def _evaluate(self, node):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError("Only numeric constants are allowed.")

        if isinstance(node, ast.BinOp):
            operator_fn = self._OPERATORS.get(type(node.op))
            if operator_fn is None:
                raise ValueError(f"Unsupported operator: {type(node.op).__name__}")

            return operator_fn(
                self._evaluate(node.left),
                self._evaluate(node.right),
            )

        if isinstance(node, ast.UnaryOp):
            operator_fn = self._OPERATORS.get(type(node.op))
            if operator_fn is None:
                raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")

            return operator_fn(self._evaluate(node.operand))

        raise ValueError(f"Unsupported expression: {type(node).__name__}")