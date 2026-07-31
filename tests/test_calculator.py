import pytest

from agents.tools.calculator import CalculatorTool
from agents.tools.base import BaseTool

@pytest.fixture
def calculator():
    return CalculatorTool()


def test_tool_name(calculator):
    assert calculator.name == "calculator"


def test_tool_description(calculator):
    assert isinstance(calculator.description, str)
    assert len(calculator.description) > 0


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("2 + 2", "4"),
        ("10 - 3", "7"),
        ("5 * 6", "30"),
        ("20 / 4", "5.0"),
        ("20 // 3", "6"),
        ("20 % 3", "2"),
        ("2 ** 10", "1024"),
        ("2 * (3 + 4)", "14"),
        ("-(5 + 2)", "-7"),
        ("3 + 4 * 2", "11"),
    ],
)
def test_valid_expressions(calculator, expression, expected):
    assert calculator.invoke(expression) == expected


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os')",
        "open('file.txt')",
        "print('hello')",
        "abc",
        "x + 1",
        "[1, 2, 3]",
        "{'a': 1}",
        "(lambda x: x)(5)",
    ],
)
def test_invalid_expressions_raise_value_error(calculator, expression):
    with pytest.raises(ValueError):
        calculator.invoke(expression)


def test_division_by_zero_raises_value_error(calculator):
    with pytest.raises(ValueError):
        calculator.invoke("1 / 0")


def test_nested_expression(calculator):
    expression = "((2 + 3) * 4) ** 2"

    assert calculator.invoke(expression) == "400"

def test_calculator_is_a_tool(calculator):

    assert isinstance(calculator, BaseTool)