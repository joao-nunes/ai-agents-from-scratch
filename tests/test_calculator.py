import pytest

from agents.tools import BaseTool, ToolDefinition
from agents.tools.calculator import CalculatorTool


@pytest.fixture
def calculator():
    return CalculatorTool()


def test_calculator_is_a_base_tool(calculator):
    assert isinstance(calculator, BaseTool)


def test_name(calculator):
    assert calculator.name == "calculator"


def test_description(calculator):
    assert isinstance(calculator.description, str)
    assert len(calculator.description) > 0


def test_definition(calculator):
    definition = calculator.definition

    assert isinstance(definition, ToolDefinition)

    assert definition.name == "calculator"
    assert definition.description == calculator.description

    assert definition.parameters == {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Arithmetic expression.",
            }
        },
        "required": ["query"],
    }


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("2 + 2", "4"),
        ("10 - 3", "7"),
        ("6 * 7", "42"),
        ("8 / 2", "4.0"),
        ("2 ** 3", "8"),
        ("10 % 3", "1"),
        ("10 // 3", "3"),
        ("(2 + 3) * 4", "20"),
        ("-5", "-5"),
    ],
)
def test_invoke_returns_expected_result(
    calculator,
    expression,
    expected,
):
    result = calculator.invoke(
        {"query": expression}
    )

    assert result == expected


def test_missing_query_raises_value_error(calculator):
    with pytest.raises(
        ValueError,
        match="Missing required argument 'query'",
    ):
        calculator.invoke({})


def test_non_string_query_raises_type_error(calculator):
    with pytest.raises(
        TypeError,
        match="'query' must be a string",
    ):
        calculator.invoke(
            {"query": 123}
        )


@pytest.mark.parametrize(
    "expression",
    [
        "2 +",
        "(",
        "abc",
        "2 *** 3",
    ],
)
def test_invalid_expression_raises_value_error(
    calculator,
    expression,
):
    with pytest.raises(
        ValueError,
        match="Invalid expression",
    ):
        calculator.invoke(
            {"query": expression}
        )


def test_extra_arguments_are_ignored(calculator):
    result = calculator.invoke(
        {
            "query": "2 + 2",
            "unused": 123,
        }
    )

    assert result == "4"