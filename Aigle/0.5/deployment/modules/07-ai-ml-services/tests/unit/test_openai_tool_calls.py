"""A tool round-trip sent back in OpenAI form must reach Ollama with function.arguments as an object."""
from src.api.openai_api import ChatMessage, _plain_message


def _assistant(arguments):
    return ChatMessage(role="assistant", content="", tool_calls=[
        {"id": "call_1", "type": "function", "function": {"name": "unified_search_tool", "arguments": arguments}}])


def test_string_arguments_become_an_object():
    out = _plain_message(_assistant('{"query": "黃仁勳"}'))
    assert out["tool_calls"][0]["function"] == {"name": "unified_search_tool", "arguments": {"query": "黃仁勳"}}
    assert out["tool_calls"][0]["id"] == "call_1"


def test_empty_string_arguments_become_an_empty_object():
    assert _plain_message(_assistant(""))["tool_calls"][0]["function"]["arguments"] == {}


def test_object_arguments_and_unparseable_strings_are_left_alone():
    assert _plain_message(_assistant({"query": "x"}))["tool_calls"][0]["function"]["arguments"] == {"query": "x"}
    assert _plain_message(_assistant("not json"))["tool_calls"][0]["function"]["arguments"] == "not json"
    assert _plain_message(_assistant("[1, 2]"))["tool_calls"][0]["function"]["arguments"] == "[1, 2]"


def test_tool_result_message_keeps_its_id_and_name():
    out = _plain_message(ChatMessage(role="tool", content="r", tool_call_id="call_1", name="unified_search_tool"))
    assert out == {"role": "tool", "content": "r", "tool_call_id": "call_1", "name": "unified_search_tool"}
