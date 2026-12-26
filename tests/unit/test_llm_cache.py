from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration

from matcher.llm_cache import SQLiteLLMCache
from matcher.schemas import InterviewQuestion


def test_round_trip_keeps_tool_calls(tmp_path):
    cache = SQLiteLLMCache(tmp_path / "c.sqlite")
    msg = AIMessage(content="", tool_calls=[{"name": "f", "args": {"x": 1}, "id": "t1"}])
    cache.update("p", "llm", [ChatGeneration(message=msg)])

    hit = cache.lookup("p", "llm")
    assert hit[0].message.tool_calls[0]["args"] == {"x": 1}
    assert cache.lookup("p", "other-llm") is None
    assert cache.lookup("other-prompt", "llm") is None


def test_survives_reopen_and_clear(tmp_path):
    path = tmp_path / "c.sqlite"
    SQLiteLLMCache(path).update("p", "llm", [ChatGeneration(message=AIMessage("hi"))])
    cache = SQLiteLLMCache(path)
    assert cache.lookup("p", "llm")[0].message.text == "hi"
    cache.clear()
    assert cache.lookup("p", "llm") is None


def test_corrupt_row_is_a_miss(tmp_path):
    cache = SQLiteLLMCache(tmp_path / "c.sqlite")
    with cache._conn:
        cache._conn.execute(
            "INSERT INTO llm_cache VALUES (?, ?)", (cache._key("p", "llm"), "not json")
        )
    assert cache.lookup("p", "llm") is None


def test_chat_model_serves_second_call_from_cache(tmp_path):
    cache = SQLiteLLMCache(tmp_path / "c.sqlite")
    model = GenericFakeChatModel(
        messages=iter([AIMessage("first"), AIMessage("second")]), cache=cache
    )
    assert model.invoke("hello").text == "first"
    assert model.invoke("hello").text == "first"


def test_parsed_pydantic_output_is_stored_as_dict(tmp_path):
    cache = SQLiteLLMCache(tmp_path / "c.sqlite")
    parsed = InterviewQuestion(question="Why?", targets="go")
    msg = AIMessage(content="{}", additional_kwargs={"parsed": parsed})
    cache.update("p", "llm", [ChatGeneration(message=msg)])

    hit = cache.lookup("p", "llm")
    assert hit[0].message.additional_kwargs["parsed"]["question"] == "Why?"
    assert msg.additional_kwargs["parsed"] is parsed
