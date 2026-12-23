"""Tests for routing between Yew Search and the LLM."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from homeassistant.components import conversation
from homeassistant.config_entries import ConfigSubentry
from homeassistant.const import CONF_LLM_HASS_API, CONF_PROMPT
from homeassistant.core import Context, HomeAssistant
from homeassistant.helpers import llm
import httpx
import openai
from openai.types.chat import ChatCompletionMessage
from openai.types.chat.chat_completion_message_function_tool_call import (
    ChatCompletionMessageFunctionToolCall,
    Function,
)
import probatio
import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry
from pytest_homeassistant_custom_component.test_util.aiohttp import AiohttpClientMocker

from custom_components.yew_search.const import (
    CONF_CONFIG_ID,
    CONF_LLM_MODEL,
    CONF_LLM_URL,
    CONF_MODE,
    CONF_ROUTER_MODEL,
    CONFIG_ID_DEFAULT,
    MODE_SUMMARY,
)

from .conftest import mock_user_setting
from .test_conversation import mock_search, sse

ENTITY_ID = "conversation.yew_router"


def reply(content: str | None = None, tool_calls: list | None = None):
    """A chat completions response with one message."""
    message = ChatCompletionMessage(
        role="assistant", content=content, tool_calls=tool_calls
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class LightTool(llm.Tool):
    """A stand-in Home Assistant tool."""

    name = "turn_on_light"
    description = "Turn on a light"
    parameters = probatio.Schema({probatio.Required("name"): str})

    async def async_call(
        self, hass: HomeAssistant, tool_input: llm.ToolInput, llm_context
    ) -> llm.ToolResult:
        """Turn on the light."""
        return llm.ToolResult(
            data={"success": True, "name": tool_input.tool_args["name"]}
        )


class HomeAPI(llm.API):
    """A stand-in for Home Assistant's Assist API."""

    async def async_get_api_instance(self, llm_context) -> llm.APIInstance:
        """Return the API with its one tool."""
        return llm.APIInstance(
            api=self, api_prompt="", llm_context=llm_context, tools=[LightTool()]
        )


class AdminTool(LightTool):
    """A tool from an admin-only tool set."""

    name = "call_any_action"


class AdminAPI(llm.API):
    """A stand-in for HA's admin-only "Home Assistant" tool set."""

    requires_admin = True

    async def async_get_api_instance(self, llm_context) -> llm.APIInstance:
        """Return the API with its one tool."""
        return llm.APIInstance(
            api=self, api_prompt="", llm_context=llm_context, tools=[AdminTool()]
        )


@pytest.fixture
def llm_client() -> MagicMock:
    """An OpenAI-compatible client whose replies each test sets."""
    client = MagicMock()
    client.chat.completions.create = AsyncMock()
    return client


@pytest.fixture
async def router_entry(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
    llm_client: MagicMock,
) -> MockConfigEntry:
    """An agent with an LLM and a separate router model."""
    llm.async_register_api(hass, HomeAPI(hass=hass, id="home", name="Home"))
    llm.async_register_api(hass, AdminAPI(hass=hass, id="admin", name="Admin"))
    hass.config_entries.async_add_subentry(
        mock_config_entry,
        ConfigSubentry(
            data={
                CONF_MODE: MODE_SUMMARY,
                CONF_CONFIG_ID: CONFIG_ID_DEFAULT,
                # Saved with stray spaces, as the config flow could before it
                # trimmed: they're trimmed when read.
                CONF_LLM_URL: " http://llm.test/v1 ",
                CONF_LLM_MODEL: "big ",
                CONF_ROUTER_MODEL: " small",
                CONF_PROMPT: "Be brief.",
                # "admin" was selectable before the config flow hid admin-only
                # tool sets, and "gone" has since been removed from HA.
                CONF_LLM_HASS_API: ["home", "admin", "gone"],
            },
            subentry_type="conversation",
            title="Yew Router",
            unique_id=None,
        ),
    )
    mock_user_setting(aioclient_mock)
    with patch("openai.AsyncOpenAI", return_value=llm_client) as mock_openai:
        await hass.config_entries.async_setup(mock_config_entry.entry_id)
        await hass.async_block_till_done()
    llm_call = next(
        call
        for call in mock_openai.call_args_list
        if call.kwargs["base_url"].endswith("/v1")
    )
    assert llm_call.kwargs["base_url"] == "http://llm.test/v1"
    return mock_config_entry


async def ask(hass: HomeAssistant, text: str, conversation_id: str | None = None):
    """Ask the routing agent a question."""
    return await conversation.async_converse(
        hass, text, conversation_id, Context(), agent_id=ENTITY_ID
    )


def yew_searched(aioclient_mock: AiohttpClientMocker) -> bool:
    return any(call[0] == "POST" for call in aioclient_mock.mock_calls)


async def test_general_question_goes_to_llm(
    hass: HomeAssistant,
    router_entry: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
    llm_client: MagicMock,
) -> None:
    """The router model picks the LLM, which answers; Yew isn't searched."""
    llm_client.chat.completions.create.side_effect = [
        reply("GENERAL"),
        reply("About 10 minutes."),
    ]
    result = await ask(hass, "how long do I boil an egg?")

    assert result.response.speech["plain"]["speech"] == "About 10 minutes."
    assert not yew_searched(aioclient_mock)
    router_call, answer_call = llm_client.chat.completions.create.call_args_list
    assert router_call.kwargs["model"] == "small"
    assert router_call.kwargs["messages"][1]["content"] == (
        "how long do I boil an egg?"
    )
    assert answer_call.kwargs["model"] == "big"
    assert "Be brief." in answer_call.kwargs["messages"][0]["content"]
    assert "Yew Search" not in answer_call.kwargs["messages"][0]["content"]
    assert [tool["function"]["name"] for tool in answer_call.kwargs["tools"]] == [
        "turn_on_light"
    ]


async def test_admin_only_tools_are_skipped(
    hass: HomeAssistant,
    router_entry: MockConfigEntry,
    llm_client: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Admin-only and missing tool sets are left out, with one warning."""
    llm_client.chat.completions.create.side_effect = [
        reply("GENERAL"),
        reply("Done."),
        reply("GENERAL"),
        reply("Done again."),
    ]
    result = await ask(hass, "dim the lights")
    assert result.response.speech["plain"]["speech"] == "Done."
    await ask(hass, "and the porch", result.conversation_id)

    tools = llm_client.chat.completions.create.call_args.kwargs["tools"]
    assert [tool["function"]["name"] for tool in tools] == ["turn_on_light"]
    warnings = [r for r in caplog.records if "admin-only" in r.getMessage()]
    assert len(warnings) == 1
    assert "admin, gone" in warnings[0].getMessage()


async def test_llm_runs_home_assistant_tools(
    hass: HomeAssistant,
    router_entry: MockConfigEntry,
    llm_client: MagicMock,
) -> None:
    """The LLM's tool calls run, and their results go back to it."""
    tool_call = ChatCompletionMessageFunctionToolCall(
        id="call_1",
        type="function",
        function=Function(name="turn_on_light", arguments='{"name": "kitchen"}'),
    )
    llm_client.chat.completions.create.side_effect = [
        reply("GENERAL"),
        reply(None, [tool_call]),
        reply("The kitchen light is on."),
    ]
    result = await ask(hass, "light up the kitchen")

    assert result.response.speech["plain"]["speech"] == "The kitchen light is on."
    # The tool result is sent back on the call that produced the final answer.
    messages = llm_client.chat.completions.create.call_args.kwargs["messages"]
    tool_messages = [m for m in messages if m["role"] == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == "call_1"
    assert '"name":"kitchen"' in tool_messages[0]["content"].replace(" ", "")


async def test_personal_question_goes_to_yew(
    hass: HomeAssistant,
    router_entry: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
    llm_client: MagicMock,
) -> None:
    """The router picks Yew; a follow-up is routed with the earlier turn."""
    llm_client.chat.completions.create.return_value = reply("YEW")
    mock_search(
        aioclient_mock,
        "/v1/search/rag",
        sse({"type": "chunk", "text": "Tuesday at 3pm [1]."}, {"type": "done"}),
    )
    result = await ask(hass, "when is my dentist appointment?")
    assert result.response.speech["plain"]["speech"] == "Tuesday at 3pm."
    assert yew_searched(aioclient_mock)

    await ask(hass, "and who with?", result.conversation_id)
    router_prompt = llm_client.chat.completions.create.call_args.kwargs["messages"][1][
        "content"
    ]
    assert "user: when is my dentist appointment?" in router_prompt
    assert "yew search: Tuesday at 3pm." in router_prompt
    assert router_prompt.endswith("Question: and who with?")


async def test_llm_is_told_which_answers_came_from_yew(
    hass: HomeAssistant,
    router_entry: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
    llm_client: MagicMock,
) -> None:
    """A Yew answer earlier in the conversation is labelled for the LLM.

    Without the label the LLM takes it as its own reply and, knowing it can't
    read email, apologises for it.
    """
    mock_search(
        aioclient_mock,
        "/v1/search/rag",
        sse({"type": "chunk", "text": "You have 3 unread emails."}, {"type": "done"}),
    )
    llm_client.chat.completions.create.side_effect = [
        reply("YEW"),
        reply("GENERAL"),
        reply("The president is ..."),
    ]
    result = await ask(hass, "how many unread emails do I have?")
    await ask(hass, "who is the president?", result.conversation_id)

    messages = llm_client.chat.completions.create.call_args.kwargs["messages"]
    assert messages[0]["role"] == "system"
    assert "Be brief." in messages[0]["content"]
    assert "came from Yew Search" in messages[0]["content"]
    assert [m["role"] for m in messages].count("system") == 1
    assert {
        "role": "assistant",
        "content": (
            "[Yew Search answered this from the user's own data] "
            "You have 3 unread emails."
        ),
    } in messages


async def test_router_failure_falls_back_to_yew(
    hass: HomeAssistant,
    router_entry: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
    llm_client: MagicMock,
) -> None:
    """If the router model can't be reached, Yew answers as before."""
    llm_client.chat.completions.create.side_effect = openai.APIConnectionError(
        request=httpx.Request("POST", "http://llm.test/v1/chat/completions")
    )
    mock_search(
        aioclient_mock,
        "/v1/search/rag",
        sse({"type": "chunk", "text": "From Yew."}, {"type": "done"}),
    )
    result = await ask(hass, "anything")
    assert result.response.speech["plain"]["speech"] == "From Yew."


async def test_unclear_route_goes_to_yew(
    hass: HomeAssistant,
    router_entry: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
    llm_client: MagicMock,
) -> None:
    """An answer that isn't GENERAL counts as Yew."""
    llm_client.chat.completions.create.return_value = reply("Hmm, not sure.")
    mock_search(
        aioclient_mock,
        "/v1/search/rag",
        sse({"type": "chunk", "text": "From Yew."}, {"type": "done"}),
    )
    result = await ask(hass, "anything")
    assert result.response.speech["plain"]["speech"] == "From Yew."


async def test_llm_error_is_reported(
    hass: HomeAssistant,
    router_entry: MockConfigEntry,
    llm_client: MagicMock,
) -> None:
    """An LLM failure after routing is an error response."""
    llm_client.chat.completions.create.side_effect = [
        reply("GENERAL"),
        openai.APIConnectionError(
            request=httpx.Request("POST", "http://llm.test/v1/chat/completions")
        ),
    ]
    result = await ask(hass, "tell me a joke")
    assert result.response.response_type.value == "error"


async def test_control_feature_only_with_tools(
    hass: HomeAssistant, router_entry: MockConfigEntry
) -> None:
    """The agent says it can control the home only when it has tools."""
    state = hass.states.get(ENTITY_ID)
    assert state.attributes["supported_features"] == (
        conversation.ConversationEntityFeature.CONTROL
    )
    assert (
        hass.states.get("conversation.yew_search").attributes.get(
            "supported_features", 0
        )
        == 0
    )
