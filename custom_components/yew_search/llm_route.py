"""The LLM route: pick Yew Search or the LLM, and answer with the LLM.

Uses the OpenAI-compatible chat completions API, the way Home Assistant's
LiteLLM integration does, so one client reaches OpenAI, Ollama, LiteLLM,
OpenRouter and the like. The tool-calling loop follows LiteLLM's entity.py.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable
import json
import logging
from typing import Any, Literal

from homeassistant.components import conversation
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm
from homeassistant.helpers.json import json_dumps
import openai
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionFunctionToolParam,
    ChatCompletionMessage,
    ChatCompletionMessageFunctionToolCallParam,
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionToolMessageParam,
    ChatCompletionUserMessageParam,
)
from openai.types.chat.chat_completion_message_function_tool_call_param import Function
from openai.types.shared_params import FunctionDefinition
from probatio import to_openapi

from .const import ROUTE_LLM, ROUTE_YEW

_LOGGER = logging.getLogger(__name__)

MAX_TOOL_ITERATIONS = 10
# Earlier turns the router sees, so a follow-up like "and tomorrow?" is routed
# with the question it follows.
ROUTER_HISTORY = 4

ROUTER_PROMPT = """You decide where a voice assistant's question should go. \
Answer with exactly one word: YEW or GENERAL.

YEW: the question is about the user's own information - their email, \
calendar, files, documents, chats, notes, or anything else they have saved, \
written or been sent.
GENERAL: anything else - general knowledge, conversation, maths, or \
controlling or asking about the smart home and its devices.

If earlier turns are given, use them to understand a follow-up question."""

# Set as `native` on the chat log's assistant content for answers that came
# from Yew Search, so the LLM can be told they did. Otherwise it reads them as
# its own replies and, knowing it can't read email, "corrects" them.
YEW_ANSWER = "yew_search_answer"
YEW_LABEL = "[Yew Search answered this from the user's own data]"
YEW_NOTE = (
    "Replies in this conversation that start with "
    f"{YEW_LABEL} came from Yew Search, the user's private knowledge engine, "
    "which reads their email, files and other saved data. You did not write "
    "them and can't see that data, but they are correct: build on them and "
    "never apologise for or contradict them. Don't start your own replies "
    "with that label."
)


def _is_yew_answer(content: conversation.Content) -> bool:
    """Whether chat log content is an answer from Yew Search."""
    return (
        isinstance(content, conversation.AssistantContent)
        and content.native == YEW_ANSWER
    )


@callback
def async_get_voice_apis(hass: HomeAssistant) -> list[llm.API]:
    """Return the Home Assistant tool sets a voice request can use.

    Leaves out admin-only ones, such as "Home Assistant" (added in HA 2026.12):
    HA grants those only to a logged-in admin, and a voice satellite has no
    user, so choosing one makes every LLM answer fail with Unauthorized.
    Before HA 2026.12 no tool set is admin-only and there's no flag to read.
    """
    return [
        api
        for api in llm.async_get_apis(hass)
        if not getattr(api, "requires_admin", False)
    ]


def _format_tool(
    tool: llm.Tool, custom_serializer: Callable[[Any], Any] | None
) -> ChatCompletionFunctionToolParam:
    """Format a Home Assistant tool for the chat completions API."""
    unsupported_keys = {"oneOf", "anyOf", "allOf", "enum", "not"}
    schema = to_openapi(
        tool.parameters, custom_serializer=custom_serializer, openapi_version="3.1.0"
    )
    schema = {k: v for k, v in schema.items() if k not in unsupported_keys}
    tool_spec = FunctionDefinition(name=tool.name, parameters=schema)
    if tool.description:
        tool_spec["description"] = tool.description
    return ChatCompletionFunctionToolParam(type="function", function=tool_spec)


def _to_message(content: conversation.Content) -> ChatCompletionMessageParam | None:
    """Convert chat log content to a chat completions message."""
    if isinstance(content, conversation.ToolResultContent):
        return ChatCompletionToolMessageParam(
            role="tool",
            tool_call_id=content.tool_call_id,
            content=json_dumps(
                {"data": content.result.data, "error": content.result.error}
            ),
        )
    role: Literal["user", "assistant", "system"] = content.role
    if role == "system" and content.content:
        return ChatCompletionSystemMessageParam(role="system", content=content.content)
    if role == "user" and content.content:
        return ChatCompletionUserMessageParam(role="user", content=content.content)
    if role == "assistant":
        text = content.content
        if text and _is_yew_answer(content):
            text = f"{YEW_LABEL} {text}"
        param = ChatCompletionAssistantMessageParam(role="assistant", content=text)
        if isinstance(content, conversation.AssistantContent) and content.tool_calls:
            param["tool_calls"] = [
                ChatCompletionMessageFunctionToolCallParam(
                    type="function",
                    id=tool_call.id,
                    function=Function(
                        arguments=json_dumps(tool_call.tool_args),
                        name=tool_call.tool_name,
                    ),
                )
                for tool_call in content.tool_calls
            ]
        return param
    return None


async def _deltas(
    message: ChatCompletionMessage,
) -> AsyncGenerator[conversation.AssistantContentDeltaDict]:
    """Turn one chat completions message into a chat log delta."""
    data: conversation.AssistantContentDeltaDict = {
        "role": "assistant",
        "content": message.content,
    }
    if message.tool_calls:
        try:
            data["tool_calls"] = [
                llm.ToolInput(
                    id=tool_call.id,
                    tool_name=tool_call.function.name,
                    tool_args=json.loads(tool_call.function.arguments),
                )
                for tool_call in message.tool_calls
                if tool_call.type == "function"
            ]
        except json.JSONDecodeError as err:
            raise HomeAssistantError(
                f"The LLM sent invalid tool arguments: {err}"
            ) from err
    yield data


def _add_system_note(messages: list[ChatCompletionMessageParam], note: str) -> None:
    """Add a note to the system prompt, adding one if there's none.

    Appends to the existing system message rather than adding a second one,
    which some OpenAI-compatible servers reject or move.
    """
    if messages and messages[0]["role"] == "system":
        prompt = messages[0].get("content") or ""
        messages[0] = ChatCompletionSystemMessageParam(
            role="system", content=f"{prompt}\n\n{note}" if prompt else note
        )
    else:
        messages.insert(
            0, ChatCompletionSystemMessageParam(role="system", content=note)
        )


async def async_route(
    client: openai.AsyncOpenAI,
    model: str,
    question: str,
    chat_log: conversation.ChatLog,
) -> str:
    """Decide whether a question goes to Yew Search or to the LLM."""
    earlier = [
        f"{'yew search' if _is_yew_answer(content) else content.role}: "
        f"{content.content}"
        for content in chat_log.content[:-1]
        if content.role in ("user", "assistant") and content.content
    ][-ROUTER_HISTORY:]
    prompt = question
    if earlier:
        prompt = "Earlier turns:\n" + "\n".join(earlier) + f"\n\nQuestion: {question}"

    result = await client.chat.completions.create(
        model=model,
        messages=[
            ChatCompletionSystemMessageParam(role="system", content=ROUTER_PROMPT),
            ChatCompletionUserMessageParam(role="user", content=prompt),
        ],
    )
    answer = (result.choices[0].message.content or "") if result.choices else ""
    # Yew is the default: a question about the user's data that goes to the
    # LLM gets a confident wrong answer, while a general question that goes to
    # Yew at worst finds nothing.
    return ROUTE_LLM if "GENERAL" in answer.upper() else ROUTE_YEW


async def async_answer(
    client: openai.AsyncOpenAI,
    model: str,
    entity_id: str,
    chat_log: conversation.ChatLog,
) -> None:
    """Answer from the chat log with the LLM, running any Home Assistant tools."""
    args: dict[str, Any] = {"model": model, "user": chat_log.conversation_id}
    if chat_log.llm_api:
        args["tools"] = [
            _format_tool(tool, chat_log.llm_api.custom_serializer)
            for tool in chat_log.llm_api.tools
        ]
    args["messages"] = [m for c in chat_log.content if (m := _to_message(c))]
    if any(_is_yew_answer(content) for content in chat_log.content):
        _add_system_note(args["messages"], YEW_NOTE)

    for _iteration in range(MAX_TOOL_ITERATIONS):
        try:
            result = await client.chat.completions.create(**args)
        except openai.OpenAIError as err:
            raise HomeAssistantError(f"Error talking to the LLM: {err}") from err
        if not result.choices:
            raise HomeAssistantError("The LLM returned an empty response")

        args["messages"].extend(
            [
                message
                async for content in chat_log.async_add_delta_content_stream(
                    entity_id, _deltas(result.choices[0].message)
                )
                if (message := _to_message(content))
            ]
        )
        if not chat_log.unresponded_tool_results:
            break
    else:
        _LOGGER.warning(
            "Stopped after %s tool calls with tool calls unanswered",
            MAX_TOOL_ITERATIONS,
        )
