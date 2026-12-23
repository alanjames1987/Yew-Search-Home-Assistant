"""Conversation agents that answer from Yew Search."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Mapping
from functools import partial
import logging
from typing import Any, Literal, override

from homeassistant.components import conversation
from homeassistant.config_entries import ConfigSubentry
from homeassistant.const import CONF_LLM_HASS_API, CONF_PROMPT, MATCH_ALL
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.helpers.httpx_client import get_async_client
import openai

from . import YewSearchConfigEntry
from .api import CitationStripper, YewSearchAuthError, YewSearchError
from .const import (
    CONF_CONFIG_ID,
    CONF_LLM_API_KEY,
    CONF_LLM_MODEL,
    CONF_LLM_URL,
    CONF_MODE,
    CONF_ROUTER_MODEL,
    CONFIG_ID_DEFAULT,
    DOMAIN,
    MODE_SUMMARY,
    ROUTE_LLM,
)
from .llm_route import YEW_ANSWER, async_answer, async_get_voice_apis, async_route

_LOGGER = logging.getLogger(__name__)

PARALLEL_UPDATES = 0


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: YewSearchConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Add one conversation entity per conversation subentry."""
    for subentry in config_entry.subentries.values():
        if subentry.subentry_type != "conversation":
            continue
        llm_client = None
        if _setting(subentry.data, CONF_LLM_URL) and _setting(
            subentry.data, CONF_LLM_MODEL
        ):
            llm_client = await async_create_llm_client(
                hass,
                _setting(subentry.data, CONF_LLM_URL),
                _setting(subentry.data, CONF_LLM_API_KEY) or None,
            )
        async_add_entities(
            [YewSearchConversationEntity(config_entry, subentry, llm_client)],
            config_subentry_id=subentry.subentry_id,
        )


def _setting(data: Mapping[str, Any], key: str) -> str:
    """Read a saved LLM setting, trimmed.

    The config flow trims what it saves; this also covers agents saved
    before it did.
    """
    return str(data.get(key) or "").strip()


async def async_create_llm_client(
    hass: HomeAssistant, url: str, api_key: str | None
) -> openai.AsyncOpenAI:
    """Create an OpenAI-compatible client, off the event loop like HA does."""
    return await hass.async_add_executor_job(
        partial(
            _create_llm_client,
            url,
            # The client needs a key; servers without auth (Ollama) ignore it.
            api_key or "none",
            get_async_client(hass),
        )
    )


def _create_llm_client(url: str, api_key: str, http_client: Any) -> openai.AsyncOpenAI:
    """Create the client and load the parts of it we use, in the executor.

    The openai package imports client.chat and client.models on first use;
    doing that on the event loop is a blocking call Home Assistant warns about.
    """
    client = openai.AsyncOpenAI(base_url=url, api_key=api_key, http_client=http_client)
    _ = client.chat.completions, client.models
    return client


class YewSearchConversationEntity(
    conversation.ConversationEntity, conversation.AbstractConversationAgent
):
    """Answers a question with a Yew summary or the Yew agent, or an LLM.

    With no LLM set, every question goes to Yew Search. With one, a router
    model decides per question: questions about the user's data go to Yew,
    everything else to the LLM, which can also control the home through
    Home Assistant's tools. Each Yew question is a new Yew search: earlier
    turns are not sent, since Yew has no follow-up questions yet.
    """

    _attr_has_entity_name = True
    _attr_name = None
    _attr_supports_streaming = True

    def __init__(
        self,
        entry: YewSearchConfigEntry,
        subentry: ConfigSubentry,
        llm_client: openai.AsyncOpenAI | None = None,
    ) -> None:
        """Initialize the agent."""
        self.entry = entry
        self.subentry = subentry
        self._llm_client = llm_client
        self._skipped_api_ids: set[str] = set()
        if llm_client is not None and subentry.data.get(CONF_LLM_HASS_API):
            self._attr_supported_features = (
                conversation.ConversationEntityFeature.CONTROL
            )
        self._attr_unique_id = subentry.subentry_id
        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, subentry.subentry_id)},
            name=subentry.title,
            manufacturer="Yew Search",
            model="Summary" if subentry.data[CONF_MODE] == MODE_SUMMARY else "Agent",
            entry_type=dr.DeviceEntryType.SERVICE,
        )

    @property
    @override
    def supported_languages(self) -> list[str] | Literal["*"]:
        """Yew answers in whatever language its model does."""
        return MATCH_ALL

    @override
    async def _async_handle_message(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
    ) -> conversation.ConversationResult:
        """Answer from Yew Search or the LLM, into the chat log."""
        if (
            self._llm_client is not None
            and await self._async_route(user_input, chat_log) == ROUTE_LLM
        ):
            return await self._async_handle_with_llm(user_input, chat_log)

        client = self.entry.runtime_data
        mode = self.subentry.data[CONF_MODE]
        try:
            search_query_id = await client.async_create_search(
                await self._async_search_body(user_input.text)
            )
            async for _content in chat_log.async_add_delta_content_stream(
                self.entity_id,
                _answer_deltas(client.async_stream_answer(mode, search_query_id)),
            ):
                pass
        except YewSearchAuthError as err:
            self.entry.async_start_reauth(self.hass)
            raise HomeAssistantError(
                "Yew Search rejected the API key. Re-authenticate the integration."
            ) from err
        except YewSearchError as err:
            _LOGGER.error("Error answering from Yew Search: %s", err)
            raise HomeAssistantError(
                f"Sorry, I had a problem getting an answer from Yew Search: {err}"
            ) from err

        return conversation.async_get_result_from_chat_log(user_input, chat_log)

    async def _async_route(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
    ) -> str | None:
        """Ask the router model where the question goes. None means Yew."""
        assert self._llm_client is not None
        data = self.subentry.data
        try:
            route = await async_route(
                self._llm_client,
                _setting(data, CONF_ROUTER_MODEL) or _setting(data, CONF_LLM_MODEL),
                user_input.text,
                chat_log,
            )
        except openai.OpenAIError as err:
            _LOGGER.warning("Router failed, asking Yew Search instead: %s", err)
            return None
        # Turn on debug logging for the integration to collect real routing
        # decisions, for tuning the prompt or trying embedding routing later.
        _LOGGER.debug("Routed %r to %s", user_input.text, route)
        return route

    async def _async_handle_with_llm(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
    ) -> conversation.ConversationResult:
        """Answer with the LLM, with Home Assistant's tools if any are chosen."""
        assert self._llm_client is not None
        data = self.subentry.data
        try:
            await chat_log.async_provide_llm_data(
                user_input.as_llm_context(DOMAIN),
                self._voice_api_ids(),
                data.get(CONF_PROMPT),
                user_input.extra_system_prompt,
            )
        except conversation.ConverseError as err:
            return err.as_conversation_result()
        await async_answer(
            self._llm_client,
            _setting(data, CONF_LLM_MODEL),
            self.entity_id,
            chat_log,
        )
        return conversation.async_get_result_from_chat_log(user_input, chat_log)

    def _voice_api_ids(self) -> list[str] | None:
        """The chosen Home Assistant tool sets a voice request can use.

        Drops admin-only ones (saved before the config flow hid them) and
        ones that no longer exist, either of which would fail every answer.
        """
        chosen = self.subentry.data.get(CONF_LLM_HASS_API) or []
        usable = {api.id for api in async_get_voice_apis(self.hass)}
        if skipped := sorted(set(chosen) - usable - self._skipped_api_ids):
            self._skipped_api_ids.update(skipped)
            _LOGGER.warning(
                "%s: not giving the LLM these Home Assistant tools, which are "
                "admin-only or no longer exist: %s. Reconfigure the agent to "
                "remove them",
                self.subentry.title,
                ", ".join(skipped),
            )
        return [api_id for api_id in chosen if api_id in usable] or None

    async def _async_search_body(self, question: str) -> dict[str, Any]:
        """Build the search, filling in the user's Yew defaults.

        Yew applies default configs in its web app, not on the server, so an
        API client has to read them from the user's settings and send them.
        """
        settings = await self.entry.runtime_data.async_get_user_setting()
        mode = self.subentry.data[CONF_MODE]
        config_id = self.subentry.data[CONF_CONFIG_ID]
        if mode == MODE_SUMMARY:
            key, default_key, label = "ragConfigId", "defaultRagConfigId", "summary"
        else:
            key, default_key, label = "agentConfigId", "defaultAgentConfigId", "agent"
        if config_id == CONFIG_ID_DEFAULT:
            config_id = settings.get(default_key)
        if not config_id:
            raise YewSearchError(
                f"no {label} config is chosen. Pick one for this agent in Home "
                f"Assistant, or set a default {label} config in your Yew Search "
                "settings"
            )

        body: dict[str, Any] = {"q": question, key: config_id}
        for body_key, settings_key in (
            ("embeddingConfigId", "defaultSearchEmbeddingConfigId"),
            ("rerankConfigId", "defaultRerankConfigId"),
        ):
            if value := settings.get(settings_key):
                body[body_key] = value
        return body


async def _answer_deltas(
    events: AsyncGenerator[dict[str, Any]],
) -> AsyncGenerator[conversation.AssistantContentDeltaDict]:
    """Turn Yew's summary or agent events into chat log deltas.

    Summary: 'chunk' events carry text, then 'done'. Agent: 'status' events
    report progress, then one 'completion' carries the whole answer. Either
    can send an 'error' event instead.
    """
    yield {"role": "assistant", "native": YEW_ANSWER}
    stripper = CitationStripper()
    answered = False
    async for event in events:
        event_type = event.get("type")
        if event_type == "chunk":
            if text := stripper.feed(event.get("text") or ""):
                answered = True
                yield {"content": text}
        elif event_type == "completion":
            answer = event.get("answer") or ""
            if not answer and event.get("outcome") != "answered":
                raise YewSearchError(
                    f"the agent stopped without an answer ({event.get('outcome')})"
                )
            if text := stripper.feed(answer):
                answered = True
                yield {"content": text}
        elif event_type == "error":
            raise YewSearchError(str(event.get("message") or "unknown error"))
        elif event_type == "done" and str(event.get("status")).startswith("failed"):
            # The summary model failed; a 'skipped' summary (no results)
            # falls through to the nothing-found answer below.
            raise YewSearchError("the summary model failed")
    if text := stripper.flush():
        answered = True
        yield {"content": text}
    if not answered:
        yield {"content": "Yew Search found nothing to answer that with."}
