"""Config flow for Yew Search."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
import logging
from typing import Any, override

from homeassistant.config_entries import (
    ConfigEntryState,
    ConfigFlow,
    ConfigFlowResult,
    ConfigSubentryFlow,
    SubentryFlowResult,
)
from homeassistant.const import (
    CONF_API_KEY,
    CONF_LLM_HASS_API,
    CONF_NAME,
    CONF_PROMPT,
    CONF_URL,
)
from homeassistant.core import callback
from homeassistant.helpers import config_validation as cv, llm
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.selector import (
    SelectOptionDict,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
    TemplateSelector,
    TextSelector,
    TextSelectorConfig,
    TextSelectorType,
)
import openai
import probatio

from . import YewSearchConfigEntry
from .api import (
    YewSearchAuthError,
    YewSearchClient,
    YewSearchConnectionError,
    YewSearchError,
)
from .const import (
    CONF_CONFIG_ID,
    CONF_LLM_API_KEY,
    CONF_LLM_MODEL,
    CONF_LLM_URL,
    CONF_MODE,
    CONF_ROUTER_MODEL,
    CONFIG_ID_DEFAULT,
    DEFAULT_CONVERSATION_NAME,
    DEFAULT_CONVERSATION_OPTIONS,
    DOMAIN,
    MODE_AGENT,
    MODE_SUMMARY,
    REQUEST_TIMEOUT,
)
from .conversation import async_create_llm_client
from .llm_route import async_get_voice_apis

_LOGGER = logging.getLogger(__name__)

STEP_USER_DATA_SCHEMA = probatio.Schema(
    {
        probatio.Required(CONF_URL): TextSelector(
            TextSelectorConfig(type=TextSelectorType.URL)
        ),
        probatio.Required(CONF_API_KEY): TextSelector(
            TextSelectorConfig(type=TextSelectorType.PASSWORD)
        ),
    }
)

STEP_REAUTH_DATA_SCHEMA = probatio.Schema(
    {
        probatio.Required(CONF_API_KEY): TextSelector(
            TextSelectorConfig(type=TextSelectorType.PASSWORD)
        ),
    }
)


class YewSearchConfigFlow(ConfigFlow, domain=DOMAIN):
    """Connect Home Assistant to a Yew Search backend."""

    VERSION = 1

    async def _async_validate(self, url: str, api_key: str) -> dict[str, str]:
        """Check the URL and API key by reading the key owner's settings."""
        client = YewSearchClient(async_get_clientsession(self.hass), url, api_key)
        try:
            await client.async_get_user_setting()
        except YewSearchAuthError:
            return {"base": "invalid_auth"}
        except YewSearchConnectionError:
            return {"base": "cannot_connect"}
        except YewSearchError, KeyError, ValueError:
            # Reachable, but not answering like a Yew Search backend.
            _LOGGER.exception("Unexpected response from Yew Search at %s", url)
            return {"base": "unknown"}
        return {}

    @override
    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Ask for the Yew Search URL and an API key."""
        errors: dict[str, str] = {}
        if user_input is not None:
            api_key = user_input[CONF_API_KEY].strip()
            try:
                url = cv.url(user_input[CONF_URL].strip()).rstrip("/")
            except probatio.Invalid:
                errors["base"] = "invalid_url"
            else:
                self._async_abort_entries_match({CONF_URL: url})
                errors = await self._async_validate(url, api_key)
                if not errors:
                    return self.async_create_entry(
                        title=DEFAULT_CONVERSATION_NAME,
                        data={CONF_URL: url, CONF_API_KEY: api_key},
                        subentries=[
                            {
                                "subentry_type": "conversation",
                                "data": DEFAULT_CONVERSATION_OPTIONS,
                                "title": DEFAULT_CONVERSATION_NAME,
                                "unique_id": None,
                            }
                        ],
                    )

        return self.async_show_form(
            step_id="user",
            data_schema=self.add_suggested_values_to_schema(
                STEP_USER_DATA_SCHEMA, user_input
            ),
            errors=errors,
        )

    async def async_step_reauth(
        self, entry_data: Mapping[str, Any]
    ) -> ConfigFlowResult:
        """Ask for a new API key when the old one is rejected."""
        return await self.async_step_reauth_confirm()

    async def async_step_reauth_confirm(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Check and save the new API key."""
        errors: dict[str, str] = {}
        if user_input is not None:
            entry = self._get_reauth_entry()
            api_key = user_input[CONF_API_KEY].strip()
            errors = await self._async_validate(entry.data[CONF_URL], api_key)
            if not errors:
                return self.async_update_reload_and_abort(
                    entry, data_updates={CONF_API_KEY: api_key}
                )
        return self.async_show_form(
            step_id="reauth_confirm",
            data_schema=STEP_REAUTH_DATA_SCHEMA,
            errors=errors,
        )

    @classmethod
    @callback
    @override
    def async_get_supported_subentry_types(
        cls, config_entry: YewSearchConfigEntry
    ) -> dict[str, type[ConfigSubentryFlow]]:
        """Each conversation agent is a subentry."""
        return {"conversation": ConversationFlowHandler}


class ConversationFlowHandler(ConfigSubentryFlow):
    """Add or change a conversation agent: summary or agent, and which config."""

    def __init__(self) -> None:
        """Initialize the flow."""
        super().__init__()
        self._data: dict[str, Any] = {}
        self._name: str | None = None

    @property
    def _is_new(self) -> bool:
        return self.source == "user"

    async def async_step_set_mode(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Pick a name (new agents only) and summary or agent."""
        if self._get_entry().state is not ConfigEntryState.LOADED:
            return self.async_abort(reason="entry_not_loaded")

        current = (
            DEFAULT_CONVERSATION_OPTIONS
            if self._is_new
            else self._get_reconfigure_subentry().data
        )
        if user_input is not None:
            if self._is_new:
                self._name = user_input[CONF_NAME]
            self._data[CONF_MODE] = user_input[CONF_MODE]
            if user_input[CONF_MODE] != current[CONF_MODE]:
                current = {**current, CONF_CONFIG_ID: CONFIG_ID_DEFAULT}
            self._data[CONF_CONFIG_ID] = current[CONF_CONFIG_ID]
            return await self.async_step_set_config()

        schema: dict[Any, Any] = {}
        if self._is_new:
            schema[probatio.Required(CONF_NAME, default=DEFAULT_CONVERSATION_NAME)] = (
                str
            )
        schema[probatio.Required(CONF_MODE, default=current[CONF_MODE])] = (
            SelectSelector(
                SelectSelectorConfig(
                    options=[MODE_SUMMARY, MODE_AGENT],
                    translation_key=CONF_MODE,
                    mode=SelectSelectorMode.LIST,
                )
            )
        )
        return self.async_show_form(
            step_id="set_mode", data_schema=probatio.Schema(schema)
        )

    async def async_step_set_config(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Pick the Yew summary or agent config, or the Yew default."""
        if user_input is not None:
            self._data[CONF_CONFIG_ID] = user_input[CONF_CONFIG_ID]
            return await self.async_step_set_llm()

        client: YewSearchClient = self._get_entry().runtime_data
        try:
            configs = await client.async_list_configs(self._data[CONF_MODE])
        except YewSearchConnectionError:
            return self.async_abort(reason="cannot_connect")
        except YewSearchError as err:
            # Most likely the key's owner may not list configs (a permission
            # in Yew). They can still use their default.
            _LOGGER.warning("Could not list Yew Search configs: %s", err)
            configs = []

        options = [
            SelectOptionDict(value=CONFIG_ID_DEFAULT, label="Your Yew Search default")
        ] + [
            SelectOptionDict(
                value=config["id"],
                label=config.get("name") or config.get("model") or config["id"],
            )
            for config in configs
        ]
        default = self._data[CONF_CONFIG_ID]
        if default not in {option["value"] for option in options}:
            default = CONFIG_ID_DEFAULT
        return self.async_show_form(
            step_id="set_config",
            data_schema=probatio.Schema(
                {
                    probatio.Required(CONF_CONFIG_ID, default=default): SelectSelector(
                        SelectSelectorConfig(
                            options=options, mode=SelectSelectorMode.DROPDOWN
                        )
                    )
                }
            ),
            description_placeholders={"mode": self._data[CONF_MODE]},
        )

    async def async_step_set_llm(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Optionally add an LLM for questions that aren't about your data."""
        errors: dict[str, str] = {}
        if user_input is not None:
            # Trim pasted values: a stray space in the URL makes it invalid.
            llm_data = {
                key: value.strip()
                if isinstance(value, str) and key != CONF_PROMPT
                else value
                for key, value in user_input.items()
            }
            llm_data = {key: value for key, value in llm_data.items() if value}
            errors = await self._async_validate_llm(llm_data)
            if not errors:
                if not llm_data.get(CONF_LLM_URL):
                    # No LLM: drop the prompt and tools it would have used.
                    llm_data = {}
                data = {**self._data, **llm_data}
                if self._is_new:
                    assert self._name is not None
                    return self.async_create_entry(title=self._name, data=data)
                return self.async_update_and_abort(
                    self._get_entry(), self._get_reconfigure_subentry(), data=data
                )
            current: Mapping[str, Any] = user_input
        elif self._is_new:
            current = {}
        else:
            current = self._get_reconfigure_subentry().data

        def suggested(key: str, default: Any = None) -> dict[str, Any]:
            return {"suggested_value": current.get(key, default)}

        voice_apis = async_get_voice_apis(self.hass)
        valid_apis = [api.id for api in voice_apis]
        schema = {
            probatio.Optional(CONF_LLM_URL, description=suggested(CONF_LLM_URL)): (
                TextSelector(TextSelectorConfig(type=TextSelectorType.URL))
            ),
            probatio.Optional(
                CONF_LLM_API_KEY, description=suggested(CONF_LLM_API_KEY)
            ): TextSelector(TextSelectorConfig(type=TextSelectorType.PASSWORD)),
            probatio.Optional(
                CONF_LLM_MODEL, description=suggested(CONF_LLM_MODEL)
            ): TextSelector(),
            probatio.Optional(
                CONF_ROUTER_MODEL, description=suggested(CONF_ROUTER_MODEL)
            ): TextSelector(),
            probatio.Optional(
                CONF_PROMPT,
                description=suggested(CONF_PROMPT, llm.DEFAULT_INSTRUCTIONS_PROMPT),
            ): TemplateSelector(),
            probatio.Optional(
                CONF_LLM_HASS_API,
                description={
                    "suggested_value": [
                        api
                        for api in current.get(CONF_LLM_HASS_API, [])
                        if api in valid_apis
                    ]
                },
            ): SelectSelector(
                SelectSelectorConfig(
                    options=[
                        SelectOptionDict(label=api.name, value=api.id)
                        for api in voice_apis
                    ],
                    multiple=True,
                    mode=SelectSelectorMode.LIST,
                )
            ),
        }
        return self.async_show_form(
            step_id="set_llm", data_schema=probatio.Schema(schema), errors=errors
        )

    async def _async_validate_llm(self, data: dict[str, Any]) -> dict[str, str]:
        """Check the LLM settings, if there are any."""
        if not data.get(CONF_LLM_URL) and not data.get(CONF_LLM_MODEL):
            if any(key in data for key in (CONF_LLM_API_KEY, CONF_ROUTER_MODEL)):
                return {"base": "llm_incomplete"}
            return {}
        if not data.get(CONF_LLM_URL) or not data.get(CONF_LLM_MODEL):
            return {"base": "llm_incomplete"}
        try:
            cv.url(data[CONF_LLM_URL])
        except probatio.Invalid:
            return {"base": "llm_invalid_url"}
        client = await async_create_llm_client(
            self.hass, data[CONF_LLM_URL], data.get(CONF_LLM_API_KEY)
        )
        try:
            async with asyncio.timeout(REQUEST_TIMEOUT):
                await client.models.list()
        except openai.AuthenticationError:
            return {"base": "llm_invalid_auth"}
        except openai.APIConnectionError, TimeoutError:
            return {"base": "llm_cannot_connect"}
        except openai.OpenAIError:
            # Reachable, but it doesn't list models. Not every
            # OpenAI-compatible server does, so this isn't an error.
            pass
        return {}

    async_step_user = async_step_set_mode
    async_step_reconfigure = async_step_set_mode
