"""Tests for the Yew Search config flow."""

from unittest.mock import AsyncMock, MagicMock, patch

from homeassistant import config_entries
from homeassistant.const import CONF_LLM_HASS_API, CONF_PROMPT
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.helpers import llm
import httpx
import openai
import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry
from pytest_homeassistant_custom_component.test_util.aiohttp import AiohttpClientMocker

from custom_components.yew_search.const import (
    CONF_CONFIG_ID,
    CONF_LLM_API_KEY,
    CONF_LLM_MODEL,
    CONF_LLM_URL,
    CONF_MODE,
    CONF_ROUTER_MODEL,
    CONFIG_ID_DEFAULT,
    DOMAIN,
    MODE_AGENT,
    MODE_SUMMARY,
)

from .conftest import API_KEY, URL, mock_user_setting
from .test_routing import AdminAPI, HomeAPI


async def test_user_flow(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    """A good URL and key create the entry with a default summary agent."""
    mock_user_setting(aioclient_mock)
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    assert result["type"] is FlowResultType.FORM

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"url": f" {URL}/ ", "api_key": f" {API_KEY} "}
    )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["data"] == {"url": URL, "api_key": API_KEY}
    entry = result["result"]
    (subentry,) = entry.subentries.values()
    assert subentry.subentry_type == "conversation"
    assert subentry.data == {CONF_MODE: MODE_SUMMARY, CONF_CONFIG_ID: CONFIG_ID_DEFAULT}
    assert aioclient_mock.mock_calls[0][3]["Authorization"] == f"Bearer {API_KEY}"


async def test_user_flow_errors_then_recovers(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    """Bad URL, rejected key and unreachable server show errors, then it works."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"url": "not a url", "api_key": API_KEY}
    )
    assert result["errors"] == {"base": "invalid_url"}

    aioclient_mock.get(f"{URL}/v1/user-setting", status=401)
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"url": URL, "api_key": API_KEY}
    )
    assert result["errors"] == {"base": "invalid_auth"}

    aioclient_mock.clear_requests()
    aioclient_mock.get(f"{URL}/v1/user-setting", exc=TimeoutError())
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"url": URL, "api_key": API_KEY}
    )
    assert result["errors"] == {"base": "cannot_connect"}

    aioclient_mock.clear_requests()
    aioclient_mock.get(f"{URL}/v1/user-setting", text="<html>not yew</html>")
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"url": URL, "api_key": API_KEY}
    )
    assert result["errors"] == {"base": "unknown"}

    aioclient_mock.clear_requests()
    mock_user_setting(aioclient_mock)
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"url": URL, "api_key": API_KEY}
    )
    assert result["type"] is FlowResultType.CREATE_ENTRY


async def test_user_flow_already_configured(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry
) -> None:
    """The same backend can't be added twice."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"url": URL, "api_key": API_KEY}
    )
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "already_configured"


async def test_reauth(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    """A new key replaces a rejected one."""
    mock_user_setting(aioclient_mock)
    result = await mock_config_entry.start_reauth_flow(hass)
    assert result["step_id"] == "reauth_confirm"
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"api_key": "new-key"}
    )
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reauth_successful"
    assert mock_config_entry.data["api_key"] == "new-key"


async def test_add_agent_subentry(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    """Add an agent-mode conversation agent with a chosen config."""
    aioclient_mock.get(
        f"{URL}/v1/agent-config?limit=100",
        json={"results": [{"id": "agent-1", "name": "Deep", "model": "m"}]},
    )
    result = await hass.config_entries.subentries.async_init(
        (setup_integration.entry_id, "conversation"),
        context={"source": config_entries.SOURCE_USER},
    )
    assert result["step_id"] == "set_mode"
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {"name": "Yew Agent", CONF_MODE: MODE_AGENT}
    )
    assert result["step_id"] == "set_config"
    options = result["data_schema"].schema[CONF_CONFIG_ID].config["options"]
    assert [option["value"] for option in options] == [CONFIG_ID_DEFAULT, "agent-1"]

    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_CONFIG_ID: "agent-1"}
    )
    assert result["step_id"] == "set_llm"
    # Left empty (the prompt field is pre-filled): no LLM, Yew only.
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_PROMPT: "You are a voice assistant."}
    )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    subentry = next(
        s for s in setup_integration.subentries.values() if s.title == "Yew Agent"
    )
    assert subentry.data == {CONF_MODE: MODE_AGENT, CONF_CONFIG_ID: "agent-1"}


async def test_add_subentry_when_configs_cannot_be_listed(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    """Without permission to list configs, only the Yew default is offered."""
    aioclient_mock.get(f"{URL}/v1/rag-config?limit=100", status=403)
    result = await hass.config_entries.subentries.async_init(
        (setup_integration.entry_id, "conversation"),
        context={"source": config_entries.SOURCE_USER},
    )
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {"name": "Summary", CONF_MODE: MODE_SUMMARY}
    )
    options = result["data_schema"].schema[CONF_CONFIG_ID].config["options"]
    assert [option["value"] for option in options] == [CONFIG_ID_DEFAULT]


async def test_reconfigure_subentry(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    """Switch the default agent to a specific summary config."""
    aioclient_mock.get(
        f"{URL}/v1/rag-config?limit=100",
        json={"results": [{"id": "rag-2", "name": None, "model": "qwen"}]},
    )
    (subentry,) = setup_integration.subentries.values()
    result = await setup_integration.start_subentry_reconfigure_flow(
        hass, subentry.subentry_id
    )
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_MODE: MODE_SUMMARY}
    )
    options = result["data_schema"].schema[CONF_CONFIG_ID].config["options"]
    assert options[1] == {"value": "rag-2", "label": "qwen"}
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_CONFIG_ID: "rag-2"}
    )
    result = await hass.config_entries.subentries.async_configure(result["flow_id"], {})
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    assert setup_integration.subentries[subentry.subentry_id].data[CONF_CONFIG_ID] == (
        "rag-2"
    )


async def _to_llm_step(hass: HomeAssistant, entry: MockConfigEntry) -> dict:
    """Walk a new subentry flow to its LLM step."""
    result = await hass.config_entries.subentries.async_init(
        (entry.entry_id, "conversation"),
        context={"source": config_entries.SOURCE_USER},
    )
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {"name": "Router", CONF_MODE: MODE_SUMMARY}
    )
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_CONFIG_ID: CONFIG_ID_DEFAULT}
    )
    assert result["step_id"] == "set_llm"
    return result


def _llm_client(models_list: AsyncMock) -> MagicMock:
    client = MagicMock()
    client.models.list = models_list
    return client


async def test_llm_step_hides_admin_only_tools(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    """Tool sets a voice request can't use aren't offered."""
    llm.async_register_api(hass, HomeAPI(hass=hass, id="home", name="Home"))
    llm.async_register_api(hass, AdminAPI(hass=hass, id="admin", name="Admin"))
    aioclient_mock.get(f"{URL}/v1/rag-config?limit=100", json={"results": []})
    result = await _to_llm_step(hass, setup_integration)
    options = result["data_schema"].schema[CONF_LLM_HASS_API].config["options"]
    values = [option["value"] for option in options]
    assert "home" in values
    assert "admin" not in values


async def test_add_subentry_with_llm(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    """An LLM is checked, then saved with its router model and tools."""
    aioclient_mock.get(f"{URL}/v1/rag-config?limit=100", json={"results": []})
    result = await _to_llm_step(hass, setup_integration)
    llm_data = {
        # Pasted with stray spaces, which are trimmed.
        CONF_LLM_URL: " http://ollama.test/v1 ",
        CONF_LLM_MODEL: "qwen3:14b ",
        CONF_ROUTER_MODEL: "qwen3:1.7b",
        CONF_PROMPT: "Be brief.",
        CONF_LLM_HASS_API: ["assist"],
    }
    with patch(
        "openai.AsyncOpenAI", return_value=_llm_client(AsyncMock())
    ) as mock_openai:
        result = await hass.config_entries.subentries.async_configure(
            result["flow_id"], llm_data
        )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert mock_openai.call_args.kwargs["base_url"] == "http://ollama.test/v1"
    assert mock_openai.call_args.kwargs["api_key"] == "none"
    subentry = next(
        s for s in setup_integration.subentries.values() if s.title == "Router"
    )
    assert subentry.data == {
        CONF_MODE: MODE_SUMMARY,
        CONF_CONFIG_ID: CONFIG_ID_DEFAULT,
        **llm_data,
        CONF_LLM_URL: "http://ollama.test/v1",
        CONF_LLM_MODEL: "qwen3:14b",
    }


_REQUEST = httpx.Request("GET", "http://ollama.test/v1/models")


@pytest.mark.parametrize(
    ("user_input", "side_effect", "error"),
    [
        ({CONF_LLM_URL: "http://ollama.test/v1"}, None, "llm_incomplete"),
        ({CONF_LLM_MODEL: "qwen3"}, None, "llm_incomplete"),
        ({CONF_LLM_API_KEY: "k"}, None, "llm_incomplete"),
        (
            {CONF_LLM_URL: "api.anthropic.com/v1", CONF_LLM_MODEL: "claude"},
            None,
            "llm_invalid_url",
        ),
        (
            {CONF_LLM_URL: "http://ollama.test/v1", CONF_LLM_MODEL: "qwen3"},
            openai.APIConnectionError(request=_REQUEST),
            "llm_cannot_connect",
        ),
        (
            {CONF_LLM_URL: "http://ollama.test/v1", CONF_LLM_MODEL: "qwen3"},
            openai.AuthenticationError(
                "bad key", response=httpx.Response(401, request=_REQUEST), body=None
            ),
            "llm_invalid_auth",
        ),
    ],
)
async def test_llm_step_errors(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
    user_input: dict,
    side_effect: Exception | None,
    error: str,
) -> None:
    """Half-filled or unreachable LLM settings are shown as errors."""
    aioclient_mock.get(f"{URL}/v1/rag-config?limit=100", json={"results": []})
    result = await _to_llm_step(hass, setup_integration)
    with patch(
        "openai.AsyncOpenAI",
        return_value=_llm_client(AsyncMock(side_effect=side_effect)),
    ):
        result = await hass.config_entries.subentries.async_configure(
            result["flow_id"], user_input
        )
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {"base": error}


async def test_llm_step_server_without_model_list(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    """A server that doesn't list models (404) is still accepted."""
    aioclient_mock.get(f"{URL}/v1/rag-config?limit=100", json={"results": []})
    result = await _to_llm_step(hass, setup_integration)
    not_found = openai.NotFoundError(
        "no", response=httpx.Response(404, request=_REQUEST), body=None
    )
    with patch(
        "openai.AsyncOpenAI",
        return_value=_llm_client(AsyncMock(side_effect=not_found)),
    ):
        result = await hass.config_entries.subentries.async_configure(
            result["flow_id"],
            {CONF_LLM_URL: "http://llm.test/v1", CONF_LLM_MODEL: "m"},
        )
    assert result["type"] is FlowResultType.CREATE_ENTRY
