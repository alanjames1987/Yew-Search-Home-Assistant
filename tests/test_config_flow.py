"""Tests for the Yew Search config flow."""

from homeassistant import config_entries
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from pytest_homeassistant_custom_component.common import MockConfigEntry
from pytest_homeassistant_custom_component.test_util.aiohttp import AiohttpClientMocker

from custom_components.yew_search.const import (
    CONF_CONFIG_ID,
    CONF_MODE,
    CONFIG_ID_DEFAULT,
    DOMAIN,
    MODE_AGENT,
    MODE_SUMMARY,
)

from .conftest import API_KEY, URL, mock_user_setting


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
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    assert setup_integration.subentries[subentry.subentry_id].data[CONF_CONFIG_ID] == (
        "rag-2"
    )
