"""Fixtures for Yew Search tests."""

from homeassistant.core import HomeAssistant
from homeassistant.setup import async_setup_component
import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry
from pytest_homeassistant_custom_component.test_util.aiohttp import AiohttpClientMocker

from custom_components.yew_search.const import (
    DEFAULT_CONVERSATION_NAME,
    DEFAULT_CONVERSATION_OPTIONS,
    DOMAIN,
)

URL = "http://yew.test"
API_KEY = "test-key"
SEARCH_ID = "11111111-1111-4111-8111-111111111111"
USER_SETTING = {
    "defaultSearchEmbeddingConfigId": "emb-1",
    "defaultRagConfigId": "rag-default",
    "defaultAgentConfigId": "agent-default",
    "defaultRerankConfigId": None,
    "defaultCitationConfigId": "cite-1",
}


@pytest.fixture(autouse=True)
async def auto_enable_custom_integrations(
    hass: HomeAssistant, enable_custom_integrations
) -> None:
    """Load custom_components/ and HA's core component in every test."""
    assert await async_setup_component(hass, "homeassistant", {})


@pytest.fixture
def mock_config_entry(hass: HomeAssistant) -> MockConfigEntry:
    """A Yew Search entry with the default summary agent."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        title=DEFAULT_CONVERSATION_NAME,
        data={"url": URL, "api_key": API_KEY},
        version=1,
        subentries_data=[
            {
                "subentry_type": "conversation",
                "data": DEFAULT_CONVERSATION_OPTIONS,
                "title": DEFAULT_CONVERSATION_NAME,
                "unique_id": None,
            }
        ],
    )
    entry.add_to_hass(hass)
    return entry


def mock_user_setting(aioclient_mock: AiohttpClientMocker, **overrides) -> None:
    """Answer GET /v1/user-setting."""
    aioclient_mock.get(
        f"{URL}/v1/user-setting", json={"result": {**USER_SETTING, **overrides}}
    )


@pytest.fixture
async def setup_integration(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> MockConfigEntry:
    """Set up the integration against a mocked backend."""
    mock_user_setting(aioclient_mock)
    await hass.config_entries.async_setup(mock_config_entry.entry_id)
    await hass.async_block_till_done()
    return mock_config_entry
