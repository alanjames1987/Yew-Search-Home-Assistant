"""Tests for the Yew Search conversation agent."""

import json

from homeassistant.components import conversation
from homeassistant.config_entries import ConfigEntryState, ConfigSubentry
from homeassistant.core import Context, HomeAssistant
from homeassistant.helpers import entity_registry as er, intent
import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry
from pytest_homeassistant_custom_component.test_util.aiohttp import AiohttpClientMocker

from custom_components.yew_search.const import CONF_CONFIG_ID, CONF_MODE, MODE_AGENT

from .conftest import SEARCH_ID, URL, mock_user_setting

ENTITY_ID = "conversation.yew_search"


def sse(*events: dict) -> str:
    """Encode events as a server-sent event stream."""
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events)


def mock_search(aioclient_mock: AiohttpClientMocker, path: str, body: str) -> None:
    """Answer POST /v1/search-query and the answer stream."""
    aioclient_mock.post(f"{URL}/v1/search-query", json={"result": {"id": SEARCH_ID}})
    aioclient_mock.get(
        f"{URL}{path}",
        params={"searchQueryId": SEARCH_ID},
        text=body,
        headers={"Content-Type": "text/event-stream"},
    )


async def ask(hass: HomeAssistant, text: str, agent_id: str = ENTITY_ID):
    """Ask the agent a question."""
    return await conversation.async_converse(
        hass, text, None, Context(), agent_id=agent_id
    )


async def test_summary_answer(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    """A question becomes a Yew search, and the summary is the spoken answer."""
    mock_search(
        aioclient_mock,
        "/v1/search/rag",
        sse(
            {"type": "chunk", "text": "The Mad Hatter hosts the tea party ["},
            {"type": "chunk", "text": "2]."},
            {"type": "done", "status": "processed from 3 results", "sources": []},
        ),
    )

    result = await ask(hass, "who hosts the tea party?")

    assert result.response.response_type is intent.IntentResponseType.ACTION_DONE
    assert result.response.speech["plain"]["speech"] == (
        "The Mad Hatter hosts the tea party."
    )
    _, _, body, _ = next(
        call for call in aioclient_mock.mock_calls if call[0] == "POST"
    )
    # Default configs come from the user's Yew settings; null ones are left out.
    assert body == {
        "q": "who hosts the tea party?",
        "ragConfigId": "rag-default",
        "embeddingConfigId": "emb-1",
    }


async def test_agent_answer(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    """An agent-mode subentry uses the agent and its chosen config."""
    hass.config_entries.async_add_subentry(
        mock_config_entry,
        ConfigSubentry(
            data={CONF_MODE: MODE_AGENT, CONF_CONFIG_ID: "agent-7"},
            subentry_type="conversation",
            title="Yew Agent",
            unique_id=None,
        ),
    )
    mock_user_setting(aioclient_mock)
    await hass.config_entries.async_setup(mock_config_entry.entry_id)
    await hass.async_block_till_done()

    mock_search(
        aioclient_mock,
        "/v1/search/agent",
        sse(
            {"type": "status", "step": 1, "message": "Searching"},
            {
                "type": "completion",
                "outcome": "answered",
                "answer": "Three episodes [1][2].",
                "stepsUsed": 2,
                "sources": [],
            },
        ),
    )

    result = await ask(hass, "how many episodes?", "conversation.yew_agent")

    assert result.response.speech["plain"]["speech"] == "Three episodes."
    _, _, body, _ = next(c for c in aioclient_mock.mock_calls if c[0] == "POST")
    assert body["agentConfigId"] == "agent-7"
    assert "ragConfigId" not in body


async def test_no_results(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    """A skipped summary (nothing found) still gives a spoken answer."""
    mock_search(
        aioclient_mock,
        "/v1/search/rag",
        sse({"type": "done", "status": "skipped from 0 results", "sources": []}),
    )
    result = await ask(hass, "anything?")
    assert result.response.speech["plain"]["speech"] == (
        "Yew Search found nothing to answer that with."
    )


@pytest.mark.parametrize(
    "body",
    [
        sse({"type": "error", "message": "search_rag_failed"}),
        sse({"type": "done", "status": "failed from 2 results", "sources": []}),
    ],
)
async def test_summary_errors(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
    body: str,
) -> None:
    """A failed summary is reported as an error, not a blank answer."""
    mock_search(aioclient_mock, "/v1/search/rag", body)
    result = await ask(hass, "anything?")
    assert result.response.response_type is intent.IntentResponseType.ERROR


async def test_no_default_config(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    """With no summary config chosen or defaulted, say how to fix it."""
    mock_user_setting(aioclient_mock, defaultRagConfigId=None)
    await hass.config_entries.async_setup(mock_config_entry.entry_id)
    await hass.async_block_till_done()

    result = await ask(hass, "anything?")
    assert result.response.response_type is intent.IntentResponseType.ERROR
    assert "default summary config" in result.response.speech["plain"]["speech"]


async def test_setup_auth_failure_starts_reauth(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    """A rejected key at startup asks the user for a new one."""
    aioclient_mock.get(f"{URL}/v1/user-setting", status=401)
    await hass.config_entries.async_setup(mock_config_entry.entry_id)
    await hass.async_block_till_done()
    assert mock_config_entry.state is ConfigEntryState.SETUP_ERROR
    flows = hass.config_entries.flow.async_progress()
    assert [flow["context"]["source"] for flow in flows] == ["reauth"]


async def test_setup_not_ready(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    """An unreachable backend retries later."""
    aioclient_mock.get(f"{URL}/v1/user-setting", exc=TimeoutError())
    await hass.config_entries.async_setup(mock_config_entry.entry_id)
    await hass.async_block_till_done()
    assert mock_config_entry.state is ConfigEntryState.SETUP_RETRY


async def test_entity_registered(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    """The default agent is an entity tied to its subentry."""
    entity = er.async_get(hass).async_get(ENTITY_ID)
    assert entity is not None
    (subentry,) = setup_integration.subentries.values()
    assert entity.unique_id == subentry.subentry_id
