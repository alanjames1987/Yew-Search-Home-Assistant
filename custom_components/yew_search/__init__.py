"""The Yew Search integration: ask your Yew Search knowledge from Assist."""

from __future__ import annotations

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import CONF_API_KEY, CONF_URL, Platform
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryAuthFailed, ConfigEntryNotReady
from homeassistant.helpers.aiohttp_client import async_get_clientsession

from .api import (
    YewSearchAuthError,
    YewSearchClient,
    YewSearchConnectionError,
    YewSearchError,
)

PLATFORMS = (Platform.CONVERSATION,)

type YewSearchConfigEntry = ConfigEntry[YewSearchClient]


async def async_setup_entry(hass: HomeAssistant, entry: YewSearchConfigEntry) -> bool:
    """Set up Yew Search from a config entry."""
    client = YewSearchClient(
        async_get_clientsession(hass), entry.data[CONF_URL], entry.data[CONF_API_KEY]
    )
    try:
        await client.async_get_user_setting()
    except YewSearchAuthError as err:
        raise ConfigEntryAuthFailed(err) from err
    except (YewSearchConnectionError, YewSearchError) as err:
        raise ConfigEntryNotReady(err) from err

    entry.runtime_data = client
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    entry.async_on_unload(entry.add_update_listener(_async_update_listener))
    return True


async def async_unload_entry(hass: HomeAssistant, entry: YewSearchConfigEntry) -> bool:
    """Unload a config entry."""
    return await hass.config_entries.async_unload_platforms(entry, PLATFORMS)


async def _async_update_listener(
    hass: HomeAssistant, entry: YewSearchConfigEntry
) -> None:
    """Reload when an agent is added, changed or removed."""
    await hass.config_entries.async_reload(entry.entry_id)
