"""Constants for the Yew Search integration."""

DOMAIN = "yew_search"

# A conversation agent answers with a Yew summary or with the Yew agent.
CONF_MODE = "mode"
MODE_SUMMARY = "summary"
MODE_AGENT = "agent"

# The Yew summary or agent config the agent uses. CONFIG_ID_DEFAULT means
# "whatever is the default in the user's Yew settings", read at question
# time, so changing the default in Yew takes effect without touching HA.
CONF_CONFIG_ID = "config_id"
CONFIG_ID_DEFAULT = "default"

DEFAULT_CONVERSATION_NAME = "Yew Search"
DEFAULT_CONVERSATION_OPTIONS = {
    CONF_MODE: MODE_SUMMARY,
    CONF_CONFIG_ID: CONFIG_ID_DEFAULT,
}

# Seconds to wait for a plain API call. An answer can take much longer (the
# agent runs several searches), so the answer stream has its own limit.
REQUEST_TIMEOUT = 15
ANSWER_TIMEOUT = 300
