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

# Optional LLM for questions that aren't about the user's data. Any
# OpenAI-compatible endpoint works (OpenAI, Ollama's /v1, LiteLLM, OpenRouter,
# vLLM, llama.cpp), the same way Home Assistant's own LiteLLM and OpenRouter
# integrations reach many providers through one client. With no URL and model
# set, every question goes to Yew Search, as before.
CONF_LLM_URL = "llm_url"
CONF_LLM_API_KEY = "llm_api_key"
CONF_LLM_MODEL = "llm_model"
# A smaller, faster model just for deciding where a question goes. Empty means
# the LLM model decides.
CONF_ROUTER_MODEL = "router_model"

ROUTE_YEW = "yew"
ROUTE_LLM = "llm"
