# Yew Search for Home Assistant

Ask Home Assistant's Assist about anything you've indexed in [Yew Search](https://yewsearch.com). Your email, calendar, files, chats and the rest. It works like the built-in Anthropic, OpenAI and Ollama conversation agents, except the answers come from your own knowledge, through Yew Search.

Each question becomes a Yew Search search, answered with one of these:

- **Summary** (default): a model summarizes the top results. Quick, and it suits voice.
- **Agent**: Yew's agent runs several searches to answer harder questions. Slower, and it needs the agent add-on.

Citation markers like `[2]` are removed, so answers read well aloud.

On its own, it answers questions about your data only. Add an LLM (see below) and it can also answer general questions and control your home.

## Requirements

- Home Assistant 2026.10 or later
- A Yew Search backend that Home Assistant can reach
- A Yew Search API key (in Yew Search, **API Keys** in the sidebar). Answers are made with the key owner's permissions.
- A summary config (or, for agent mode, an agent config) in Yew Search

## Installation

### With HACS

1. In HACS, open the menu, choose **Custom repositories**, and add this repository as an **Integration**.
2. Install **Yew Search** and restart Home Assistant.

### By Hand

Copy `custom_components/yew_search` into your Home Assistant `config/custom_components/` folder and restart Home Assistant.

## Setup

1. Go to **Settings → Devices & services → Add integration** and pick **Yew Search**.
2. Enter the URL of the Yew Search **backend** (the API, not the web app) and your API key.
3. A conversation agent called **Yew Search** is created, using summaries and your Yew Search default configs.
4. Go to **Settings → Voice assistants**, add or edit an assistant, and pick **Yew Search** as its conversation agent.

To add another agent, for example one in agent mode or with a specific summary config, open the integration and choose **Add conversation agent**.

## Adding an LLM for Everything Else

Each conversation agent can optionally have an LLM. With one, every question goes through three steps:

1. **Basic controls:** turn on **Prefer handling commands locally** in your Assist pipeline (**Settings → Voice assistants**). Home Assistant then handles commands like "turn off the kitchen lights" itself, with no LLM, and only passes on what it doesn't recognize.
2. **Routing:** a router model decides whether the question is about your own data (email, calendar, files, chats) or something else.
3. **Answering:** questions about your data go to Yew Search. Everything else goes to the LLM, which can also control your home if you pick Home Assistant tools (usually **Assist**) for it.

Set it up in the last step when adding or reconfiguring a conversation agent:

- **LLM URL** and **LLM model:** any OpenAI-compatible API, for example OpenAI (`https://api.openai.com/v1`), Anthropic (`https://api.anthropic.com/v1/`, through its [OpenAI SDK compatibility](https://platform.claude.com/docs/en/cli-sdks-libraries/libraries/openai-sdk)), Ollama (`http://<host>:11434/v1`), LiteLLM or OpenRouter.
- **Router model** (optional): a small, fast model just for routing, such as a 1–3B model on Ollama or a "mini" tier, so routing adds a fraction of a second. Empty means the LLM model routes too.
- **Instructions** and **Control Home Assistant:** like Home Assistant's own LLM agents. Pick **Device control** to let the LLM turn things on and off and read sensors (for the entities you've exposed to Assist). Admin-only tool sets, such as **Home Assistant** in HA 2026.12, aren't offered: HA only allows them for a logged-in admin, and voice requests have no user.

If the router can't decide or can't be reached, the question goes to Yew Search. To see each routing decision, turn on debug logging for the integration.

## How It Picks Configs

A search uses your default embedding and rerank configs from your Yew Search settings. The summary or agent config is the one you picked for that conversation agent. If you chose **Your Yew Search default**, it's read from your Yew Search settings on every question, so changing your default in Yew Search takes effect right away.

## Limits

- Each question is a new search. Follow-up questions don't know about earlier ones yet.
- Without an LLM, it doesn't control devices or answer general questions.

## Development

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements_test.txt
.venv/bin/pytest
.venv/bin/ruff check . && .venv/bin/ruff format --check .
```
