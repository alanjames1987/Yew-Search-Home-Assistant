# Yew Search for Home Assistant

Ask Home Assistant's Assist about anything you've indexed in [Yew Search](https://yewsearch.com). Your email, calendar, files, chats and the rest. It works like the built-in Anthropic, OpenAI and Ollama conversation agents, except the answers come from your own knowledge, through Yew Search.

Each question becomes a Yew Search search, answered with one of these:

- **Summary** (default): a model summarizes the top results. Quick, and it suits voice.
- **Agent**: Yew's agent runs several searches to answer harder questions. Slower, and it needs the agent add-on.

Citation markers like `[2]` are removed, so answers read well aloud.

It answers questions only. It doesn't control your devices, so use it in its own Assist pipeline, or next to Home Assistant's default agent.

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

## How It Picks Configs

A search uses your default embedding and rerank configs from your Yew Search settings. The summary or agent config is the one you picked for that conversation agent. If you chose **Your Yew Search default**, it's read from your Yew Search settings on every question, so changing your default in Yew Search takes effect right away.

## Limits

- Each question is a new search. Follow-up questions don't know about earlier ones yet.
- It doesn't control devices or answer questions about your Home Assistant.

## Development

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements_test.txt
.venv/bin/pytest
.venv/bin/ruff check . && .venv/bin/ruff format --check .
```
