# Text Adventure Agent – ReAct + MCP

An AI agent that plays classic text adventure games (Zork, Lost Pig, Colossal Cave...) using the ReAct reasoning pattern and the Model Context Protocol (MCP). Built as part of the MVA (Mathématiques, Vision, Apprentissage) program.

## Approach

The agent follows a **Thought → Action → Observation** loop powered by `Qwen/Qwen2.5-72B-Instruct` via the HuggingFace Inference API.

At each step, the LLM reasons about the current game state, picks an MCP tool to call, and updates its context with the result.

### Agent (`agent.py`)

- **Structured prompt engineering** – an "Adventurer Checklist" is injected at each step to keep the agent focused on taking items, examining the environment, and testing all exits
- **Command validation** – a post-processing layer translates natural language verbs into valid game commands (`grab` → `take`, `check` → `examine`, etc.)
- **Loop prevention** – the prompt dynamically warns the agent when it repeats the same action consecutively, forcing it to try something new

### MCP Server (`mcp_server.py`)

The server exposes 5 tools to the agent:

| Tool | Description |
|---|---|
| `play_action` | Execute a game command; highlights score gains in real time |
| `memory` | Return current location, score, and last 5 actions |
| `inventory` | List items currently carried |
| `get_map` | Return all explored locations to encourage new discoveries |
| `get_valid_actions` | Leverage the Jericho API to suggest valid commands, reducing hallucinations |

## Results

Evaluated on **Lost Pig** (100 steps):

- **Score**: 2/3 points
- **Locations explored**: 60+
- The agent successfully interacts with objects, tracks its history, and avoids revisiting already-exhausted rooms

## Setup

```bash
pip install jericho fastmcp huggingface_hub python-dotenv gradio
```

Create a `.env` file with your HuggingFace token:

```
HF_TOKEN=hf_your_token_here
```

Download the Z-machine game files:

```bash
git clone https://github.com/BYU-PCCL/z-machine-games z-machine-games-master
```

Test the MCP server interactively:

```bash
fastmcp dev mcp_server.py
```

## Tech Stack

- Python, FastMCP, Jericho
- Qwen/Qwen2.5-72B-Instruct (HuggingFace Inference API)
- Gradio (HuggingFace Space)
