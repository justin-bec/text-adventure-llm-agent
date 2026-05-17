"""
Student Agent for Text Adventure Games

This is your submission file. Implement the StudentAgent class to play
text adventure games using the MCP server you also implement.

Your agent should:
1. Connect to the MCP server via the provided client
2. Use the ReAct pattern (Thought -> Action -> Observation)
3. Call MCP tools to interact with the game
4. Maximize the game score within the step limit

Required method:
    async def run(self, client, game, max_steps, seed, verbose) -> RunResult

The 'client' is a FastMCP Client already connected to your MCP server.
Use it to call tools like: await client.call_tool("play_action", {"action": "look"})

Tips:
- Start by looking around and understanding your environment
- Keep track of visited locations to avoid loops
- Pick up useful items (lamp, sword, etc.)
- The seed parameter should be used to set your LLM's seed for reproducibility
"""

import json
import os
import re
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv
from huggingface_hub import InferenceClient

# Load environment variables
load_dotenv()

# =============================================================================
# LLM Configuration - DO NOT MODIFY
# =============================================================================

# Model to use (fixed for fair evaluation)
LLM_MODEL = "Qwen/Qwen2.5-72B-Instruct"

# Initialize the LLM client (uses HF_TOKEN from environment)
_hf_token = os.getenv("HF_TOKEN")
if not _hf_token:
    raise ValueError("HF_TOKEN not found. Set it in your .env file.")

LLM_CLIENT = InferenceClient(token=_hf_token)


def call_llm(prompt: str, system_prompt: str, seed: int, max_tokens: int = 300) -> str:
    """
    Call the LLM with the given prompt. Use this function in your agent.

    Args:
        prompt: The user prompt (current game state, history, etc.)
        system_prompt: The system prompt (instructions for the agent)
        seed: Random seed for reproducibility
        max_tokens: Maximum tokens in response (default: 300)

    Returns:
        The LLM's response text

    Example:
        response = call_llm(
            prompt="You are in a forest. What do you do?",
            system_prompt=SYSTEM_PROMPT,
            seed=42,
        )
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]

    response = LLM_CLIENT.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=0.0,  # Deterministic for reproducibility
        max_tokens=max_tokens,
        seed=seed,
    )

    return response.choices[0].message.content


@dataclass
class RunResult:
    """Result of running the agent. Do not modify this class."""

    final_score: int
    max_score: int
    moves: int
    locations_visited: set[str]
    game_completed: bool
    error: Optional[str] = None
    history: list[tuple[str, str, str]] = field(default_factory=list)


# =============================================================================
# System Prompt - Customize this for your agent
# =============================================================================

SYSTEM_PROMPT = """You are an expert text adventure game player. Your goal is to MAXIMIZE your score.

AVAILABLE TOOLS (use these via MCP):
1. play_action - Execute game commands (north, take lamp, open mailbox, etc.)
2. memory - Get current game state, score, and recent history
3. get_map - See explored locations and connections
4. inventory - Check what you're carrying

VALID GAME COMMANDS for play_action:
- Movement: north, south, east, west, up, down, enter, exit
- Objects: take <item>, drop <item>, open <thing>, close <thing>, examine <thing>
- Light: turn on lamp, turn off lamp
- Combat: attack <enemy> with <weapon>
- Other: inventory, look, read <thing>, wait

FORBIDDEN (will NOT work): check, inspect, search, grab, use, help

RESPOND IN THIS EXACT FORMAT (no markdown):
THOUGHT: <brief reasoning about what to do next>
TOOL: <tool_name>
ARGS: <JSON arguments>

Examples:
THOUGHT: I need to see what's around me.
TOOL: play_action
ARGS: {"action": "look"}

THOUGHT: Let me check my current state and score.
TOOL: memory
ARGS: {}

THOUGHT: The mailbox might contain something useful.
TOOL: play_action
ARGS: {"action": "open mailbox"}

STRATEGY:
1. Start by looking around and checking memory
2. If the observation mentions any object (e.g., "a green pole", "a key", "a bottle"), your
priority is to 'take <object>'.
3. Open containers (mailbox, window, etc.)
4. If an object doesn't work (e.g., "torch won't turn on"), it's a puzzle. Think: does it need fire
? A tool? Look at your inventory.
5. Explore systematically - try all directions but keep in mind that moving (go north, east, etc.) 
does NOT give points. Interactions do. 'Open' chests, 'Push' statues, 'Pull' curtains, 'Examine' 
everything.
6. If you have examined everything in a room and found nothing new, LEAVE the room. Try every exit: 
North, South, East, West, etc...
6. Use get_map to avoid getting lost
7. Turn on lamp before dark areas!

DO NOT repeat the same action multiple times in a row."""


# =============================================================================
# Student Agent - IMPLEMENT THIS CLASS
# =============================================================================


class StudentAgent:
    """
    Your ReAct agent implementation.

    TODO:
    1. Implement the run() method with the ReAct loop
    2. Parse LLM responses to extract tool calls
    3. Track state and avoid loops

    Use the provided call_llm() function to interact with the LLM.
    """

    def __init__(self):
        """Initialize your agent here."""
        # TODO: Initialize any state tracking you need
        self.history = []
        self.visited_locations = set()
        self.score = 0

    async def run(
        self,
        client,  # FastMCP Client connected to your MCP server
        game: str,
        max_steps: int,
        seed: int,
        verbose: bool = False,
    ) -> RunResult:
        """
        Run the agent for a game session.

        Args:
            client: FastMCP Client connected to your MCP server
            game: Name of the game being played (e.g., "zork1")
            max_steps: Maximum number of steps to take
            seed: Random seed for reproducibility (use for LLM calls)
            verbose: Whether to print detailed output

        Returns:
            RunResult with final score and statistics
        """
        locations_visited = set()
        history = []
        final_score = 0
        moves = 0

        # Get list of available tools
        tools = await client.list_tools()
        tool_names = [t.name for t in tools]

        # 1. Initial observation
        init_res = await client.call_tool("play_action", {"action": "look"})
        observation = init_res.content[0].text if init_res else "No response"

        if verbose:
            print(f"\n--- Step {0} ---")
            print(f"OBSERVATION: {observation}")

        for step in range(max_steps):
            # a. & b.
            prompt = self._build_prompt(f"{observation}", self.history, final_score)
            response = self._call_llm(prompt, SYSTEM_PROMPT, seed)

            # c.
            thought, tool_name, args = self._parse_response(response)
            tool_name, tool_args = self._validate_tool_call(tool_name, args, tool_names)

            # d.
            result = await client.call_tool(tool_name, args)
            observation = result.content[0].text if result else "No response"

            # e.
            self.history.append((thought, f"{tool_name}({args})", observation))
            moves += 1

            # Extraction du nom du lieu (souvent la 1ère ligne)
            current_room = observation.split("\n")[0].strip()
            self.visited_locations.add(current_room)

            # Extraction du score (formaté par notre mcp_server)
            self._update_score(observation)

            if verbose:
                print(f"\n--- Step {step + 1} ---")
                print(f"Thought: {thought}")
                print(f"Action: {tool_name}({args})")
                print(f"Observation: {observation}")
                print(f"Number of Locations: {len(self.visited_locations)}")

            # f. Check for game over
            if any(
                stop_word in observation.lower()
                for stop_word in ["game over", "you have died", "you have won"]
            ):
                break

        return RunResult(
            final_score=final_score,
            max_score=350,  # Zork1 max score, adjust if needed
            moves=moves,
            locations_visited=locations_visited,
            game_completed=False,
            history=history,
        )

    def _build_prompt(self, observation: str, history: list, current_score: int) -> str:
        """
        Build the prompt for the LLM.

        TODO: Implement this to create effective prompts
        """

        hist_str = "\n".join(
            [f"Past Action: {h[1]} | Result: {h[2][:100]}..." for h in history[-8:]]
        )
        visited_str = ", ".join(self.visited_locations)

        last_actions = [h[1] for h in history[-3:]]
        if len(set(last_actions)) == 1 and len(last_actions) >= 3:
            warning = "\nWARNING: You are repeating the same action! Try something different or move to another room."
        else:
            warning = ""

        return f"""
        CURRRENT SCORE: {current_score}

        OBJECTIVE: Increase this score by finding objects, solving puzzles, and visiting new locations.

        LOCATIONS VISITED: {visited_str}
        RECENT HISTORY:
        {hist_str}

        CURRENT OBSERVATION:
        {observation}

        {warning}

        ADVENTURER CHECKLIST:
        - Is there an item mentioned in the description that I haven't taken yet?
        - Have I tried to 'examine' and 'use' every object in this room?
        - If I'm stuck, what's in my inventory that could help?
        - Is there a direction I haven't explored yet?

        Think carefully and choose your next move to increase the score.
        """

    def _parse_response(self, response: str) -> tuple[str, str, dict]:
        """
        Parse LLM response to extract thought, tool name, and arguments.

        TODO: Implement robust parsing

        Returns:
            Tuple of (thought, tool_name, args_dict)
        """

        thought_match = re.search(
            r"THOUGHT:\s*(.*?)(?=TOOL:|$)", response, re.DOTALL | re.IGNORECASE
        )
        tool_match = re.search(r"TOOL:\s*(\w+)", response, re.IGNORECASE)
        args_match = re.search(r"ARGS:\s*({.*})", response, re.DOTALL)

        thought = (
            thought_match.group(1).strip() if thought_match else "No thought provided."
        )
        tool_name = tool_match.group(1).strip() if tool_match else "play_action"
        try:
            args = json.loads(args_match.group(1)) if args_match else {"action": "look"}
        except json.JSONDecodeError:
            args = {"action": "look"}

        return (thought, tool_name, args)

    def _validate_tool_call(
        self, tool_name: str, tool_args: dict, valid_tools: list[str]
    ) -> tuple[str, dict]:
        """Validate and fix common tool call issues."""
        # Fix tool name
        if tool_name not in valid_tools:
            if tool_name in ["action", "do", "command"]:
                tool_name = "play_action"
            elif tool_name in ["map", "location"]:
                tool_name = "get_map"
            elif tool_name in ["mem", "state", "status"]:
                tool_name = "memory"
            elif tool_name in ["inv", "items"]:
                tool_name = "inventory"
            else:
                tool_name = "play_action"

        # Fix action verbs
        if tool_name == "play_action":
            action = tool_args.get("action", "look")

            invalid_verb_map = {
                "check": "examine",
                "inspect": "examine",
                "search": "look",
                "grab": "take",
                "pick": "take",
                "use": "examine",
                "investigate": "examine",
            }

            words = action.lower().split()
            if words and words[0] in invalid_verb_map:
                words[0] = invalid_verb_map[words[0]]
                action = " ".join(words)

            action = action.lower().strip()
            action = action.replace("**", "").replace("*", "").replace("`", "")
            action = " ".join(action.split())

            tool_args["action"] = action

        return tool_name, tool_args

    def _update_score(self, text: str) -> None:
        """Update score from game text."""
        patterns = [
            r"Score:\s*(\d+)",
            r"score[:\s]+(\d+)",
            r"\[Score:\s*(\d+)",
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                self.score = max(self.score, int(match.group(1)))

    def _call_llm(self, prompt: str, system_prompt: str, seed: int) -> str:
        """
        Call the LLM with the given prompt.

        This is a convenience wrapper - you can also use call_llm() directly.
        """
        return call_llm(prompt, system_prompt, seed)


# =============================================================================
# For local testing
# =============================================================================


async def test_agent():
    """Test the agent locally."""
    from fastmcp import Client

    # Path to your MCP server
    server_path = "mcp_server.py"

    agent = StudentAgent()

    async with Client(server_path) as client:
        result = await agent.run(
            client=client,
            game="zork1",
            max_steps=10,
            seed=42,
            verbose=True,
        )

        print(f"\nFinal Score: {result.final_score}")
        print(f"Moves: {result.moves}")
        print(f"Locations: {result.locations_visited}")


if __name__ == "__main__":
    import asyncio

    asyncio.run(test_agent())
