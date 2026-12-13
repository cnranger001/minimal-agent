"""Project rules shared by the parent and its children."""

from pathlib import Path

from agent.tools import ToolContext, ToolRegistry


INSTRUCTIONS_PATH = Path("AGENTS.md")


def load_instructions(path: Path = INSTRUCTIONS_PATH) -> str:
    if path.exists():
        return path.read_text(encoding="utf-8-sig").strip()
    return ""


def register_instruction_tool(registry: ToolRegistry) -> None:
    registry.register(
        name="instructions_write",
        description=(
            "Propose an edit to AGENTS.md only when the user explicitly asks to change "
            "project instructions. Include the full Markdown and keep unrelated rules. "
            "The user reviews the result before it is saved."
        ),
        parameters={
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "Complete new contents of AGENTS.md."},
            },
            "required": ["content"],
            "additionalProperties": False,
        },
        handler=_instructions_write,
    )


def confirm_in_terminal(content: str) -> bool:
    print("\nProposed AGENTS.md\n" + (content or "(empty)"))
    return input("Save these project instructions? [y/N] ").strip().lower() in {"y", "yes"}


def _instructions_write(ctx: ToolContext, content: str) -> str:
    content = content.strip()
    if not ctx.config.confirm_instructions(content):
        return "User declined. Leave AGENTS.md unchanged."
    ctx.config.instructions_path.write_text(content + "\n" if content else "", encoding="utf-8")
    ctx.config.project_instructions = content
    return "Saved AGENTS.md."
