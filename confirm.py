"""Trade confirmation gate.

Nothing is sent without passing through here. Default is an interactive terminal
y/n prompt. 'auto' approves automatically (only for dry-run/testing) and 'telegram'
is a placeholder that currently falls back to the terminal.
"""
from __future__ import annotations

import asyncio
import logging

from config import Config

logger = logging.getLogger("trader.confirm")


async def _ainput(prompt: str) -> str:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, lambda: input(prompt))


async def confirm(cfg: Config, proposal: str) -> bool:
    """Return True if the trade is approved for execution."""
    print("\n" + proposal, flush=True)

    mode = cfg.confirm_mode
    if mode == "auto":
        logger.warning("CONFIRM_MODE=auto: approving without human input.")
        return True

    if mode == "telegram":
        logger.warning("Telegram confirm not configured yet; using terminal prompt.")

    try:
        answer = (await _ainput("  >> Execute this trade? [y/N]: ")).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    approved = answer in {"y", "yes"}
    logger.info("trade %s by user", "APPROVED" if approved else "REJECTED")
    return approved
