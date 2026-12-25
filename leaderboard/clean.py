"""Text that gets scored. Raw generations are never changed.

1. Leaked reasoning before a closing marker (</think>, or Kimi's <|close|>think<|sep|>) is dropped,
   and so is a stray end marker.
2. Answers longer than the paper's 512-token limit are cut to 512 tokens, using the provider's own
   token count. This only concerns models whose reasoning cannot be switched off: they ran with a
   higher limit because reasoning tokens count towards it.
"""
import re

LIMIT = 512
MARK = re.compile(r"</think>|<\|close\|>think<\|sep\|>(?:<\|open\|>response<\|sep\|>)?")
TAIL = re.compile(r"\s*<\|(?:close|sep|end)\|>\w*\s*$")


def clean(row):
    raw = row.get("res") or ""
    leaked = bool(MARK.search(raw))
    t = TAIL.sub("", MARK.split(raw)[-1].strip() if leaked else raw)
    visible = (row.get("out") or 0) - (row.get("think") or 0)
    if t and visible > LIMIT and not leaked:
        t = t[: int(len(t) * LIMIT / visible)]
    return t
