"""Production model test — reads nicknames from stdin, predicts with LevenshteinModerator.

Usage:
    python -m nick_moderator.try_nick           # type nicks, Enter, Ctrl-D to quit
    python -m nick_moderator.try_nick -t 0.7    # custom threshold
    echo "xXkurw4Xx" | python -m nick_moderator.try_nick
"""
from __future__ import annotations

import argparse
import sys

from .config import NICK_MAX_LEN, NICK_MIN_LEN
from .levenshtein_moderator import LevenshteinModerator


def main() -> int:
    parser = argparse.ArgumentParser(description="Read nicknames from stdin and classify with LevenshteinModerator.")
    parser.add_argument("-t", "--threshold", type=float, default=0.5, help="Decision threshold (default: 0.5).")
    args = parser.parse_args()

    print("Loading LevenshteinModerator...", file=sys.stderr)
    moderator = LevenshteinModerator()
    print("Ready. Type a nick and press Enter (Ctrl-D to quit).\n", file=sys.stderr)

    while True:
        try:
            nick = input().strip()
        except (EOFError, KeyboardInterrupt):
            print(file=sys.stderr)
            return 0
        if not nick:
            continue
        if not (NICK_MIN_LEN <= len(nick) <= NICK_MAX_LEN):
            print(f"{nick!r}  skipped (length {len(nick)} outside {NICK_MIN_LEN}..{NICK_MAX_LEN})", flush=True)
            continue
        result = moderator.predict_one(nick)
        score = float(result.score)
        flag = "VULGAR" if score >= args.threshold else "ok"
        print(f"{nick!r}  {score:.3f}  {flag}  {result.admin_note}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
