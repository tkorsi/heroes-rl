"""Records of research games: what was played, by whom, what each side could see and did, how it ended, what failed.

One JSON object per game, appended to a JSON Lines file of the run; bulky streams (each player's decisions,
battles, the game's own saves) live in files beside it and are named here with their SHA-256. Nothing here starts
a game. Counting games per hour follows the user's rules for targets A and B: only complete games that reached
a natural result inside the measured window count; failed, cut-off, synthetic or replayed games never do, and
nothing is projected.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path

# How a game may end and still count: one side wins by the game's own rules.
NATURAL_ENDS = ("all-towns-and-heroes-lost", "scenario-victory", "scenario-defeat", "surrender")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class Configuration:
    """The game's own options as chosen in its menus (random map generator and scenario options)."""
    map_size: str = "L"                 # 108 by 108
    two_levels: bool = True             # with underground
    template: str = ""                  # the generator's template as the game names it
    players: int = 2
    teams: str = "none"
    water: str = "random"
    monsters: str = "random"
    difficulty: str = "King (200%)"
    options: dict = field(default_factory=dict)   # every further option shown in the menus, as shown


@dataclass
class Player:
    color: str                          # the slot's color, which also orders the slots
    controller: str                     # "native-ai", "native-ai-gosolo" (a human slot handed to the AI) or
                                        # "neural:<checkpoint digest>"
    faction: str = ""
    starting_conditions: dict = field(default_factory=dict)   # as observed in this game, with the source


@dataclass
class Stream:
    """A file of one side's decisions, each with only what that side could see when it decided."""
    player: str
    path: str
    events: int
    sha256: str


@dataclass
class Failure:
    stage: str                          # "start", "menus", "generation", "play", "recording", "stop"
    kind: str
    message: str
    evidence: list[str] = field(default_factory=list)


@dataclass
class Result:
    winner: str | None                  # a color, or None for no winner
    day: int                            # the game's day when it ended (day 1 = first day)
    end: str                            # one of NATURAL_ENDS, or what else stopped it


@dataclass
class GameRecord:
    game_id: str
    instance: str
    installation: dict                  # versions and digests from Installation.identity()
    configuration: Configuration
    players: list[Player]
    started: float                      # wall clock (epoch seconds) when the instance was told to start
    ended: float | None = None          # wall clock when the result (or the failure) was recorded
    map_identity: dict = field(default_factory=dict)   # e.g. the generated map's file digest
    streams: list[Stream] = field(default_factory=list)
    battles: str | None = None          # file of battles with each side's view, where accessible
    saves: list[dict] = field(default_factory=list)    # the game's own saves kept for the record: path, digest
    result: Result | None = None
    failures: list[Failure] = field(default_factory=list)
    processor_seconds: float | None = None

    @property
    def complete(self) -> bool:
        """Counts toward a target: a natural result, no failure, a measured end."""
        return (self.result is not None and self.result.end in NATURAL_ENDS and not self.failures
                and self.ended is not None)


def append(path: Path, record: GameRecord) -> None:
    line = json.dumps(asdict(record), sort_keys=True)
    with open(path, "a") as stream:
        stream.write(line + "\n")


def load(path: Path) -> list[GameRecord]:
    records = []
    for line in path.read_text().splitlines():
        raw = json.loads(line)
        raw["configuration"] = Configuration(**raw["configuration"])
        raw["players"] = [Player(**player) for player in raw["players"]]
        raw["streams"] = [Stream(**stream) for stream in raw["streams"]]
        raw["failures"] = [Failure(**failure) for failure in raw["failures"]]
        raw["result"] = Result(**raw["result"]) if raw["result"] else None
        records.append(GameRecord(**raw))
    return records


def games_in_window(records: list[GameRecord], start: float, end: float) -> dict:
    """Complete games that started and ended inside [start, end], and everything that did not count, by reason."""
    counted, excluded = [], {}
    for record in records:
        if record.started < start or record.ended is None or record.ended > end:
            reason = "outside-window"
        elif record.failures:
            reason = "failed"
        elif record.result is None:
            reason = "no-result"
        elif record.result.end not in NATURAL_ENDS:
            reason = f"end:{record.result.end}"
        else:
            counted.append(record.game_id)
            continue
        excluded[reason] = excluded.get(reason, 0) + 1
    hours = (end - start) / 3600
    return {"window_seconds": end - start, "complete_games": len(counted),
            "complete_games_per_hour": len(counted) / hours if hours else None, "excluded": excluded}
