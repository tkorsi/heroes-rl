"""Launch one headless VCMI game and stop it again.

Every game is a fresh ``vcmiclient`` process with its own profile directory.
Both seats are played by the ExplorerRL AI plugin, which connects back to two
loopback TCP ports and asks the policy for every adventure-map decision; for an
evaluation, one seat can be ExplorerRL and the other VCMI's own Nullkiller AI.
Battles are fought by VCMI's BattleAI.
"""
from __future__ import annotations

from dataclasses import dataclass
import functools
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import zipfile

from ..game import contract

_OWNED_VARIABLES = ("EXPLORER_RL_", "VCMI_RECORD_", "VCMI_EXPERIMENT_", "VCMI_USER_DATA_DIR", "XDG_")
# The adventure AI that plays the other seat when the policy plays one (EXPLORER_RL_BUILTIN_OPPONENT): the only module
# the engine accepts there. Its battles, like every seat's, are fought by BattleAI (settings, "combat*AI").
BUILTIN_OPPONENT = "Nullkiller"


@dataclass(frozen=True)
class Engine:
    binary: Path  # the patched vcmiclient
    data: Path  # folder holding the original game's Data directory
    game_map: Path  # the .vmap or .h3m both seats play
    interface: str = contract.EXPANDED_ENVIRONMENT
    army_information: str | None = contract.OWN_ARMY_INFORMATION
    equipment_policy: str | None = "no-artifacts-v1"
    # "native-rules-v1": windows and dialogs the interface has no action for get the plugin's fixed answers (a
    # teleporter's exit is the engine's, other windows close, unreadable dialogs are declined), each logged by the
    # engine as "Experiment delegated: player=P day=D rule=R"; None fails the game on them, as training requires.
    delegation: str | None = None
    # "native-commands-v1" (opt-in, the expanded interface only): commands VCMI's own adventure map sends that the
    # interface otherwise lacks. move_to on the hero's own tile is then the map's visit-object command when the seat
    # sees another object there (otherwise it stays a no-op). The engine reads EXPLORER_RL_NATIVE_COMMANDS.
    native_commands: str | None = None
    replay_ledger: bool = False  # let the engine write its replay ledger: 130 KB per decision that training never reads
    # Without the ledger, still let the server write its replay log (engine/replay.jsonl): both seats' requests and the
    # engine's digest after each, all a replay needs (vcmireplay), at about 0.5 KB per request.
    replay_log: bool = False
    # Players shown the map mirrored left to right (EXPLORER_RL_MIRROR_<player>=1): every x the engine shows them is
    # width - 1 - x, and an x they name is mapped back. On a mirror-symmetric map both seats then see the world from
    # the same side, so what one learns serves the other.
    mirrored: tuple = ()
    # Instead of fixed players, mirror in each game the players whose main town stands right of the middle of that
    # game's map (own_start_on_right), so every seat sees its own start on the left whichever side the map gives it.
    # A left-right mirror keeps the game's rules (visit directions, town gates and guard zones are left-right
    # symmetric), so it is a seat-relative view of any map, not only of a mirror-symmetric one.
    seat_relative: bool = False
    # Instead, (player, code) pairs: the player is shown the map through one of the eight symmetries of its grid
    # (EXPLORER_RL_VIEW_<player>, VIEW_CODES): "x" mirrors left to right, "y" top to bottom, then "s" swaps x and y.
    # Unlike the mirror, a turn that swaps the axes changes which side of an object a hero can visit it from, as the
    # policy sees it; the rules stay the engine's. Meant for diagnostics (tools/experiments/nullkiller.py --turned).
    views: tuple = ()
    # Each of the policy's seats writes every battle it fights to engine/battles-p<player>.jsonl
    # (EXPLORER_RL_BATTLE_RECORD=1, the ExplorerRL plugin's BattleRecord.cpp): both sides' armies, heroes and strength
    # figures and both players' whole armies, read from the engine's own state through the fog of war, and both players'
    # whole armies at the start of days 7, 14 and 28. The policy is never shown it, so its game is the same with or
    # without it. Meant for diagnostics (nullkiller.py --battles).
    battle_record: bool = False
    # With the battle record: its "day" line at the start of every day instead of days 7, 14 and 28 alone
    # (EXPLORER_RL_DAY_LINES=1). Like the rest of the record it is never shown to the policy.
    day_lines: bool = False
    # The day lines carry each player's economy (resources, daily income, the weekly growth value of its built
    # dwellings, buildings; ``heroes.economy``), as the plugin of claude-nk-econ-v1 and later always writes them.
    # Nothing is asked of the engine: this only refuses, before any game, an engine whose plugin cannot.
    economy: bool = False
    # Every visible neutral stack carries its size band, the "few" to "legion" its hover text names to any player
    # (EXPLORER_RL_STACK_SIZE=1, ``ObjectView.quantity``). Unlike the battle record, this changes what the policy is
    # shown: only a checkpoint whose band inputs start at zero (policy.BAND_BIT) plays as it did without it.
    stack_sizes: bool = False
    # Every visible neutral stack carries its threat level against the seat's strongest hero, the "effortless" to
    # "impossible" of VCMI's popup with its interface enhancements (EXPLORER_RL_THREAT=1, ``ObjectView.threat``). It
    # changes what the policy is shown: only a checkpoint whose threat inputs start at zero (policy.THREAT_BIT)
    # plays as it did without it.
    threat_levels: bool = False
    # Each decision carries each visible neutral stack's threat level against each of the seat's heroes on the map
    # (EXPLORER_RL_HERO_THREAT=1, ``Frame.hero_threats``), for the guard's fights rule (heroes.game.guard). The
    # policy is not shown it, so its inputs are those it had without it; the guard refuses more moves.
    hero_threats: bool = False
    # And each visible neutral town's, for the guard's towns rule (EXPLORER_RL_TOWN_THREAT=1), the same way.
    town_threats: bool = False
    # The HotA path (2026-12-16): a mod folder (the community port) linked into each profile's Mods and named, with
    # VCMI's own "vcmi", in the profile's modSettings.json, so the worker loads it with its default submods. None
    # keeps the base game alone, as every earlier path had it.
    mods: Path | None = None
    # StartInfo's difficulty (settings general.lastDifficulty): 0 (Pawn) on the legacy paths, whose built-in opponent
    # (engine patch 0023) requires it; 4 (King) for the HotA path's built-in seats.
    difficulty: int = 0
    # The built-in adventure AI of every seat the policy does not play.
    adventure_ai: str = "Nullkiller"

    def check(self):
        """Fail early, with the path, when the runtime is not where the configuration says."""
        binary = Path(self.binary)
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise FileNotFoundError(f"VCMI client not found or not executable: {binary}")
        if not (Path(self.data) / "Data").is_dir():
            raise FileNotFoundError(f"Original game assets not found: {Path(self.data) / 'Data'}")
        if not Path(self.game_map).is_file():
            raise FileNotFoundError(f"Map not found: {self.game_map}")
        if self.mods is not None and not (Path(self.mods) / "mod.json").is_file():
            raise FileNotFoundError(f"Mod folder without mod.json: {self.mods}")
        if type(self.difficulty) is not int or not 0 <= self.difficulty <= 4:
            raise ValueError(f"Difficulty is 0 (Pawn) to 4 (King): {self.difficulty}")
        if self.delegation not in (None, "native-rules-v1"):
            raise ValueError(f"Unknown delegation rules: {self.delegation}")
        if self.native_commands not in (None, "native-commands-v1") or (
                self.native_commands is not None and self.interface != contract.EXPANDED_ENVIRONMENT):
            raise ValueError(f"Native commands need native-commands-v1 and the expanded interface: {self.native_commands}")
        if self.mirrored and self.seat_relative:
            raise ValueError("Mirror fixed players or mirror seats by their start, not both")
        if (self.mirrored or self.seat_relative) and not mirrors(binary):
            raise RuntimeError(f"This engine cannot mirror the map (its ExplorerRL plugin has no EXPLORER_RL_MIRROR_): {binary}")
        if self.views:
            if self.mirrored or self.seat_relative:
                raise ValueError("Turn a player's view, or mirror players, not both")
            if any(code not in VIEW_CODES for _, code in self.views) or len({p for p, _ in self.views}) != len(self.views):
                raise ValueError(f"A view is one of {VIEW_CODES}, once per player: {self.views}")
            if not turns(binary):
                raise RuntimeError(f"This engine cannot turn the map (its ExplorerRL plugin has no EXPLORER_RL_VIEW_): {binary}")
        if self.battle_record and not records_battles(binary):
            raise RuntimeError(f"This engine cannot record battles (its ExplorerRL plugin has no EXPLORER_RL_BATTLE_RECORD): "
                               f"{binary}")
        if self.day_lines and not self.battle_record:
            raise ValueError("A line for every day is part of the battle record: ask for the record too")
        if self.day_lines and not records_every_day(binary):
            raise RuntimeError(f"This engine cannot record every day (its ExplorerRL plugin has no EXPLORER_RL_DAY_LINES): "
                               f"{binary}")
        if self.economy and not self.day_lines:
            raise ValueError("The economy is part of the record's day lines: ask for a line every day too")
        if self.economy and not records_economy(binary):
            raise RuntimeError(f"This engine cannot record the economy (its ExplorerRL plugin writes no growth_value): "
                               f"{binary}")
        if self.stack_sizes and not shows_stack_sizes(binary):
            raise RuntimeError(f"This engine cannot show stack sizes (its ExplorerRL plugin has no EXPLORER_RL_STACK_SIZE): "
                               f"{binary}")
        if self.threat_levels and not shows_threat_levels(binary):
            raise RuntimeError(f"This engine cannot show threat levels (its ExplorerRL plugin has no EXPLORER_RL_THREAT): "
                               f"{binary}")
        if self.hero_threats and not sends_hero_threats(binary):
            raise RuntimeError(f"This engine cannot send each hero's threat levels (its ExplorerRL plugin has no "
                               f"EXPLORER_RL_HERO_THREAT): {binary}")
        if self.town_threats and not sends_town_threats(binary):
            raise RuntimeError(f"This engine cannot send each hero's levels against neutral towns (its ExplorerRL "
                               f"plugin has no EXPLORER_RL_TOWN_THREAT): {binary}")

    def settings(self, seed):
        server = {"seed": seed, "useProcess": False, "localPort": 0}
        if self.equipment_policy is not None:
            server["experimentEquipmentPolicy"] = self.equipment_policy
        return {
            "general": {"lastDifficulty": self.difficulty, "music": 0, "sound": 0},
            "server": server,
            "ai": {"adventureEnemyAI": self.adventure_ai, "adventureAlliedAI": self.adventure_ai,
                   "combatEnemyAI": "BattleAI", "combatAlliedAI": "BattleAI", "combatNeutralAI": "BattleAI"},
            # Outcomes are read from info-level log lines; trace logging is far slower.
            "logging": {"loggers": [{"domain": "global", "level": "info"}, {"domain": "rng", "level": "info"}]},
        }

    def launch(self, directory, episode, seed, ports, log, game_map=None, sockets=None, players=(0, 1), teacher=False):
        """Start the game in ``directory`` as a process of its own (``prepare`` tells what it is given)."""
        command, environment = self.prepare(directory, episode, seed, ports, game_map=game_map, sockets=sockets,
                                            players=players, teacher=teacher)
        inherited = {key: value for key, value in os.environ.items() if not key.startswith(_OWNED_VARIABLES)}
        # Its own session, so the whole process group can be stopped at once.
        return subprocess.Popen(command, cwd=Path(command[0]).parent, env={**inherited, **environment},
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)

    def _profile(self, profile, made=False):
        """The data and config folders of the VCMI profile ``profile`` and the variables that name it to the engine;
        unless ``made``, its folders are made and its data linked."""
        if sys.platform == "darwin":
            data_root, config_root = profile, profile / "config"
            environment = {"VCMI_USER_DATA_DIR": str(profile)}
        else:
            data_root, config_root = profile / "data" / "vcmi", profile / "config" / "vcmi"
            environment = {"XDG_DATA_HOME": str(profile / "data"), "XDG_CONFIG_HOME": str(profile / "config"),
                           "XDG_CACHE_HOME": str(profile / "cache")}
        if not made:
            for folder in (data_root / "Maps", config_root):
                folder.mkdir(parents=True, exist_ok=True)
            (data_root / "Data").symlink_to(Path(self.data).resolve() / "Data", target_is_directory=True)
            if self.mods is not None:
                mods = Path(self.mods).resolve()
                (data_root / "Mods").mkdir()
                (data_root / "Mods" / mods.name).symlink_to(mods, target_is_directory=True)
                # Unnamed submods take the mod's own defaults (active unless keepDisabled): VCMI's ModManager.
                (config_root / "modSettings.json").write_text(json.dumps(
                    {"activePreset": "default", "presets": {"default": {"mods": ["vcmi", mods.name]}}}, indent=2) + "\n")
        return data_root, config_root, environment

    def prepare_profile(self, profile):
        """Make the VCMI profile folder ``profile`` (new) for an engine library started before its games
        (``heroes.engine.env.HostedEnv.prepare``); return the arguments and variables the start is given. Its
        settings are a game's (any seed: the library's loading reads none that differs between games), and it holds
        no map: each game writes its own there (``prepare`` with ``profile``)."""
        profile = Path(profile).resolve()
        profile.mkdir(parents=True)
        (profile / "logs").mkdir()
        _, config_root, environment = self._profile(profile)
        (config_root / "settings.json").write_text(json.dumps(self.settings(0), indent=2, sort_keys=True) + "\n")
        binary = Path(self.binary).resolve()
        command = [str(binary), "--headless", "--testmap", "Maps/headless.vmap", "--nointro", "--disable-video",
                   "--logLocation", str(profile / "logs")]
        return command, environment

    def prepare(self, directory, episode, seed, ports=(), game_map=None, sockets=None, players=(0, 1), teacher=False,
                tables=None, profile=None):
        """Make the game's folders in ``directory`` and return the engine's command line and the environment
        variables it is given; ``ports`` are the policy listeners of ``players``, in that order.

        ``tables`` are, for a game hosted in the policy's own process (``heroes.engine.env.HostedEnv``), the
        addresses of the seats' functions (``EXPLORER_RL_CALLBACKS_<player>``) in place of ports and sockets.

        ``players`` are the seats the policy plays: both (self-play), or one, and then the other seat is played by
        the engine's built-in ``BUILTIN_OPPONENT`` (engine patches 0023 and 0029), which the engine accepts only at
        difficulty 0 (Pawn) with cheats disabled, as ``settings`` sets them. ``game_map`` is another map file for this
        game alone, in place of the engine's own. ``sockets`` are the paths of local (Unix) sockets the policy listens
        on as well, one per player; an engine that knows them connects there. With ``teacher`` the engine records
        the built-in opponent's army requests (``EXPLORER_RL_TEACHER``, engine patch 0035) in
        ``engine/teacher-p<its player>.jsonl``, shown as the opponent's seat would be shown the map.

        ``profile`` is the VCMI profile folder of an engine whose library this process prepared before the game
        (``heroes.engine.env.HostedEnv.prepare``, made by ``prepare_profile``): the game's map and settings are
        written there as well as into the game's own folder, and the engine reads them from there.
        """
        players = tuple(players)
        if players not in ((0, 1), (0,), (1,)) or len(ports) != (0 if tables is not None else len(players)) or (
                sockets is not None and len(sockets) != len(players)) or (
                tables is not None and (len(tables) != len(players) or sockets is not None)):
            raise ValueError(f"The policy plays both seats or one, with a listener for each: {players}")
        if teacher and len(players) != 1:
            raise ValueError("Only a built-in opponent's army requests are recorded")
        if teacher and self.views:
            raise ValueError("A turned view is not recorded for the built-in opponent")
        directory = Path(directory).resolve()  # the engine runs in its own folder, not ours
        prepared = None if profile is None else Path(profile).resolve()
        profile, logs, engine = directory / "profile", directory / "logs", directory / "engine"
        for folder in (logs, engine):
            folder.mkdir(parents=True, exist_ok=True)
        data_root, config_root, environment = self._profile(profile)
        played = self.game_map if game_map is None else game_map
        local_map = data_root / "Maps" / ("headless" + Path(played).suffix.lower())
        shutil.copyfile(played, local_map)
        (config_root / "settings.json").write_text(json.dumps(self.settings(seed), indent=2, sort_keys=True) + "\n")
        if prepared is not None:  # the engine reads the game's files from the profile its library was started with
            data_root, config_root, environment = self._profile(prepared, made=True)
            for stale in (data_root / "Maps").iterdir():  # a new profile holds no map but the game's
                if stale.name != local_map.name:
                    stale.unlink()
            shutil.copyfile(played, data_root / "Maps" / local_map.name)
            (config_root / "settings.json").write_text(
                json.dumps(self.settings(seed), indent=2, sort_keys=True) + "\n")
        environment.update({
            "VCMI_EXPERIMENT_DIR": str(engine), "VCMI_EXPERIMENT_NO_CHEATS": "1",
            "EXPLORER_RL_PLAYERS": ",".join(str(player) for player in players), "EXPLORER_RL_EPISODE": str(episode),
            "EXPLORER_RL_TIMEOUT": "0",  # the engine waits for each answer without a deadline
            "EXPLORER_RL_PROFILE": "0", "EXPLORER_RL_INTERFACE": self.interface,
            # Evidence mode selects the engine's orderly end-of-game shutdown,
            # which the outcome check relies on. That shutdown is built on the
            # replay recorder, so the recorder stays on; the next switch stops
            # it from writing its ledger.
            "VCMI_EXPERIMENT_CONTEXTUAL_EVIDENCE": "1", "VCMI_EXPERIMENT_REPLAY": "1",
            # A decision is always about the observation of the seat's latest
            # view, so the engine need not send it a second time.
            "EXPLORER_RL_DECISION_OBSERVATION": "0",
            # Most views change a window and not the map, so the engine sends
            # tiles and objects only in a view that changed them.
            "EXPLORER_RL_REPEATED_MAP": "0",
            # A hero's step changes two tiles of four hundred: when the same
            # tiles stay visible, a view carries only the ones that changed.
            "EXPLORER_RL_TILE_CHANGES": "1",
        })
        for player, port in zip(players, ports):
            environment[f"EXPLORER_RL_PORT_{player}"] = str(port)
        for player, path in zip(players, sockets or ()):
            environment[f"EXPLORER_RL_SOCKET_{player}"] = str(path)
        for player, address in zip(players, tables or ()):
            environment[f"EXPLORER_RL_CALLBACKS_{player}"] = str(int(address))
        if len(players) == 1:
            environment["EXPLORER_RL_BUILTIN_OPPONENT"] = BUILTIN_OPPONENT
        if not self.replay_ledger:
            environment["VCMI_EXPERIMENT_LEDGER"] = "0"
            # Nor the server's replay log, unless asked for: the recorder then keeps only the counts its shutdown
            # reads. A game's files are removed when it ends unless they are kept, and the log is only read from kept
            # games.
            if not self.replay_log:
                environment["VCMI_EXPERIMENT_REPLAY_LOG"] = "0"
        if self.army_information is not None:
            environment["EXPLORER_RL_ARMY_INFORMATION"] = self.army_information
        if self.delegation is not None:
            environment["EXPLORER_RL_DELEGATION"] = self.delegation
        if self.native_commands is not None:
            environment["EXPLORER_RL_NATIVE_COMMANDS"] = self.native_commands
        for player in own_start_on_right(played) if self.seat_relative else self.mirrored:
            if player in players:  # the built-in opponent reads the engine's own map
                environment[f"EXPLORER_RL_MIRROR_{player}"] = "1"
            elif teacher:  # its recorder writes what our policy would be shown on that seat
                environment["EXPLORER_RL_TEACHER_MIRROR"] = "1"
        for player, code in self.views:
            if player in players:
                environment[f"EXPLORER_RL_VIEW_{player}"] = code
        if teacher:
            environment["EXPLORER_RL_TEACHER"] = "1"
        if self.battle_record:  # read by the policy's seats only; the built-in opponent's recorder ignores it
            environment["EXPLORER_RL_BATTLE_RECORD"] = "1"
        if self.day_lines:
            environment["EXPLORER_RL_DAY_LINES"] = "1"
        if self.stack_sizes:  # the policy's seats only; the built-in opponent reads the engine's state itself
            environment["EXPLORER_RL_STACK_SIZE"] = "1"
        if self.threat_levels:  # the policy's seats only, as the bands
            environment["EXPLORER_RL_THREAT"] = "1"
        if self.hero_threats:  # the policy's seats only, for their guard
            environment["EXPLORER_RL_HERO_THREAT"] = "1"
        if self.town_threats:  # the same
            environment["EXPLORER_RL_TOWN_THREAT"] = "1"
        binary = Path(self.binary).resolve()  # the engine runs in its folder
        command = [str(binary), "--headless", "--testmap", "Maps/" + local_map.name,
                   "--nointro", "--disable-video", "--logLocation", str(logs)]
        return command, environment


PLAYER_COLORS = ("red", "blue", "tan", "green", "orange", "purple", "teal", "pink")  # VCMI's player numbers 0-7


def own_start_on_right(game_map):
    """The players whose main town stands right of the middle of the .vmap ``game_map``, in player order: the ones
    ``Engine.seat_relative`` mirrors. A player without a main town is not mirrored."""
    game_map = Path(game_map)
    if game_map.suffix.lower() != ".vmap":
        raise ValueError(f"Seats are mirrored by their start only on a .vmap: {game_map}")
    with zipfile.ZipFile(game_map) as archive:
        text = archive.read("header.json").decode("utf-8")
    # VCMI's own writer may put a mod's name on a comment line of its own.
    header = json.loads("\n".join(line for line in text.splitlines() if not line.lstrip().startswith("//")))
    width = header["mapLevels"]["surface"]["width"]
    return tuple(number for number, color in enumerate(PLAYER_COLORS)
                 if "x" in (header.get("players", {}).get(color, {}).get("mainTown") or {})
                 and 2 * header["players"][color]["mainTown"]["x"] > width - 1)


VIEW_CODES = ("x", "y", "xy", "s", "xs", "ys", "xys")  # EXPLORER_RL_VIEW_'s symmetries; no code, no turn


def shown_place(code, width, height, x, y):
    """Where a player shown the map through the symmetry ``code`` (VIEW_CODES, or "" for none) sees the tile (x, y):
    x mirrored, then y mirrored, then the two swapped, as the engine's ContextualState::shown does."""
    if "x" in code:
        x = width - 1 - x
    if "y" in code:
        y = height - 1 - y
    return (y, x) if "s" in code else (x, y)


@functools.lru_cache(maxsize=None)
def turns(binary):
    """Whether the engine at ``binary`` can show a player the map through any symmetry of its grid."""
    plugins = Path(binary).resolve().parent / "AI"
    return any(b"EXPLORER_RL_VIEW_" in path.read_bytes() for path in plugins.glob("*ExplorerRL*"))


@functools.lru_cache(maxsize=None)
def shows_stack_sizes(binary):
    """Whether the engine at ``binary`` can show neutral stacks' size bands (``Engine.stack_sizes``). One that cannot
    would ignore EXPLORER_RL_STACK_SIZE and show none, so the request is refused before any game instead."""
    plugins = Path(binary).resolve().parent / "AI"
    return any(b"EXPLORER_RL_STACK_SIZE" in path.read_bytes() for path in plugins.glob("*ExplorerRL*"))


@functools.lru_cache(maxsize=None)
def shows_threat_levels(binary):
    """Whether the engine at ``binary`` can show neutral stacks' threat levels (``Engine.threat_levels``). One that
    cannot would ignore EXPLORER_RL_THREAT and show none, so the request is refused before any game instead."""
    plugins = Path(binary).resolve().parent / "AI"
    return any(b"EXPLORER_RL_THREAT" in path.read_bytes() for path in plugins.glob("*ExplorerRL*"))


@functools.lru_cache(maxsize=None)
def sends_hero_threats(binary):
    """Whether the engine at ``binary`` can send neutral stacks' threat levels against each hero
    (``Engine.hero_threats``). One that cannot would ignore EXPLORER_RL_HERO_THREAT and send none, and the guard's
    fights rule would refuse nothing, so the request is refused before any game instead."""
    plugins = Path(binary).resolve().parent / "AI"
    return any(b"EXPLORER_RL_HERO_THREAT" in path.read_bytes() for path in plugins.glob("*ExplorerRL*"))


@functools.lru_cache(maxsize=None)
def sends_town_threats(binary):
    """Whether the engine at ``binary`` can send neutral towns' levels against each hero (``Engine.town_threats``).
    One that cannot would ignore EXPLORER_RL_TOWN_THREAT and send none, and the guard's towns rule would refuse
    nothing, so the request is refused before any game instead."""
    plugins = Path(binary).resolve().parent / "AI"
    return any(b"EXPLORER_RL_TOWN_THREAT" in path.read_bytes() for path in plugins.glob("*ExplorerRL*"))


@functools.lru_cache(maxsize=None)
def records_every_day(binary):
    """Whether the engine at ``binary`` can write its record's day line every day (``Engine.day_lines``). One that
    cannot would ignore EXPLORER_RL_DAY_LINES and write days 7, 14 and 28 alone, so the request is refused instead."""
    plugins = Path(binary).resolve().parent / "AI"
    return any(b"EXPLORER_RL_DAY_LINES" in path.read_bytes() for path in plugins.glob("*ExplorerRL*"))


@functools.lru_cache(maxsize=None)
def records_economy(binary):
    """Whether the engine at ``binary`` writes each player's economy in its record's day lines (``Engine.economy``).
    One that cannot would write lines without it, and the economy bonus would pay nothing, so it is refused instead."""
    plugins = Path(binary).resolve().parent / "AI"
    return any(b"growth_value" in path.read_bytes() for path in plugins.glob("*ExplorerRL*"))


@functools.lru_cache(maxsize=None)
def records_battles(binary):
    """Whether the engine at ``binary`` can record its battles (``Engine.battle_record``). One that cannot would ignore
    EXPLORER_RL_BATTLE_RECORD and write nothing, so the request is refused before any game instead."""
    plugins = Path(binary).resolve().parent / "AI"
    return any(b"EXPLORER_RL_BATTLE_RECORD" in path.read_bytes() for path in plugins.glob("*ExplorerRL*"))


@functools.lru_cache(maxsize=None)
def mirrors(binary):
    """Whether the engine at ``binary`` can mirror the map. One that cannot ignores EXPLORER_RL_MIRROR_ and plays
    the seat unmirrored, so the request is refused before any game instead."""
    plugins = Path(binary).resolve().parent / "AI"
    return any(b"EXPLORER_RL_MIRROR_" in path.read_bytes() for path in plugins.glob("*ExplorerRL*"))


def stop(process):
    """Stop the game's process group, stragglers included."""
    # macOS answers EPERM, not ESRCH, while the group's only member is an unreaped zombie.
    gone = (ProcessLookupError, PermissionError)
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except gone:
        pass
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except gone:
        pass
    process.wait(timeout=5)


def capture_stacks(process, path, seconds=1):
    """Write the thread stacks of the running engine ``process`` to ``path`` with macOS ``sample``.

    Called before a silent engine is stopped: what its threads wait for shows only while they wait. Best effort;
    returns whether a file was written (there is no ``sample`` off macOS, and an engine that already ended has none).
    """
    tool = shutil.which("sample")
    if tool is None or process is None or process.poll() is not None:
        return False
    try:
        subprocess.run([tool, str(process.pid), str(seconds), "-file", str(path)], stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60, check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    return Path(path).is_file()
