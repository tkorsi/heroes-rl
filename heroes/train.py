"""The training loop: play a batch of games in parallel, update once, save, repeat.

Every game of a batch is played by the same weights, the ones in the newest
checkpoint. Actor processes play the games and hand back the learner seat's
trajectory; this process runs one PPO update over the whole batch and writes
the next checkpoint, which the actors then load for the next batch.

With ``play_during_update`` the actors do not wait for the update: they start
on the next batch at once, with the weights from before it. Those games are one
update behind; the rest of that batch is played with the new weights. Only the
reference backend takes such a batch: the MLX update refuses games that the
weights it starts from did not play.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, replace
from datetime import datetime, timezone
import fcntl
import gc
import itertools
import json
import math
import mmap
import multiprocessing
import multiprocessing.connection
import os
from pathlib import Path
import pickle
import re
import secrets
import select
import shutil
import signal
import socket
import sys
import threading
import time
import traceback
import warnings

import torch

from . import checkpoint, priority
from .actor import Game, Job, compact_recipe, compile_recipe, play, play_builtin
from .engine.env import COLORS, ENGINE_FAILURE_MARKERS, Env, HostedEnv, NativeEnv
from .learner.ppo import WINDOW_REPEAT_PENALTY, value_readout
from .model.policy import weights_sha256


def restore(config, *, fresh=False, save=True):
    """Load the existing state or initialize it from the selected source.

    A state that does not come from this folder is saved as its first checkpoint.
    """
    path = checkpoint.latest(config.state)
    if path is not None:
        return checkpoint.load(path, learning_rate=config.ppo.learning_rate)
    if fresh:
        state = checkpoint.fresh(learning_rate=config.ppo.learning_rate)
    elif config.initial_checkpoint is not None:
        state = checkpoint.load(config.initial_checkpoint, learning_rate=config.ppo.learning_rate)
    else:
        pair = checkpoint.find_legacy(config.legacy)
        if pair is None:
            raise SystemExit(f"No checkpoint in {config.state} and no earlier one to continue in {config.legacy}.\n"
                             "Pass --fresh to start from a randomly initialized policy.")
        state = checkpoint.import_legacy(*pair, learning_rate=config.ppo.learning_rate)
    earlier = checkpoint.unlisted(config.state, state.updates)
    if earlier:
        raise SystemExit(f"{config.state} holds checkpoints up to {earlier[-1]} but no latest.json that names the "
                         "newest, so starting here would replace them. Nothing was changed. Write latest.json, "
                         f'for example {{"checkpoint": "checkpoints/{earlier[-1]}"}}, or use another --state folder.')
    if save:
        checkpoint.save(config.state, state)
    return state


def step_size(config, progress):
    """The Adam step size of the next update, from the update that made the checkpoint (``progress``).

    Without ``Config.kl_band`` it is ``ppo.learning_rate`` for every update. With the band (LOW, HIGH) an update
    steps ``kl_factor`` times as far as the update before it when that one's approximate KL was below LOW,
    ``kl_factor`` times less far when it was above HIGH, and as far otherwise, never below a tenth of
    ``ppo.learning_rate`` nor above ten times it. The update before it is the one whose rate and KL the checkpoint's
    progress keeps; a checkpoint without them, made without the band, starts the band from ``ppo.learning_rate``.

    Why: an update moved the policy by a median KL of 0.0007 at the campaign's rate, against a target of 0.02, and a
    rate set once larger overshot it (journal, 2026-12-05). A rate that follows the measured KL from update to update
    is the remaining way to make an update move the policy measurably (journal, 2026-12-12).
    """
    base = config.ppo.learning_rate
    if not config.kl_band:
        return base
    before, kl = progress.get("learning_rate"), progress.get("approximate_kl")
    if before is None or kl is None or not math.isfinite(kl):
        return base
    low, high = config.kl_band
    rate = before * config.kl_factor if kl < low else before / config.kl_factor if kl > high else before
    return min(max(rate, base / 10), base * 10)


def followed_kl(report):
    """The KL that ``step_size`` follows from an update: its approximate KL, the mean over the steps it took. When a
    step's own KL ended it (``PPOConfig.step_kl_stop``), the larger of that mean and the stopping KL, which the mean
    leaves out: the policy had moved that far, and the next update should step less far."""
    if getattr(report, "stopped", None) == "step_kl_stop" and report.steps:
        return max(report.approximate_kl, report.steps[-1][3])
    return report.approximate_kl


def update_function(config):
    """The PPO update of the configured backend, checked before any game is played."""
    if config.backend == "torch":
        from .learner.ppo import update
        return update
    if config.backend != "mlx":
        raise SystemExit(f"Unknown backend {config.backend!r}; use mlx or torch.")
    try:
        import mlx.core as mx
        available = mx.metal.is_available()
    except Exception:
        available = False
    if not available:
        raise SystemExit("The MLX backend needs an Apple GPU and the mlx package. "
                         "Use --backend torch for the slow reference update.")
    from .learner.mlx.update import update
    return update


# -- actor processes -----------------------------------------------------------

FAILED_GAMES = "failed-games"  # under the state folder: the engine folders of failed games, kept for diagnosis


def _keep_failed(directory, folder):
    """Move a failed game's engine folder into ``folder``: its logs, and a hung engine's stacks, tell why it failed."""
    try:
        folder.mkdir(parents=True, exist_ok=True)
        kept = folder / directory.name
        shutil.rmtree(kept, ignore_errors=True)
        directory.rename(kept)
    except OSError:
        pass  # nothing to keep (an actor error before the engine started), or it is removed as before


def _play_job(env, model, job, config, report, frozen=None, tidy=True):
    """Play ``job`` and return its ``Game``. Without ``tidy`` the game's folder is left to the caller."""
    directory = _game_directory(config, job)
    shutil.rmtree(directory, ignore_errors=True)
    started = time.monotonic()
    game = None
    try:
        try:
            # The update by whole games reads arrays; an actor then records for it alone and keeps no frames.
            record = config.backend == "mlx" and ("arrays" if config.ppo.games_per_minibatch is not None else True)
            if config.opponent is not None:
                game = play_builtin(env, model, job, directory, guard=config.guard, on_progress=report,
                                    record=record, teacher=config.teacher)
                if config.teacher:
                    _teacher_examples(game, model, job, directory, config)
            else:
                # Against a frozen opponent the policy plays the learner's seat and the checkpoint the other.
                players = model if frozen is None else (model, frozen) if job.learner == 0 else (frozen, model)
                game = play(env, players, job, directory, guard=config.guard, on_progress=report,
                            both_seats=config.both_seats, record=record, learner_only=frozen is not None,
                            parity=config.parity_plan(),
                            defeat_penalty=config.defeat_penalty, defeat_limit=config.defeat_limit,
                            gathering=config.gathering_bonus, gathering_limit=config.gathering_limit,
                            growth=(config.growth_bonus, config.growth_scale) if config.growth_bonus else None,
                            standing=config.standing_bonus,
                            economy=((tuple(config.economy_bonus), tuple(config.economy_scales))
                                     if config.economy_bonus else None))
            if config.backend == "mlx":
                compiling = time.monotonic()
                for trajectory in game.trajectories:
                    if trajectory.compact is not None:  # recorded as arrays by native seats
                        continue
                    if trajectory.recipe is None:  # not recorded while playing
                        compile_recipe(model, trajectory)
                    if config.ppo.games_per_minibatch is not None:
                        compact_recipe(trajectory)
                game.compile_seconds = time.monotonic() - compiling
        except Exception:
            game = Game(job, "failed", "actor_error", None, traceback.format_exc(limit=8), 0, (0, 0),
                        time.monotonic() - started, None)
        finally:
            env.close()
        if game.status == "failed":
            try:
                tail = (directory / "logs" / "process.log").read_text(errors="replace")[-1500:]
                game.detail = f"{game.detail or ''}\n--- end of the engine log ---\n{tail}".strip()
            except OSError:
                pass
        return game
    finally:  # also when the actor is told to stop in the middle of the game
        if tidy and not config.keep_game_files:
            if game is not None and game.status == "failed":
                _keep_failed(directory, config.state / FAILED_GAMES)
            shutil.rmtree(directory, ignore_errors=True)


def _teacher_examples(game, model, job, directory, config):
    """The built-in opponent's army requests of a finished game, as examples when this update learns from them."""
    from . import teacher
    try:
        rows = teacher.read(teacher.record_path(directory, 1 - job.learner))
        examples, report = teacher.examples(rows, model, interface=config.engine().interface, guard=config.guard,
                                            episode=f"{job.number}", compile_examples=job.teacher)
        game.teacher = tuple(examples) if job.teacher else ()
        game.teacher_report = report.as_dict()
    except Exception:
        game.teacher_report = {"error": traceback.format_exc(limit=4)}


def _end_with_trainer(trainer):
    """Stop this actor once the trainer is gone, even while it waits on a silent engine."""
    while os.getppid() == trainer:
        time.sleep(1)
    os.kill(os.getpid(), signal.SIGTERM)


def _stop_actor(*_):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)  # once: nothing interrupts the cleanup this starts
    sys.exit(0)  # unwinds through the game in play, stopping its engine and removing its folder


class _PlaySlot:
    """One of a fixed number of games in play on this machine, among the runs that name the same folder.

    Runs started side by side (``tools/experiments/pipeline.py``) each have their own actors. While one run's last
    games end, most of its actors are idle, and the next run's actors may already play: with a slot per game the
    two runs together never play more games at once than one run alone does. ``HEROES_PLAY_SLOTS`` is
    ``FOLDER:COUNT``; a slot is an exclusive lock on one of COUNT files in FOLDER, so a slot is free again the moment
    its actor ends, however it ends. Without the variable every actor plays at once, as before.
    """

    def __init__(self):
        self.files, self.stream = (), None
        spec = os.environ.get("HEROES_PLAY_SLOTS")
        if spec:
            folder, _, count = spec.rpartition(":")
            os.makedirs(folder, exist_ok=True)
            first = os.getpid() % int(count)  # actors start their search at different slots
            self.files = [os.path.join(folder, f"slot-{(first + index) % int(count):02d}")
                          for index in range(int(count))]

    def __enter__(self):
        while self.files and self.stream is None:
            for path in self.files:
                stream = open(path, "w")
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    stream.close()
                    continue
                self.stream = stream
                break
            else:
                time.sleep(0.2)
        return self

    def __exit__(self, *_):
        if self.stream is not None:
            self.stream.close()  # releases the lock
            self.stream = None


def native_seats(config, engine):
    """Whether this run's actors play on native seats (``heroes.model.native``) rather than the Python ones.

    Native seats play exactly as the Python seats do, under every interaction guard, and record only the arrays of
    the MLX update by whole games; a built-in or a frozen opponent is played by the Python seats. They need an engine
    they can read, and ``HEROES_PYTHON_SEATS=1`` keeps the Python seats (``NativeEnv.usable``).
    """
    return (config.backend == "mlx" and config.ppo.games_per_minibatch is not None and config.opponent is None
            and config.frozen_opponent is None and NativeEnv.usable(engine))


def _game_directory(config, job):
    return config.state / ("kept-games" if config.keep_game_files else "games") / f"game-{job.number:07d}"


def _play_in_copy(config, engine, model, job, report, weights, send, trainer):
    """Play ``job`` in a copy of this actor (a fork), whose engine runs inside it (``HostedEnv``), and wait for it.

    A hosted game cannot share its process with the next one: the engine is started once, as its program is, and a
    game stopped at a limit leaves the engine's threads where they wait. The copy has everything this actor has
    loaded (the interpreter, the model, the extension) without starting or loading it again; it plays the one
    game, sends it to the trainer over this actor's pipe and ends without tearing anything down. This actor, which
    never plays, stays as small as it started, so it is not replaced after a long game.

    The game's folder is removed here once the copy has ended, since the engine in it may write until then. A copy
    that ends without having sent its game (the engine crashed it, or it was killed) is reported as a failed
    game: as an engine's error when the engine's log names one, else as an actor that died is. Told to stop, this
    actor ends its copy first.
    """
    started = time.monotonic()
    directory = _game_directory(config, job)
    flags = mmap.mmap(-1, 2)  # shared with the copy: [0] it began to send its game, [1] the game failed
    alive_read, alive_write = os.pipe()
    for stream in (sys.stdout, sys.stderr):
        stream.flush()
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})  # no stop between making the copy and minding it
    with warnings.catch_warnings():
        # Python warns that a process with other threads is copied. Whatever threads the libraries keep here are
        # idle between games, and the copy uses nothing of theirs: it plays with one thread of its own.
        warnings.simplefilter("ignore", DeprecationWarning)
        child = os.fork()
    if child == 0:
        status = 1
        try:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
            os.close(alive_read)
            actor = os.getppid()

            def minded(day, choices):  # about every second
                if os.getppid() != actor:
                    os._exit(1)  # the actor is gone: its game goes with it, as an engine goes with its actor
                report(day, choices)

            game = _play_job(HostedEnv(engine, config.limits), model, job, config, minded, tidy=False)
            game.weights, game.hosted = weights, True
            flags[1] = int(game.status == "failed")
            flags[0] = 1
            send("game", game)
            status = 0
        except BaseException:
            traceback.print_exc()  # into the game's log, whose end the failed game's report carries
        finally:
            os._exit(status)  # nothing is unwound: the engine's threads are where they wait
    status = None
    try:
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
        os.close(alive_write)
        while not select.select([alive_read], [], [], 1.0)[0]:  # readable once the copy has ended
            if os.getppid() != trainer:
                raise SystemExit(0)  # the trainer is gone
        _, status = os.waitpid(child, 0)
    finally:
        os.close(alive_read)
        if status is None:  # this actor is stopping: its copy and the engine in it go with it
            try:
                os.kill(child, signal.SIGKILL)
                os.waitpid(child, 0)
            except OSError:
                pass
        sent, failed = bool(flags[0]), bool(flags[1])
        flags.close()
        lost = status is not None and not sent  # the copy ended, however it ended, without its game
        reason = detail = None
        if lost:
            reason = "actor_died"
            detail = (f"The game's process ended with signal {os.WTERMSIG(status)}" if os.WIFSIGNALED(status)
                      else f"The game's process ended with status {os.waitstatus_to_exitcode(status)}")
            try:
                log = (directory / "logs" / "process.log").read_text(errors="replace")
                marker = next((marker for marker in ENGINE_FAILURE_MARKERS if marker in log), None)
                if marker is not None:  # the engine said why it gave up: named as the environment names it
                    reason, detail = "engine_error", f"The engine log reports: {marker.strip()}; {detail}"
                detail = f"{detail}\n--- end of the engine log ---\n{log[-1500:]}".strip()
            except OSError:
                pass
        if not config.keep_game_files:
            if lost or (status is not None and failed):
                _keep_failed(directory, config.state / FAILED_GAMES)
            shutil.rmtree(directory, ignore_errors=True)
    if status != 0 and sent:
        os._exit(1)  # part of a game may be in the pipe: the trainer reads its end and replaces this actor
    if lost:
        game = Game(job, "failed", reason, None, detail, 0, (0, 0), time.monotonic() - started, None)
        game.weights, game.hosted = weights, True
        send("game", game)


def worker(config, pipe, trainer):
    """One actor process. It plays the games it is handed, one at a time."""
    torch.set_num_threads(1)
    # Beside another run's update, the games give way: the update needs little of a processor but needs it at once,
    # or the GPU waits (journal, 2026-11-30). The engine an actor starts inherits its niceness.
    niceness = int(os.environ.get("HEROES_ACTOR_NICE", "0"))
    if niceness > 0:
        os.nice(niceness)
    slot = _PlaySlot()
    # A game allocates millions of objects that are freed by reference counting. The cyclic collector
    # finds nearly nothing among them and took a tenth of a game's time; it runs between games instead.
    gc.disable()
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the trainer handles Ctrl-C and stops its actors
    signal.signal(signal.SIGTERM, _stop_actor)
    engine = config.engine()
    # Hosted games are played in copies of this actor (_play_in_copy); it then stays one thread, as a process
    # that is copied should be, and looks for the trainer itself while it waits for a copy.
    hosted = native_seats(config, engine) and HostedEnv.usable(engine)
    if hosted:
        # The engine runs in its own folder, as its program does: a copy's paths cannot lean on this one.
        config = replace(config, state=Path(os.path.abspath(config.state)))
        if os.environ.get("HEROES_HOSTED_PRELOAD", "1") != "0":
            # The engine's library is loaded here once, and every copy has it; with 0 each copy loads it itself.
            from .model import native
            native.module().host_preload(str(HostedEnv.library(engine)))
        if os.environ.get("HEROES_HOSTED_PREPARE", "0") == "1":
            # And started once: VCMI's start-up up to its library's loading runs here, not in every copy.
            HostedEnv.prepare(engine, config.state / "engine-profiles" / f"actor-{os.getpid()}")
    else:
        threading.Thread(target=_end_with_trainer, args=(trainer,), daemon=True).start()
    env = (NativeEnv if native_seats(config, engine) else Env)(engine, config.limits)
    model = loaded = weights = None
    frozen = frozen_weights = None
    if config.frozen_opponent is not None:  # loaded once: its weights never change
        frozen = checkpoint.load_model(config.frozen_opponent).freeze()
        frozen_weights = weights_sha256(frozen)

    def send(kind, payload):
        # Plain pickle keeps tensors inside the message instead of in shared memory files.
        pipe.send_bytes(pickle.dumps((kind, payload), protocol=pickle.HIGHEST_PROTOCOL))

    try:
        while True:
            item = pipe.recv()
            if item is None:
                return
            path, job = item
            if path != loaded:
                model, loaded = checkpoint.load_model(path).freeze(), path  # an actor only plays with it
                weights = weights_sha256(model)  # of the weights as this process holds them
            last = [time.monotonic()]

            def report(day, choices, job=job):
                now = time.monotonic()
                if now - last[0] >= 1:
                    last[0] = now
                    send("progress", (job.number, day, choices))

            with slot:
                if hosted:
                    _play_in_copy(config, engine, model, job, report, weights, send, trainer)
                    continue  # the copy sent the game
                game = _play_job(env, model, job, config, report, frozen)
            game.weights, game.opponent_weights = weights, frozen_weights
            send("game", game)
            del game
            gc.collect()
    except (EOFError, ConnectionError):
        pass  # the pipe closed: the trainer is gone
    finally:
        env.close()
        if HostedEnv.prepared is not None:
            shutil.rmtree(HostedEnv.prepared, ignore_errors=True)


RENEW_AFTER_DECISIONS = 20_000  # an actor that played a game this long is replaced by a new process
# A game comes back to the trainer as one message of tens of megabytes (its seats' recorded arrays). The pipe to an
# actor is a pair of Unix sockets whose buffers are the system's default, 8 KB on macOS, and what may be in flight
# is the sending socket's buffer: a game then crosses in thousands of hand-offs between the sender and the trainer,
# which reads one message at a time while the other actors' games wait (journal, 2026-12-15). The bytes sent are
# the same with any buffer.
PIPE_BUFFER = 1 << 20


def _widen(connection):
    """Give the socket under ``connection`` send and receive buffers of ``PIPE_BUFFER`` where it is a socket."""
    try:
        sock = socket.socket(fileno=os.dup(connection.fileno()))
    except OSError:
        return  # not a socket: nothing to set
    with sock:
        for option in (socket.SO_SNDBUF, socket.SO_RCVBUF):
            try:
                sock.setsockopt(socket.SOL_SOCKET, option, PIPE_BUFFER)
            except OSError:
                pass  # the system's limit is lower: its default stays


class Pool:
    """The actor processes and which game each of them is playing.

    Every actor has its own pipe to the trainer. An actor that dies closes its
    end, which the trainer sees at once; a trainer that dies closes the other
    end, which stops the actor and its engine. An actor that finished a long
    game is replaced by a new process: Python does not give the memory of a
    game back, so fourteen actors would each stay as large as their largest game.
    """

    def __init__(self, config):
        self.config = config
        if os.environ.get("HEROES_HOSTED_ENGINE", "0") not in ("", "0"):
            # Actors copy themselves for each hosted game; the system's Objective-C runtime otherwise ends a copy
            # that initializes a class, on the chance that another thread was doing so when the copy was made.
            os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")
        from .model import allocator
        if allocator.requested():
            # The actors start as new processes and the loader reads this as each starts; the trainer is not one.
            os.environ["DYLD_INSERT_LIBRARIES"] = allocator.inserted(os.environ.get("DYLD_INSERT_LIBRARIES"))
        self.context = multiprocessing.get_context("spawn")
        self.retired = []  # replaced actors that have not exited yet
        self.pipes, self.processes = [None] * config.workers, [None] * config.workers
        for index in range(config.workers):
            self._start(index)
        self.idle = list(range(config.workers))
        self.busy = {}  # worker index -> its job

    def _start(self, index):
        ours, theirs = self.context.Pipe()
        _widen(ours)
        _widen(theirs)  # the actor sends through this one, and its copies of a hosted game too
        process = self.context.Process(target=worker, args=(self.config, theirs, os.getpid()),
                                       name=f"actor-{index}", daemon=True)
        process.start()
        theirs.close()  # the actor now holds the only copy, so its death ends our stream
        self.pipes[index], self.processes[index] = ours, process

    def submit(self, path, job):
        index = self.idle.pop()
        self.busy[index] = job
        try:
            self.pipes[index].send((str(path), job))
        except OSError:
            pass  # the actor is gone; next() replaces it and reports the game as failed

    def next(self, timeout=1):
        """The next message from an actor, or None after ``timeout`` quiet seconds.

        Returns ``("progress", index, (number, day, choices))`` or
        ``("game", index, Game)``. An actor that died is replaced, and the game
        it was playing comes back as failed.
        """
        ready = multiprocessing.connection.wait(self.pipes, timeout=timeout)
        if not ready:
            return None
        index = self.pipes.index(ready[0])
        try:
            kind, payload = pickle.loads(ready[0].recv_bytes())
        except (EOFError, OSError):
            process = self.processes[index]
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()
            ready[0].close()
            self._start(index)
            job = self.busy.pop(index, None)
            if job is None:
                return None  # it was waiting for a game
            self.idle.append(index)
            return "game", index, Game(job, "failed", "actor_died", None,
                                       f"The actor process exited with status {process.exitcode}",
                                       0, (0, 0), 0.0, None)
        if kind == "game":
            del self.busy[index]
            # An actor whose games are hosted plays none itself (worker, _play_in_copy): it has nothing to give back.
            if sum(payload.choices) >= RENEW_AFTER_DECISIONS and not getattr(payload, "hosted", False):
                self._renew(index)
            self.idle.append(index)
        return kind, index, payload

    def _renew(self, index):
        """Replace an idle actor by a new process; the old one ends by itself."""
        pipe, process = self.pipes[index], self.processes[index]
        try:
            pipe.send(None)
        except OSError:
            pass
        pipe.close()
        self.retired = [old for old in self.retired if old.is_alive()] + [process]
        self._start(index)

    def shutdown(self):
        for pipe in self.pipes:
            try:
                pipe.send(None)
            except OSError:
                pass
        deadline = time.monotonic() + 5
        processes = self.processes + self.retired
        for process in processes:
            process.join(timeout=max(0, deadline - time.monotonic()))
        for process in processes:
            if process.is_alive():
                process.terminate()  # its handler stops the game it is playing
        for process in processes:
            process.join(timeout=15)


# -- what the person watching sees ---------------------------------------------

def _clock(seconds, *, tenths=False):
    whole, fraction = divmod(round(seconds * 10), 10) if tenths else (int(seconds), 0)
    clock = f"{whole // 3600}:{whole % 3600 // 60:02d}:{whole % 60:02d}"
    return f"{clock}.{fraction}" if tenths else clock


class Display:
    """Keep a rolling table above one live status line."""

    rows = 10
    team_labels = re.compile(r"\b(?:Red|Blue|[RB][0-9]+)\b")
    header = f"{'Game':>8}  {'Result':<18}  {'Learner':<7}  {'Day':>3}  {'Gold mines':<11}  {'Samples':>9}  {'Time':>11}"

    def __init__(self, out):
        self.out = out
        self.live = out.isatty() and os.environ.get("TERM", "").lower() != "dumb"
        self.color = self.live and "NO_COLOR" not in os.environ
        self.table_live = self.live and shutil.get_terminal_size().lines >= self.rows + 2
        self.table_visible = False
        self.recent = deque(maxlen=self.rows)
        self.playing = {}  # worker index -> (game number, day, choices)

    def color_teams(self, text):
        if not self.color:
            return text
        return self.team_labels.sub(
            lambda match: f"\x1b[{91 if match[0].startswith('R') else 94}m{match[0]}\x1b[0m", text)

    def line(self, text):
        self.out.write(("\r\x1b[2K" if self.live else "") + self.color_teams(text) + "\n")
        self.out.flush()

    def status(self, *fields):
        if not self.live:
            return
        width = max(0, shutil.get_terminal_size().columns - 1)
        text = fields[0][:width]
        for field in fields[1:]:
            if len(text) + 2 + len(field) > width:
                break
            text += "  " + field
        self.out.write("\r\x1b[2K" + self.color_teams(text))
        self.out.flush()

    def table(self, *, pad):
        rows = [self.header, *self.recent]
        if pad:
            rows.extend("       ·" for _ in range(self.rows - len(self.recent)))
        if self.live:
            width = max(0, shutil.get_terminal_size().columns - 1)
            above = f"\x1b[{self.rows + 1}A" if self.table_visible else ""
            self.out.write(above + "".join("\r\x1b[2K" + self.color_teams(row[:width]) + "\n" for row in rows))
        else:
            self.out.write("\n".join(rows) + "\n")
        self.out.flush()

    def finish_games(self):
        if self.table_visible or self.recent:
            self.table(pad=self.table_visible)
        self.table_visible = False
        self.recent.clear()

    def collecting(self, update, done, target, tally, started, average_days=None):
        if not self.live:
            return
        if self.table_live:
            self.table(pad=True)
            self.table_visible = True
        days = " ".join(str(day) for _, day, _ in sorted(self.playing.values()))
        average = f"Avg days {average_days:.1f}" if average_days is not None else "Avg days –"
        self.status(f"Games {done}/{target}", average, *self.score(tally), _clock(time.monotonic() - started),
                    f"Update {update}", f"Days in play {days}" if days else "")

    def game(self, game, samples):
        if game.status == "completed":
            result = COLORS[game.outcomes.index("win")].title() + " won"
        elif game.status == "truncated":
            limit = "day" if game.reason == "game_day_limit" else "action"
            result = f"Cutoff ({limit})"
        else:
            result = f"Failed ({game.reason})"
        if len(result) > 18:
            result = result[:17] + "…"
        learner = COLORS[game.job.learner].title()
        gold = "?"
        if game.gold_mine_captures is not None:
            red, blue = (value or 0 for value in game.gold_mine_captures)  # one seat against the built-in opponent
            total = red + blue
            gold = "-" if total == 0 else "Red" if red else "Blue"
            if total > 1:
                gold = f"({total}) R{red}/B{blue}"
        self.recent.append(f"{game.job.number:>8}  {result:<18}  {learner:<7}  {game.day:>3}"
                           f"  {gold:<11}  {samples:>9,}  {_clock(game.seconds, tenths=True):>11}")

    @staticmethod
    def score(tally):
        return (f"Blue wins {tally['blue']:,}", f"Red wins {tally['red']:,}",
                f"Cutoffs {tally['truncated']:,}", f"Failed {tally['failed']:,}")


class Log:
    """Append-only ``log.jsonl``: one record per game and per update."""

    def __init__(self, path):
        self.last_game = 0  # the highest game number earlier runs handed out
        line = "\n"
        if path.exists():
            with path.open() as stream:
                for line in stream:
                    if line.startswith('{"event": "job"'):
                        try:
                            self.last_game = max(self.last_game, json.loads(line)["number"])
                        except ValueError:
                            pass  # cut short by a crash
        self.stream = path.open("a")
        if not line.endswith("\n"):
            self.stream.write("\n")  # the previous run stopped inside a line

    def write(self, event, **fields):
        record = {"event": event, "time": datetime.now(timezone.utc).isoformat(timespec="seconds"), **fields}
        self.stream.write(json.dumps(record) + "\n")
        self.stream.flush()


# -- the loop --------------------------------------------------------------------

class Batch:
    """The games of one update while they are being played."""

    def __init__(self, pool, config, target, numbers, update, display, log, seeds=None, starts=None):
        self.pool, self.config, self.target, self.numbers, self.update = pool, config, target, numbers, update
        self.display, self.log = display, log
        self.seeds = seeds  # a ``random.Random`` that gives the games' seeds, for runs that must play the same games
        self.starts = starts  # practice games: the start positions a game's own is drawn from (``heroes.starts``)
        self.began = {}  # game number -> the name of its start position
        # Against the built-in opponent a failed game's job is played once more under a new number, with its seeds,
        # map and seat, so that runs drawing the same seeds keep playing the same jobs (journal, 2026-11-29).
        self.retry, self.retried = deque(), set()
        self.drawn = 0  # the new jobs drawn so far, retries not counted
        self.games, self.tally, self.started = [], {"red": 0, "blue": 0, "truncated": 0, "failed": 0}, time.monotonic()
        self.handed = False  # every game of the batch has been handed to an actor

        self.days_played = 0

    @property
    def average_days(self):
        return self.days_played / len(self.games) if self.games else None

    @property
    def done(self):
        return len(self.games) >= self.target

    def step(self, path, timeout=1):
        """Hand games to idle actors, played with the weights at ``path``, and take one message.

        Returns False when none came within ``timeout`` seconds.
        """
        pool, games, tally = self.pool, self.games, self.tally
        while pool.idle and len(games) + len(pool.busy) < self.target:
            number = next(self.numbers)
            self.log.write("job", number=number)  # before the game exists, so its number is never handed out twice
            if self.retry:
                job, start = self.retry.popleft()
                if start is not None:
                    self.began[number] = start
                pool.submit(path, replace(job, number=number))
                continue
            if self.seeds is None:
                job = Job(number, secrets.randbelow(2**31 - 1) + 1, number % 2,
                          (secrets.randbits(62), secrets.randbits(62)))
            else:
                # The seat alternates with the job's place among the drawn seeds, not with its number: a job played
                # again takes a number of its own, and runs drawing the same seeds must give each seat the same games.
                job = Job(number, self.seeds.randrange(1, 2**31 - 1), self.drawn % 2,
                          (self.seeds.getrandbits(62), self.seeds.getrandbits(62)))
            self.drawn += 1
            if self.starts is not None:  # drawn after the seeds: a run without start positions draws what it drew
                self.began[number], file, days = self.starts.choose(self.seeds)
                job = replace(job, game_map=file, max_days=days)
            if self.config.opponent is not None and self.config.imitation_weight(self.update) > 0:
                job = replace(job, teacher=True)
            pool.submit(path, job)
        if not self.handed and len(games) + len(pool.busy) >= self.target:
            # From here on this run's actors only finish what they play: whoever starts the next run beside this one
            # may do so now (tools/experiments/pipeline.py). A failed game is still replaced by another.
            self.handed = True
            self.log.write("handed", update=self.update, playing=len(pool.busy),
                           seconds=round(time.monotonic() - self.started, 1))
        message = pool.next(timeout)
        if message is None:
            return False
        if message[0] == "progress":
            self.display.playing[message[1]] = message[2]
            return True
        _, index, game = message
        self.display.playing.pop(index, None)
        samples = sum(len(trajectory.decisions) for trajectory in game.trajectories)
        seat_trajectories = {COLORS[seat]: trajectory for seat, trajectory in
                             ((game.job.learner, game.trajectory), (1 - game.job.learner, game.other))
                             if trajectory is not None}
        self.log.write("game", number=game.job.number, engine_seed=game.job.engine_seed,
                       policy_seeds=list(game.job.policy_seeds), learner=COLORS[game.job.learner],
                       status=game.status, reason=game.reason, outcomes=game.outcomes, day=game.day,
                       training_rewards={seat: t.reward for seat, t in seat_trajectories.items()},
                       window_repeats={seat: len(t.window_repeat_indices) for seat, t in seat_trajectories.items()},
                       window_penalties={seat: t.window_penalty for seat, t in seat_trajectories.items()},
                       **({} if game.parity is None else {
                           "parity": game.parity, "field": game.field,
                           "parity_bonuses": {seat: round(sum(bonus for _, bonus in t.bonuses), 6)
                                              for seat, t in seat_trajectories.items()}}),
                       gold_mine_captures=(dict(zip(COLORS, game.gold_mine_captures))
                                           if game.gold_mine_captures is not None else None),
                       **({} if game.opponent_weights is None else {"opponent_weights": game.opponent_weights}),
                       **({} if game.mechanics is None else {"mechanics": dict(zip(COLORS, game.mechanics))}),
                       **({} if game.tour is None else {"tour_steps": dict(zip(COLORS, game.tour))}),
                       **({} if not self.config.defeat_penalty else {"defeats": game.defeats}),
                       **({} if not self.config.gathering_bonus else {"gathering": game.gathering}),
                       **({} if not self.config.growth_bonus else {"growth": game.growth}),
                       **({} if not self.config.standing_bonus else {"standing": game.standing}),
                       **({} if not self.config.economy_bonus else {"economy": game.economy}),
                       **({} if game.economy_marks is None else {"economy_marks": game.economy_marks}),
                       choices=list(game.choices), samples=samples, seconds=round(game.seconds, 1),
                       compile_seconds=round(game.compile_seconds, 1), update=self.update,
                       weights=game.weights, detail=game.detail,
                       **({} if self.starts is None else {"start": self.began.get(game.job.number)}),
                       **({} if game.job.max_days is None else {"max_days": game.job.max_days}),
                       **({} if self.config.opponent is None else {"opponent": self.config.opponent,
                                                                   "engine": game.engine}),
                       **({} if game.teacher_report is None else {"teacher": game.teacher_report,
                                                                  "teacher_examples": len(game.teacher)}))
        start = self.began.pop(game.job.number, None)
        self.display.game(game, samples)
        if not game.trajectories:
            tally["failed"] += 1
            key = (game.job.engine_seed, tuple(game.job.policy_seeds))
            if self.config.opponent is not None and key not in self.retried:
                self.retried.add(key)
                self.retry.append((game.job, start))
            if tally["failed"] > self.target or (not games and tally["failed"] >= max(3, self.config.workers)):
                raise RuntimeError(f"{tally['failed']} games failed, the last one with {game.reason}:\n{game.detail}\n"
                                   f"Every failed game is in {self.config.state / 'log.jsonl'}.")
        else:
            tally["truncated" if game.status == "truncated" else COLORS[game.outcomes.index("win")]] += 1
            games.append(game)
            # A day cutoff is delivered on the first request of the following day.
            self.days_played += min(game.day, game.job.max_days or self.config.limits.max_days)
        return True


def _teacher_audit(batch, examples, imitation):
    """The round's teacher record in counts: what the opponent asked, what could be made, what is trained on."""
    from collections import Counter
    totals = {name: Counter() for name in ("requests", "unrepresentable", "categories", "dropped")}
    written = labels = 0
    for game in batch:
        report = game.teacher_report or {}
        for name, counter in totals.items():
            counter.update(report.get(name) or {})
        written += report.get("examples", 0)
        labels += report.get("labels", 0)
    return {"lambda": imitation, **{name: dict(counter) for name, counter in totals.items()},
            "examples_valid": written, "labels_valid": labels, "examples_used": len(examples),
            "labels_used": sum(example.labels for example in examples)}


def collect(pool, config, path, target, numbers, update, display, log, batch=None, seeds=None, starts=None):
    """Play until ``target`` games have given a trajectory, with the weights at ``path``.

    ``batch`` is a batch begun earlier, during the previous update.
    """
    batch = batch or Batch(pool, config, target, numbers, update, display, log, seeds, starts)
    started = time.monotonic()
    display.collecting(update, len(batch.games), target, batch.tally, started, batch.average_days)
    while not batch.done:
        batch.step(path)
        display.collecting(update, len(batch.games), target, batch.tally, started, batch.average_days)
    return batch.games, batch.tally, batch.average_days


def train(config, games, *, fresh=False, out=sys.stderr, seed=None):
    """Play ``games`` games in batches of ``config.games_per_update`` and update after each batch.

    The games' seeds are random. With ``seed`` they are drawn from that number
    instead, so that two runs from the same checkpoint play the same games.
    """
    batch_size = games if config.games_per_update is None else min(games, config.games_per_update)
    config = replace(config, games_per_update=batch_size, workers=min(config.workers, batch_size))
    if config.play_during_update and config.backend == "mlx":
        # Before its first step the MLX update compares what it computes for a
        # minibatch with what was recorded while playing, and stops if they
        # differ. Games begun during an update were played by the weights from
        # before it, so that check would stop the next update.
        raise SystemExit("--play-during-update works with --backend torch only: the MLX update checks its first "
                         "minibatch against the weights that played the games, and the first games of each "
                         "batch would have been played by the weights from before the previous update.")
    config.engine().check()
    update_policy = update_function(config)
    config.state.mkdir(parents=True, exist_ok=True)
    with (config.state / "lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another training run is using {config.state}.")
        return _train(config, games, update_policy, fresh, out, seed)


def _adam_steps(optimizer):
    """The steps Adam has taken, as its state counts them: one number, unless its parameters disagree."""
    return sorted({int(entry["step"]) for entry in optimizer.state_dict()["state"].values() if "step" in entry})


def _adam_step_of(model, optimizer):
    """Each parameter's Adam step count, by the parameter's name; a parameter without Adam state is left out."""
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    return {names.get(id(parameter), f"{group_index}.{index}"): int(optimizer.state[parameter]["step"])
            for group_index, group in enumerate(optimizer.param_groups) for index, parameter in enumerate(group["params"])
            if parameter in optimizer.state and "step" in optimizer.state[parameter]}


class _UpdateTurn:
    """A fixed number of updates at a time on this machine's GPU, among the training runs that name the same lock.

    Runs started side by side (``tools/experiments/pipeline.py``) play their games while another run updates. A run
    whose games are played waits here for its turn. ``HEROES_UPDATE_LOCK`` names the lock file; ``FILE:N`` lets N
    updates run at once (an update is held back mostly by its own processor thread, so two share the GPU well; more
    than fit its memory must not). Without the variable nothing is locked. ``waited`` is the seconds spent waiting.
    """

    def __init__(self):
        spec = os.environ.get("HEROES_UPDATE_LOCK")
        self.paths, self.stream, self.waited = (), None, 0.0
        if spec:
            path, _, count = spec.rpartition(":")
            if path and count.isdigit() and int(count) >= 1:
                self.paths = [path] + [f"{path}.{index}" for index in range(1, int(count))]
            else:
                self.paths = [spec]

    def __enter__(self):
        if self.paths:
            started = time.monotonic()
            if len(self.paths) == 1:
                self.stream = open(self.paths[0], "w")
                fcntl.flock(self.stream, fcntl.LOCK_EX)
            while self.stream is None:
                for path in self.paths:
                    stream = open(path, "w")
                    try:
                        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        stream.close()
                        continue
                    self.stream = stream
                    break
                else:
                    time.sleep(0.2)
            self.waited = time.monotonic() - started
        priority.update_thread()  # before the update starts its own threads, which then start as this one is
        return self

    def __exit__(self, *_):
        priority.after_update()
        if self.stream is not None:
            self.stream.close()  # releases the lock


def _train(config, games, update_policy, fresh, out, seed=None):
    import random
    seeds = None if seed is None else random.Random(seed)
    state = restore(config, fresh=fresh)
    if config.new_optimizer:
        # The moments the checkpoint kept are those of the update that made it; this run's updates start their own.
        state.optimizer.state.clear()
    shutil.rmtree(config.state / "games", ignore_errors=True)  # left behind by actors that were killed
    display, log = Display(out), Log(config.state / "log.jsonl")
    display.line(f"Continuing from update {state.updates} ({state.progress['games']} games, "
                 f"{state.progress['decisions']} decisions) in {config.state}")
    starts = None
    if config.starts is not None:
        from .starts import load
        starts = load(config.starts)
        display.line(f"Practice games: every game begins from one of {len(starts.names)} starts ({config.starts}); "
                     f"a start without a day limit of its own is stopped after day {config.limits.max_days}")
    log.write("start", games=games, games_per_update=config.games_per_update,
              backend=config.backend, workers=config.workers, progress=state.progress,
              game_map=str(config.game_map), window_repeat_penalty=WINDOW_REPEAT_PENALTY,
              ppo=config.ppo.to_dict(), limits=asdict(config.limits), guard=config.guard,
              both_seats=config.both_seats, weights=weights_sha256(state.model), seed=seed,
              new_optimizer=config.new_optimizer, mirror_blue=config.mirror_blue, seat_relative=config.seat_relative,
              opponent=config.opponent, teacher=config.teacher, imitation=list(config.imitation),
              frozen_opponent=None if config.frozen_opponent is None else str(config.frozen_opponent),
              imitation_start=config.imitation_start, battle_record=config.battle_record,
              stack_sizes=config.stack_sizes, threat_levels=config.threat_levels,
              parity_bonus=config.parity_bonus, parity_scales=list(config.parity_scales),
              parity_days=list(config.parity_days), parity_complete=config.parity_complete, day_lines=config.day_lines,
              parity_complete_decay=config.ppo.day_discount * config.ppo.day_lambda,
              parity_measure=config.parity_measure, parity_weights=list(config.parity_weights),
              defeat_penalty=config.defeat_penalty, defeat_limit=config.defeat_limit,
              gathering_bonus=config.gathering_bonus, gathering_limit=config.gathering_limit,
              growth_bonus=config.growth_bonus, growth_scale=config.growth_scale,
              standing_bonus=config.standing_bonus, kl_band=list(config.kl_band), kl_factor=config.kl_factor,
              economy_bonus=list(config.economy_bonus), economy_scales=list(config.economy_scales),
              **({} if starts is None else {"starts": starts.shares(), "starts_file": str(config.starts)}))
    # Failed and discarded games keep their numbers, so a number never names two games.
    numbers = itertools.count(max(state.progress["games"], log.last_game) + 1)
    pool, saved_update = Pool(config), state.updates
    following = None  # the next batch, begun while an update ran
    try:
        while games > 0:
            target = min(config.games_per_update, games)
            update, started = state.updates + 1, time.monotonic()
            path = checkpoint.latest(config.state)
            batch, tally, average_days = collect(
                pool, config, path, target, numbers, update, display, log, following, seeds, starts)
            collected = time.monotonic()
            # For whoever starts the next run while this one updates (tools/experiments/pipeline.py).
            log.write("collected", update=update, games=len(batch), seconds=round(collected - started, 1))
            display.finish_games()
            display.line("  |  ".join(display.score(tally)))
            following = None
            if config.play_during_update and games > target:
                following = Batch(pool, config, min(config.games_per_update, games - target), numbers, update + 1,
                                  display, log, seeds, starts)

            failed = []  # what stopped the next batch while this update ran

            def progress(step, total, update=update, collected=collected, path=path, following=following,
                         failed=failed):
                display.status(f"PPO {update}  step {step}/{total}", _clock(time.monotonic() - collected))
                # The actors play on with the weights this update started from.
                # If that batch fails, this update still finishes and is saved first.
                try:
                    while following is not None and not failed and not following.done and following.step(path, timeout=0):
                        pass
                except Exception as error:
                    failed.append(error)

            trajectories = [trajectory for game in batch for trajectory in game.trajectories]
            keep = os.environ.get("HEROES_SAVE_BATCH")
            if keep:
                # For timing the update alone on a real batch (tools/perf/bench_update_games.py): what it is given.
                os.makedirs(keep, exist_ok=True)
                with open(os.path.join(keep, f"update-{update:06d}.pkl"), "wb") as stream:
                    pickle.dump(trajectories, stream, protocol=pickle.HIGHEST_PROTOCOL)
            # What the update started from and what it trained on, for whoever checks the round afterwards.
            stepped_before = _adam_step_of(state.model, state.optimizer)
            audit = {"weights_before": weights_sha256(state.model), "adam_steps_before": _adam_steps(state.optimizer),
                     "window_memory_weight_before": state.model.window_memory.weight.item(),
                     "played_with": sorted({str(game.weights) for game in batch}), "trajectories": len(trajectories),
                     "trajectory_samples": sum(len(trajectory.decisions) for trajectory in trajectories)}
            try:  # a readout for the log; it is no part of the update and must never stop one
                audit["value_readout"] = value_readout(trajectories, config.ppo, config.limits.max_days)
            except Exception as error:  # noqa: BLE001
                audit["value_readout"] = {"error": repr(error)}
            # Against the built-in opponent with a teacher: the round's examples of its army requests, kept apart from
            # the trajectories, and the imitation term's weight in this update (Config.imitation_weight).
            imitation = config.imitation_weight(update)
            examples = [example for game in batch for example in game.teacher] if imitation > 0 else []
            if config.teacher:
                audit["teacher"] = _teacher_audit(batch, examples, imitation)
            extra = {"teacher": examples, "imitation": imitation} if examples else {}
            rate = step_size(config, state.progress)  # the rate this update steps with (Config.kl_band)
            for group in state.optimizer.param_groups:
                group["lr"] = rate
            with _UpdateTurn() as turn:
                waited = turn.waited
                report = update_policy(state.model, state.optimizer, trajectories,
                                       config=config.ppo, generator=state.generator, progress=progress, **extra)
            del examples
            if getattr(report, "imitation", None) is not None:
                audit["imitation"] = report.imitation
            if getattr(report, "clip_groups", None) is not None:
                audit["clip_groups"] = report.clip_groups
            if getattr(report, "stopped", None) is not None:  # what ended the update before its planned steps
                audit["stopped"] = report.stopped
            if getattr(report, "adam_caps", None) is not None:
                audit["adam_caps"] = report.adam_caps
            del trajectories
            updated = time.monotonic()
            audit.update(weights_after=weights_sha256(state.model), adam_steps_after=_adam_steps(state.optimizer),
                         window_memory_weight_after=state.model.window_memory.weight.item(),
                         steps=report.steps, initial_check=report.initial_check)
            # A parameter no decision of the batch reached has no gradient, and Adam does not count its steps: under the
            # guard's tour no empty window is reopened, so the window memory's weight is never used (journal, 2026-12-12).
            unstepped = sorted(name for name, step in _adam_step_of(state.model, state.optimizer).items()
                               if name in stepped_before and step == stepped_before[name])
            if unstepped and report.optimizer_steps:
                audit["adam_unstepped"] = unstepped
            state.progress = {"updates": update, "games": state.progress["games"] + len(batch),
                              "decisions": state.progress["decisions"] + report.samples,
                              "optimizer_steps": state.progress["optimizer_steps"] + report.optimizer_steps}
            if config.kl_band:  # what the next update's rate follows from (step_size), in this update's checkpoint
                state.progress.update(learning_rate=rate, approximate_kl=followed_kl(report))
            saved = checkpoint.save(config.state, state)
            saved_update = update
            del batch
            log.write("update", update=update, games=target, **tally, samples=report.samples,
                      optimizer_steps=report.optimizer_steps, policy_loss=report.policy_loss,
                      value_loss=report.value_loss, approximate_kl=report.approximate_kl, learning_rate=rate,
                      clip_fraction=report.clip_fraction, collect_seconds=round(collected - started, 1),
                      update_seconds=round(updated - collected, 1), update_timings=report.timings_seconds,
                      **({"update_wait_seconds": round(waited, 1)} if waited else {}),
                      checkpoint=saved.name, progress=state.progress, average_days=round(average_days, 2), **audit)
            display.line(f"update {update} saved  |  {saved.name}  |  games {_clock(collected - started, tenths=True)}"
                         f"  |  PPO {_clock(updated - collected, tenths=True)}"
                         f"  |  {report.optimizer_steps:,} steps  |  {report.samples:,} samples")
            display.line(f"  Total {_clock(updated - started, tenths=True)}  |  Avg days {average_days:.1f}"
                         f"  |  policy loss {report.policy_loss:+.4f}"
                         f"  |  value loss {report.value_loss:.4f}  |  KL {report.approximate_kl:.5f}")
            games -= target
            if failed:
                raise failed[0]
    except KeyboardInterrupt:
        display.finish_games()
        display.line(f"Stopped. The next run continues from update {saved_update}; "
                     "games of the unfinished batch are discarded.")
    finally:
        display.finish_games()
        pool.shutdown()
    return state
