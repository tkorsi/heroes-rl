"""Which of this Mac's threads get a processor first, for an update that runs beside another run's games.

The whole-game update builds each segment's graph on its main thread while the GPU evaluates the one before, and
builds the next game's plan on a helper thread. Beside two dozen actors of another run those two threads wait for a
processor or are given a slow one, and the GPU waits for them: an update measured alone at about 350 s took 525 s and
655 s (journal, 2026-11-30). Niceness did not change that. A thread's quality-of-service class does: the scheduler
gives the higher classes the performance cores and the processor at once.

``HEROES_UPDATE_QOS=1`` turns it on for the update's threads; without it nothing is touched. It is Darwin only and
never changes what a thread computes.
"""
from __future__ import annotations

import ctypes
import os
import sys

USER_INTERACTIVE, USER_INITIATED, DEFAULT, UTILITY = 0x21, 0x19, 0x15, 0x11
_SET = None


def set_thread_qos(level):
    """Give the calling thread the quality-of-service class ``level``; False where that cannot be done."""
    global _SET
    if sys.platform != "darwin":
        return False
    try:
        if _SET is None:
            _SET = ctypes.CDLL("/usr/lib/libSystem.B.dylib").pthread_set_qos_class_self_np
            _SET.argtypes, _SET.restype = (ctypes.c_uint, ctypes.c_int), ctypes.c_int
        return _SET(level, 0) == 0
    except (OSError, AttributeError):
        return False


def wanted():
    return os.environ.get("HEROES_UPDATE_QOS", "0") not in ("", "0")


def update_thread():
    """Called by each thread of an update as it starts work: ahead of other runs' games when that is asked for."""
    return wanted() and set_thread_qos(USER_INTERACTIVE)


_OVERRIDES = {}  # pthread handle -> the override started on it
_MACH = None


def _mach():
    global _MACH
    if _MACH is None:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        lib.task_threads.argtypes = (ctypes.c_uint, ctypes.POINTER(ctypes.POINTER(ctypes.c_uint)),
                                     ctypes.POINTER(ctypes.c_uint))
        lib.task_threads.restype = ctypes.c_int
        lib.pthread_from_mach_thread_np.argtypes, lib.pthread_from_mach_thread_np.restype = (
            (ctypes.c_uint,), ctypes.c_void_p)
        lib.pthread_override_qos_class_start_np.argtypes = (ctypes.c_void_p, ctypes.c_uint, ctypes.c_int)
        lib.pthread_override_qos_class_start_np.restype = ctypes.c_void_p
        lib.pthread_override_qos_class_end_np.argtypes, lib.pthread_override_qos_class_end_np.restype = (
            (ctypes.c_void_p,), ctypes.c_int)
        lib.mach_port_deallocate.argtypes, lib.mach_port_deallocate.restype = (ctypes.c_uint, ctypes.c_uint), ctypes.c_int
        lib.vm_deallocate.argtypes, lib.vm_deallocate.restype = (
            (ctypes.c_uint, ctypes.c_void_p, ctypes.c_size_t), ctypes.c_int)
        _MACH = (lib, ctypes.c_uint.in_dll(lib, "mach_task_self_").value)
    return _MACH


def update_process():
    """Put every thread this process has now ahead of other runs' games, when that is asked for.

    The array library evaluates on threads of its own, which start in the default class whatever the thread that
    started them has. An override raises a thread from outside it; this starts one on each thread that has none
    from here yet, so it is called again as the update goes on. Returns how many it started.
    """
    if not wanted() or sys.platform != "darwin":
        return 0
    try:
        lib, task = _mach()
        threads, count = ctypes.POINTER(ctypes.c_uint)(), ctypes.c_uint(0)
        if lib.task_threads(task, ctypes.byref(threads), ctypes.byref(count)):
            return 0
        started = 0
        for index in range(count.value):
            port = threads[index]
            handle = lib.pthread_from_mach_thread_np(port)
            if handle and handle not in _OVERRIDES:
                token = lib.pthread_override_qos_class_start_np(handle, USER_INTERACTIVE, 0)
                if token:
                    _OVERRIDES[handle] = token
                    started += 1
            lib.mach_port_deallocate(task, port)
        lib.vm_deallocate(task, ctypes.cast(threads, ctypes.c_void_p), count.value * ctypes.sizeof(ctypes.c_uint))
        return started
    except (OSError, AttributeError, ValueError):
        return 0


def after_update():
    """The trainer's threads go back to their own classes once its update is saved."""
    if not wanted():
        return False
    try:
        lib, _ = _mach()
        for token in _OVERRIDES.values():
            lib.pthread_override_qos_class_end_np(token)
    except (OSError, AttributeError):
        pass
    _OVERRIDES.clear()
    return set_thread_qos(DEFAULT)
