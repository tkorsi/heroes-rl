"""Offline research software around a genuine installed copy of Heroes III: Horn of the Abyss.

The installation is used in place and only read. Research instances run in their own Wine prefix,
from their own folder whose read-only entries are links into the installation, under a macOS sandbox
profile that denies every write into the installation and the user's own Wine prefix, and every
network connection. Nothing here copies the game's files, changes them, or gives a policy
information its player cannot see.

    python3 -m hota_engine inventory         # what is installed, read-only
    python3 -m hota_engine check             # is the user's own game running, which prefixes are busy
    python3 -m hota_engine instance NAME     # build an isolated instance (no process is started)
    python3 -m hota_engine command NAME      # print the exact command that would start it
"""
