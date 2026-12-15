/* The ordinary headless client as a library. GPL-2.0-or-later.
 *
 * clientapp/EntryPoint.cpp is compiled into this library unchanged, its main under another name (the build
 * defines it), so a game hosted in another process runs the code a vcmiclient process runs, from the first line
 * of main to its return value: the same options, start-up, shutdown and exit status. The host calls it with the
 * arguments it would have given the program, on a thread it keeps for the game, in a process that runs one game.
 */
#include "StdInc.h"
#include "../lib/callback/ExperimentHooks.h"

int heroes_vcmi_client_main(int argc, char * argv[]);

extern "C" __attribute__((visibility("default"))) int heroes_vcmi_main(int argc, char ** argv)
{
	// The host set the game's environment just before this call, as for a program it starts; switches the engine
	// read from the environment before it (in the host's process, or the one it was copied from) are read again.
	experimentEnvironmentChanged();
	return heroes_vcmi_client_main(argc, argv);
}
