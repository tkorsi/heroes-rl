/* The ordinary headless client as a library. GPL-2.0-or-later.
 *
 * clientapp/EntryPoint.cpp is compiled into this library unchanged, its main under another name (the build
 * defines it), so a game hosted in another process runs the code a vcmiclient process runs, from the first line
 * of main to its return value: the same options, start-up, shutdown and exit status. The host calls it with the
 * arguments it would have given the program, on a thread it keeps for the game, in a process that runs one game.
 */
int heroes_vcmi_client_main(int argc, char * argv[]);

extern "C" __attribute__((visibility("default"))) int heroes_vcmi_main(int argc, char ** argv)
{
	return heroes_vcmi_client_main(argc, argv);
}
