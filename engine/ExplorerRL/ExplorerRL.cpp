#include "StdInc.h"
#include "ExplorerRL.h"
#include "ContextualEvidence.h"
#include "VisibleWorld.h"

#include "../../lib/battle/BattleAction.h"
#include "../../lib/battle/BattleSide.h"
#include "../../lib/callback/CCallback.h"
#include "../../lib/callback/ExperimentHooks.h"
#include "../../lib/gameState/CGameState.h"
#include "../../lib/gameState/EVictoryLossCheckResult.h"
#include "../../lib/mapObjects/CGHeroInstance.h"
#include "../../lib/mapObjects/CGTownInstance.h"
#include "../../lib/mapObjects/army/CStackInstance.h"
#include "../../lib/mapping/TerrainTile.h"
#include "../../lib/networkPacks/PacksForClient.h"
#include "../../lib/networkPacks/PacksForClientBattle.h"
#include "../../lib/serializer/CTypeList.h"

#include "SocketPolicyTransport.h"
#include <cstdlib>
#include <unistd.h>

namespace
{
// Clockwise, beginning north. These are primitive one-tile commands.
constexpr std::array<std::array<int, 2>, 8> DIRECTIONS{{
	{{0, -1}}, {{1, -1}}, {{1, 0}}, {{1, 1}},
	{{0, 1}}, {{-1, 1}}, {{-1, 0}}, {{-1, -1}}
}};

int environmentInteger(const char * key, int fallback, int minimum, int maximum)
{
	const char * value = std::getenv(key);
	if(!value)
		return fallback;
	char * end = nullptr;
	const long result = std::strtol(value, &end, 10);
	if(!*value || *end || result < minimum || result > maximum)
		throw std::runtime_error(std::string("Invalid ") + key);
	return static_cast<int>(result);
}

/// The table of a hosted seat's functions that EXPLORER_RL_CALLBACKS_<player> names, as connectPolicy reads it; null
/// without one, and for a value that is no address (connectPolicy then reports it).
const HeroesPolicyCallbacks * hostedCallbacks(int player)
{
	if(!std::getenv("EXPLORER_RL_PLAYERS"))
		return nullptr;
	const char * table = std::getenv(("EXPLORER_RL_CALLBACKS_" + std::to_string(player)).c_str());
	if(!table || !*table)
		return nullptr;
	char * end = nullptr;
	const auto address = std::strtoull(table, &end, 10);
	if(!address || !end || *end)
		return nullptr;
	return reinterpret_cast<const HeroesPolicyCallbacks *>(static_cast<uintptr_t>(address));
}

bool inProcessTransport() ///< EXPLORER_RL_TRANSPORT=in-process: the policy is a native session's, never a table
{
	const char * mode = std::getenv("EXPLORER_RL_TRANSPORT");
	return mode && std::string(mode) == "in-process";
}

int64_t microsecondsSince(std::chrono::steady_clock::time_point start)
{
	return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
}

JsonNode positionJson(const std::array<int, 3> & position)
{
	JsonNode result;
	for(const int coordinate : position)
		result.Vector().emplace_back(coordinate);
	return result;
}

JsonNode tileFactJson(const explorer_rl::TileFact & fact)
{
	JsonNode result;
	result["x"].Integer() = fact.position[0];
	result["y"].Integer() = fact.position[1];
	result["z"].Integer() = fact.position[2];
	result["terrain"].Integer() = fact.tile.terrain;
	result["blocked"].Bool() = fact.tile.blocked;
	result["visitable"].Bool() = fact.tile.visitable;
	return result;
}

JsonNode ownStateJson(const explorer_rl::OwnState & own)
{
	JsonNode result;
	result["hero"] = own.hero ? positionJson(*own.hero) : JsonNode();
	result["movement"].Integer() = own.movement;
	result["movement_max"].Integer() = own.movementMax;
	auto & resources = result["resources"].Vector();
	for(const auto amount : own.resources)
		resources.emplace_back(amount);
	auto & army = result["army"].Vector();
	army.clear();
	for(const auto & stack : own.army)
	{
		JsonNode entry;
		entry["slot"].Integer() = stack.slot;
		entry["creature"].Integer() = stack.creature;
		entry["count"].Integer() = stack.count;
		army.push_back(std::move(entry));
	}
	auto & towns = result["towns"].Vector();
	towns.clear();
	for(const auto & town : own.towns)
		towns.push_back(positionJson(town));
	result["mines"].Integer() = own.mines;
	return result;
}

JsonNode visibleObjectJson(const explorer_rl::VisibleObject & object)
{
	JsonNode result;
	result["id"].Integer() = object.id; // routing only; the adapter replaces it with an opaque handle
	result["x"].Integer() = object.x;
	result["y"].Integer() = object.y;
	result["z"].Integer() = object.z;
	result["type"].Integer() = object.type;
	result["subtype"].Integer() = object.subtype;
	result["owner"].Integer() = object.owner;
	return result;
}

JsonNode visibleChangeJson(const explorer_rl::VisibleChange & change, int64_t sequence, int day)
{
	JsonNode event;
	event["kind"].String() = "visible_update";
	event["sequence"].Integer() = sequence;
	event["day"].Integer() = day;
	auto & appeared = event["appeared"].Vector();
	for(const auto & object : change.appeared)
		appeared.push_back(visibleObjectJson(object));
	auto & updated = event["changed"].Vector();
	for(const auto & object : change.changed)
		updated.push_back(visibleObjectJson(object));
	auto & disappeared = event["disappeared"].Vector();
	for(const auto id : change.disappeared)
		disappeared.emplace_back(id);
	auto & revealed = event["revealed"].Vector();
	revealed.clear();
	for(const auto & fact : change.revealed)
		revealed.push_back(tileFactJson(fact));
	auto & tilesChanged = event["tiles_changed"].Vector();
	tilesChanged.clear();
	for(const auto & fact : change.tilesChanged)
		tilesChanged.push_back(tileFactJson(fact));
	auto & hidden = event["hidden"].Vector();
	hidden.clear();
	for(const auto & tile : change.hidden)
		hidden.push_back(positionJson(tile));
	event["own"] = change.own ? ownStateJson(*change.own) : JsonNode();
	return event;
}

thread_local bool gameStateReadHeld = false;

// A seat's worker and the thread that applies the server's messages write to one record, and two things would
// otherwise depend on which of them the system runs first.
//
// A battle's actions are requests of the battle AI, sent by the applying thread, and nobody waits for them. When the
// battle is reported as ended the server is still inside the last of them, or inside the answer to a hero's level:
// what the visited object does next, and the game's end where the battle ends the game. The worker whose move began
// the battle goes on only when no request of either seat is in flight, so everything the battle caused is in the
// record before the move's result. A seat's answer is given under the same condition (settleRequests).
//
// Where a game ends, the server tells the player whose game ends, then marks the place (PlayerBlocked with
// EXPERIMENT_GAME_END), then ends the player's game, which takes it long: it copies the game's statistics. The
// applying thread stops at the mark (gameEndMarked). The worker waiting for a battle then goes on as if the last
// action were acknowledged: it writes the move's result and its next question, which is what it nearly always did
// in that long time. Its seat works an answer out, and the worker comes to rest before the answer is given,
// because the request that ends the game is still in flight. Only then is the end applied, and the answer is
// never given. So the player that loses its last battle reads the notice of its loss before its move's result,
// and the winner its move's result before the notices, as they nearly always did; and the end of a game is one
// record, whatever the threads' timing.
//
// A replay takes the order of the game it replays, so none of this is applied there: nothing is counted.
std::mutex flightMutex; ///< guards the two sets below; taken alone
std::unordered_set<int> flightRequests; ///< the requests of either seat that the server has not acknowledged
std::unordered_set<int> earlyAcknowledgements; ///< acknowledged before the request was noted as sent
std::atomic<int> requestsInFlight{0};
std::atomic<bool> gameEnding{false}; ///< a mark has come and the request that ends the game is still in flight
std::atomic<uint64_t> endRound{0}; ///< one for each mark; raised after gameEnding is set
std::mutex registryMutex; ///< the seats whose workers run; taken before a seat's stateMutex, never after it
std::vector<ExplorerRL *> seats;
std::mutex gateMutex;
std::condition_variable gateChanged;
}

ExplorerRL::GameStateRead::GameStateRead(const char * actor) : event(actor, "read")
{
	if(gameStateReadHeld)
		throw std::logic_error("Nested game-state read lock");
	lock = std::shared_lock(CGameState::mutex);
	gameStateReadHeld = true;
}

ExplorerRL::GameStateRead::~GameStateRead()
{
	gameStateReadHeld = false;
}

ExplorerRL::~ExplorerRL()
{
	finish();
}

void ExplorerRL::readInterfaceProfile()
{
	if(const char * interface = std::getenv("EXPLORER_RL_INTERFACE"))
	{
		const std::string name(interface);
		if(name != "movement-v1" && name != "adventure-windows-v1" && name != "adventure-town-v1" && name != "adventure-armies-v1" && name != "adventure-heroes-v1" && name != "adventure-army-management-v1" && name != "adventure-dialogs-v1" && name != "adventure-capabilities-v1")
			throw std::runtime_error("Unsupported ExplorerRL interface");
		expandedInterface = name == "adventure-capabilities-v1";
		adventureDialogs = expandedInterface || name == "adventure-dialogs-v1";
		armyManagement = adventureDialogs || name == "adventure-army-management-v1";
		heroRecruitment = armyManagement || name == "adventure-heroes-v1";
		armyTransfer = name == "adventure-heroes-v1" || name == "adventure-armies-v1";
		townEconomy = heroRecruitment || armyTransfer || name == "adventure-town-v1";
		contextual = townEconomy || name == "adventure-windows-v1";
	}
	if(const char * rules = std::getenv("EXPLORER_RL_DELEGATION"); rules && *rules)
	{
		if(std::string(rules) != "native-rules-v1" || !contextual)
			throw std::runtime_error("Unsupported ExplorerRL delegation");
		delegation = true;
	}
	// native-commands-v1 (opt-in, v8 only): commands the native adventure map sends that the interface otherwise
	// lacks. move_to on the hero's own tile is the map's visit-object command (AdventureMapShortcuts::visitObject,
	// offered when the player sees another object on that tile); without it such a move_to stays a no-op.
	if(const char * commands = std::getenv("EXPLORER_RL_NATIVE_COMMANDS"); commands && *commands)
	{
		if(!expandedInterface || std::string(commands) != "native-commands-v1")
			throw std::runtime_error("Unsupported native command extension");
		nativeCommands = true;
	}
	if(const char * information = std::getenv("EXPLORER_RL_ARMY_INFORMATION"); information && *information)
	{
		if(!expandedInterface || std::string(information) != explorer_rl::ContextualEvidence::OWN_ARMY_INFORMATION)
			throw std::runtime_error("Unsupported passive army information contract");
		ownArmyInformation = true;
	}
}

void ExplorerRL::initGameInterface(std::shared_ptr<Environment> ENV, std::shared_ptr<CCallback> CB)
{
	env = std::move(ENV);
	callback = std::move(CB);
	cbc = callback;
	const auto callbackPlayer = callback->getPlayerID();
	if(!callbackPlayer)
		throw std::runtime_error("ExplorerRL requires a player-specific callback");
	playerID = *callbackPlayer;
	evidenceActor = "player" + std::to_string(playerID.getNum());
	{
		PackageApplied applied;
		PackageReceived received;
		PlayerBlocked blocked;
		auto & types = CTypeList::getInstance();
		neutralPackTypes = {types.getTypeID(&applied), types.getTypeID(&received), types.getTypeID(&blocked)};
		const auto keeping = [&](auto pack)
		{
			if(const uint16_t type = types.getTypeID(&pack)) // 0 is a type the list does not know
				mapKeepingPackTypes.push_back(type);
		};
		mapKeepingPackTypes.clear();
		keeping(ChangeStackCount());
		keeping(SetStackType());
		keeping(EraseStack());
		keeping(SwapStacks());
		keeping(InsertNewStack());
		keeping(RebalanceStacks());
		keeping(BulkRebalanceStacks());
		keeping(SetResources());
		keeping(SetAvailableCreatures());
		keeping(SetMovePoints());
		keeping(HeroVisit());
		keeping(PlayerStartsTurn());
		keeping(PlayerEndsTurn());
		keeping(DaysWithoutTown());
		keeping(TurnTimeUpdate());
		TryMoveHero move;
		heroMovePackType = types.getTypeID(&move);
		const char * unseen = std::getenv("HEROES_UNSEEN_MOVES");
		unseenMoves = !(unseen && std::string(unseen) == "0");
		if(const char * path = std::getenv("HEROES_CAPTURE_COUNTS"); path && *path)
			captureCountsPath = path;
		const char * map = std::getenv("HEROES_KEPT_MAP");
		keptMap = !(map && std::string(map) == "0");
		const char * check = std::getenv("HEROES_CAPTURE_CHECK");
		captureCheck = check && std::string(check) == "1";
		const char * sameState = std::getenv("HEROES_SAME_STATE_CAPTURE");
		sameStateCapture = !(sameState && std::string(sameState) == "0");
		const char * kept = std::getenv("HEROES_KEPT_TEXT");
		keptText = !(kept && std::string(kept) == "0");
	}
	readInterfaceProfile();
	if(contextual && playerID != PlayerColor(0) && playerID != PlayerColor(1))
		throw std::runtime_error("Contextual interface requires the two baseline players");
	callback->waitTillRealize = false;
	human = false;
	const char * episodeValue = std::getenv("EXPLORER_RL_EPISODE");
	episode = episodeValue ? episodeValue : "unspecified";
	if(contextual && contextualEvidenceEnabled())
		explorer_rl::ContextualEvidence::live(episode, townEconomy, armyTransfer, heroRecruitment, armyManagement, adventureDialogs, expandedInterface, ownArmyInformation);
	profile = environmentInteger("EXPLORER_RL_PROFILE", 0, 0, 1) == 1;
	decisionObservation = environmentInteger("EXPLORER_RL_DECISION_OBSERVATION", 1, 0, 1) == 1;
	repeatedMap = environmentInteger("EXPLORER_RL_REPEATED_MAP", 1, 0, 1) == 1;
	tileChanges = environmentInteger("EXPLORER_RL_TILE_CHANGES", 0, 0, 1) == 1;
	stackSizes = environmentInteger("EXPLORER_RL_STACK_SIZE", 0, 0, 1) == 1;
	threatLevels = environmentInteger("EXPLORER_RL_THREAT", 0, 0, 1) == 1;
	heroThreats = environmentInteger("EXPLORER_RL_HERO_THREAT", 0, 0, 1) == 1;
	townThreats = environmentInteger("EXPLORER_RL_TOWN_THREAT", 0, 0, 1) == 1;
	timeoutSeconds = environmentInteger("EXPLORER_RL_TIMEOUT", 30, 0, 300);
	snapshotEvery = environmentInteger("EXPLORER_RL_SNAPSHOT_EVERY", 1, 0, 1000000);
	// EXPLORER_RL_MIRROR_<player>=1: this player is shown the map mirrored left to right (ContextualState::View),
	// so on a mirror-symmetric map the two players see the same world from the same side.
	// EXPLORER_RL_VIEW_<player>=<letters>: instead, any of the eight symmetries of the map's grid. "x" mirrors left to
	// right, "y" top to bottom, then "s" swaps x and y (a square map only); the letters come in that order, each at
	// most once, so "x" is the mirror above and "xys" shows (x, y) at (height - 1 - y, width - 1 - x). The game's rules
	// and the engine's state are unchanged: only the coordinates the policy is shown and names are transformed.
	const bool mirrored = environmentInteger(("EXPLORER_RL_MIRROR_" + std::to_string(playerID.getNum())).c_str(), 0, 0, 1) == 1;
	const char * viewCode = std::getenv(("EXPLORER_RL_VIEW_" + std::to_string(playerID.getNum())).c_str());
	if(mirrored || viewCode)
	{
		if(!contextual)
			throw std::runtime_error("A mirrored or turned map needs the contextual interface");
		if(mirrored && viewCode)
			throw std::runtime_error("Choose EXPLORER_RL_MIRROR_ or EXPLORER_RL_VIEW_ for a player, not both");
		const std::string code = viewCode ? viewCode : "x";
		static const std::vector<std::string> codes = {"x", "y", "xy", "s", "xs", "ys", "xys"};
		if(std::find(codes.begin(), codes.end(), code) == codes.end())
			throw std::runtime_error("EXPLORER_RL_VIEW_ takes x, y, xy, s, xs, ys or xys");
		const auto size = callback->getMapSize();
		contextState.view.width = size.x;
		contextState.view.height = size.y;
		contextState.view.mirrorX = code.find('x') != std::string::npos;
		contextState.view.mirrorY = code.find('y') != std::string::npos;
		contextState.view.swap = code.find('s') != std::string::npos;
		if(contextState.view.swap && size.x != size.y)
			throw std::runtime_error("Swapping x and y needs a square map");
	}
	if(const char * replay = std::getenv("VCMI_EXPERIMENT_REPLAY"); replay && std::string(replay) == "1")
	{
		const char * directory = std::getenv("VCMI_EXPERIMENT_DIR");
		const std::string path = std::string(directory ? directory : "") + "/observations-p" + std::to_string(playerID.getNum()) + ".jsonl";
		observationLedger = directory && *directory ? std::fopen(path.c_str(), "w") : nullptr;
		if(observationLedger)
			ledgerEnabled = true;
		else
			failure = "Cannot create the replay observation ledger " + path; // reported by the worker
	}
	// EXPLORER_RL_BATTLE_RECORD=1: every battle of this seat, both sides, in a side file the policy never reads
	// (BattleRecord.cpp).
	battleRecord = environmentInteger("EXPLORER_RL_BATTLE_RECORD", 0, 0, 1) == 1;
	// EXPLORER_RL_DAY_LINES=1: the record's "day" line at the start of every day, not of days 7, 14 and 28 alone.
	dayLines = environmentInteger("EXPLORER_RL_DAY_LINES", 0, 0, 1) == 1;
	if(battleRecord)
		openBattleRecord();
	// The typed parts of a hosted seat whose table reads them are chosen here, before the seat is registered for
	// captures, as every other switch a view is written with. Chosen when the worker had connected, a view captured
	// before then was JSON and the next typed: two unequal views of one game state, and a seat was sent its first
	// view twice (seen once in 600 loaded walk games; a connection 5 ms late repeats it).
	if(!explorer_rl::ContextualEvidence::replaying() && !inProcessTransport())
		if(const auto * table = hostedCallbacks(playerID.getNum()); table && callbackTableTyped(table))
		{
			const char * typed = std::getenv("HEROES_TYPED_ARMIES");
			if(!(typed && std::string(typed) == "0"))
			{
				typedArmyLists = std::make_unique<explorer_rl::TypedArmyLists>(playerID.getNum());
				typedArmies = true;
				const char * rows = std::getenv("HEROES_TYPED_ROWS");
				typedRows = callbackTableRows(table) && !(rows && std::string(rows) == "0");
			}
		}
	{
		std::lock_guard registry(registryMutex);
		seats.push_back(this);
		setExperimentGameEndGate(&ExplorerRL::gameEndMarked);
	}
	worker = std::thread([this]
	{
		run();
		{
			std::lock_guard lock(stateMutex);
			workerExited = true;
		}
		gateChanged.notify_all();
	});
}

void ExplorerRL::finish()
{
	{
		std::lock_guard lock(stateMutex);
		stopping = true;
	}
	changed.notify_all();
	if(const auto endpoint = std::atomic_load(&policyTransport)) endpoint->close();
	if(worker.joinable())
		worker.join();
	{
		std::lock_guard registry(registryMutex);
		seats.erase(std::remove(seats.begin(), seats.end(), this), seats.end());
		if(seats.empty())
			setExperimentGameEndGate(nullptr);
	}
	{
		std::lock_guard lock(stateMutex);
		if(counts.packs % 8192 != 0)
			writeCaptureCounts(0); // the rest since the last line; the day is not asked of a game that may be gone
		captureCountsPath.clear();
		if(observationLedger)
			std::fclose(observationLedger);
		observationLedger = nullptr;
		if(teacherOutput)
			std::fclose(teacherOutput);
		teacherOutput = nullptr;
		if(battleOutput)
			std::fclose(battleOutput);
		battleOutput = nullptr;
	}
	std::atomic_store(&policyTransport, std::shared_ptr<native_session::PolicyTransport>{});
}

void ExplorerRL::connectPolicy()
{
	if(explorer_rl::ContextualEvidence::replaying())
		return;
	auto endpoint = native_session::claimPolicy(playerID.getNum(), episode);
	if(endpoint && typedArmyLists)
		throw std::runtime_error("A seat given typed parts is bound to an in-process policy");
	if(!endpoint)
	{
		if(const char * mode = std::getenv("EXPLORER_RL_TRANSPORT"); mode && std::string(mode) == "in-process")
			throw std::runtime_error("Missing explicitly requested in-process policy endpoint");
		const std::string portKey = std::getenv("EXPLORER_RL_PLAYERS")
			? "EXPLORER_RL_PORT_" + std::to_string(playerID.getNum()) : "EXPLORER_RL_PORT";
		// EXPLORER_RL_SOCKET_<player>: the policy also listens on a local socket at that path, which is used instead
		const std::string socketKey = "EXPLORER_RL_SOCKET_" + std::to_string(playerID.getNum());
		const char * path = std::getenv("EXPLORER_RL_PLAYERS") ? std::getenv(socketKey.c_str()) : nullptr;
		// EXPLORER_RL_CALLBACKS_<player>: the policy is in this process (a hosted game) and the value is the
		// address, in decimal, of its table of functions (HeroesPolicyCallbacks); no socket is opened
		const std::string tableKey = "EXPLORER_RL_CALLBACKS_" + std::to_string(playerID.getNum());
		const char * table = std::getenv("EXPLORER_RL_PLAYERS") ? std::getenv(tableKey.c_str()) : nullptr;
		if(table && *table)
		{
			char * end = nullptr;
			const auto address = std::strtoull(table, &end, 10);
			if(!address || !end || *end)
				throw std::runtime_error(tableKey + " is not an address");
			const auto * callbacks = reinterpret_cast<const HeroesPolicyCallbacks *>(static_cast<uintptr_t>(address));
			// With the typed parts initGameInterface chose before the first view.
			endpoint = typedArmyLists ? makeCallbackPolicyTransport(callbacks, typedArmyLists->source())
				: makeCallbackPolicyTransport(callbacks);
		}
		else if(path && *path)
			endpoint = makeLocalSocketPolicyTransport(path, timeoutSeconds);
		else
		{
			const int port = environmentInteger(portKey.c_str(), 0, 1, 65535);
			if(port == 0) throw std::runtime_error(portKey + " is required");
			endpoint = makeSocketPolicyTransport(port, timeoutSeconds);
		}
	}
	std::lock_guard lock(stateMutex);
	if(stopping)
	{
		endpoint->close();
		throw std::runtime_error("Stopped while connecting to policy endpoint");
	}
	std::atomic_store(&policyTransport, std::move(endpoint));
}

JsonNode ExplorerRL::message(const std::string & type) const
{
	JsonNode result;
	result["type"].String() = type;
	result["protocol_version"].Integer() = expandedInterface ? 10 : adventureDialogs ? 9 : armyManagement ? 8 : heroRecruitment ? 7 : armyTransfer ? 6 : townEconomy ? 5 : contextual ? 4 : 3;
	result["player"].Integer() = playerID.getNum();
	result["episode"].String() = episode;
	return result;
}

bool ExplorerRL::buildAndSend(const std::function<JsonNode()> & build)
{
	ExperimentEventGuard event(evidenceActor.c_str(), "send");
	// gameOver writes the terminal under sendMutex on the network thread. A
	// message's events are taken and written under the same lock, so the
	// terminal either follows this message or this message is never built and
	// the terminal takes its events: the stream stays gap-free, terminal last.
	std::lock_guard lock(sendMutex);
	{
		std::lock_guard stateLock(stateMutex);
		if(terminal || stopping)
			return false;
	}
	writeMessage(build());
	return true;
}

void ExplorerRL::writeMessage(const JsonNode & message)
{
	if(auto * evidence = explorer_rl::ContextualEvidence::current())
	{
		evidence->message(playerID.getNum(), message);
		if(explorer_rl::ContextualEvidence::replaying())
			return;
	}
	const auto endpoint = std::atomic_load(&policyTransport);
	if(!endpoint) throw std::runtime_error("Policy transport is not connected");
	const auto metrics = endpoint->send(message);
	lastEncodeMicros = metrics.encodeMicros;
	lastSendMicros = metrics.sendMicros;
	lastMessageBytes = metrics.wireBytes;
	sentMessages.fetch_add(1, std::memory_order_relaxed);
	sentBytes.fetch_add(static_cast<uint64_t>(std::max<int64_t>(0, metrics.wireBytes)), std::memory_order_relaxed);
}

JsonNode ExplorerRL::receiveMessage()
{
	if(explorer_rl::ContextualEvidence::replaying())
		return explorer_rl::ContextualEvidence::current()->replayResponse(playerID.getNum());
	const auto endpoint = std::atomic_load(&policyTransport);
	if(!endpoint) throw std::runtime_error("Policy transport is not connected");
	// The answer is held while a request of either seat is in flight (settleRequests).
	auto response = endpoint->receiveHeld(timeoutSeconds == 0 ? native_session::Deadline::max()
		: std::chrono::steady_clock::now() + std::chrono::seconds(timeoutSeconds),
		{[] { return requestsInFlight.load() != 0; }, [this] { settleRequests(); }});
	ExperimentEventGuard event(evidenceActor.c_str(), "receive");
	if(auto * evidence = explorer_rl::ContextualEvidence::current())
		evidence->response(playerID.getNum(), response);
	receivedMessages.fetch_add(1, std::memory_order_relaxed);
	return response;
}

void ExplorerRL::rest(uint64_t round)
{
	if(restRound != round)
	{
		restRound = round;
		gateChanged.notify_all();
	}
}

void ExplorerRL::wakeSeats(bool flightWaitersOnly)
{
	std::lock_guard registry(registryMutex);
	for(auto * seat : seats)
	{
		if(flightWaitersOnly && !seat->awaitsFlight.load())
			continue;
		{ std::lock_guard lock(seat->stateMutex); } // its worker is before its reading or already waiting
		seat->changed.notify_all();
	}
}

void ExplorerRL::gameEndMarked()
{
	if(explorer_rl::ContextualEvidence::replaying())
		return;
	const auto start = std::chrono::steady_clock::now();
	// Set before the round is raised: a worker that reads the new round then reads this as set.
	gameEnding.store(true);
	const auto round = endRound.fetch_add(1) + 1;
	wakeSeats(false);
	const auto deadline = start + std::chrono::seconds(2);
	bool rested = false;
	while(!rested)
	{
		rested = true;
		{
			std::lock_guard registry(registryMutex);
			for(auto * seat : seats)
			{
				std::lock_guard lock(seat->stateMutex);
				rested = rested && (seat->workerExited || seat->stopping || seat->terminal || !seat->failure.empty() || seat->restRound >= round);
			}
		}
		if(rested)
			break;
		if(std::chrono::steady_clock::now() > deadline)
		{
			// The end is applied all the same; its place in a seat's record is then the threads' to decide.
			logAi->warn("ExplorerRL: a seat was not at rest when the end of the game was applied");
			break;
		}
		std::unique_lock lock(gateMutex);
		gateChanged.wait_for(lock, std::chrono::microseconds(200));
	}
	// Counted with the first seat's counters: the marks are the game's, not a seat's.
	std::lock_guard registry(registryMutex);
	if(!seats.empty())
	{
		auto & seat = *seats.front();
		std::lock_guard lock(seat.stateMutex);
		++seat.counts.endMarks;
		seat.counts.endGateMicros += static_cast<uint64_t>(microsecondsSince(start));
		seat.counts.endGateUnrested += rested ? 0 : 1;
	}
}

void ExplorerRL::settleRequests()
{
	if(requestsInFlight.load() == 0)
		return;
	const auto start = std::chrono::steady_clock::now();
	const auto deadline = start + std::chrono::seconds(timeoutSeconds > 0 ? timeoutSeconds : 120);
	struct Waiting
	{
		std::atomic<bool> & flag;
		~Waiting() { flag.store(false); }
	} waiting{awaitsFlight};
	std::unique_lock lock(stateMutex);
	while(true)
	{
		const auto round = endRound.load();
		if(!failure.empty())
			throw std::runtime_error(failure);
		// The flag is set before the count is read: the thread that lowers the count to nothing then finds the flag
		// and wakes this one, or this one finds the count lowered.
		awaitsFlight.store(true);
		// A game that ended meanwhile releases the answer when its last record is written: the seat then knows of
		// the end whichever thread runs first.
		if(stopping || (terminal ? terminalWritten : requestsInFlight.load() == 0) || explorer_rl::ContextualEvidence::cancelled())
		{
			++counts.heldAnswers;
			counts.heldMicros += static_cast<uint64_t>(microsecondsSince(start));
			return;
		}
		if(std::chrono::steady_clock::now() > deadline)
			throw std::runtime_error("The server did not acknowledge a request before an answer was due");
		rest(round);
		changed.wait_for(lock, std::chrono::milliseconds(20));
	}
}

bool ExplorerRL::ended()
{
	if(explorer_rl::ContextualEvidence::cancelled())
		return true;
	std::lock_guard lock(stateMutex);
	if(!failure.empty())
		throw std::runtime_error(failure);
	return stopping || terminal;
}

void ExplorerRL::run() noexcept
{
	try
	{
		connectPolicy();
		auto ready = message("ready");
		if(contextual)
		{
			ready["interface"].String() = expandedInterface ? "adventure-capabilities-v1" : adventureDialogs ? "adventure-dialogs-v1" : armyManagement ? "adventure-army-management-v1" : heroRecruitment ? "adventure-heroes-v1" : armyTransfer ? "adventure-armies-v1" : townEconomy ? "adventure-town-v1" : "adventure-windows-v1";
			ready["history_schema"].String() = expandedInterface ? "heroes-player-history-v8" : adventureDialogs ? "heroes-player-history-v7" : armyManagement ? "heroes-player-history-v6" : heroRecruitment ? "heroes-player-history-v5" : armyTransfer ? "heroes-player-history-v4" : townEconomy ? "heroes-player-history-v3" : "heroes-player-history-v2";
			ready["action_schema"].String() = expandedInterface ? "heroes-context-actions-v8" : adventureDialogs ? "heroes-context-actions-v7" : armyManagement ? "heroes-context-actions-v6" : heroRecruitment ? "heroes-context-actions-v5" : armyTransfer ? "heroes-context-actions-v4" : townEconomy ? "heroes-context-actions-v3" : "heroes-context-actions-v2";
			if(ownArmyInformation)
				ready["army_information"].String() = explorer_rl::ContextualEvidence::OWN_ARMY_INFORMATION;
		}
		else
		{
			ready["adventure_actions"].Integer() = 9;
			ready["action_mask_semantics"].String() = "player-visible primitive attempts; server validates movement";
			ready["battle_ai"].String() = getBattleAIName();
			// Ordered player-visible changes between decisions; see VisibleState.h.
			ready["observation_events"].String() = "visible_update-v2";
			ready["profiling"].Bool() = profile;
			ready["snapshot_every"].Integer() = snapshotEvery;
			{
				const auto gameLock = readGameState();
				const auto size = callback->getMapSize();
				ready["map_size"] = positionJson({size.x, size.y, size.z}); // public map dimensions
			}
		}
		if(!buildAndSend([&ready] { return ready; }))
			return;
		while(true)
		{
			QueryID query;
			{
				std::unique_lock lock(stateMutex);
				while(true)
				{
					const auto round = endRound.load();
					if(stopping || terminal || !failure.empty() || !decisions.empty() || !turns.empty() || (expandedInterface && contextState.capabilityDialog))
						break;
					rest(round);
					changed.wait(lock);
				}
				if(stopping || terminal)
					return;
				if(!failure.empty())
					throw std::runtime_error(failure);
				if(!decisions.empty())
				{
					auto decision = std::move(decisions.front());
					decisions.pop_front();
					lock.unlock();
					handleDecision(std::move(decision));
					continue;
				}
				if(expandedInterface && contextState.capabilityDialog && turns.empty())
				{
					lock.unlock();
					runContextualTurn(QueryID(-1), true);
					continue;
				}
				query = turns.front();
				turns.pop_front();
			}
			if(contextual)
				runContextualTurn(query);
			else
				runTurn(query);
		}
	}
	catch(const std::exception & error)
	{
		if(explorer_rl::ContextualEvidence::cancelled())
			return;
		// Explicit native-session truncation closes the channel before joining
		// the client network thread. It is not a failed game or a scored loss.
		if(dynamic_cast<const native_session::PolicyTransportCancelled *>(&error))
			return;
		const auto endpoint = std::atomic_load(&policyTransport);
		bool report;
		{
			std::lock_guard lock(stateMutex);
			// A genuine error must survive a concurrent native-session close.
			// Only the typed, failure-free channel cancellation above is benign.
			report = !terminal && (!stopping || (endpoint && endpoint->cancelled()));
			if(report)
				failure = error.what();
		}
		if(!report)
			return; // A simultaneous natural terminal must finish its socket write.
		logAi->error("ExplorerRL: %s", error.what());
		try
		{
			buildAndSend([this, &error]
			{
				if(contextual)
				{
					// Preserve the known failure prefix, including an actually sent
					// command without a result. Never invent completion or recapture
					// state after an unsupported interaction.
					auto pending = takeContextualRecords();
					if(!pending["records"].Vector().empty())
						writeMessage(pending);
				}
				auto result = message("error");
				result["message"].String() = error.what();
				return result;
			});
		}
		catch(...) {}
		// The error record is diagnostic; the client's failure exit is what
		// makes an unattended run end as a technical failure.
		reportExperimentFailure(std::string("ExplorerRL: ") + error.what());
		if(const auto endpoint = std::atomic_load(&policyTransport)) endpoint->close();
	}
}

void ExplorerRL::yourTurn(QueryID queryID)
{
	{
		std::lock_guard lock(stateMutex);
		turns.push_back(queryID);
	}
	changed.notify_all();
}

void ExplorerRL::requestSent(const CPackForServer *, int requestID)
{
	if(!explorer_rl::ContextualEvidence::replaying())
	{
		std::lock_guard flight(flightMutex);
		if(!earlyAcknowledgements.erase(requestID) && flightRequests.insert(requestID).second)
			requestsInFlight.fetch_add(1);
	}
	if(std::this_thread::get_id() == worker.get_id())
	{
		std::unique_lock lock(stateMutex, std::defer_lock);
		if(!contextualIssueLockHeld)
			lock.lock();
		pendingRequest = requestID;
		if(contextual && contextState.issueArmed && contextState.executing && contextState.decision)
		{
			const auto command = contextState.commands++;
			contextState.requests.emplace(requestID, explorer_rl::ContextualState::Request{*contextState.decision, command});
			auto record = contextState.record("issued", callback->getDate(Date::DAY));
			record["decision_id"].Integer() = *contextState.decision;
			record["command_index"].Integer() = command;
			contextState.records.push_back(std::move(record));
			contextState.issueArmed = false;
		}
	}
}

void ExplorerRL::acknowledgeRequest(PackageApplied * pack)
{
	std::lock_guard lock(stateMutex);
	// BattleAI uses the same callback. Parent moves and nested dialogs
	// have separate IDs; responses may precede requestSent returning.
	acknowledgements[pack->requestID] = pack->result;
	if(contextual)
	{
		const auto found = contextState.requests.find(pack->requestID);
		if(found != contextState.requests.end())
		{
			if(contextState.decision == found->second.decision && !terminal)
			{
				auto record = contextState.record("acknowledged", callback->getDate(Date::DAY));
				record["decision_id"].Integer() = found->second.decision;
				record["command_index"].Integer() = found->second.command;
				record["accepted"].Bool() = pack->result;
				contextState.records.push_back(std::move(record));
			}
			contextState.requests.erase(found);
		}
	}
}

void ExplorerRL::requestRealized(PackageApplied * pack)
{
	bool withResult = false;
	if(contextual)
	{
		std::lock_guard lock(stateMutex);
		const auto found = contextState.requests.find(pack->requestID);
		withResult = contextState.resultAtAcknowledgement && found != contextState.requests.end()
			&& found->second.decision == contextState.resultAtAcknowledgement->decision;
	}
	try
	{
		if(withResult)
			acknowledgeWithResult(pack->requestID, pack->result);
		else
			acknowledgeRequest(pack);
	}
	catch(const std::exception & error)
	{
		// The applying thread reports a failure as its other callbacks do; the worker then finds it.
		{
			std::lock_guard lock(stateMutex);
			acknowledgements[pack->requestID] = pack->result;
			if(failure.empty())
				failure = std::string("ExplorerRL acknowledged result failed: ") + error.what();
		}
		logAi->error("ExplorerRL acknowledged result failed: %s", error.what());
	}
	// The acknowledgement's records are written: the request is in flight no longer. The count is lowered before
	// this seat's worker hears of the acknowledgement, for which it may wait as well.
	bool landed = false;
	if(!explorer_rl::ContextualEvidence::replaying())
	{
		std::lock_guard flight(flightMutex);
		if(flightRequests.erase(pack->requestID))
			landed = requestsInFlight.fetch_sub(1) == 1;
		else
			earlyAcknowledgements.insert(pack->requestID);
	}
	if(landed)
		gameEnding.store(false); // what ended has been applied, with all that this request caused
	changed.notify_all();
	if(landed)
		wakeSeats(true);
}

void ExplorerRL::playerBlocked(int reason, bool start)
{
	if(reason == PlayerBlocked::EXPERIMENT_GAME_END)
		return; // the server's mark of a game's end blocks nothing; the applying thread met it in gameEndMarked
	{
		std::lock_guard lock(stateMutex);
		if(reason == PlayerBlocked::ONGOING_MOVEMENT)
			moving = start;
		else if(reason == PlayerBlocked::UPCOMING_BATTLE && start)
			inBattle = true;
	}
	changed.notify_all();
}

void ExplorerRL::battleStart(const BattleID & battleID, const CCreatureSet * army1, const CCreatureSet * army2, int3 tile,
	const CGHeroInstance * hero1, const CGHeroInstance * hero2, BattleSide side, bool replayAllowed)
{
	// The opponent kind is shown to a player entering its own battle.
	const bool left = side == BattleSide::LEFT_SIDE;
	const auto * opposingHero = left ? hero2 : hero1;
	const auto * opposingArmy = left ? army2 : army1;
	JsonNode event;
	event["kind"].String() = "battle_start";
	event["side"].String() = left ? "attacker" : "defender";
	// As SideInBattle::init assigns the neutral color: unowned armies and creature generators' guards.
	const auto * object = dynamic_cast<const CGObjectInstance *>(opposingArmy);
	const bool unowned = object && (!object->getOwner().isValidPlayer() || object->ID == Obj::CREATURE_GENERATOR1
		|| object->ID == Obj::CREATURE_GENERATOR2 || object->ID == Obj::CREATURE_GENERATOR3 || object->ID == Obj::CREATURE_GENERATOR4);
	event["opponent"].String() = explorer_rl::opponentKind(opposingHero != nullptr,
		dynamic_cast<const CGTownInstance *>(opposingArmy) != nullptr, unowned);
	if(contextual)
	{
		event.Struct().erase("opponent");
		contextualEvent(event);
	}
	{
		std::lock_guard lock(stateMutex);
		battleSide = side;
		battleWon.reset();
		if(!contextual)
			events.push_back(std::move(event));
	}
	recordBattleStart(battleID, army1, army2, tile, hero1, hero2, side); // nothing without EXPLORER_RL_BATTLE_RECORD=1
	if(!explorer_rl::ContextualEvidence::replaying())
		CAdventureAI::battleStart(battleID, army1, army2, tile, hero1, hero2, side, replayAllowed);
}

void ExplorerRL::battleEnd(const BattleID & battleID, const BattleResult * result, QueryID queryID)
{
	{
		std::lock_guard lock(stateMutex);
		if(result && battleSide && (result->winner == BattleSide::ATTACKER || result->winner == BattleSide::DEFENDER))
			battleWon = result->winner == *battleSide;
	}
	recordBattleEnd(battleID, result); // nothing without EXPLORER_RL_BATTLE_RECORD=1
	if(!explorer_rl::ContextualEvidence::replaying())
		CAdventureAI::battleEnd(battleID, result, queryID);
}

void ExplorerRL::battleEnded()
{
	{
		std::lock_guard lock(stateMutex);
		inBattle = false;
		++completedBattles;
		JsonNode event;
		event["kind"].String() = "battle_complete";
		if(battleWon)
			event["won"].Bool() = *battleWon;
		else
			event["won"] = JsonNode();
		battleSide.reset();
		battleWon.reset();
		if(contextual)
		{
			const auto day = callback->getDate(Date::DAY);
			if(!contextState.executing)
				contextState.supersede(day, "visible_event");
			++contextState.interactions;
			auto record = contextState.record("event", day);
			record["event"] = std::move(event);
			contextState.records.push_back(std::move(record));
		}
		else
			events.push_back(std::move(event));
	}
	changed.notify_all();
}

void ExplorerRL::heroVisit(const CGHeroInstance * hero, const CGObjectInstance * object, bool start)
{
	if(!start || !hero || !object || hero->getOwner() != playerID)
		return;
	if(contextual)
	{
		JsonNode event;
		event["kind"].String() = "visit";
		{
			std::lock_guard lock(stateMutex);
			event["subject"].String() = contextState.handle(object->id.getNum());
		}
		event["object_kind"].Integer() = object->ID.getNum();
		event["object_subtype"].Integer() = object->subID.getNum();
		event["owner"].String() = object->getOwner() == playerID ? "self" : object->getOwner().isValidPlayer() ? "opponent" : "neutral";
		contextualEvent(std::move(event));
		return;
	}
	// This event is explicitly delivered for our hero's own interaction.
	JsonNode event;
	event["kind"].String() = "visit";
	event["object_id"].Integer() = object->id.getNum();
	event["object_type"].Integer() = object->ID.getNum();
	event["object_subtype"].Integer() = object->subID.getNum();
	event["owner"].Integer() = object->getOwner().getNum();
	std::lock_guard lock(stateMutex);
	events.push_back(std::move(event));
}

JsonNode ExplorerRL::takeEvents()
{
	std::lock_guard lock(stateMutex);
	JsonNode result;
	result.Vector() = std::move(events);
	events.clear();
	return result;
}

ExplorerRL::GameStateRead ExplorerRL::readGameState() const
{
	return GameStateRead(evidenceActor.c_str());
}

void ExplorerRL::noteVisibleChanges()
{
	if(contextual)
	{
		captureContextual();
		return;
	}
	// Callers guarantee a stable state: the worker holds readGameState(), and
	// network callbacks run on the single thread that applies packets.
	const int day = callback->getDate(Date::DAY);
	// Before the first day nobody has acted, so nothing observable can be
	// missed; the first capture of day one reports the whole initial view.
	if(day < 1)
		return;
	const auto start = std::chrono::steady_clock::now();
	auto snapshot = explorer_rl::captureVisible(explorer_rl::CallbackWorld{*callback, playerID, callback->getMapSize()});
	const auto position = experimentPackPosition();
	const uint64_t digest = ledgerEnabled ? explorer_rl::snapshotDigest(snapshot) : 0;
	std::lock_guard lock(stateMutex);
	const auto change = visibleTracker.update(std::move(snapshot));
	++visibleCaptures;
	visibleCaptureMicros += microsecondsSince(start);
	lastCapture = Capture{position.index, position.type, digest};
	if(change.empty())
		return;
	if(observationLedger)
		std::fprintf(observationLedger, "{\"kind\":\"capture\",\"sequence\":%lld,\"pack\":%llu,\"pack_type\":%u,\"digest\":\"%016llx\"}\n",
			static_cast<long long>(visibleSequence), static_cast<unsigned long long>(position.index),
			static_cast<unsigned>(position.type), static_cast<unsigned long long>(digest));
	events.push_back(visibleChangeJson(change, visibleSequence++, day));
}

void ExplorerRL::noteLedgerMessage(const char * type)
{
	std::lock_guard lock(stateMutex);
	if(!observationLedger || !lastCapture)
		return;
	std::fprintf(observationLedger, "{\"kind\":\"message\",\"type\":\"%s\",\"index\":%lld,\"pack\":%llu,\"pack_type\":%u,\"digest\":\"%016llx\"}\n",
		type, static_cast<long long>(ledgerMessages++), static_cast<unsigned long long>(lastCapture->pack),
		static_cast<unsigned>(lastCapture->packType), static_cast<unsigned long long>(lastCapture->digest));
	// Before the message is sent: whatever a policy received has its engine
	// evidence on disk, even if the environment then stops the engine.
	std::fflush(observationLedger);
}

void ExplorerRL::visibleChangeTrigger() noexcept
{
	try
	{
		bool finalContextual = false;
		{
			std::lock_guard lock(stateMutex);
			if(stopping || (terminal && !contextual) || !failure.empty())
				return;
			finalContextual = contextual && terminal;
		}
		if(finalContextual)
		{
			// Finalization belongs to the external process/stream verifier. Keep
			// later permitted final packs, without manufacturing another decision.
			std::lock_guard sendLock(sendMutex);
			captureContextual();
			auto envelope = takeContextualRecords();
			if(!envelope["records"].Vector().empty())
				writeMessage(envelope);
			return;
		}
		noteVisibleChanges();
	}
	catch(const std::exception & error)
	{
		bool finalFailure;
		{
			std::lock_guard lock(stateMutex);
			if(failure.empty())
				failure = std::string("Visible change capture failed: ") + error.what();
			finalFailure = terminal;
		}
		changed.notify_all();
		if(finalFailure)
			reportExperimentFailure("ExplorerRL final visible capture failed");
	}
}

JsonNode ExplorerRL::takeProfile()
{
	JsonNode result;
	if(!profile)
		return result;
	result["previous_message_encode_us"].Integer() = lastEncodeMicros;
	result["previous_message_send_us"].Integer() = lastSendMicros;
	result["previous_message_bytes"].Integer() = lastMessageBytes;
	std::lock_guard lock(stateMutex);
	result["visible_captures"].Integer() = visibleCaptures;
	result["visible_capture_us"].Integer() = visibleCaptureMicros;
	visibleCaptures = 0;
	visibleCaptureMicros = 0;
	return result;
}

bool ExplorerRL::executeRequest(const std::function<void()> & request, bool waitForAdventure, int64_t policyActionID,
	bool * issued, const std::function<bool()> & beforeIssue)
{
	{
		std::lock_guard lock(stateMutex);
		pendingRequest = -1;
		if(waitForAdventure)
			acknowledgements.clear();
	}
	{
		const auto gameLock = readGameState();
		if(policyActionID >= 0)
		{
			// The consumption watermark is committed where no pack can be applied. The pack that ends this
			// player's game was either applied already, and the action is never issued, or is applied after
			// the request has left. gameOver runs only after that pack is applied and reads the watermark,
			// so it names exactly the actions issued before the end. Contextual
			// requests also serialize visible events with the actual native send.
			const bool playing = callback->getPlayerStatus(playerID, false) == EPlayerStatus::INGAME;
			std::unique_lock lock(stateMutex);
			if(!failure.empty())
				throw std::runtime_error(failure);
			if(!playing || stopping || terminal)
				return false;
			if(contextual)
			{
				if(contextState.decision != policyActionID)
					return false;
				if(contextState.routeInteractions && *contextState.routeInteractions != contextState.interactions)
				{
					contextState.issueArmed = false;
					return false;
				}
				if(beforeIssue && !beforeIssue())
					return false;
				submittedActionID = policyActionID;
				// Serialize the actual send and its requestSent notification with
				// visible events. A notice already queued cannot be followed by a
				// further route command. The synchronous notification uses this lock.
				contextualIssueLockHeld = true;
				try { request(); }
				catch(...) { contextualIssueLockHeld = false; throw; }
				contextualIssueLockHeld = false;
			}
			else
			{
				submittedActionID = policyActionID;
				lock.unlock();
				request();
			}
		}
		else
			request();
	}
	if(issued)
		*issued = true;
	std::unique_lock lock(stateMutex);
	if(!captureCountsPath.empty())
		++counts.requests;
	// Keep this local: a nested dialog answer has its own request identifier.
	const int requestID = pendingRequest;
	if(requestID < 0)
		throw std::runtime_error("Engine did not send the requested action");
	const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeoutSeconds);
	struct FlightWait
	{
		std::atomic<bool> & flag;
		~FlightWait() { flag.store(false); }
	} flightWait{awaitsFlight};
	while(true)
	{
		const auto round = endRound.load(); // before gameEnding is read: see gameEndMarked
		if(!failure.empty())
			throw std::runtime_error(failure);
		if(stopping || terminal)
			return false;
		// A battle can require a dialog response before movement can complete.
		// Never wait for parent movement/battle completion when answering it.
		if(!decisions.empty())
		{
			auto decision = std::move(decisions.front());
			decisions.pop_front();
			lock.unlock();
			handleDecision(std::move(decision));
			lock.lock();
			continue;
		}
		const auto acknowledged = acknowledgements.find(requestID);
		// A battle is over for the worker when nothing either seat requested is in flight, so that all the battle
		// caused is applied, or at the mark of the game's end (the note at requestsInFlight). The flag is set before
		// the count is read: the thread that lowers the count to nothing then finds the flag and wakes this one,
		// or this one finds the count lowered.
		bool battleOver = !inBattle;
		if(battleOver && acknowledged != acknowledgements.end() && !gameEnding.load())
		{
			awaitsFlight.store(true);
			battleOver = requestsInFlight.load() == 0;
		}
		if(acknowledged != acknowledgements.end() && (!waitForAdventure || (!moving && battleOver)
			|| (armyManagement && contextState.ownHeroExchange && !contextState.ownHeroExchange->installed && battleOver)
			|| (adventureDialogs && contextState.adventureDialog && !contextState.adventureDialog->installed && battleOver)
			|| (expandedInterface && contextState.capabilityDialog && !contextState.capabilityDialog->installed)))
		{
			const bool accepted = acknowledged->second;
			acknowledgements.erase(acknowledged);
			return accepted;
		}
		rest(round);
		if(timeoutSeconds == 0)
		{
			changed.wait(lock);
			continue;
		}
		if(changed.wait_until(lock, deadline) == std::cv_status::timeout)
		{
			// Native routing diagnostics stay in the private engine log, never in
			// the policy observation or the public failure message.
			std::string received;
			for(const auto & [id, accepted] : acknowledgements)
				received += (received.empty() ? "" : ",") + std::to_string(id) + (accepted ? ":1" : ":0");
			logAi->error("ExplorerRL request timeout state: request=%d pending=%d acknowledgements=[%s] "
				"waitForAdventure=%d moving=%d inBattle=%d armyManagement=%d exchange=%d exchangeInstalled=%d "
				"adventureDialog=%d adventureInstalled=%d capabilityDialog=%d capabilityInstalled=%d",
				requestID, pendingRequest, received, waitForAdventure, moving, inBattle, armyManagement,
				bool(contextState.ownHeroExchange), contextState.ownHeroExchange && contextState.ownHeroExchange->installed,
				bool(contextState.adventureDialog), contextState.adventureDialog && contextState.adventureDialog->installed,
				bool(contextState.capabilityDialog), contextState.capabilityDialog && contextState.capabilityDialog->installed);
			throw std::runtime_error("Engine request or battle completion timed out");
		}
	}
}

JsonNode ExplorerRL::playerState()
{
	// Callers hold readGameState() on the worker; see noteVisibleChanges().
	JsonNode result;
	result["day"].Integer() = callback->getDate(Date::DAY);
	const auto heroes = callback->getHeroesInfo();
	result["own_heroes"].Integer() = heroes.size();
	result["own_towns"].Integer() = callback->getTownsInfo().size();
	std::vector<int3> towns;
	for(const auto * town : callback->getTownsInfo())
		if(town->getOwner() == playerID)
			towns.push_back(town->visitablePos());
	std::sort(towns.begin(), towns.end(), [](const int3 & a, const int3 & b) { return std::tie(a.x, a.y, a.z) < std::tie(b.x, b.y, b.z); });
	auto & townPositions = result["towns"].Vector();
	townPositions.clear();
	for(const auto & town : towns)
		townPositions.push_back(positionJson({town.x, town.y, town.z}));
	int mines = 0;
	for(const auto * object : callback->getMyObjects())
		if(object->getOwner() == playerID && object->ID == Obj::MINE)
			++mines;
	result["own_mines"].Integer() = mines;
	for(int resource = 0; resource < GameConstants::RESOURCE_QUANTITY; ++resource)
		result["resources"].Vector().emplace_back(callback->getResourceAmount(GameResID(resource)));
	result["hero_id"].Integer() = -1;
	result["army"].Vector().clear();
	result["movement"].Integer() = 0;
	result["movement_max"].Integer() = 0;
	result["x"] = JsonNode();
	result["y"] = JsonNode();
	result["z"] = JsonNode();
	for(const auto * hero : heroes)
	{
		if(hero->getOwner() != playerID)
			continue;
		result["hero_id"].Integer() = hero->id.getNum();
		const auto position = hero->visitablePos();
		result["x"].Integer() = position.x;
		result["y"].Integer() = position.y;
		result["z"].Integer() = position.z;
		result["movement"].Integer() = hero->movementPointsRemaining();
		result["movement_max"].Integer() = hero->movementPointsLimit();
		for(const auto & [slot, stack] : hero->Slots())
		{
			JsonNode entry;
			entry["slot"].Integer() = slot.getNum();
			entry["creature"].Integer() = stack->getCreatureID().getNum();
			entry["count"].Integer() = stack->getCount();
			result["army"].Vector().push_back(std::move(entry));
		}
		break;
	}
	{
		// Every pack is captured as it is applied, so the latest capture
		// describes this state.
		std::lock_guard lock(stateMutex);
		result["visible_tiles"].Integer() = visibleTracker.visibleTiles();
		result["completed_battles"].Integer() = completedBattles;
	}
	return result;
}

JsonNode ExplorerRL::observation(std::array<bool, 9> & mask, ObjectInstanceID & heroID, int3 & position)
{
	// Callers hold readGameState(); see noteVisibleChanges().
	auto heroes = callback->getHeroesInfo();
	heroes.erase(std::remove_if(heroes.begin(), heroes.end(), [this](const auto * hero) { return hero->getOwner() != playerID; }), heroes.end());
	if(heroes.size() > 1)
		throw std::runtime_error("ExplorerRL scenario supports at most one owned hero");
	const auto * hero = heroes.empty() ? nullptr : heroes.front();
	heroID = hero ? hero->id : ObjectInstanceID(-1);
	position = hero ? hero->visitablePos() : int3(-1, -1, -1);
	const auto size = callback->getMapSize();
	auto result = message("observation");
	result["action_id"].Integer() = actionID;
	result["day"].Integer() = callback->getDate(Date::DAY);
	result["hero_id"].Integer() = heroID.getNum();
	if(hero)
	{
		result["x"].Integer() = position.x;
		result["y"].Integer() = position.y;
		result["z"].Integer() = position.z;
	}
	else
	{
		result["x"] = JsonNode();
		result["y"] = JsonNode();
		result["z"] = JsonNode();
	}
	result["width"].Integer() = size.x;
	result["height"].Integer() = size.y;
	result["levels"].Integer() = size.z;
	result["movement"].Integer() = hero ? hero->movementPointsRemaining() : 0;
	result["movement_max"].Integer() = hero ? hero->movementPointsLimit() : 0;
	// The tile list repeats what the events already established, so the
	// adapter can verify its fold. It may be sent periodically: events never are.
	const bool snapshot = snapshotEvery > 0 && observations++ % snapshotEvery == 0;
	auto & tiles = result["tiles"].Vector();
	for(int z = 0; snapshot && z < size.z; ++z)
		for(int y = 0; y < size.y; ++y)
			for(int x = 0; x < size.x; ++x)
			{
				const int3 location(x, y, z);
				if(!callback->isVisible(location))
					continue;
				const auto * tile = callback->getTile(location, false);
				if(!tile)
					continue;
				JsonNode item;
				item["x"].Integer() = x;
				item["y"].Integer() = y;
				item["z"].Integer() = z;
				const auto facts = explorer_rl::visibleTileFacts(*callback, *tile);
				item["terrain"].Integer() = facts.terrain;
				item["blocked"].Bool() = facts.blocked;
				item["visitable"].Bool() = facts.visitable;
				auto & objects = item["objects"].Vector();
				for(const auto objectID : tile->visitableObjects)
				{
					const auto * object = explorer_rl::playerVisibleObject(*callback, objectID);
					if(!object)
						continue;
					JsonNode entry;
					entry["id"].Integer() = object->id.getNum();
					entry["type"].Integer() = object->ID.getNum();
					entry["subtype"].Integer() = object->subID.getNum();
					entry["owner"].Integer() = object->getOwner().getNum();
					objects.push_back(std::move(entry));
				}
				tiles.push_back(std::move(item));
			}
	if(!snapshot)
		result.Struct().erase("tiles");
	mask.fill(false);
	mask[8] = true;
	const auto * source = hero ? callback->getTile(position, false) : nullptr;
	for(size_t i = 0; i < DIRECTIONS.size(); ++i)
	{
		const int3 destination(position.x + DIRECTIONS[i][0], position.y + DIRECTIONS[i][1], position.z);
		if(!hero || hero->movementPointsRemaining() <= 0 || !callback->isInTheMap(destination))
			continue;
		// Never query a hidden tile to construct an action mask. An unobserved
		// neighbor remains a possible attempt and the server judges validity.
		if(!callback->isVisible(destination))
		{
			mask[i] = true;
			continue;
		}
		const auto * target = callback->getTile(destination, false);
		if(!target || !source)
			continue;
		const auto facts = explorer_rl::visibleTileFacts(*callback, *target);
		mask[i] = target->entrableTerrain(source) && (!facts.blocked || facts.visitable);
	}
	for(bool allowed : mask)
		result["action_mask"].Vector().emplace_back(allowed);
	return result;
}

void ExplorerRL::runTurn(QueryID queryID)
{
	// VCMI uses -1 for a normal initial turn without a pending query.
	// Like its built-in AI, acknowledge only a real query identifier.
	if(queryID != QueryID(-1) && !executeRequest([this, queryID] { callback->selectionMade(0, queryID); }))
	{
		if(!ended())
			throw std::runtime_error("Engine rejected turn acknowledgement");
		return;
	}
	while(!ended())
	{
		std::array<bool, 9> mask;
		ObjectInstanceID heroID;
		int3 position;
		const bool sent = buildAndSend([&]
		{
			const auto buildStart = std::chrono::steady_clock::now();
			JsonNode state;
			{
				// No packet can be applied while this lock is held, so the events
				// end exactly at the state described by this decision snapshot.
				// A pack applied just before it may not have reached packApplied
				// yet, so this capture is required, not redundant.
				const auto gameLock = readGameState();
				noteVisibleChanges();
				state = observation(mask, heroID, position);
				state["state"] = playerState();
				state["events"] = takeEvents();
				noteLedgerMessage("observation");
			}
			if(profile)
			{
				state["perf"] = takeProfile();
				state["perf"]["build_us"].Integer() = microsecondsSince(buildStart);
			}
			return state;
		});
		if(!sent)
			return;
		const auto response = receiveMessage();
		if(ended())
			return;
		if(response["action_id"].getType() != JsonNode::JsonType::DATA_INTEGER || response["action_id"].Integer() != actionID || response["action"].getType() != JsonNode::JsonType::DATA_INTEGER)
			throw std::runtime_error("Policy response must contain matching action_id and integer action");
		const auto action = response["action"].Integer();
		if(action < 0 || action >= static_cast<int64_t>(mask.size()) || !mask[action])
			throw std::runtime_error("Policy selected a masked or unsupported action");
		JsonNode before;
		{
			const auto gameLock = readGameState();
			before = playerState();
		}
		const auto requestStart = std::chrono::steady_clock::now();
		bool issued = false;
		const bool accepted = executeRequest([this, action, heroID, position] {
			if(action == 8)
			{
				callback->endTurn();
				return;
			}
			const auto * hero = callback->getHero(heroID);
			if(!hero || hero->getOwner() != playerID || hero->visitablePos() != position)
				throw std::runtime_error("Hero changed before its primitive action");
			const int3 destination(position.x + DIRECTIONS[action][0], position.y + DIRECTIONS[action][1], position.z);
			callback->moveHero(hero, hero->convertFromVisitablePos(destination), false);
		}, true, actionID, &issued);
		// An action the game ended before is never issued; the terminal's watermark then excludes it.
		if(!issued || ended())
			return;
		const auto requestMicros = microsecondsSince(requestStart);
		const bool resultSent = buildAndSend([&]
		{
			auto result = message("action_result");
			result["action_id"].Integer() = actionID;
			result["action"].Integer() = action;
			result["accepted"].Bool() = accepted;
			result["before"] = before;
			{
				const auto gameLock = readGameState();
				noteVisibleChanges();
				result["after"] = playerState();
				result["events"] = takeEvents();
				noteLedgerMessage("action_result");
			}
			if(profile)
			{
				result["perf"] = takeProfile();
				result["perf"]["request_us"].Integer() = requestMicros;
			}
			return result;
		});
		if(!resultSent)
			return;
		++actionID;
		if(action == 8 && accepted)
		{
			buildAndSend([this] { return message("turn_end"); });
			return;
		}
	}
}

void ExplorerRL::gameOver(PlayerColor player, const EVictoryLossCheckResult & result)
{
	if(player != playerID || (!result.victory() && !result.loss()))
		return;
	std::string earlierFailure;
	{
		std::lock_guard lock(stateMutex);
		if(terminal)
			return;
		terminal = true;
		earlierFailure = failure;
	}
	changed.notify_all();
	struct Written
	{
		ExplorerRL & self;
		~Written()
		{
			{
				std::lock_guard lock(self.stateMutex);
				self.terminalWritten = true;
			}
			self.changed.notify_all();
		}
	} written{*this};
	if(!earlierFailure.empty())
	{
		// A failed episode never becomes a natural ending, even when the game
		// reaches one before the worker has reported the failure.
		reportExperimentFailure("ExplorerRL failed before the game ended: " + earlierFailure);
		return;
	}
	try
	{
		// Holding sendMutex first lets an in-flight worker message finish, or
		// return its events, before this record takes the remaining ones.
		std::lock_guard sendLock(sendMutex);
		if(contextual)
		{
			contextualTerminal(result.victory() ? "win" : "loss");
			return;
		}
		auto record = message("terminal");
		record["outcome"].String() = result.victory() ? "win" : "loss";
		{
			// The last action issued before this player's game ended (see executeRequest); a later reply never is.
			std::lock_guard lock(stateMutex);
			record["last_action_id"].Integer() = submittedActionID;
		}
		// Packet callbacks run on the applying thread, so the state is stable here.
		noteVisibleChanges();
		record["events"] = takeEvents();
		record["state"] = playerState();
		noteLedgerMessage("terminal");
		writeMessage(record);
		std::lock_guard lock(stateMutex);
		if(observationLedger)
			std::fflush(observationLedger);
	}
	catch(const std::exception & error)
	{
		logAi->error("ExplorerRL terminal delivery failed: %s", error.what());
		reportExperimentFailure(std::string("ExplorerRL terminal delivery failed: ") + error.what());
	}
}

void ExplorerRL::unsupported(const std::string & operation)
{
	bool finalFailure;
	{
		std::lock_guard lock(stateMutex);
		failure = "Unsupported scenario interaction: " + operation;
		finalFailure = terminal;
	}
	changed.notify_all();
	if(finalFailure)
		reportExperimentFailure("ExplorerRL unsupported final interaction: " + operation);
}

void ExplorerRL::enqueueDecision(QueryID query, JsonNode payload)
{
	if(contextual)
	{
		unsupported("unsupported_interaction: query dialog");
		return;
	}
	if(query == QueryID(-1))
	{
		unsupported("non-query dialog");
		return;
	}
	{
		std::lock_guard lock(stateMutex);
		decisions.push_back({query, std::move(payload)});
	}
	changed.notify_all();
}

bool ExplorerRL::delegate(QueryID query, int reply, const char * rule)
{
	if(!delegation)
		return false;
	// The rule is the answer, so the line names it; no native text, object or hidden payload goes into it.
	logGlobal->info("Experiment delegated: player=%d day=%d rule=%s", playerID.getNum(), callback->getDate(Date::DAY), rule);
	if(query != QueryID(-1))
	{
		std::lock_guard lock(stateMutex);
		decisions.push_back(Decision{query, JsonNode(), reply});
	}
	changed.notify_all();
	return true;
}

void ExplorerRL::handleDecision(Decision decision)
{
	if(decision.automatic)
	{
		const bool accepted = executeRequest([this, reply = *decision.automatic, query = decision.query] {
			callback->selectionMade(reply, query);
		}, false);
		if(!accepted && !ended())
			throw std::runtime_error("Engine rejected a delegated answer");
		return;
	}
	auto request = message("decision");
	for(const auto & [key, value] : decision.payload.Struct())
		request[key] = value;
	const auto id = decisionID++;
	request["decision_id"].Integer() = id;
	const bool sent = buildAndSend([&]
	{
		auto built = request;
		const auto gameLock = readGameState();
		noteVisibleChanges();
		built["events"] = takeEvents();
		noteLedgerMessage("decision");
		return built;
	});
	if(!sent)
		return;
	const auto response = receiveMessage();
	if(ended())
		return;
	if(response["decision_id"].getType() != JsonNode::JsonType::DATA_INTEGER || response["decision_id"].Integer() != id || response["choice"].getType() != JsonNode::JsonType::DATA_INTEGER)
		throw std::runtime_error("Policy decision requires matching decision_id and integer choice");
	const auto choice = response["choice"].Integer();
	bool allowed = false;
	for(const auto & entry : request["choices"].Vector())
		allowed |= entry["choice"].Integer() == choice;
	if(!allowed)
		throw std::runtime_error("Policy selected an unsupported dialog choice");
	const bool accepted = executeRequest([this, choice, query = decision.query] {
		callback->selectionMade(static_cast<int>(choice), query);
	}, false);
	if(!accepted && !ended())
		throw std::runtime_error("Engine rejected the policy's dialog choice");
	JsonNode event;
	event["kind"].String() = "decision";
	event["decision_kind"] = request["kind"];
	event["decision_id"].Integer() = id;
	event["choice"].Integer() = choice;
	std::lock_guard lock(stateMutex);
	events.push_back(std::move(event));
}

void ExplorerRL::heroGotLevel(const CGHeroInstance * hero, PrimarySkill primary, std::vector<SecondarySkill> & skills, QueryID query)
{
	if(expandedInterface)
	{
		receiveLevelUp(hero, primary, skills, query);
		return;
	}
	if(contextual)
	{
		unsupported("unsupported_interaction: hero level-up");
		return;
	}
	if(!hero || hero->getOwner() != playerID)
	{
		unsupported("level-up of a hero the player does not own");
		return;
	}
	if(query == QueryID(-1))
	{
		// With at most one secondary skill offered the server applies the
		// level-up itself and opens no query: there is nothing to choose.
		JsonNode event;
		event["kind"].String() = "level_up";
		event["primary_skill"].Integer() = primary.getNum();
		auto & offered = event["secondary_skills"].Vector();
		offered.clear();
		for(const auto & skill : skills)
			offered.emplace_back(skill.getNum());
		std::lock_guard lock(stateMutex);
		events.push_back(std::move(event));
		return;
	}
	if(skills.empty())
	{
		unsupported("level-up query without choices");
		return;
	}
	JsonNode payload;
	payload["kind"].String() = "hero_level_up";
	payload["hero_id"].Integer() = hero->id.getNum();
	payload["primary_skill"].Integer() = primary.getNum();
	for(size_t i = 0; i < skills.size(); ++i)
	{
		JsonNode choice;
		choice["choice"].Integer() = i;
		choice["secondary_skill"].Integer() = skills[i].getNum();
		payload["choices"].Vector().push_back(std::move(choice));
	}
	enqueueDecision(query, std::move(payload));
}

void ExplorerRL::showBlockingDialog(const std::string & text, const std::vector<Component> & components, QueryID query, int, bool selection, bool cancel, bool safeToAutoaccept)
{
	if(contextual)
	{
		unsupported("unsupported_interaction: blocking dialog");
		return;
	}
	// These flags describe VCMI's ordinary finite-choice query protocol.
	// Unknown window-specific operations are handled separately and rejected.
	if(selection && components.empty())
	{
		unsupported("selection dialog without choices");
		return;
	}
	JsonNode payload;
	payload["kind"].String() = selection ? "selection" : cancel ? "yes_no" : "acknowledge";
	payload["text"].String() = text;
	payload["safe_to_autoaccept"].Bool() = safeToAutoaccept;
	const int first = selection && !cancel ? 1 : 0;
	const int last = selection ? static_cast<int>(components.size()) : cancel ? 1 : 0;
	for(int i = first; i <= last; ++i)
	{
		JsonNode choice;
		choice["choice"].Integer() = i;
		if(selection && i > 0)
		{
			const auto & component = components.at(i - 1);
			choice["component_type"].Integer() = static_cast<int>(component.type);
			choice["component_subtype"].Integer() = component.subType.getNum();
			if(component.value)
				choice["value"].Integer() = *component.value;
		}
		payload["choices"].Vector().push_back(std::move(choice));
	}
	enqueueDecision(query, std::move(payload));
}

void ExplorerRL::showGarrisonDialog(const CArmedInstance * army, const CGHeroInstance * hero, bool removable, QueryID query, const MetaString &)
{
	if(expandedInterface) { receiveGarrison(army, hero, removable, query); return; }
	// The first action interface has no army-transfer action. Closing this
	// window is still an explicit, logged external choice, never a strategy.
	JsonNode payload;
	payload["kind"].String() = "garrison_close_only";
	JsonNode choice;
	choice["choice"].Integer() = 0;
	payload["choices"].Vector().push_back(std::move(choice));
	enqueueDecision(query, std::move(payload));
}

// With delegation (native-rules-v1) these windows get the fixed answers below. A teleporter's exit is the engine's
// choice (-1), as VCMI's own client answers for a hero whose path does not continue through it
// (HeroMovementController::showTeleportDialog): a policy's route never does, being adjacent steps on one level.
// The other windows close without a purchase, trade or recruitment; a commander takes its first offered skill.
void ExplorerRL::commanderGotLevel(const CCommanderInstance *, std::vector<ui32>, QueryID query)
{
	if(!delegate(query, 0, "commander-first-skill")) unsupported("commander level-up");
}
void ExplorerRL::showTeleportDialog(const CGHeroInstance *, TeleportChannelID, TTeleportExitsList exits, bool impassable, QueryID query)
{
	if(nativeCommands)
	{
		// HeroMovementController::showTeleportDialog: the listed exit the route continues to, else the engine's choice
		// (-1), as for a visit without a route through the teleporter. The route's exit is a tile the player sees.
		int reply = -1;
		{
			std::lock_guard lock(stateMutex);
			if(!impassable && teleportExit)
				for(size_t i = 0; i < exits.size(); ++i)
					if(exits[i].second == *teleportExit)
					{
						reply = static_cast<int>(i);
						break;
					}
			decisions.push_back(Decision{query, JsonNode(), reply});
		}
		changed.notify_all();
		return;
	}
	if(!delegate(query, -1, "teleport-engine-exit")) unsupported("teleport");
}
void ExplorerRL::showRecruitmentDialog(const CGDwelling *, const CArmedInstance *, int, QueryID query)
{
	if(!delegate(query, 0, "dwelling-closed")) unsupported("dwelling recruitment");
}
void ExplorerRL::showMarketWindow(const IMarket *, const CGHeroInstance *, QueryID query)
{
	if(!delegate(query, 0, "market-closed")) unsupported("market");
}
void ExplorerRL::showUniversityWindow(const IMarket *, const CGHeroInstance *, QueryID query)
{
	if(!delegate(query, 0, "university-closed")) unsupported("university");
}
void ExplorerRL::showTavernWindow(const CGObjectInstance *, const CGHeroInstance *, QueryID query)
{
	if(!delegate(query, 0, "tavern-closed")) unsupported("tavern");
}

void ExplorerRL::packApplied()
{
	{
		// The client applies a pack under the game-state lock and notifies after releasing it, one pack at a
		// time on its network thread. A pack that is the only one since the last notification, and of a type
		// that changes no game state, leaves the generation as it was; anything else counts as a change.
		const auto position = experimentPackPosition();
		// A hero's move within which this player was told of no move and of no tile (see unseenMoves). The client
		// tells a player that has neither hero nor town of no move at all, so such a player's moves all count.
		const bool unseenMove = unseenMoves && heroMovePackType != 0 && position.type == heroMovePackType && sightAt != position.index
			&& (callback->howManyTowns() > 0 || callback->howManyHeroes(true) > 0);
		std::lock_guard lock(stateMutex);
		const bool alone = position.index == notifiedPacks + 1;
		const bool unseen = alone && unseenMove;
		const bool neutral = alone
			&& (unseen || std::find(neutralPackTypes.begin(), neutralPackTypes.end(), position.type) != neutralPackTypes.end());
		// A pack between two notifications has no known type: it and anything of another kind may have changed the map.
		const bool keeps = alone && (unseen || keepsMap(position.type));
		if(!keeps)
			mapSpoiledAt = position.index;
		if(unseen)
			unseenMoveAt = position.index;
		stateGeneration += neutral ? 0 : position.index - notifiedPacks;
		notifiedPacks = position.index;
		if(!captureCountsPath.empty())
		{
			++counts.packs;
			counts.gaps += alone ? 0 : 1;
			counts.unseenMoves += unseen ? 1 : 0;
			counts.neutral += neutral && !unseen ? 1 : 0;
			counts.keepingMap += keeps && !neutral ? 1 : 0;
			if(!keeps)
				++counts.spoilers[position.type];
			if(counts.packs % 8192 == 0)
				writeCaptureCounts(callback->getDate(Date::DAY));
		}
	}
	visibleChangeTrigger();
}

void ExplorerRL::heroMoved(const TryMoveHero &, bool)
{
	sightAt = experimentPackPosition().index;
}

void ExplorerRL::tileRevealed(const FowTilesType &)
{
	sightAt = experimentPackPosition().index;
}

void ExplorerRL::tileHidden(const FowTilesType &)
{
	sightAt = experimentPackPosition().index;
}

void ExplorerRL::writeCaptureCounts(int day)
{
	if(captureCountsPath.empty())
		return;
	std::string line = "{\"pid\":" + std::to_string(static_cast<long long>(getpid())) + ",\"player\":" + std::to_string(playerID.getNum())
		+ ",\"day\":" + std::to_string(day);
	const auto field = [&line](const char * name, uint64_t value) { line += std::string(",\"") + name + "\":" + std::to_string(value); };
	field("packs", counts.packs);
	field("neutral", counts.neutral);
	field("unseen_moves", counts.unseenMoves);
	field("keeping_map", counts.keepingMap);
	field("gaps", counts.gaps);
	field("captures", counts.captures);
	field("skipped", counts.skipped);
	field("same_state", counts.sameState);
	field("same_state_views", counts.sameStateViews);
	field("maps_kept", counts.mapsKept);
	field("maps_read", counts.mapsRead);
	field("print_equal", counts.printEqual);
	field("built_equal", counts.builtEqual);
	field("views", counts.views);
	field("view_bytes", counts.viewBytes);
	field("base_bytes", counts.baseBytes);
	field("requests", counts.requests);
	field("held_answers", counts.heldAnswers);
	field("held_micros", counts.heldMicros);
	field("end_marks", counts.endMarks);
	field("end_gate_micros", counts.endGateMicros);
	field("end_gate_unrested", counts.endGateUnrested);
	field("sent_messages", sentMessages.load(std::memory_order_relaxed));
	field("sent_bytes", sentBytes.load(std::memory_order_relaxed));
	field("received_messages", receivedMessages.load(std::memory_order_relaxed));
	line += ",\"spoilers\":{";
	bool first = true;
	for(const auto & [type, count] : counts.spoilers)
	{
		line += std::string(first ? "" : ",") + "\"" + std::to_string(type) + "\":" + std::to_string(count);
		first = false;
	}
	line += "},\"actions\":{";
	first = true;
	for(const auto & [kind, count] : counts.actions) // kinds are the action schema's words: letters and underscores
	{
		line += std::string(first ? "" : ",") + "\"" + kind + "\":" + std::to_string(count);
		first = false;
	}
	line += "}}\n";
	// One short line, one write: lines of the engines that share the file do not mix.
	if(std::FILE * file = std::fopen(captureCountsPath.c_str(), "a"))
	{
		std::fwrite(line.data(), 1, line.size(), file);
		std::fclose(file);
	}
}

std::optional<BattleAction> ExplorerRL::makeSurrenderRetreatDecision(const BattleID &, const BattleStateInfoForRetreat &)
{
	// Auto-battle is an explicitly fixed part of this exploration experiment.
	// No adventure-layer tactical surrender policy is supplied.
	return std::nullopt;
}
