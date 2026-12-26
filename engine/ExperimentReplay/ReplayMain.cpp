/*
 * ReplayMain.cpp, part of the Heroes RL experiment tools for VCMI
 *
 * License: GNU General Public License v2.0 or later
 *
 */
#include "StdInc.h"
#include "ReplayWorker.h"
#include <chrono>
#ifdef HEROES_CONTEXTUAL_REPLAY
#include "ContextualReplay.h"
#include "../AI/ExplorerRL/Dialog.h"
#include "../AI/ExplorerRL/GarrisonRules.h"
#include "../AI/ExplorerRL/ArtifactMoveRules.h"
#include "../lib/gameState/UpgradeInfo.h"
#include "../lib/spells/CSpellHandler.h"
#include "../lib/spells/Problem.h"
#include "../lib/spells/adventure/AdventureSpellEffect.h"
#include "../lib/spells/adventure/AdventureSpellMechanics.h"
#include "../lib/GameLibrary.h"
#include "../lib/entities/artifact/ArtifactUtils.h"
#include "../lib/entities/artifact/CArtifact.h"
#include "../lib/entities/artifact/CArtifactInstance.h"
#include "../AI/ExplorerRL/KnowledgePlanner.h"
#include "../lib/callback/ExperimentHooks.h"
#include "../lib/CCreatureHandler.h"
#include "../lib/IGameSettings.h"
#include "../lib/mapObjects/CGTownInstance.h"
#include "../lib/mapObjects/MiscObjects.h"
#endif

#include "../AI/ExplorerRL/VisibleWorld.h"
#include "../server/CGameHandler.h"
#include "../server/ExperimentReplay.h"
#include "../server/IGameServer.h"

#include "../lib/CConfigHandler.h"
#include "../lib/CConsoleHandler.h"
#include "../lib/GameConstants.h"
#include "../lib/GameLibrary.h"
#include "../lib/LoadProgress.h"
#include "../lib/StartInfo.h"
#include "../lib/battle/BattleInfo.h"
#include "../lib/VCMIDirs.h"
#include "../lib/callback/CCallback.h"
#include "../lib/gameState/CGameState.h"
#include "../lib/json/JsonNode.h"
#include "../lib/logging/CBasicLogConfigurator.h"
#include "../lib/mapObjects/CGObjectInstance.h"
#include "../lib/mapping/CMap.h"
#include "../lib/networkPacks/NetPacksBase.h"
#include "../lib/networkPacks/PacksForClientBattle.h"
#include "../lib/networkPacks/PacksForServer.h"
#include "../lib/mapObjects/CGHeroInstance.h"
#include "../lib/mapping/TerrainTile.h"
#include "../lib/pathfinder/TurnInfo.h"
#include "../server/queries/BattleQueries.h"
#include "../server/queries/MapQueries.h"
#include "../server/queries/QueriesProcessor.h"
#include "../lib/serializer/CTypeList.h"
#include "../lib/serializer/ESerializationVersion.h"

#include <fstream>

namespace
{
// Every change of the environment is announced: the engine keeps the switches it reads from it until then.
void setEnvironment(const char * key, const char * value)
{
	setenv(key, value, 1);
	experimentEnvironmentChanged();
}
void unsetEnvironment(const char * key)
{
	unsetenv(key);
	experimentEnvironmentChanged();
}
}

/// Replays the inputs an experiment's server recorded and stops at the first
/// divergence from the recorded outcomes, sent-pack digests, state digests or
/// the players' recorded observation digests.
///
/// vcmireplay --log <engine>/replay.jsonl --observations <engine> --report <report.json>
///            [--trace <trace.jsonl>] [--demonstrations <demonstrations.jsonl>] [--prefix] [--allow-platform-mismatch]
///
/// --demonstrations writes one line for every recorded input, before it is applied: who sent it, the day, its pack
/// type and the facts it names; for each recorded player also the digest of that player's own visible capture at
/// that moment, its explored tiles and visible objects, and which of the objects and tiles the command names that
/// capture does not contain. It pairs every decision of a game with its player's pre-action view, rebuilt from the
/// recorded inputs alone; nothing in it reaches a player.
///
/// --labels (with --demonstrations, in builds with the contextual client) adds to each line whether the command's
/// exact arguments are among the choices the portable interface offers that player at that moment, judged from the
/// player's own callback: "exact" when the interface could issue exactly this command (moves: the interface's own
/// route planner, ExplorerRL/KnowledgePlanner, gives exactly this step and transit flag; dialogs: the interface's
/// own dialog reader offers this reply; army arrangements: the two armies are shown together in one of the
/// interface's army windows and its army rules accept this operation, slots and quantity; resource trades and
/// artifact moves: the interface's marketplace and artifacts panels offer this exact choice, see checkTrade and
/// checkArtifactMove); unsupported_* marks a form the interface has no action for;
/// otherwise why not, or "unchecked" for command types this check does not
/// cover yet. It reads the state only, before the command is applied, and changes no replay check.
///
/// --tolerate-state is a diagnostic: a boundary whose state digest differs from the record is noted (stage,
/// every differing part) and the replay continues, so that it shows whether and where the difference reaches
/// what the server sends; every other check still stops it, and a replay with a noted difference never verifies.
///
/// --prefix accepts a log the environment cut short by stopping the engine:
/// its records are replayed in full, and observations the clients recorded
/// after the last replayed pack are counted instead of required. Every loaded
/// observation is either checked or counted: a record must name a client pack
/// position of at least 1, and positions may not decrease within a player's file.
namespace
{
using namespace experiment_replay;
using Clock = std::chrono::steady_clock;
struct PhaseTimer
{
	double & total;
	Clock::time_point start = Clock::now();
	explicit PhaseTimer(double & value) : total(value) {}
	~PhaseTimer() { total += std::chrono::duration<double>(Clock::now() - start).count(); }
};

/// Where and why a replay stopped matching its recording.
struct Divergence : std::runtime_error
{
	JsonNode details;

	Divergence(const std::string & stage, const std::string & field, const std::string & expected, const std::string & actual)
		: std::runtime_error(stage + ": " + field + " differs")
	{
		details["stage"].String() = stage;
		details["field"].String() = field;
		details["expected"].String() = expected;
		details["actual"].String() = actual;
	}
};

void expectEqual(const std::string & stage, const std::string & field, const std::string & expected, const std::string & actual)
{
	if(expected != actual)
		throw Divergence(stage, field, expected, actual);
}

/// Check both the individual packet evidence and the rolling chain.
void expectChain(const std::string & stage, const JsonNode & record, const Outgoing & outgoing)
{
	if(!record["sent"].isVector() || !record["chain"].isString())
		throw std::runtime_error("Missing packet evidence at " + stage);
	const auto & recorded = record["sent"].Vector();
	for(size_t index = 0; index < std::max(recorded.size(), outgoing.sent.size()); ++index)
	{
		if(index < recorded.size() && (!recorded[index].isVector() || recorded[index].Vector().size() != 2
			|| recorded[index][0].getType() != JsonNode::JsonType::DATA_INTEGER || !recorded[index][1].isString()))
			throw std::runtime_error("Malformed packet evidence at " + stage);
		const std::string expected = index < recorded.size()
			? std::to_string(recorded[index][0].Integer()) + ":" + recorded[index][1].String() : "none";
		const std::string actual = index < outgoing.sent.size()
			? std::to_string(outgoing.sent[index].first) + ":" + digestHex(outgoing.sent[index].second) : "none";
		expectEqual(stage, "sent pack " + std::to_string(index) + " (type:digest)", expected, actual);
	}
	expectEqual(stage, "chain", record["chain"].String(), digestHex(outgoing.chain));
}

/// The names of the recorded digest parts that the replayed state does not match.
JsonNode differingParts(const JsonNode & record, CGameHandler & gameHandler)
{
	JsonNode names;
	names.Vector().clear();
	for(const auto & [name, digest] : stateDigestParts(gameHandler))
	{
		if(record["parts"][name].String() == digestHex(digest))
			continue;
		JsonNode entry;
		entry.String() = name;
		names.Vector().push_back(entry);
	}
	return names;
}

/// The logical-state digest, naming the first part that differs when it does not match (and listing all that do).
void expectState(const std::string & stage, const JsonNode & record, CGameHandler & gameHandler)
{
	const auto actual = digestHex(stateDigest(gameHandler));
	if(record["digest"].String() == actual)
		return;
	const auto differing = differingParts(record, gameHandler);
	for(const auto & [name, digest] : stateDigestParts(gameHandler))
	{
		if(record["parts"][name].String() == digestHex(digest))
			continue;
		Divergence divergence(stage, std::string("digest part ") + name, record["parts"][name].String(), digestHex(digest));
		divergence.details["parts_differing"] = differing;
		throw divergence;
	}
	throw Divergence(stage, "digest", record["digest"].String(), actual);
}

JsonNode parseLine(const std::string & line, const std::string & name)
{
	JsonParsingSettings parsing;
	parsing.mode = JsonParsingSettings::JsonFormatMode::JSON;
	parsing.strict = true;
	return JsonNode(reinterpret_cast<const std::byte *>(line.data()), line.size(), parsing, name);
}

std::vector<JsonNode> readLines(const boost::filesystem::path & path)
{
	std::ifstream input(path.string());
	if(!input)
		throw std::runtime_error("Cannot read " + path.string());
	std::vector<JsonNode> result;
	std::string line;
	while(std::getline(input, line))
		if(!line.empty())
			result.push_back(parseLine(line, path.string()));
	return result;
}

/// One JSON line: VCMI's compact writer keeps formatting newlines in structs
/// with more than one key, and JSON strings escape their own line breaks.
std::string jsonLine(const JsonNode & node)
{
	auto line = node.toCompactString();
	line.erase(std::remove_if(line.begin(), line.end(), [](char c) { return c == '\n' || c == '\r'; }), line.end());
	return line;
}

std::string text(const JsonNode & node)
{
	if(node.isNull())
		return "null";
	if(node.getType() == JsonNode::JsonType::DATA_BOOL)
		return node.Bool() ? "true" : "false";
	if(node.getType() == JsonNode::JsonType::DATA_STRING)
		return node.String();
	if(node.isNumber())
		return std::to_string(node.Integer());
	return jsonLine(node);
}

/// One player capture the client recorded at a position in the pack stream.
/// --labels judges against the interface with native-commands-v1 when EXPLORER_RL_NATIVE_COMMANDS names it, as the
/// interface reads it (ExplorerRL::readInterfaceProfile).
static bool labelNativeCommands()
{
	static const bool enabled = [] {
		const char * value = std::getenv("EXPLORER_RL_NATIVE_COMMANDS");
		return value && std::string(value) == "native-commands-v1";
	}();
	return enabled;
}

/// Diagnostics only (vcmireplay --labels): collects a MetaString's serialized pools.
struct MetaStringDump
{
	JsonNode node;
	int field = 0;
	template<typename Values> MetaStringDump & operator&(Values & values)
	{
		static const char * names[] = {"raw", "local", "ids", "ops", "numbers"};
		auto & out = node[names[std::min(field, 4)]].Vector();
		for(const auto & value : values)
		{
			using V = std::decay_t<decltype(value)>;
			if constexpr(std::is_same_v<V, std::string>)
				out.emplace_back(value);
			else if constexpr(std::is_same_v<V, std::pair<EMetaText, ui32>>)
				out.emplace_back(std::to_string(static_cast<int>(value.first)) + "." + std::to_string(value.second));
			else
				out.emplace_back(static_cast<int64_t>(value));
		}
		++field;
		return *this;
	}
};

struct ObservationRecord
{
	int player;
	std::string kind; ///< capture or message
	int64_t number; ///< visible sequence or message index
	uint16_t packType;
	std::string digest;
};

/// The server side of a replay: answers the game handler like the recorded
/// server did and digests what it sends, as the live recorder did.
class ReplayServer final : public IGameServer
{
public:
	CGameHandler * gameHandler = nullptr;
	Outgoing outgoing;
	std::map<uint64_t, std::vector<uint32_t>> legacyRemovals;
	int clientConnection = -1;
	std::map<int, std::set<int>> connections;
	std::set<int> hosts;
	EServerState state = EServerState::LOBBY;
	std::function<void(uint16_t)> clientPackApplied;
	std::function<void(const CPackForClient &)> clientPackProduced;
	uint64_t experimentClientPacketCount() const override { return outgoing.clientCount; }
	GameConnectionID experimentClientConnection() const override { return GameConnectionID(static_cast<int8_t>(clientConnection)); }

	void setState(EServerState value) override { state = value; }
	EServerState getState() const override { return state; }
	bool isPlayerHost(const PlayerColor & color) const override { return hosts.count(color.getNum()) != 0; }

	bool hasPlayerAt(PlayerColor player, GameConnectionID connectionID) const override
	{
		const auto connection = connections.find(static_cast<int>(connectionID));
		return connection != connections.end() && connection->second.count(player.getNum());
	}

	bool hasBothPlayersAtSameConnection(PlayerColor left, PlayerColor right) const override
	{
		for(const auto & [connection, players] : connections)
			if(players.count(left.getNum()) && players.count(right.getNum()))
				return true;
		return false;
	}

	void applyPack(CPackForClient & pack) override
	{
		// Before 0062, simultaneous removals followed allocator order. A
		// legacy recording may supply that order, never replacement changes.
		if(auto order = legacyRemovals.find(outgoing.count); order != legacyRemovals.end())
		{
			auto * removal = dynamic_cast<BattleObstaclesChanged *>(&pack);
			if(!removal || removal->changes.size() != order->second.size())
				throw std::runtime_error("Legacy order does not match an obstacle removal packet");
			auto next = removal->changes.begin();
			for(const auto id : order->second)
			{
				auto match = std::find_if(next, removal->changes.end(), [id](const ObstacleChanges & change)
				{
					return change.operation == BattleChanges::EOperation::REMOVE && change.id == id;
				});
				if(match == removal->changes.end())
					throw std::runtime_error("Legacy order is not a permutation of the removed obstacles");
				std::iter_swap(next, match);
				++next;
			}
			legacyRemovals.erase(order);
		}
		// As CVCMIServer::applyPack: noted, sent, then applied to the server's state.
		const auto before = outgoing.clientCount;
		outgoing.note(pack, -1, clientConnection);
		if(outgoing.clientCount != before && clientPackProduced)
			clientPackProduced(pack);
		gameHandler->gs->apply(pack);
		if(outgoing.clientCount != before && clientPackApplied)
			clientPackApplied(CTypeList::getInstance().getTypeID(&pack));
	}

	void sendPack(CPackForClient & pack, GameConnectionID connectionID) override
	{
		const auto before = outgoing.clientCount;
		outgoing.note(pack, static_cast<int>(connectionID), clientConnection);
		if(outgoing.clientCount != before && clientPackProduced)
			clientPackProduced(pack);
		if(outgoing.clientCount != before && clientPackApplied)
			clientPackApplied(CTypeList::getInstance().getTypeID(&pack));
	}
};

class Replay
{
#ifdef HEROES_CONTEXTUAL_REPLAY
	ContextualReplay * contextual = nullptr;
#endif
	ReplayServer server;
	std::unique_ptr<CGameHandler> gameHandler;
	std::map<int, std::shared_ptr<CCallback>> callbacks; ///< per recorded player, over the replayed state
	std::multimap<uint64_t, ObservationRecord> observations; ///< by client pack position
	std::map<int, int64_t> observationsLoaded;
	std::map<int, int64_t> observationsChecked;
	std::ofstream trace;
	std::ofstream demonstrations; ///< --demonstrations
	bool labels = false; ///< --labels
	bool tolerateState = false; ///< --tolerate-state (diagnostic: a boundary state mismatch is noted, not fatal)
	JsonNode stateMismatches; ///< the first noted mismatches: stage, differing parts, digests
	int64_t stateMismatchCount = 0;
	int64_t inputs = 0;
	/// --labels route runs: the records being replayed and the index of the input being checked, so a move can be
	/// compared with the following recorded moves of the same hero; and per player the rest of a route the interface
	/// would issue without consulting its policy (ExplorerRL Contextual route loop), as the input index each step must
	/// come at, its hero, tile and transit.
	const std::vector<JsonNode> * replayRecords = nullptr;
	size_t replayIndex = 0;
	struct PendingRoute
	{
		ObjectInstanceID hero;
		int3 target;
		std::vector<std::tuple<size_t, int3, bool>> steps;
	};
	std::map<int, PendingRoute> pendingRoutes; ///< diagnostics only: a route identified by the player's later inputs
	/// The routes a move_to could be issuing, from the player's past inputs only: at a run's first step, every
	/// destination reached today whose plan begins with that step; at each following step of the same hero, as the
	/// player's next input, those whose plan continues with it and which a move_to chosen again now plans the same.
	struct RunCandidates
	{
		ObjectInstanceID hero;
		size_t lastIndex = 0;
		size_t matched = 0;
		bool endedHere = false; ///< some candidate's route ends with the last matched step
		std::vector<std::pair<int3, std::vector<explorer_rl::RouteStep>>> plans; ///< routes still continuing
		int64_t segment = 0; ///< the run's number for the player (its steps carry it)
		size_t startIndex = 0;
		bool boundary = false; ///< some step of the run followed a step where a candidate route ended
	};
	std::map<int, RunCandidates> runCandidates;
	std::map<int, int64_t> nextSegment;
	std::map<int, JsonNode> runClosures; ///< per player: the run its current input closed, written on its label
	/// A run of route steps closes at the player's next input that does not continue it. It was one fixed-destination
	/// decision when a candidate route ends with its last step (route_end), or when that input answers a dialog or
	/// battle, which stops the interface's route (interaction). Otherwise no single move_to issues exactly these steps:
	/// every candidate would have continued automatically (prefix_only).
	void closeRun(int player, const char * reason)
	{
		const auto run = runCandidates.find(player);
		if(run == runCandidates.end())
			return;
		JsonNode closed;
		closed["segment"].Integer() = run->second.segment;
		closed["steps"].Integer() = static_cast<int64_t>(run->second.matched);
		closed["start_index"].Integer() = static_cast<int64_t>(run->second.startIndex);
		const bool interaction = std::string(reason) == "interaction";
		closed["end"].String() = run->second.endedHere ? "route_end" : interaction ? "interaction" : "prefix_only";
		closed["complete"].Bool() = run->second.endedHere || interaction;
		closed["boundary_inside"].Bool() = run->second.boundary;
		runClosures[player] = std::move(closed);
		runCandidates.erase(run);
	}
	/// Per player: the hero and input index of the last own-tile visit labelled exact (native commands).
	std::map<int, std::pair<ObjectInstanceID, size_t>> ownTileVisits;
	std::map<int, size_t> lastLabelled; ///< per player: the input index of its previous labelled input
	std::map<int, std::pair<ObjectInstanceID, size_t>> lastMoves; ///< per player: its latest move's hero and input
	/// Per player: a transit step onto a teleport entrance the native route enters with a plain move, as
	/// {hero, input index, tile}; an own-tile visit by that hero there right after completes the native form.
	std::map<int, std::tuple<ObjectInstanceID, size_t, int3>> transitEntries;

	/// Equivalent forms, reported beside a strict verdict and never as exact: whether a recorded move onto step with
	/// transit, where the native route moves without it (or the reverse), reaches the same server state. The server
	/// (CGameHandler::moveHero) differs between the two only in the visit and the guard check, and charges the same
	/// cost: with no visitable object and no guarding creature at the tile, neither applies.
	static bool sameWithoutTransit(const int3 & step, const CCallback & callback)
	{
		return callback.getVisitableObjs(step, false).empty() && !callback.isInTheMap(callback.guardingCreaturePosition(step));
	}
	std::map<std::string, int64_t> boundaries;
	JsonNode terminals;
	std::map<std::string, double> timings;

	uint64_t digestCapture(int player)
	{
		const auto & callback = *callbacks.at(player);
		return explorer_rl::snapshotDigest(explorer_rl::captureVisible(
			explorer_rl::CallbackWorld{callback, PlayerColor(player), callback.getMapSize()}));
	}

	void checkObservations(uint16_t packType)
	{
		PhaseTimer timer(timings["observation_verification"]);
		const auto position = server.outgoing.clientCount;
		const auto [first, last] = observations.equal_range(position);
		for(auto entry = first; entry != last; ++entry)
		{
			const auto & record = entry->second;
			const std::string stage = "observation p" + std::to_string(record.player) + " " + record.kind + " "
				+ std::to_string(record.number) + " at client pack " + std::to_string(position);
			expectEqual(stage, "pack_type", std::to_string(record.packType), std::to_string(packType));
			expectEqual(stage, "digest", record.digest, digestHex(digestCapture(record.player)));
			++observationsChecked[record.player];
		}
	}

	void writeTrace(int64_t sequence, const char * boundary)
	{
		if(!trace.is_open())
			return;
		const auto & state = gameHandler->gameState();
		JsonNode frame;
		frame["kind"].String() = "frame";
		frame["seq"].Integer() = sequence;
		frame["day"].Integer() = state.getDate(Date::DAY);
		frame["boundary"] = boundary ? JsonNode(boundary) : JsonNode();
		auto & battles = frame["battles"].Vector();
		battles.clear();
		for(const auto & battle : state.currentBattles)
		{
			// Where, and which players' clients took part: only they saw the battle.
			JsonNode entry;
			for(const int64_t value : {int64_t{battle->tile.x}, int64_t{battle->tile.y}, int64_t{battle->tile.z},
					int64_t{battle->getSidePlayer(BattleSide::ATTACKER).getNum()},
					int64_t{battle->getSidePlayer(BattleSide::DEFENDER).getNum()}})
				entry.Vector().emplace_back(value);
			battles.push_back(std::move(entry));
		}
		auto & objects = frame["objects"].Vector();
		for(const auto & object : state.getMap().getObjects())
		{
			if(!object)
				continue;
			const auto position = object->visitablePos();
			JsonNode entry;
			for(const int64_t value : {int64_t{object->id.getNum()}, int64_t{position.x}, int64_t{position.y}, int64_t{position.z},
					int64_t{object->ID.getNum()}, int64_t{object->subID.getNum()}, int64_t{object->getOwner().getNum()}})
				entry.Vector().emplace_back(value);
			objects.push_back(std::move(entry));
		}
		for(const auto & [player, callback] : callbacks)
		{
			const auto snapshot = explorer_rl::captureVisible(explorer_rl::CallbackWorld{*callback, PlayerColor(player), callback->getMapSize()});
			JsonNode view;
			std::string visible;
			for(const auto tile : snapshot.tiles)
				visible += tile ? '1' : '0';
			view["visible"].String() = visible;
			for(const auto & [id, object] : snapshot.objects)
				view["objects"].Vector().emplace_back(id);
			frame["players"][std::to_string(player)] = view;
		}
		trace << jsonLine(frame) << '\n';
	}

	static std::string queryKind(const CQuery * query)
	{
		if(!query)
			return "none";
		if(dynamic_cast<const CHeroLevelUpDialogQuery *>(query))
			return "hero_level_up";
		if(dynamic_cast<const CCommanderLevelUpDialogQuery *>(query))
			return "commander_level_up";
		if(dynamic_cast<const CGarrisonDialogQuery *>(query))
			return "garrison";
		if(dynamic_cast<const CTeleportDialogQuery *>(query))
			return "teleport";
		if(dynamic_cast<const CBlockingDialogQuery *>(query))
			return "blocking";
		if(dynamic_cast<const OpenWindowQuery *>(query))
			return "open_window";
		if(dynamic_cast<const CBattleDialogQuery *>(query))
			return "battle_dialog";
		if(dynamic_cast<const CGenericQuery *>(query))
			return "generic";
		return "other";
	}

#ifdef HEROES_CONTEXTUAL_REPLAY
	/// --labels for one ArrangeStacks: "exact" when the interface would issue exactly this pack (see checkLabel).
	JsonNode checkArrange(const ArrangeStacks & arrange, const PlayerColor color, const CCallback * callback)
	{
		JsonNode result;
		const auto verdict = [&result](const char * kind, const char * status)
		{
			if(kind)
				result["kind"].String() = kind;
			result["status"].String() = status;
			return result;
		};
		// The interface (ExplorerRL ArmyOperations) issues swap, merge and split only between armies it shows
		// together: one own hero (hero window), an own town's upper army with its visiting hero (town window), or
		// the two armies of the player's open native exchange query (own heroes, a joining neutral, an object
		// garrison). It sends swap and merge with value 0 and a split as the destination's final count.
		const char * kind = arrange.what == 1 ? "swap_stacks" : arrange.what == 2 ? "merge_stacks"
			: arrange.what == 3 ? "split_stack" : nullptr;
		if(!kind)
			return verdict("arrange_stacks", "unknown_operation");
		const auto armed = [&](ObjectInstanceID id)
		{
			return dynamic_cast<const CArmedInstance *>(callback->getObj(id, false));
		};
		const auto * first = armed(arrange.id1);
		const auto * second = armed(arrange.id2);
		if(!first || !second)
			return verdict(kind, "army_unseen");
		const auto ownHero = [&](const CArmedInstance * army)
		{
			return army && army->ID == Obj::HERO && army->getOwner() == color;
		};
		std::vector<std::vector<ObjectInstanceID>> windows;
		for(const auto * army : {first, second})
		{
			if(ownHero(army))
				windows.push_back({army->id});
			const auto * hero = dynamic_cast<const CGHeroInstance *>(army);
			const auto * town = hero ? hero->getVisitedTown() : dynamic_cast<const CGTownInstance *>(army);
			if(town && town->getOwner() == color)
			{
				std::vector<ObjectInstanceID> rows{town->getUpperArmy()->id};
				if(const auto * visitor = town->getVisitingHero())
					rows.push_back(visitor->id);
				windows.push_back(rows);
			}
		}
		for(const auto & query : gameHandler->queries->allQueries())
		{
			const auto * exchange = dynamic_cast<const CGarrisonDialogQuery *>(query.get());
			if(!exchange || std::find(query->players.begin(), query->players.end(), color) == query->players.end())
				continue;
			const auto * up = armed(exchange->exchangingArmies[0]->id);
			const auto * down = armed(exchange->exchangingArmies[1]->id);
			const auto partner = [&](const CArmedInstance * army)
			{
				return ownHero(army) || (army && army->ID == Obj::MONSTER && !army->getOwner().isValidPlayer())
					|| (army && army->getOwner() == color
						&& (army->ID == Obj::MINE || army->ID == Obj::GARRISON || army->ID == Obj::GARRISON2));
			};
			if((ownHero(up) && partner(down)) || (ownHero(down) && partner(up)))
				windows.push_back({up->id, down->id});
		}
		bool together = false;
		for(const auto & rows : windows)
			together = together || (vstd::contains(rows, arrange.id1) && vstd::contains(rows, arrange.id2));
		if(!together)
			return verdict(kind, "not_shown_together");
		const int from = arrange.p1.getNum();
		const int to = arrange.p2.getNum();
		if(from < 0 || from >= 7 || to < 0 || to >= 7)
			return verdict(kind, "invalid_slot");
		const auto snapshot = [](const CArmedInstance & army)
		{
			explorer_rl::TransferArmy army7{};
			for(const auto & [slot, stack] : army.Slots())
			{
				if(!slot.validSlot() || slot.getNum() >= 7 || !stack || !stack->getCreature())
					throw std::invalid_argument("Unsupported army slots");
				army7.at(slot.getNum()) = {stack->getCreatureID().getNum(), stack->getCount()};
			}
			return army7;
		};
		const auto accessOf = [&](const CArmedInstance * army)
		{
			const auto * garrison = dynamic_cast<const CGGarrison *>(army);
			return explorer_rl::ArmyAccess{army->getOwner() == color, army->getOwner() == PlayerColor::UNFLAGGABLE,
				!garrison || garrison->removableUnits};
		};
		const auto operation = arrange.what == 1 ? explorer_rl::ArmyOperation::SWAP
			: arrange.what == 2 ? explorer_rl::ArmyOperation::MERGE : explorer_rl::ArmyOperation::SPLIT;
		try
		{
			const bool sameArmy = arrange.id1 == arrange.id2;
			const auto source = snapshot(*first);
			const auto destination = snapshot(*second);
			int64_t moved = 0;
			if(operation == explorer_rl::ArmyOperation::SPLIT)
			{
				moved = static_cast<int64_t>(arrange.val) - destination[to].count;
				result["moved"].Integer() = moved;
				if(moved < 1)
					return verdict(kind, "split_toward_source"); // the interface's split only adds to the destination
			}
			else if(arrange.val != 0)
				return verdict(kind, "different_value");
			explorer_rl::validateArmyOperationAccess(operation, sameArmy, source[from].count, destination[to].count,
				accessOf(first), accessOf(second));
			const auto effect = explorer_rl::armyOperationEffect(operation, source, destination, from, to, moved,
				sameArmy, first->needsLastStack(), second->needsLastStack());
			if(operation == explorer_rl::ArmyOperation::SPLIT && effect.destinationTotal != arrange.val)
				return verdict(kind, "different_value");
			return verdict(kind, "exact");
		}
		catch(const std::exception & error)
		{
			result["reason"].String() = error.what();
			return verdict(kind, "not_accepted");
		}
	}

	/// Diagnostic (VCMI_EXPERIMENT_LABEL_MUTANTS=1): altered copies of a recorded ArrangeStacks, judged by
	/// checkArrange on the same state and never applied, each with the verdicts it must get.
	JsonNode arrangeMutants(const ArrangeStacks & arrange, const PlayerColor color, const CCallback * callback)
	{
		JsonNode list;
		list.Vector();
		const auto add = [&](const char * name, const ArrangeStacks & altered, std::vector<std::string> expected)
		{
			JsonNode entry;
			entry["name"].String() = name;
			entry["status"].String() = checkArrange(altered, color, callback)["status"].String();
			entry["as_expected"].Bool() = vstd::contains(expected, entry["status"].String());
			list.Vector().push_back(entry);
		};
		const auto altered = [&](ui8 what, int p1, int p2, ObjectInstanceID id1, ObjectInstanceID id2, si32 val)
		{
			return ArrangeStacks(what, SlotID(p1), SlotID(p2), id1, id2, val);
		};
		const int p1 = arrange.p1.getNum();
		const int p2 = arrange.p2.getNum();
		const auto & map = gameHandler->gameState().getMap();
		const auto * first = dynamic_cast<const CArmedInstance *>(map.getObject(arrange.id1));
		const auto * second = dynamic_cast<const CArmedInstance *>(map.getObject(arrange.id2));
		if(!first || !second)
			return list;
		add("unknown_operation", altered(4, p1, p2, arrange.id1, arrange.id2, arrange.val), {"unknown_operation"});
		add("slot_7", altered(arrange.what, p1, 7, arrange.id1, arrange.id2, arrange.val), {"invalid_slot"});
		const int sourceCount = first->getStackCount(arrange.p1);
		const int destinationCount = second->getStackCount(arrange.p2);
		if(arrange.what != 3)
			add("value_1", altered(arrange.what, p1, p2, arrange.id1, arrange.id2, 1), {"different_value"});
		else
		{
			if(destinationCount >= 1)
				add("split_toward_source", altered(3, p1, p2, arrange.id1, arrange.id2, destinationCount),
					{"split_toward_source"});
			add("split_more_than_source", altered(3, p1, p2, arrange.id1, arrange.id2, destinationCount + sourceCount + 1),
				{"not_accepted"});
		}
		add("same_slot", altered(arrange.what == 3 ? 1 : arrange.what, p1, p1, arrange.id1, arrange.id1, 0), {"not_accepted"});
		if(sourceCount > 0)
			for(int slot = 0; slot < 7; ++slot)
				if((arrange.id1 != arrange.id2 || slot != p1) && slot != p2
					&& second->getCreature(SlotID(slot)) != first->getCreature(arrange.p1))
				{
					add("merge_into_other_slot", altered(2, p1, slot, arrange.id1, arrange.id2, 0), {"not_accepted"});
					break;
				}
		// An own hero not shown with the first army: another tile, and no exchange query between them.
		const auto exchanging = [&](ObjectInstanceID a, ObjectInstanceID b)
		{
			for(const auto & query : gameHandler->queries->allQueries())
				if(const auto * garrison = dynamic_cast<const CGarrisonDialogQuery *>(query.get()))
				{
					const auto x = garrison->exchangingArmies[0]->id, y = garrison->exchangingArmies[1]->id;
					if((x == a && y == b) || (x == b && y == a))
						return true;
				}
			return false;
		};
		bool ownDone = false, enemyDone = false;
		for(const auto id : map.getHeroesOnMap())
		{
			const auto * hero = dynamic_cast<const CGHeroInstance *>(map.getObject(id));
			if(!hero || id == arrange.id1 || id == arrange.id2 || hero->visitablePos() == first->visitablePos()
				|| exchanging(arrange.id1, id))
				continue;
			if(!ownDone && hero->getOwner() == color)
			{
				add("own_hero_not_shown", altered(arrange.what, p1, 0, arrange.id1, id, arrange.what == 3 ? 1 : 0),
					{"not_shown_together"});
				ownDone = true;
			}
			if(!enemyDone && hero->getOwner().isValidPlayer() && hero->getOwner() != color)
			{
				add("enemy_hero", altered(arrange.what, p1, 0, arrange.id1, id, arrange.what == 3 ? 1 : 0),
					{"army_unseen", "not_shown_together"});
				enemyDone = true;
			}
		}
		return list;
	}

	/// What a hero sending a move to its own tile stands on, from the player's view: "teleport_entrance" (moving there
	/// enters it, the second of Nullkiller2's three teleport commands), "teleport_exit_only", "town", "other_object" or
	/// "no_object". Only the class is written.
	static const char * ownTileClass(const CGHeroInstance & hero, const CCallback & callback)
	{
		return tileClass(hero.visitablePos(), hero, callback);
	}

	/// The same class for any tile, from the player's view ("unseen" when the tile is not visible).
	static const char * tileClass(const int3 & tile, const CGHeroInstance & hero, const CCallback & callback)
	{
		if(!callback.isVisible(tile))
			return "unseen";
		const char * found = "no_object";
		for(const auto * object : callback.getVisitableObjs(tile, false))
		{
			if(!object || object == &hero)
				continue;
			if(const auto * teleport = dynamic_cast<const CGTeleport *>(object))
				return teleport->isEntrance() ? "teleport_entrance" : "teleport_exit_only";
			found = object->ID == Obj::TOWN ? "town" : "other_object";
		}
		return found;
	}

	/// The class of a reply to a teleport dialog, from the pending dialog and the player's view. Only the class is
	/// written, never an exit's id, index or position or the number of exits listed: a dialog can list exits the player
	/// has not seen (a two-way monolith lists its whole channel, a protected whirlpool every whirlpool tile), and naming
	/// one is a disclosure by the game, not use of hidden state.
	/// - forced_impassable, forced_no_list (one-way entrance, exit-only object, unprotected whirlpool: the game picks
	///   or does nothing), forced_single_exit (subterranean gate: the same exit either way): the reply chooses nothing;
	/// - random_exit: any value outside the list (Nullkiller2 sends -1) asks the game for a random exit;
	/// - visible_choice: a listed exit whose object the player sees; dialog_only_exit: one known only from the dialog;
	/// - invalid_not_own (not the player's query), unknown_no_reply (no value).
	static const char * teleportReplyClass(const CTeleportDialogQuery & query, const QueryReply & reply, bool own,
		const CCallback & callback)
	{
		if(!own)
			return "invalid_not_own";
		const auto & dialog = query.td;
		if(dialog.impassable)
			return "forced_impassable";
		if(dialog.exits.empty())
			return "forced_no_list";
		if(dialog.exits.size() == 1)
			return "forced_single_exit";
		if(!reply.reply)
			return "unknown_no_reply";
		const int64_t answer = *reply.reply;
		if(answer < 0 || answer >= static_cast<int64_t>(dialog.exits.size()))
			return "random_exit";
		return callback.getObj(dialog.exits[answer].first, false) ? "visible_choice" : "dialog_only_exit";
	}

	/// native-commands-v1: the interface answers a teleport dialog itself (ExplorerRL::showTeleportDialog, after
	/// HeroMovementController::showTeleportDialog): with the listed exit its route's teleport step goes to, else -1.
	/// A route's teleport step leaves from the entrance the hero stands on with the own-tile visit command, so a
	/// listed exit is exact when the previous input of the player was that visit by this hero and a move_to to the
	/// exit, planned now from the entrance, leaves by this teleport (its first step is the teleport to the exit), on
	/// the hero's level or, with the map's level switch, on its other one. -1 is exact when no route the interface is
	/// issuing continues.
	JsonNode teleportAnswer(const CTeleportDialogQuery & query, const QueryReply & reply, bool own, int player,
		const CCallback * callback)
	{
		JsonNode result;
		const auto verdict = [&result](const char * kind, const char * status)
		{
			result["kind"].String() = kind;
			result["status"].String() = status;
			return result;
		};
		const PlayerColor color(player);
		if(!own)
			return verdict("teleport_exit", "not_own");
		if(!reply.reply)
			return verdict("teleport_exit", "no_reply");
		const auto & dialog = query.td;
		const auto * hero = callback->getHero(dialog.hero);
		if(!hero || hero->getOwner() != color)
			return verdict("teleport_exit", "hero_not_own");
		const int64_t answer = *reply.reply;
		const bool listed = answer >= 0 && answer < static_cast<int64_t>(dialog.exits.size());
		if(!listed)
		{
			// -1 when no route the interface is issuing continues: exact unless every candidate route continues.
			const auto run = runCandidates.find(player);
			const auto previous = lastLabelled.find(player);
			if(run != runCandidates.end() && run->second.hero == hero->id && previous != lastLabelled.end()
				&& run->second.lastIndex == previous->second && !run->second.endedHere && !run->second.plans.empty())
				return verdict("teleport_exit", "route_continues");
			return verdict("teleport_exit", "exact");
		}
		if(dialog.impassable)
			return verdict("teleport_exit", "exit_on_impassable");
		const auto visit = ownTileVisits.find(player);
		const auto previous = lastLabelled.find(player);
		if(visit == ownTileVisits.end() || visit->second.first != hero->id || previous == lastLabelled.end()
			|| visit->second.second != previous->second)
		{
			auto judged = verdict("teleport_exit", "exit_without_visit");
			if(visit != ownTileVisits.end()) // diagnostics: which visit was last, and the player's previous input
			{
				judged["visit_index"].Integer() = static_cast<int64_t>(visit->second.second);
				judged["visit_hero_matches"].Bool() = visit->second.first == hero->id;
			}
			judged["index"].Integer() = static_cast<int64_t>(replayIndex);
			if(previous != lastLabelled.end())
				judged["previous_index"].Integer() = static_cast<int64_t>(previous->second);
			return judged;
		}
		const int3 exit = dialog.exits[answer].second;
		if(exit == hero->visitablePos()) // a route's next node is never the tile the hero stands on
			return verdict("teleport_exit", "exit_is_own_tile");
		if(exit.z != hero->visitablePos().z && !(labelNativeCommands() && callback->getMapSize().z == 2))
			return verdict("teleport_exit", "exit_other_level");
		// With no movement left the interface's move_to still leaves by the teleport the hero stands on (the native
		// visit command answered with the stored path's next node, whatever its turn): the plan's nextTeleport.
		const bool resting = hero->movementPointsRemaining() == 0;
		if(resting && !labelNativeCommands())
			return verdict("teleport_exit", "no_movement_points");
		try
		{
			const auto plan = explorer_rl::planRoute(*callback, *hero, exit, false, true);
			if(resting)
			{
				if(!plan.known || plan.nextTeleport != exit)
					return verdict("teleport_exit", "route_not_through_teleport");
			}
			else
			{
				if(!plan.known || plan.steps.empty())
					return verdict("teleport_exit", "exit_not_routed");
				if(plan.steps.front().position != exit || !plan.steps.front().teleport)
					return verdict("teleport_exit", "route_not_through_teleport");
			}
		}
		catch(const std::exception & error)
		{
			auto judged = verdict("teleport_exit", "planner_error");
			judged["error"].String() = std::string(error.what()).substr(0, 120);
			return judged;
		}
		return verdict("teleport_exit", "exact");
	}

	/// Whether the interface could issue a trade or artifact move now, apart from its panel rules (used by checkTrade
	/// and checkArtifactMove only, so the other verdicts are unchanged). Returns a non-exact status, or nullptr:
	/// - profile: both panels exist only in the adventure-capabilities-v1 interface. That is the training default
	///   (heroes/engine/process.py, interface = contract.EXPANDED_ENVIRONMENT); EXPLORER_RL_INTERFACE naming another
	///   profile gives "panel_not_in_profile", and when it is unset the default is assumed and recorded;
	/// - turn: the player must be acting (actingPlayers, the server's throwIfPlayerNotActive; with simultaneous turns
	///   several players act at once and the same rule holds), else "not_its_turn";
	/// - pending queries: the player's top query must not block the pack (the server's isBlockedByQueries), else
	///   "blocked_by_pending_query". A top query that blocks nothing but that the interface may hold modally is not
	///   modelled: "eligibility_unknown" (an open exchange of the two heroes is modelled for artifact moves).
	const char * interfaceEligibility(const CPackForServer & pack, const PlayerColor color, const CCallback * callback,
		JsonNode & result)
	{
		if(const char * named = std::getenv("EXPLORER_RL_INTERFACE"))
		{
			if(std::string(named) != "adventure-capabilities-v1")
				return "panel_not_in_profile";
		}
		else
			result["profile_assumed"].String() = "adventure-capabilities-v1";
		if(!callback->isPlayerMakingTurn(color))
			return "not_its_turn";
		const auto top = gameHandler->queries->topQuery(color);
		if(!top)
			return nullptr;
		result["top_query"].String() = queryKind(top.get());
		if(top->blocksPack(&pack))
			return "blocked_by_pending_query";
		if(dynamic_cast<const ExchangeArtifacts *>(&pack) && dynamic_cast<const CGarrisonDialogQuery *>(top.get()))
			return nullptr;
		return "eligibility_unknown";
	}

	/// Whether the interface shows this army in one of its windows to the player: an own hero (hero window), an own
	/// town's upper army or visiting hero (town window), or an army of the player's top exchange query with an own hero
	/// (exchange window). Mirrors ExplorerRL ArmyOperations displayedRows for one army.
	bool armyShown(ObjectInstanceID id, const PlayerColor color, const CCallback * callback)
	{
		const auto * army = dynamic_cast<const CArmedInstance *>(callback->getObj(id, false));
		if(!army)
			return false;
		if(army->ID == Obj::HERO && army->getOwner() == color)
			return true;
		if(const auto * town = dynamic_cast<const CGTownInstance *>(army))
			if(town->getOwner() == color && town->getUpperArmy() == town)
				return true;
		if(const auto * exchange = dynamic_cast<const CGarrisonDialogQuery *>(gameHandler->queries->topQuery(color).get()))
		{
			const auto first = exchange->exchangingArmies[0]->id, second = exchange->exchangingArmies[1]->id;
			const auto ownHero = [&](ObjectInstanceID other)
			{
				const auto * object = callback->getObj(other, false);
				return object && object->ID == Obj::HERO && object->getOwner() == color;
			};
			return (first == id && ownHero(second)) || (second == id && ownHero(first));
		}
		return false;
	}

	/// --labels for UpgradeCreature: "exact" when the interface's stack window (ExplorerRL ArmyOperations stackPanel
	/// and executeStackAction) offers this upgrade of this stack: the army shown in one of its windows and owned, the
	/// target among the first three native upgrade buttons, the whole stack's cost affordable.
	/// DisbandCreature as dismiss_stack (native-commands-v1 only): the stack window of a shown own army, whose dismiss
	/// button the native client shows (CGarrisonSlot::getDismiss): another stack in the army, or an army that does not
	/// need its last stack (a town). The client's Yes/No confirmation is local; only the Yes sends the command.
	JsonNode checkDisband(const DisbandCreature & disband, const PlayerColor color, const CCallback * callback)
	{
		JsonNode result;
		const auto verdict = [&result](const char * status)
		{
			result["kind"].String() = "dismiss_stack";
			result["status"].String() = status;
			return result;
		};
		if(!labelNativeCommands())
			return verdict("no_interface_type");
		if(const char * status = interfaceEligibility(disband, color, callback, result))
			return verdict(status);
		const auto * army = dynamic_cast<const CArmedInstance *>(callback->getObj(disband.id, false));
		if(!army)
			return verdict("army_unseen");
		if(army->getOwner() != color)
			return verdict("army_not_own");
		if(!armyShown(disband.id, color, callback))
			return verdict("army_not_shown");
		if(!disband.pos.validSlot() || !army->hasStackAtSlot(disband.pos))
			return verdict("no_stack");
		if(army->stacksCount() <= 1 && army->needsLastStack())
			return verdict("last_stack");
		return verdict("exact");
	}

	/// BuildBoat as build_boat (native-commands-v1 only): the shipyard window of an own town with a shipyard
	/// (ExplorerRL capability panel "shipyard", after CCastleInterface and CShipyardWindow), whose Build button the
	/// native client enables while the shipyard can build and the player can pay. A map shipyard's window opens on a
	/// visit (CGShipyard::onHeroVisit) or a click where no route reaches it; the interface has neither: object_shipyard.
	JsonNode checkBuildBoat(const BuildBoat & build, const PlayerColor color, const CCallback * callback)
	{
		JsonNode result;
		const auto verdict = [&result](const char * status)
		{
			result["kind"].String() = "build_boat";
			result["status"].String() = status;
			return result;
		};
		if(!labelNativeCommands())
			return verdict("no_interface_type");
		if(const char * status = interfaceEligibility(build, color, callback, result))
			return verdict(status);
		const auto * object = callback->getObj(build.objid, false);
		if(!object)
			return verdict("shipyard_unseen");
		const auto * town = dynamic_cast<const CGTownInstance *>(object);
		if(!town)
		{
			// The window a visit opens (native-commands-v1, ExplorerRL showShipyardDialog): the player's previous input
			// was the move of the hero that now stands on the shipyard's entrance, the shipyard is the player's, it
			// can build and the player can pay. From past inputs only.
			const auto * shipyard = dynamic_cast<const IShipyard *>(object);
			const auto move = lastMoves.find(color.getNum());
			const auto previous = lastLabelled.find(color.getNum());
			const auto * visitor = move != lastMoves.end() ? callback->getHero(move->second.first) : nullptr;
			const bool visited = visitor && previous != lastLabelled.end() && move->second.second == previous->second
				&& visitor->getOwner() == color && visitor->visitablePos() == object->visitablePos();
			TResources price;
			if(shipyard)
				shipyard->getBoatCost(price);
			const bool buildable = shipyard && object->getOwner() == color && shipyard->shipyardStatus() == IBoatGenerator::GOOD
				&& callback->getResourceAmount().canAfford(price);
			if(visited && buildable)
				return verdict("exact");
			// A hero's remote shipyards (ExplorerRL remoteShipyards): the native click on the player's shipyard with a
			// hero selected that has no known route there opens its window. Exact when some own hero on the map has none.
			if(buildable)
				for(const auto * own : callback->getHeroesInfo())
				{
					if(own->isGarrisoned())
						continue;
					try
					{
						if(!explorer_rl::planRoute(*callback, *own, object->visitablePos(), false, labelNativeCommands()).known)
						{
							auto judged = verdict("exact");
							judged["source"].String() = "remote_shipyard";
							return judged;
						}
					}
					catch(const std::exception &)
					{
					}
				}
			auto judged = verdict("object_shipyard");
			bool visiting = false; // diagnostics: whether an own hero stands at the shipyard's entrance
			for(const auto * standing : callback->getVisitableObjs(object->visitablePos(), false))
				if(const auto * hero = dynamic_cast<const CGHeroInstance *>(standing))
					visiting = visiting || hero->getOwner() == color;
			judged["hero_at_shipyard"].Bool() = visiting;
			judged["previous_was_visit_move"].Bool() = visited;
			judged["shipyard_owner_relation"].Integer() = static_cast<int64_t>(callback->getPlayerRelations(object->getOwner(), color));
			// The native click on a non-enemy shipyard the selected hero has no route to opens its window
			// (AdventureMapInterface, pn->turns == 255): how many own heroes have no known route there.
			int64_t routeless = 0, heroes = 0;
			for(const auto * own : callback->getHeroesInfo())
			{
				++heroes;
				try
				{
					if(!explorer_rl::planRoute(*callback, *own, object->visitablePos(), false, labelNativeCommands()).known)
						++routeless;
				}
				catch(const std::exception &)
				{
				}
			}
			judged["heroes"].Integer() = heroes;
			judged["heroes_without_route"].Integer() = routeless;
			return judged;
		}
		if(town->getOwner() != color)
			return verdict("town_not_own");
		if(!town->hasBuilt(BuildingID::SHIPYARD))
			return verdict("no_shipyard");
		if(town->shipyardStatus() != IBoatGenerator::GOOD)
			return verdict("shipyard_cannot_build");
		TResources price;
		town->getBoatCost(price);
		if(!callback->getResourceAmount().canAfford(price))
			return verdict("not_affordable");
		return verdict("exact");
	}

	JsonNode checkUpgrade(const UpgradeCreature & upgrade, const PlayerColor color, const CCallback * callback)
	{
		JsonNode result;
		const auto verdict = [&result](const char * status)
		{
			result["kind"].String() = "upgrade_stack";
			result["status"].String() = status;
			return result;
		};
		if(const char * status = interfaceEligibility(upgrade, color, callback, result))
			return verdict(status);
		const auto * army = dynamic_cast<const CArmedInstance *>(callback->getObj(upgrade.id, false));
		if(!army)
			return verdict("army_unseen");
		if(army->getOwner() != color)
			return verdict("army_not_own");
		if(!armyShown(upgrade.id, color, callback))
			return verdict("army_not_shown");
		if(!upgrade.pos.validSlot() || !army->hasStackAtSlot(upgrade.pos))
			return verdict("no_stack");
		UpgradeInfo info(army->getStackPtr(upgrade.pos)->getCreatureID());
		callback->fillUpgradeInfo(army, upgrade.pos, info);
		const auto & offered = info.getAvailableUpgrades();
		const size_t displayed = std::min<size_t>(offered.size(), 3);
		if(std::find(offered.begin(), offered.begin() + displayed, upgrade.cid) == offered.begin() + displayed)
			return verdict(vstd::contains(offered, upgrade.cid) ? "unsupported_beyond_three_buttons" : "not_offered");
		const auto & costs = info.getUpgradeCostsFor(upgrade.cid);
		std::array<int64_t, 7> perCreature{};
		for(int i = 0; i < 7; ++i)
			perCreature[i] = costs[i];
		const auto total = explorer_rl::upgradeCost(perCreature, army->getStackCount(upgrade.pos));
		for(int i = 0; i < 7; ++i)
			if(total[i] > callback->getResourceAmount(GameResID(i)))
				return verdict("not_affordable");
		return verdict("exact");
	}

	/// --labels for GarrisonHeroSwap: "exact" when the interface's town window (ExplorerRL executeGarrisonAction) would
	/// issue it: an own town with an own visiting or garrison hero, and none of the native on-click refusals
	/// (HeroSlots::swapArmies) that the interface turns into a notice instead of a request.
	JsonNode checkGarrisonSwap(const GarrisonHeroSwap & swap, const PlayerColor color, const CCallback * callback)
	{
		JsonNode result;
		const auto verdict = [&result](const char * status)
		{
			result["kind"].String() = "swap_garrison";
			result["status"].String() = status;
			return result;
		};
		if(const char * status = interfaceEligibility(swap, color, callback, result))
			return verdict(status);
		const auto * town = dynamic_cast<const CGTownInstance *>(callback->getObj(swap.tid, false));
		if(!town)
			return verdict("town_unseen");
		if(town->getOwner() != color)
			return verdict("town_not_own");
		const auto * visitor = town->getVisitingHero();
		const auto * garrison = town->getGarrisonHero();
		if((!visitor && !garrison) || (visitor && visitor->getOwner() != color) || (garrison && garrison->getOwner() != color))
			return verdict("no_own_hero_slots");
		if(garrison && !visitor && callback->howManyHeroes(false)
			>= callback->getSettings().getInteger(EGameSettings::HEROES_PER_PLAYER_ON_MAP_CAP))
			return verdict("refused_hero_cap");
		if(garrison && garrison->stacksCount() == 0)
			return verdict("refused_empty_garrison");
		if(!garrison && visitor && !visitor->canBeMergedWith(*town))
			return verdict("refused_cannot_merge");
		return verdict("exact");
	}

	/// --labels for BuyArtifact: "exact" when the interface's purchases panel (ExplorerRL capabilityPanel) offers it:
	/// an own visiting or garrison hero of an own town; the spellbook (mage guild built, no spellbook yet) or an
	/// available war machine the hero lacks; equipment allowed; enough gold.
	JsonNode checkBuyArtifact(const BuyArtifact & buy, const PlayerColor color, const CCallback * callback)
	{
		JsonNode result;
		const auto verdict = [&result](const char * status)
		{
			result["kind"].String() = "buy_artifact";
			result["status"].String() = status;
			return result;
		};
		if(const char * status = interfaceEligibility(buy, color, callback, result))
			return verdict(status);
		const auto * owner = dynamic_cast<const CGHeroInstance *>(callback->getObj(buy.hid, false));
		if(!owner || owner->getOwner() != color)
			return verdict("hero_not_own");
		const auto * town = owner->getVisitedTown();
		if(!town || town->getOwner() != color || (town->getVisitingHero() != owner && town->getGarrisonHero() != owner))
			return verdict("unsupported_not_in_own_town");
		const auto * artifact = buy.aid.toArtifact();
		if(!artifact)
			return verdict("not_offered");
		const bool book = buy.aid == ArtifactID::SPELLBOOK;
		if((!book && !artifact->getWarMachine().hasValue()) || !ArtifactUtils::isEquipmentAllowed(buy.aid))
			return verdict("not_offered");
		if(book ? !town->hasBuilt(BuildingID::MAGES_GUILD_1) || owner->hasSpellbook() || owner->isCampaignYog()
			: !town->isWarMachineAvailable(buy.aid) || owner->hasArt(buy.aid))
			return verdict("not_offered");
		const int price = book ? GameConstants::SPELLBOOK_GOLD_COST : artifact->getPrice();
		if(callback->getResourceAmount(EGameResID::GOLD) < price)
			return verdict("not_affordable");
		return verdict("exact");
	}

	/// --labels for CastAdvSpell: "exact" when the interface's spellbook panel (ExplorerRL capabilityPanel) offers it:
	/// an own hero with a spellbook, an adventure spell it can cast now; a spell without a ranged target is sent with
	/// no tile, a ranged one with a tile in range on the hero's level that is visible and accepted, or (Dimension Door
	/// only) fogged, never checked behind the fog.
	JsonNode checkAdventureSpell(const CastAdvSpell & cast, const PlayerColor color, const CCallback * callback)
	{
		JsonNode result;
		const auto verdict = [&result](const char * status)
		{
			result["kind"].String() = "cast_adventure_spell";
			result["status"].String() = status;
			return result;
		};
		if(const char * status = interfaceEligibility(cast, color, callback, result))
			return verdict(status);
		const auto * caster = dynamic_cast<const CGHeroInstance *>(callback->getObj(cast.hid, false));
		if(!caster || caster->getOwner() != color)
			return verdict("hero_not_own");
		if(!ArtifactUtils::isEquipmentAllowed(ArtifactID::SPELLBOOK) || !caster->hasSpellbook())
			return verdict("no_spellbook_panel");
		const auto * spell = cast.sid.toSpell();
		if(!spell || !spell->isAdventure() || !caster->canCastThisSpell(spell))
			return verdict("spell_not_offered");
		spells::detail::ProblemImpl problem;
		const auto & mechanics = spell->getAdventureMechanics();
		if(!mechanics.canBeCast(problem, callback, caster))
			return verdict("cannot_cast_now");
		const auto * ranged = mechanics.getEffectAs<AdventureSpellRangedEffect>(caster);
		if(!ranged)
		{
			if(cast.pos == int3(-1, -1, -1))
				return verdict("exact");
			auto judged = verdict("different_target");
			// The native client casts Town Portal without a tile and the server asks which town
			// (TownRelatedAdventureSpellEffect::beginCast: the player's team towns without a visiting hero); the reply
			// casts at that town's tile. The recorded cast names such a town: the same cast, by the native two steps.
			// Below the mastery whose effect allows a town selection (TownPortalEffect, allowTownSelection) the server
			// ignores the tile and takes the nearest town: the native cast without a tile does exactly the same.
			const bool selection = spell->id == SpellID::TOWN_PORTAL
				&& spell->getLevelInfo(caster->getSpellSchoolLevel(spell)).adventureEffect["allowTownSelection"].Bool();
			if(spell->id == SpellID::TOWN_PORTAL)
			{
				judged["town_selection_allowed"].Bool() = selection;
				judged["mastery"].Integer() = caster->getSpellSchoolLevel(spell);
			}
			if(spell->id == SpellID::TOWN_PORTAL && !selection)
				judged["equivalent"].String() = "target_ignored";
			else if(spell->id == SpellID::TOWN_PORTAL)
				for(const auto * object : callback->getVisitableObjs(cast.pos, false))
					if(const auto * town = dynamic_cast<const CGTownInstance *>(object))
						if(town->visitablePos() == cast.pos && callback->getPlayerRelations(town->getOwner(), color) != PlayerRelations::ENEMIES
							&& !town->getVisitingHero())
							judged["equivalent"].String() = "town_selection";
			return judged;
		}
		if(cast.pos.z != caster->visitablePos().z || !ranged->isTargetInRange(callback, caster, cast.pos))
			return verdict("target_not_offered");
		if(callback->isVisible(cast.pos))
			return verdict(mechanics.canBeCastAt(problem, callback, caster, cast.pos) ? "exact" : "target_not_accepted");
		return verdict(spell->getJsonKey() == "core:dimensionDoor" ? "exact" : "target_fogged");
	}

	/// --labels for one TradeOnMarketplace: "exact" when the interface's marketplace panel (ExplorerRL
	/// capabilityPanel, "trade_resource") offers this trade and would send exactly this pack: one resource lot at an
	/// own town with a marketplace, no hero, the amount a positive count of the offer's units the player can pay.
	JsonNode checkTrade(const TradeOnMarketplace & trade, const PlayerColor color, const CCallback * callback)
	{
		JsonNode result;
		const auto verdict = [&result](const char * status)
		{
			result["kind"].String() = "trade_resource";
			result["status"].String() = status;
			return result;
		};
		if(trade.mode != EMarketMode::RESOURCE_RESOURCE)
			return verdict("unsupported_mode");
		if(trade.r1.size() != 1 || trade.r2.size() != 1 || trade.val.size() != 1)
			return verdict("unsupported_lots");
		if(trade.heroId != ObjectInstanceID())
			return verdict("different_hero");
		if(const char * status = interfaceEligibility(trade, color, callback, result))
			return verdict(status);
		const auto * object = callback->getObj(trade.marketId, false);
		const auto * town = dynamic_cast<const CGTownInstance *>(object);
		if(!object)
			return verdict("market_unseen");
		if(!town)
			return verdict("unsupported_market_object");
		if(town->getOwner() != color)
			return verdict("town_not_own");
		if(!town->hasBuilt(BuildingID::MARKETPLACE) || !town->allowsTrade(EMarketMode::RESOURCE_RESOURCE))
			return verdict("no_marketplace");
		const int from = trade.r1.front().as<GameResID>().getNum();
		const int to = trade.r2.front().as<GameResID>().getNum();
		if(from < 0 || from >= 7 || to < 0 || to >= 7 || from == to)
			return verdict("resources_not_offered");
		int give = 0, receive = 0;
		if(!town->getOffer(from, to, give, receive, EMarketMode::RESOURCE_RESOURCE) || give <= 0 || receive <= 0)
			return verdict("no_offer");
		const int64_t maximum = std::min<int64_t>(callback->getResourceAmount(GameResID(from)) / give,
			std::numeric_limits<int32_t>::max() / give);
		const int64_t amount = trade.val.front();
		result["give"].Integer() = give;
		if(amount % give != 0)
			return verdict("amount_not_multiple");
		result["count"].Integer() = amount / give;
		if(amount / give < 1 || amount / give > maximum)
			return verdict("count_outside_offer");
		return verdict("exact");
	}

	/// --labels for one ExchangeArtifacts: "exact" when the interface's artifacts panel (ExplorerRL capabilityPanel,
	/// "move_artifact") offers moving this artifact to this slot, within one own hero or between the two own heroes
	/// of the player's open exchange query, and would send exactly this pack (swapArtifacts of the two locations).
	JsonNode checkArtifactMove(const ExchangeArtifacts & move, const PlayerColor color, const CCallback * callback)
	{
		JsonNode result;
		const auto verdict = [&result](const char * status)
		{
			result["kind"].String() = "move_artifact";
			result["status"].String() = status;
			return result;
		};
		if(move.src.creature || move.dst.creature)
			return verdict("unsupported_creature_artifact");
		if(const char * status = interfaceEligibility(move, color, callback, result))
			return verdict(status);
		if(!ArtifactUtils::isEquipmentAllowed(ArtifactID::SPELLBOOK))
			return verdict("panel_not_offered"); // the interface lists its artifacts panel only then
		const auto * sourceObject = callback->getObj(move.src.artHolder, false);
		const auto * destinationObject = callback->getObj(move.dst.artHolder, false);
		if(!sourceObject || !destinationObject)
			return verdict("holder_unseen");
		const auto * source = dynamic_cast<const CGHeroInstance *>(sourceObject);
		const auto * destination = dynamic_cast<const CGHeroInstance *>(destinationObject);
		if(!source || !destination)
			return verdict("unsupported_holder");
		if(source->getOwner() != color || destination->getOwner() != color)
			return verdict("holder_not_own");
		if(source != destination)
		{
			bool exchange = false;
			const auto top = gameHandler->queries->topQuery(color);
			if(const auto * garrison = dynamic_cast<const CGarrisonDialogQuery *>(top.get()))
			{
				const auto first = garrison->exchangingArmies[0]->id, second = garrison->exchangingArmies[1]->id;
				exchange = (first == source->id && second == destination->id)
					|| (first == destination->id && second == source->id);
			}
			if(!exchange)
			{
				// Two heroes of one town (garrison and visitor) may exchange natively without a query; the interface
				// shows two heroes' artifacts only in its own-hero exchange window.
				const bool sameTown = source->getVisitedTown() && source->getVisitedTown() == destination->getVisitedTown();
				return verdict(sameTown ? "unsupported_town_heroes" : "not_shown_together");
			}
		}
		const ArtifactPosition sourceSlot = move.src.slot;
		const ArtifactPosition destinationSlot = move.dst.slot;
		const auto * artifact = source->getArt(sourceSlot, false);
		const auto * sourceInfo = source->getSlot(sourceSlot);
		if(!artifact || !sourceInfo)
			return verdict("no_artifact");
		// The panel lists worn slots and existing backpack positions only (ExplorerRL slots()).
		if(ArtifactUtils::isSlotBackpack(sourceSlot) ? sourceSlot - ArtifactPosition::BACKPACK_START
				>= static_cast<int64_t>(source->artifactsInBackpack.size())
			: !vstd::contains(ArtifactUtils::allWornSlots(), sourceSlot))
			return verdict("source_not_offered");
		if(sourceInfo->locked || vstd::contains(ArtifactUtils::unmovableSlots(), sourceSlot))
		{
			// The native artifact windows never pick these up (CWindowWithArtifacts::checkSpecialArts opens the
			// spellbook and refuses the catapult; locks are parts of a combined artifact), though the server moves a
			// spellbook. Which one it was is recorded.
			result["source"].String() = sourceInfo->locked ? "combined_part" : sourceSlot == ArtifactPosition::SPELLBOOK
				? "spellbook" : "catapult";
			// Diagnostics: whether the server's checks (CGameHandler::moveArtifact) accept this pack before it is applied.
			const ArtifactPosition target = destinationSlot == ArtifactPosition::FIRST_AVAILABLE
				? ArtifactUtils::getArtAnyPosition(destination, artifact->getTypeId()) : destinationSlot;
			const bool intoBackpack = ArtifactUtils::isSlotBackpack(target);
			const auto * occupant = ArtifactUtils::checkIfSlotValid(*destination, target) ? destination->getArt(target) : nullptr;
			const auto * targetInfo = ArtifactUtils::checkIfSlotValid(*destination, target) ? destination->getSlot(target) : nullptr;
			const bool accepts = gameHandler->isAllowedExchange(source->id, destination->id)
				&& ArtifactUtils::checkIfSlotValid(*destination, target)
				&& (intoBackpack || artifact->canBePutAt(destination, target, true))
				&& !sourceInfo->locked && !(targetInfo && targetInfo->locked)
				&& !(intoBackpack && artifact->getType()->isBig())
				&& sourceSlot != ArtifactPosition::MACH4 && target != ArtifactPosition::MACH4
				&& !(intoBackpack && !ArtifactUtils::isBackpackFreeSlots(destination))
				&& !(sourceSlot == target && source == destination)
				&& !(occupant && !intoBackpack && !occupant->canBePutAt(source, sourceSlot, true));
			result["server_accepts"].Bool() = accepts;
			result["destination_slot"].Integer() = target.num;
			result["destination_occupied"].Bool() = occupant != nullptr;
			result["same_holder"].Bool() = source == destination;
			return verdict("source_locked");
		}
		if(vstd::contains(ArtifactUtils::unmovableSlots(), destinationSlot) || (source == destination && sourceSlot == destinationSlot))
			return verdict("destination_not_offered");
		const bool backpack = ArtifactUtils::isSlotBackpack(destinationSlot);
		if(backpack)
		{
			// Offered backpack destinations: each existing position and one past the end (ExplorerRL slots()).
			const auto size = destination->artifactsInBackpack.size();
			const int64_t index = destinationSlot - ArtifactPosition::BACKPACK_START;
			result["backpack_index"].Integer() = index;
			result["backpack_size"].Integer() = static_cast<int64_t>(size);
			if(index < 0 || static_cast<uint64_t>(index) > size || !explorer_rl::backpackInsertionFits(size,
				source == destination && ArtifactUtils::isSlotBackpack(sourceSlot), index))
				return verdict("unsupported_backpack_position");
		}
		else if(!vstd::contains(ArtifactUtils::allWornSlots(), destinationSlot))
			return verdict("destination_not_offered");
		const auto * occupied = destination->getArt(destinationSlot, false);
		const auto * destinationInfo = destination->getSlot(destinationSlot);
		if(destinationInfo && destinationInfo->locked)
			return verdict("destination_locked");
		if(backpack ? artifact->getType()->isBig() || !ArtifactUtils::isBackpackFreeSlots(destination)
			: !artifact->canBePutAt(destination, destinationSlot, true) || (occupied && !occupied->canBePutAt(source, sourceSlot, true)))
			return verdict("not_accepted");
		return verdict("exact");
	}

	/// Diagnostic (VCMI_EXPERIMENT_LABEL_MUTANTS=1): altered copies of a recorded trade or artifact move, judged on the
	/// same state and never applied, each with the verdicts it must get.
	JsonNode tradeOrArtifactMutants(const CPackForServer & pack, const PlayerColor color, const CCallback * callback)
	{
		JsonNode list;
		list.Vector();
		const auto add = [&](const char * name, const JsonNode & judged, std::vector<std::string> expected)
		{
			JsonNode entry;
			entry["name"].String() = name;
			entry["status"].String() = judged["status"].String();
			entry["as_expected"].Bool() = vstd::contains(expected, entry["status"].String());
			list.Vector().push_back(entry);
		};
		const auto & map = gameHandler->gameState().getMap();
		ObjectInstanceID enemyTown, enemyHero;
		for(const auto & town : map.getObjects<CGTownInstance>())
			if(town->getOwner().isValidPlayer() && town->getOwner() != color && !enemyTown.hasValue())
				enemyTown = town->id;
		for(const auto id : map.getHeroesOnMap())
			if(const auto * hero = dynamic_cast<const CGHeroInstance *>(map.getObject(id)))
				if(hero->getOwner().isValidPlayer() && hero->getOwner() != color && !enemyHero.hasValue())
					enemyHero = id;
		const auto eligible = [&](const JsonNode & judged)
		{
			const auto & status = judged["status"].String();
			return status != "panel_not_in_profile" && status != "not_its_turn" && status != "blocked_by_pending_query"
				&& status != "eligibility_unknown";
		};
		if(const auto * trade = dynamic_cast<const TradeOnMarketplace *>(&pack); trade && eligible(checkTrade(*trade, color, callback)))
		{
			const auto copy = [&]() { return *trade; };
			auto same = copy();
			same.r2 = {TradeItemBuy(same.r1.front().as<GameResID>())};
			add("same_resource", checkTrade(same, color, callback), {"resources_not_offered"});
			auto mode = copy();
			mode.mode = EMarketMode::RESOURCE_PLAYER;
			add("other_mode", checkTrade(mode, color, callback), {"unsupported_mode"});
			auto hero = copy();
			hero.heroId = ObjectInstanceID(0);
			add("with_hero", checkTrade(hero, color, callback), {"different_hero"});
			const auto original = checkTrade(*trade, color, callback);
			if(original["status"].String() == "exact" && original["give"].Integer() > 1)
			{
				auto odd = copy();
				odd.val.front() += 1;
				add("amount_not_multiple", checkTrade(odd, color, callback), {"amount_not_multiple"});
			}
			if(original["status"].String() == "exact")
			{
				auto over = copy();
				const auto give = original["give"].Integer();
				over.val.front() = static_cast<ui32>((callback->getResourceAmount(trade->r1.front().as<GameResID>()) / give + 1) * give);
				add("more_than_stock", checkTrade(over, color, callback), {"count_outside_offer"});
			}
			if(enemyTown.hasValue())
			{
				auto enemy = copy();
				enemy.marketId = enemyTown;
				add("enemy_town", checkTrade(enemy, color, callback), {"market_unseen", "town_not_own"});
			}
		}
		else if(const auto * move = dynamic_cast<const ExchangeArtifacts *>(&pack); move && eligible(checkArtifactMove(*move, color, callback)))
		{
			auto unmovable = *move;
			unmovable.dst.slot = ArtifactPosition::SPELLBOOK;
			if(move->dst.slot != ArtifactPosition::SPELLBOOK)
				add("to_spellbook_slot", checkArtifactMove(unmovable, color, callback), {"destination_not_offered"});
			if(const auto * holder = dynamic_cast<const CGHeroInstance *>(map.getObject(move->dst.artHolder)))
			{
				auto beyond = *move;
				beyond.dst.slot = ArtifactPosition(ArtifactPosition::BACKPACK_START + static_cast<int>(holder->artifactsInBackpack.size()) + 1);
				const auto judged = checkArtifactMove(beyond, color, callback);
				if(judged["status"].String() != "not_shown_together" && judged["status"].String() != "unsupported_town_heroes")
					add("backpack_beyond_end", judged, {"unsupported_backpack_position", "source_locked"}); // a locked source fails first
			}
			auto self = *move;
			self.dst = self.src;
			add("same_slot", checkArtifactMove(self, color, callback), {"destination_not_offered", "source_locked", "no_artifact"});
			if(enemyHero.hasValue())
			{
				auto enemy = *move;
				enemy.dst.artHolder = enemyHero;
				// An open exchange blocks a move to any other hero by the server's query rule, before ownership is looked at.
				add("enemy_hero", checkArtifactMove(enemy, color, callback), {"holder_unseen", "holder_not_own", "blocked_by_pending_query"});
			}
		}
		return list;
	}

	/// The recorded one-step moves of one hero that directly follow the input being checked (no input of any player
	/// between them), up to 32: their input index, tile and transit. Decoding is read-only.
	std::vector<std::tuple<size_t, int3, bool>> followingMoves(const CGHeroInstance & hero, int player)
	{
		std::vector<std::tuple<size_t, int3, bool>> moves;
		if(!replayRecords)
			return moves;
		const auto & records = *replayRecords;
		for(size_t index = replayIndex + 2; index < records.size() && moves.size() < 32; index += 2)
		{
			const auto & input = records[index];
			if(input["kind"].String() != "input" || input["player"].Integer() != player)
				break;
			std::unique_ptr<CPack> decoded;
			try
			{
				decoded = decodePack(fromHex(input["pack"].String()), &gameHandler->gameInfo());
			}
			catch(const std::exception &)
			{
				break;
			}
			const auto * move = dynamic_cast<const MoveHero *>(decoded.get());
			if(!move || move->hid != hero.id || move->path.size() != 1)
				break;
			moves.emplace_back(index, hero.convertToVisitablePos(move->path.front()), move->transit);
		}
		return moves;
	}

	/// --labels for a one-step move that is not a whole interface route by itself: "exact" when, with the following
	/// recorded moves of the hero, it begins the command sequence the interface issues for move_to to one of those
	/// tiles. The interface plans the whole route (planRoute) and sends its steps one by one with their transit, so
	/// the recorded steps up to that tile must equal the plan exactly; the shortest such route is taken. The rest of the
	/// route is then expected as continuations. Returns null when no route matches.
	JsonNode routeRun(const CGHeroInstance & hero, int player, const int3 & step, bool transit, const CCallback & callback)
	{
		auto moves = followingMoves(hero, player);
		moves.insert(moves.begin(), {replayIndex, step, transit});
		for(size_t length = 2; length <= moves.size(); ++length)
		{
			const int3 target = std::get<1>(moves[length - 1]);
			if(target == hero.visitablePos())
				break; // a recorded step back onto the start tile is no move_to target
			const auto plan = explorer_rl::planRoute(callback, hero, target, false, labelNativeCommands());
			if(!plan.known || plan.steps.size() != length)
				continue;
			bool equal = true;
			for(size_t i = 0; i < length && equal; ++i)
				equal = plan.steps[i].position == std::get<1>(moves[i]) && plan.steps[i].transit == std::get<2>(moves[i])
					&& !plan.steps[i].teleport;
			if(!equal)
				continue;
			PendingRoute pending{hero.id, target, {moves.begin() + 1, moves.begin() + length}};
			pendingRoutes[player] = std::move(pending);
			JsonNode result;
			result["kind"].String() = "move_to";
			result["status"].String() = "exact";
			result["route_steps"].Integer() = static_cast<int64_t>(length);
			return result;
		}
		return JsonNode();
	}

	/// Diagnostics only, for a one-step move no interface route matches: the recorded run of the hero's moves up to
	/// the first tile the native planner reaches (its landing), compared step by step with that plan.
	JsonNode routeDiagnostic(const CGHeroInstance & hero, int player, const int3 & step, bool transit, const CCallback & callback)
	{
		JsonNode result;
		auto moves = followingMoves(hero, player);
		moves.insert(moves.begin(), {replayIndex, step, transit});
		if(const auto * tile = callback.getTile(step, false))
			result["step_blocked"].Bool() = tile->blocked();
		for(size_t length = 1; length <= moves.size() && length <= 64; ++length)
		{
			const int3 target = std::get<1>(moves[length - 1]);
			if(target == hero.visitablePos())
				break;
			const auto plan = explorer_rl::planRoute(callback, hero, target, false, labelNativeCommands());
			if(!plan.known)
				continue;
			result["run_length"].Integer() = static_cast<int64_t>(length);
			result["plan_length"].Integer() = static_cast<int64_t>(plan.steps.size());
			bool positions = plan.steps.size() == length;
			int64_t transits = 0;
			bool effectless = true, teleport = false;
			for(size_t i = 0; i < length && positions; ++i)
			{
				positions = plan.steps[i].position == std::get<1>(moves[i]);
				teleport = teleport || plan.steps[i].teleport;
				if(positions && plan.steps[i].transit != std::get<2>(moves[i]))
				{
					++transits;
					const auto * tile = callback.getTile(std::get<1>(moves[i]), false);
					effectless = effectless && tile && !tile->blocked() && sameWithoutTransit(std::get<1>(moves[i]), callback);
				}
			}
			result["positions_equal"].Bool() = positions;
			if(positions)
			{
				result["transit_differences"].Integer() = transits;
				result["transit_differences_effectless"].Bool() = effectless;
				result["plan_teleport"].Bool() = teleport;
			}
			return result;
		}
		result["run_length"].Integer() = static_cast<int64_t>(moves.size());
		result["no_landing"].Bool() = true;
		return result;
	}

	/// Diagnostics only: a MetaString's serialized pools (operations, local string pairs, text ids, numbers, raw strings).
	static JsonNode metaStringStructure(const MetaString & text)
	{
		MetaStringDump dump;
		auto copy = text;
		copy.serialize(dump);
		return dump.node;
	}

	/// --labels: the interface action a recorded command would be and whether exactly this command is among that
	/// action's legal choices for its player now (see the file's head comment). Reads the player's callback only.
	JsonNode checkLabel(const CPackForServer & pack, int player, const CCallback * callback)
	{
		JsonNode result;
		const auto verdict = [&result](const char * kind, const char * status)
		{
			if(kind)
				result["kind"].String() = kind;
			result["status"].String() = status;
			return result;
		};
		const PlayerColor color(player);
		if(dynamic_cast<const MakeAction *>(&pack))
			return verdict(nullptr, "battle_action");
		if(dynamic_cast<const AdvInterfaceReady *>(&pack))
			return verdict(nullptr, "technical");
		if(!callback)
			return verdict(nullptr, "no_player_callback");
		if(dynamic_cast<const EndTurn *>(&pack))
			return verdict("end_turn", callback->isPlayerMakingTurn(color) ? "exact" : "not_its_turn");
		if(const auto * move = dynamic_cast<const MoveHero *>(&pack))
		{
			const auto * hero = callback->getHero(move->hid);
			if(!hero || hero->getOwner() != color)
				return verdict("move_to", "hero_not_own");
			lastMoves[player] = {move->hid, replayIndex};
			if(move->path.size() != 1)
				return verdict("move_to", "not_one_step");
			const int3 step = hero->convertToVisitablePos(move->path.front());
			// Diagnostics only (later inputs): whether this is the next step of the route the player's later moves
			// identified at the run's first step (routeRun), and whether choosing that target again plans the rest.
			JsonNode future;
			auto pending = pendingRoutes.find(player);
			if(pending != pendingRoutes.end())
			{
				auto & route = pending->second;
				const bool expected = !route.steps.empty() && std::get<0>(route.steps.front()) == replayIndex
					&& route.hero == move->hid && std::get<1>(route.steps.front()) == step
					&& std::get<2>(route.steps.front()) == move->transit;
				bool replanned = false;
				if(expected)
					try
					{
						const auto plan = explorer_rl::planRoute(*callback, *hero, route.target, false, labelNativeCommands());
						replanned = plan.known && plan.steps.size() == route.steps.size();
						for(size_t i = 0; i < route.steps.size() && replanned; ++i)
							replanned = plan.steps[i].position == std::get<1>(route.steps[i])
								&& plan.steps[i].transit == std::get<2>(route.steps[i]) && !plan.steps[i].teleport;
					}
					catch(const std::exception &)
					{
					}
				future["continuation"].Bool() = expected && replanned;
				if(expected && replanned)
				{
					route.steps.erase(route.steps.begin());
					if(route.steps.empty())
						pendingRoutes.erase(pending);
				}
				else
					pendingRoutes.erase(pending);
			}
			const auto withFuture = [&future](JsonNode judged)
			{
				if(!future.isNull())
					judged["future_route"] = future;
				return judged;
			};
			// The next step of a route the interface could be issuing, from past inputs only (RunCandidates): exact
			// when, as the player's next input after the run's previous step, for the same hero, some candidate
			// continues with this step and its transit, and a move_to to that candidate's destination chosen again
			// now plans exactly its remaining steps (the interface stops a route that anything interrupts).
			const auto previousInput = lastLabelled.find(player);
			auto run = runCandidates.find(player);
			if(run != runCandidates.end())
			{
				auto & candidates = run->second;
				const bool continuing = candidates.hero == move->hid && previousInput != lastLabelled.end()
					&& candidates.lastIndex == previousInput->second && !candidates.plans.empty()
					&& step != hero->visitablePos() && hero->movementPointsRemaining() > 0;
				decltype(candidates.plans) kept;
				if(continuing)
					try
					{
						const explorer_rl::RouteMap now(*callback, *hero, false, labelNativeCommands());
						for(auto & candidate : candidates.plans)
						{
							const auto & next = candidate.second.at(candidates.matched);
							if(next.position != step || next.transit != move->transit || next.teleport)
								continue;
							const auto again = now.plan(candidate.first);
							bool same = again.known && again.steps.size() == candidate.second.size() - candidates.matched;
							for(size_t i = 0; i < again.steps.size() && same; ++i)
							{
								const auto & expected = candidate.second[candidates.matched + i];
								same = again.steps[i].position == expected.position && again.steps[i].transit == expected.transit
									&& again.steps[i].teleport == expected.teleport;
							}
							if(same)
								kept.push_back(std::move(candidate));
						}
					}
					catch(const std::exception &)
					{
						kept.clear();
					}
				if(!kept.empty())
				{
					candidates.boundary = candidates.boundary || candidates.endedHere;
					++candidates.matched;
					candidates.lastIndex = replayIndex;
					candidates.endedHere = false;
					candidates.plans.clear();
					for(auto & candidate : kept)
					{
						if(candidate.second.size() == candidates.matched)
							candidates.endedHere = true;
						else
							candidates.plans.push_back(std::move(candidate));
					}
					auto judged = verdict("move_to_continuation", "exact");
					judged["candidates"].Integer() = static_cast<int64_t>(kept.size());
					judged["segment"].Integer() = candidates.segment;
					return withFuture(judged);
				}
				closeRun(player, "independent");
			}
			const auto runOrVerdict = [&](const char * status)
			{
				if(step != hero->visitablePos() && (!hero->inBoat() || labelNativeCommands()) && hero->movementPointsRemaining() > 0)
				{
					// Diagnostics only: the route the player's later moves identify (routeRun; it keeps pendingRoutes).
					try
					{
						const auto later = routeRun(*hero, player, step, move->transit, *callback);
						future["route_steps"].Integer() = later.isNull() ? 0 : later["route_steps"].Integer();
					}
					catch(const std::exception &)
					{
					}
					// From past inputs only: the move_to destinations reached today whose plan begins with this step and
					// its transit; their routes are this run's candidates.
					try
					{
						const explorer_rl::RouteMap now(*callback, *hero, false, labelNativeCommands());
						RunCandidates candidates{move->hid, replayIndex, 1, false, {}, ++nextSegment[player], replayIndex, false};
						size_t count = 0;
						for(const auto & destination : now.reachableNow())
						{
							auto plan = now.plan(destination);
							if(!plan.known || plan.steps.size() < 2 || plan.steps.front().position != step
								|| plan.steps.front().transit != move->transit || plan.steps.front().teleport)
								continue;
							++count;
							candidates.plans.emplace_back(destination, std::move(plan.steps));
						}
						if(count)
						{
							const auto segment = candidates.segment;
							runCandidates[player] = std::move(candidates);
							auto judged = verdict("move_to", "exact");
							judged["route_candidates"].Integer() = static_cast<int64_t>(count);
							judged["segment"].Integer() = segment;
							return withFuture(judged);
						}
					}
					catch(const std::exception &)
					{
					}
				}
				auto judged = verdict("move_to", status);
				if(!future.isNull())
					judged["future_route"] = future;
				judged["destination"].String() = tileClass(step, *hero, *callback);
				// Diagnostics: the hero's special movement and the destination terrain.
				const auto turn = hero->getTurnInfo(0);
				judged["flying"].Bool() = turn->hasFlyingMovement();
				judged["water_walking"].Bool() = turn->hasWaterWalking();
				if(const auto * tile = callback->getTile(step, false))
					judged["water"].Bool() = tile->isWater();
				judged["recorded_transit"].Bool() = move->transit;
				if(step != hero->visitablePos() && hero->movementPointsRemaining() > 0)
					try
					{
						judged["route"] = routeDiagnostic(*hero, player, step, move->transit, *callback);
					}
					catch(const std::exception &)
					{
					}
				if(std::string(status) == "different_transit")
				{
					if(sameWithoutTransit(step, *callback))
						judged["equivalent"].String() = "transit_flag_without_effect";
					else if(judged["destination"].String() == "teleport_entrance" && move->transit
						&& (!turn->hasFlyingMovement() || !callback->isInTheMap(callback->guardingCreaturePosition(step))))
						transitEntries[player] = {move->hid, replayIndex, step}; // the native plain move visits it
				}
				return judged;
			};
			if(step == hero->visitablePos())
			{
				// move_to reports its hero's own tile as reached. The verdict is unchanged; own_tile says what the
				// hero stands on (from the player's view), since only a teleport entrance is entered this way.
				// With native-commands-v1 the interface's move_to on the own tile is the native visit-object command,
				// offered when the player's view lists another object there (as AdventureMapShortcuts does).
				const bool visit = labelNativeCommands() && !move->transit && callback->getVisitableObjs(step).size() > 1;
				auto judged = verdict("move_to", visit ? "exact" : "stay_or_teleport");
				judged["own_tile"].String() = ownTileClass(*hero, *callback);
				if(visit)
				{
					ownTileVisits[player] = {move->hid, replayIndex};
					// A transit step onto this teleport entrance by this hero as the player's previous input, then this
					// visit: together the native route's one plain move there (moveHero visits what it enters).
					const auto entry = transitEntries.find(player);
					const auto previous = lastLabelled.find(player);
					if(entry != transitEntries.end() && previous != lastLabelled.end()
						&& std::get<0>(entry->second) == move->hid && std::get<1>(entry->second) == previous->second
						&& std::get<2>(entry->second) == step)
					{
						judged["completes_equivalent"].String() = "teleport_entry";
						judged["equivalent_index"].Integer() = static_cast<int64_t>(previous->second);
					}
				}
				return judged;
			}
			if(hero->inBoat() && !labelNativeCommands())
				return verdict("move_to", "sailing"); // outside the base interface's travel modes
			if(hero->movementPointsRemaining() == 0)
				return verdict("move_to", "no_movement_points");
			try
			{
				const auto plan = explorer_rl::planRoute(*callback, *hero, step, false, labelNativeCommands());
				if(!plan.known)
					return runOrVerdict("no_known_route");
				if(plan.steps.empty()) // the route's current-turn prefix does not end on land (or no movement left)
					return runOrVerdict("no_landing_this_turn");
				if(plan.steps.size() != 1 || plan.steps.front().position != step || plan.steps.front().teleport)
					return runOrVerdict("different_route");
				if(plan.steps.front().transit != move->transit)
					return runOrVerdict("different_transit");
				return verdict("move_to", "exact");
			}
			catch(const std::exception &)
			{
				return verdict("move_to", "planner_refused");
			}
		}
		if(const auto * arrange = dynamic_cast<const ArrangeStacks *>(&pack))
		{
			auto judged = checkArrange(*arrange, color, callback);
			static const bool mutants = std::getenv("VCMI_EXPERIMENT_LABEL_MUTANTS") != nullptr;
			if(mutants)
				judged["mutants"] = arrangeMutants(*arrange, color, callback);
			return judged;
		}
		if(const auto * upgrade = dynamic_cast<const UpgradeCreature *>(&pack))
			return checkUpgrade(*upgrade, color, callback);
		if(const auto * disband = dynamic_cast<const DisbandCreature *>(&pack))
			return checkDisband(*disband, color, callback);
		if(const auto * boat = dynamic_cast<const BuildBoat *>(&pack))
			return checkBuildBoat(*boat, color, callback);
		if(const auto * swap = dynamic_cast<const GarrisonHeroSwap *>(&pack))
			return checkGarrisonSwap(*swap, color, callback);
		if(const auto * buy = dynamic_cast<const BuyArtifact *>(&pack))
			return checkBuyArtifact(*buy, color, callback);
		if(const auto * cast = dynamic_cast<const CastAdvSpell *>(&pack))
			return checkAdventureSpell(*cast, color, callback);
		if(dynamic_cast<const TradeOnMarketplace *>(&pack) || dynamic_cast<const ExchangeArtifacts *>(&pack))
		{
			const auto * trade = dynamic_cast<const TradeOnMarketplace *>(&pack);
			auto judged = trade ? checkTrade(*trade, color, callback)
				: checkArtifactMove(dynamic_cast<const ExchangeArtifacts &>(pack), color, callback);
			static const bool mutants = std::getenv("VCMI_EXPERIMENT_LABEL_MUTANTS") != nullptr;
			if(mutants)
				judged["mutants"] = tradeOrArtifactMutants(pack, color, callback);
			return judged;
		}
		if(const auto * build = dynamic_cast<const BuildStructure *>(&pack))
		{
			const auto * town = dynamic_cast<const CGTownInstance *>(callback->getObj(build->tid, false));
			if(!town || town->getOwner() != color)
				return verdict("construct", "town_not_own");
			const auto state = callback->canBuildStructure(town, build->bid);
			result["building_state"].Integer() = static_cast<int64_t>(state);
			return verdict("construct", state == EBuildingState::ALLOWED ? "exact" : "not_allowed");
		}
		if(const auto * recruit = dynamic_cast<const RecruitCreatures *>(&pack))
		{
			const auto * object = callback->getObj(recruit->tid, false);
			const auto * dwelling = dynamic_cast<const CGDwelling *>(object);
			const auto * army = dynamic_cast<const CArmedInstance *>(callback->getObj(recruit->dst, false));
			const auto * town = dynamic_cast<const CGTownInstance *>(object);
			const char * kind = town ? "recruit" : "recruit_at_dwelling";
			if(!dwelling || !army || army->getOwner() != color
				|| (dwelling->getOwner() != color && dwelling->getOwner() != PlayerColor::UNFLAGGABLE))
				return verdict(kind, "not_own");
			if(town ? (army != town && army != town->getGarrisonHero() && army != town->getVisitingHero())
				: army->visitablePos() != dwelling->visitablePos())
				return verdict(kind, "destination_not_present");
			int64_t available = -1;
			for(size_t level = 0; level < dwelling->creatures.size(); ++level)
				if((recruit->level == -1 || static_cast<int>(level) == recruit->level)
					&& vstd::contains(dwelling->creatures[level].second, recruit->crid))
					available = std::max<int64_t>(available, dwelling->creatures[level].first);
			if(available < 0)
				return verdict(kind, "not_offered");
			if(recruit->amount < 1 || recruit->amount > available)
				return verdict(kind, "amount_outside_offer");
			const auto * creature = recruit->crid.toCreature();
			if(creature->maxAmount(callback->getResourceAmount()) < static_cast<int>(recruit->amount))
				return verdict(kind, "not_affordable");
			// War machines go to the hero's equipment, not to an army slot (as CGameHandler::recruitCreatures).
			if(creature->warMachine == ArtifactID::NONE && !army->getSlotFor(recruit->crid).validSlot())
				return verdict(kind, "no_slot");
			return verdict(kind, "exact");
		}
		if(const auto * hire = dynamic_cast<const HireHero *>(&pack))
		{
			const auto * object = callback->getObj(hire->tid, false);
			const auto * town = dynamic_cast<const CGTownInstance *>(object);
			const char * kind = town ? "hire_hero" : "hire_hero_at_tavern";
			if(!object)
				return verdict(kind, "tavern_unseen");
			bool offered = false;
			for(const auto * hero : callback->getAvailableHeroes(object))
				offered = offered || (hero && hero->getHeroTypeID() == hire->hid);
			if(!offered)
				return verdict(kind, "not_offered");
			if(callback->getResourceAmount(EGameResID::GOLD) < GameConstants::HERO_GOLD_COST)
				return verdict(kind, "not_affordable");
			const auto & settings = callback->getSettings();
			if(callback->getHeroCount(color, false) >= settings.getInteger(EGameSettings::HEROES_PER_PLAYER_ON_MAP_CAP)
				|| callback->getHeroCount(color, true) >= settings.getInteger(EGameSettings::HEROES_PER_PLAYER_TOTAL_CAP))
				return verdict(kind, "hero_limit");
			if(town && (callback->getPlayerRelations(town->getOwner(), color) == PlayerRelations::ENEMIES
				|| !town->hasBuilt(BuildingID::TAVERN) || town->getVisitingHero()))
				return verdict(kind, "tavern_unavailable");
			if(!town)
			{
				// A map tavern sells only to the player's hero standing on it.
				bool visited = false;
				for(const auto * visitor : callback->getVisitableObjs(object->visitablePos(), false))
					if(const auto * hero = dynamic_cast<const CGHeroInstance *>(visitor))
						visited = visited || hero->getOwner() == color;
				if(!visited)
					return verdict(kind, "tavern_unavailable");
			}
			return verdict(kind, "exact");
		}
		if(const auto * reply = dynamic_cast<const QueryReply *>(&pack))
		{
			const auto query = gameHandler->queries->getQuery(reply->qid);
			const bool own = query && std::find(query->players.begin(), query->players.end(), color) != query->players.end();
			if(const auto * teleport = dynamic_cast<const CTeleportDialogQuery *>(query.get()))
			{
				// Without native commands the interface has no exit action; teleport_reply classifies the reply.
				if(!labelNativeCommands())
				{
					auto judged = verdict(nullptr, "no_interface_type");
					judged["teleport_reply"].String() = teleportReplyClass(*teleport, *reply, own, *callback);
					return judged;
				}
				auto judged = teleportAnswer(*teleport, *reply, own, player, callback);
				judged["teleport_reply"].String() = teleportReplyClass(*teleport, *reply, own, *callback);
				return judged;
			}
			if(dynamic_cast<const CGarrisonDialogQuery *>(query.get()) || dynamic_cast<const OpenWindowQuery *>(query.get()))
				return verdict("close", own ? "exact" : "not_own");
			if(const auto * levelUp = dynamic_cast<const CHeroLevelUpDialogQuery *>(query.get()))
			{
				if(!own)
					return verdict("choose_level_up", "not_own");
				const auto offered = static_cast<int64_t>(levelUp->hlu.skills.size());
				const int64_t answer = reply->reply ? *reply->reply : -1;
				return verdict("choose_level_up", (offered ? answer >= 0 && answer < offered : answer == 0) ? "exact" : "reply_not_offered");
			}
			if(const auto * blocking = dynamic_cast<const CBlockingDialogQuery *>(query.get()))
			{
				if(!own)
					return verdict("choose_dialog", "not_own");
				try
				{
					const auto dialog = explorer_rl::normalizeDialog(blocking->bd.text, blocking->bd.components,
						blocking->bd.selection(), blocking->bd.cancel(), labelNativeCommands());
					result["family"].String() = dialog.panel["family"].String();
					const bool offered = reply->reply && vstd::contains(dialog.replies, *reply->reply);
					return verdict("choose_dialog", offered ? "exact" : "reply_not_offered");
				}
				catch(const std::exception &)
				{
					// Diagnostics of the dialog shown to the player (its text and component kinds), to find the families
					// the interface lacks. Not a policy feature.
					auto & shown = result["dialog"];
					shown["text"].String() = blocking->bd.text.toString().substr(0, 80);
					shown["selection"].Bool() = blocking->bd.selection();
					shown["cancel"].Bool() = blocking->bd.cancel();
					for(const auto & component : blocking->bd.components)
					{
						JsonNode item;
						item["type"].Integer() = static_cast<int64_t>(component.type);
						item["subtype"].Integer() = component.subType.getNum();
						if(component.value)
							item["value"].Integer() = *component.value;
						shown["components"].Vector().push_back(std::move(item));
					}
					shown["structure"] = metaStringStructure(blocking->bd.text);
					return verdict("choose_dialog", "dialog_not_supported");
				}
			}
			return verdict(nullptr, "no_interface_type");
		}
		return verdict(nullptr, "unchecked");
	}
#endif

	/// One --demonstrations line for a recorded input, before it is applied (see the file's head comment).
	void writeDemonstration(const JsonNode & input, const CPackForServer & pack)
	{
		if(!demonstrations.is_open())
			return;
		PhaseTimer timer(timings["demonstrations"]);
		const auto & state = gameHandler->gameState();
		const auto & map = state.getMap();
		const int player = static_cast<int>(input["player"].Integer());
		JsonNode line;
		line["seq"].Integer() = input["seq"].Integer();
		line["player"].Integer() = player;
		line["day"].Integer() = state.getDate(Date::DAY);
		line["type"].Integer() = input["type"].Integer();
		JsonNode detail;
		detail.Struct();
		std::vector<int64_t> objects; // the objects the command names
		std::vector<int3> tiles; // the map tiles it names, as visitable positions
		const auto name = [&](ObjectInstanceID id)
		{
			if(id.hasValue())
				objects.push_back(id.getNum());
		};
		const auto tile = [](const int3 & value)
		{
			JsonNode node;
			for(const int64_t part : {int64_t{value.x}, int64_t{value.y}, int64_t{value.z}})
				node.Vector().emplace_back(part);
			return node;
		};
		const CCallback * callback = callbacks.count(player) ? callbacks.at(player).get() : nullptr;
		if(const auto * move = dynamic_cast<const MoveHero *>(&pack))
		{
			name(move->hid);
			const auto * hero = dynamic_cast<const CGHeroInstance *>(map.getObject(move->hid));
			for(const auto & step : move->path)
				tiles.push_back(hero ? hero->convertToVisitablePos(step) : step);
			detail["steps"].Integer() = static_cast<int64_t>(move->path.size());
			detail["transit"].Bool() = move->transit;
			if(!tiles.empty())
				detail["to"] = tile(tiles.back());
			if(hero)
				detail["from"] = tile(hero->visitablePos());
		}
		else if(const auto * arrange = dynamic_cast<const ArrangeStacks *>(&pack))
		{
			detail["what"].Integer() = arrange->what;
			detail["same_army"].Bool() = arrange->id1 == arrange->id2;
			name(arrange->id1);
			name(arrange->id2);
		}
		else if(const auto * recruit = dynamic_cast<const RecruitCreatures *>(&pack))
		{
			name(recruit->tid);
			name(recruit->dst);
			detail["creature"].Integer() = recruit->crid.getNum();
			detail["amount"].Integer() = recruit->amount;
			const auto * source = map.getObject(recruit->tid);
			detail["from_town"].Bool() = source && source->ID == Obj::TOWN;
		}
		else if(const auto * trade = dynamic_cast<const TradeOnMarketplace *>(&pack))
		{
			name(trade->marketId);
			name(trade->heroId);
			detail["mode"].Integer() = static_cast<int64_t>(trade->mode);
			detail["lots"].Integer() = static_cast<int64_t>(trade->r1.size());
			const auto * market = map.getObject(trade->marketId);
			detail["market"].Integer() = market ? market->ID.getNum() : -1;
		}
		else if(const auto * exchange = dynamic_cast<const ExchangeArtifacts *>(&pack))
		{
			name(exchange->src.artHolder);
			name(exchange->dst.artHolder);
			detail["same_holder"].Bool() = exchange->src.artHolder == exchange->dst.artHolder;
		}
		else if(const auto * build = dynamic_cast<const BuildStructure *>(&pack))
		{
			name(build->tid);
			detail["building"].Integer() = build->bid.getNum();
		}
		else if(const auto * cast = dynamic_cast<const CastAdvSpell *>(&pack))
		{
			name(cast->hid);
			detail["spell"].Integer() = cast->sid.getNum();
			detail["target"] = tile(cast->pos);
			if(map.isInTheMap(cast->pos))
				detail["target_seen"].Bool() = callback && callback->isVisible(cast->pos);
		}
		else if(const auto * swap = dynamic_cast<const GarrisonHeroSwap *>(&pack))
			name(swap->tid);
		else if(const auto * disband = dynamic_cast<const DisbandCreature *>(&pack))
			name(disband->id);
		else if(const auto * upgrade = dynamic_cast<const UpgradeCreature *>(&pack))
		{
			name(upgrade->id);
			detail["creature"].Integer() = upgrade->cid.getNum();
		}
		else if(const auto * hire = dynamic_cast<const HireHero *>(&pack))
		{
			name(hire->tid);
			detail["hero"].Integer() = hire->hid.getNum();
			bool offered = false;
			if(callback)
				if(const auto * tavern = map.getObject(hire->tid))
					for(const auto * hero : callback->getAvailableHeroes(tavern))
						offered = offered || (hero && hero->getHeroTypeID() == hire->hid);
			detail["offered"].Bool() = offered;
		}
		else if(const auto * buy = dynamic_cast<const BuyArtifact *>(&pack))
		{
			name(buy->hid);
			detail["artifact"].Integer() = buy->aid.getNum();
		}
		else if(const auto * boat = dynamic_cast<const BuildBoat *>(&pack))
			name(boat->objid);
		else if(const auto * reply = dynamic_cast<const QueryReply *>(&pack))
		{
			const auto query = gameHandler->queries->getQuery(reply->qid);
			detail["query"].String() = queryKind(query.get());
			detail["own"].Bool() = query && std::find(query->players.begin(), query->players.end(), PlayerColor(player)) != query->players.end();
			if(reply->reply)
				detail["reply"].Integer() = *reply->reply;
			if(const auto * blocking = dynamic_cast<const CBlockingDialogQuery *>(query.get()))
				detail["flags"].Integer() = blocking->bd.flags;
		}
		else if(const auto * action = dynamic_cast<const MakeAction *>(&pack))
		{
			detail["action"].Integer() = static_cast<int64_t>(action->ba.actionType);
			const auto * battle = state.getBattle(action->battleID);
			detail["side_player"].Integer() = battle ? battle->getSidePlayer(action->ba.side).getNum() : -2;
		}
		line["detail"] = detail;
#ifdef HEROES_CONTEXTUAL_REPLAY
		if(labels)
		{
			PhaseTimer labelTimer(timings["labels"]);
			line["label"] = checkLabel(pack, player, callback);
			// A run closes at the player's next input that does not continue it (moves close it in checkLabel).
			if(!dynamic_cast<const MoveHero *>(&pack))
				closeRun(player, dynamic_cast<const QueryReply *>(&pack) || dynamic_cast<const MakeAction *>(&pack)
					? "interaction" : "independent");
			if(const auto closed = runClosures.find(player); closed != runClosures.end())
			{
				line["label"]["closed_segment"] = closed->second;
				runClosures.erase(closed);
			}
			lastLabelled[player] = replayIndex;
		}
#endif
		if(callback)
		{
			const auto snapshot = explorer_rl::captureVisible(explorer_rl::CallbackWorld{*callback, PlayerColor(player), callback->getMapSize()});
			line["view"].String() = digestHex(explorer_rl::snapshotDigest(snapshot));
			int64_t explored = 0;
			for(const auto value : snapshot.tiles)
				explored += value ? 1 : 0;
			line["explored"].Integer() = explored;
			line["visible_objects"].Integer() = static_cast<int64_t>(snapshot.objects.size());
			auto & unseenObjects = line["unseen_objects"].Vector();
			unseenObjects.clear();
			for(const auto id : objects)
			{
				const auto * object = map.getObject(ObjectInstanceID(static_cast<si32>(id)));
				const bool own = object && object->getOwner() == PlayerColor(player);
				if(!own && !snapshot.objects.count(id))
					unseenObjects.emplace_back(id);
			}
			int64_t unseenTiles = 0;
			for(const auto & place : tiles)
			{
				const bool inside = map.isInTheMap(place);
				const size_t index = inside ? place.x + snapshot.width * (place.y + static_cast<size_t>(snapshot.height) * place.z) : 0;
				unseenTiles += inside && snapshot.tiles[index] ? 0 : 1;
			}
			line["unseen_tiles"].Integer() = unseenTiles;
		}
		demonstrations << jsonLine(line) << '\n';
	}

	void writeTraceMap()
	{
		if(!trace.is_open())
			return;
		const auto & map = gameHandler->gameState().getMap();
		JsonNode header;
		header["kind"].String() = "map";
		header["width"].Integer() = map.width;
		header["height"].Integer() = map.height;
		header["levels"].Integer() = map.levels();
		auto & terrain = header["terrain"].Vector();
		for(int z = 0; z < map.levels(); ++z)
			for(int y = 0; y < map.height; ++y)
				for(int x = 0; x < map.width; ++x)
					terrain.emplace_back(static_cast<int64_t>(map.getTile(int3(x, y, z)).getTerrainID().getNum()));
		trace << jsonLine(header) << '\n';
	}

public:
	void loadObservations(const boost::filesystem::path & directory)
	{
		for(int player = 0; player < PlayerColor::PLAYER_LIMIT_I; ++player)
		{
			const auto path = directory / ("observations-p" + std::to_string(player) + ".jsonl");
			if(!boost::filesystem::exists(path))
				continue;
			int64_t last = 1; // a capture follows at least the client's first applied pack
			int64_t loaded = 0;
			for(const auto & line : readLines(path))
			{
				const auto & kind = line["kind"].String();
				ObservationRecord record{player, kind, line[kind == "capture" ? "sequence" : "index"].Integer(),
					static_cast<uint16_t>(line["pack_type"].Integer()), line["digest"].String()};
				const std::string stage = "observation p" + std::to_string(player) + " " + kind + " " + std::to_string(record.number);
				if(kind != "capture" && kind != "message")
					throw Divergence(stage, "kind", "capture or message", text(line["kind"]));
				const auto & pack = line["pack"];
				if(pack.getType() != JsonNode::JsonType::DATA_INTEGER || pack.Integer() < last)
					throw Divergence(stage, "pack", "a client pack position of at least " + std::to_string(last), jsonLine(pack));
				last = pack.Integer();
				observations.emplace(static_cast<uint64_t>(last), record);
				++loaded;
			}
			observationsLoaded[player] = loaded;
			observationsChecked[player] = 0;
		}
	}

	void openTrace(const std::string & path)
	{
		trace.open(path, std::ios::out | std::ios::trunc);
		if(!trace)
			throw std::runtime_error("Cannot write " + path);
	}

	void openDemonstrations(const std::string & path)
	{
		demonstrations.open(path, std::ios::out | std::ios::trunc);
		if(!demonstrations)
			throw std::runtime_error("Cannot write " + path);
	}

	void checkLabels() { labels = true; }

	void loadLegacyRemovals(const std::string & path, const JsonNode & start)
	{
		for(const auto & entry : readLines(path))
		{
			if(!entry.isStruct() || !entry["start"].isString() || entry["start"].String() != start["digest"].String()
				|| entry["out"].getType() != JsonNode::JsonType::DATA_INTEGER || entry["out"].Integer() < 0
				|| !entry["ids"].isVector() || entry["ids"].Vector().size() < 2)
				throw std::runtime_error("Invalid legacy removal order or wrong recording");
			std::vector<uint32_t> ids;
			for(const auto & id : entry["ids"].Vector())
			{
				if(id.getType() != JsonNode::JsonType::DATA_INTEGER || id.Integer() < 0
					|| id.Integer() > std::numeric_limits<uint32_t>::max()
					|| vstd::contains(ids, static_cast<uint32_t>(id.Integer())))
					throw std::runtime_error("Invalid legacy obstacle ID");
				ids.push_back(static_cast<uint32_t>(id.Integer()));
			}
			if(!server.legacyRemovals.emplace(static_cast<uint64_t>(entry["out"].Integer()), std::move(ids)).second)
				throw std::runtime_error("Duplicate legacy removal packet");
		}
		if(server.legacyRemovals.empty())
			throw std::runtime_error("No legacy removal orders");
	}

	/// Diagnostic only: keep replaying past a boundary whose state digest differs, to find whether and where the
	/// difference becomes visible in what the server sends. Every other check still stops the replay, and a replay
	/// with any noted mismatch never verifies.
	void tolerateStateMismatches() { tolerateState = true; stateMismatches.Vector().clear(); }

	JsonNode stateMismatchReport() const
	{
		JsonNode result;
		result["count"].Integer() = stateMismatchCount;
		result["first"] = stateMismatches;
		return result;
	}

#ifdef HEROES_CONTEXTUAL_REPLAY
	void setContextual(ContextualReplay & value) { contextual = &value; }
#endif
	JsonNode run(const std::vector<JsonNode> & records, bool allowPlatformMismatch, bool prefix, const std::string & workDirectory)
	{
		if(records.size() < 2 || records[0]["kind"].String() != "init" || records[1]["kind"].String() != "start")
			throw std::runtime_error("Replay log must begin with init and start records");
		const auto & init = records[0];
		expectEqual("header", "schema", SCHEMA, init["schema"].String());
		expectEqual("header", "vcmi_version", GameConstants::VCMI_VERSION, init["vcmi_version"].String());
		expectEqual("header", "serialization_version", std::to_string(static_cast<int>(ESerializationVersion::CURRENT)), text(init["serialization_version"]));
		if(!allowPlatformMismatch)
			expectEqual("header", "platform", init["platform"].String(), platform());
		if(init["turn_timers"].Bool())
			throw std::runtime_error("Replays require games without turn timers");
		if(init["human_players"].isNull() || init["human_players"].Integer() >= 2)
			throw std::runtime_error("Replays require games with fewer than two human players");

		for(const auto & connection : init["connections"].Vector())
			for(const auto & player : connection["players"].Vector())
				server.connections[static_cast<int>(connection["id"].Integer())].insert(static_cast<int>(player.Integer()));
		for(const auto & host : init["hosts"].Vector())
			server.hosts.insert(static_cast<int>(host.Integer()));
		server.clientConnection = static_cast<int>(init["client_connection"].Integer());

		{
			Settings seed = settings.write["server"]["seed"];
			seed->Integer() = init["seed"].Integer();
		}
		// The game handler applies these exactly as in the recorded run. The
		// experiment directory only has to exist for its checks: the replay
		// records nothing, and the client code that writes evidence is absent.
		unsetEnvironment("VCMI_EXPERIMENT_REPLAY");
		unsetEnvironment("VCMI_RECORD_DIR");
		if(init["no_cheats"].isNull())
			unsetEnvironment("VCMI_EXPERIMENT_NO_CHEATS");
		else
			setEnvironment("VCMI_EXPERIMENT_NO_CHEATS", init["no_cheats"].String().c_str());
		setEnvironment("VCMI_EXPERIMENT_DIR", workDirectory.c_str());

		StartInfo startInfo;
		decodeStartInfo(fromHex(init["start_info"].String()), startInfo);
		{
			PhaseTimer timer(timings["episode_init"]);
			gameHandler = std::make_unique<CGameHandler>(server);
			server.gameHandler = gameHandler.get();
			Load::ProgressAccumulator progress;
			gameHandler->init(&startInfo, progress);
		}
		{ PhaseTimer timer(timings["state_verification"]); expectState("init", init, *gameHandler); }
#ifdef HEROES_CONTEXTUAL_REPLAY
		if(contextual)
		{
			contextual->initialize(*gameHandler->gs);
			server.clientPackProduced = [this](const CPackForClient & pack) { contextual->packet(pack); };
		}
#endif

		for(const auto & [connection, players] : server.connections)
			if(connection == server.clientConnection)
				for(const int player : players)
					if(player >= 0 && player < PlayerColor::PLAYER_LIMIT_I)
						callbacks[player] = std::make_shared<CCallback>(gameHandler->gs, PlayerColor(player), nullptr);
		server.clientPackApplied = [this](uint16_t type) { checkObservations(type); };
		writeTraceMap();

		{
			PhaseTimer timer(timings["episode_start"]);
			gameHandler->start(false);
		}
		server.setState(EServerState::GAMEPLAY);
		const auto & start = records[1];
		expectEqual("start", "out", text(start["out"]), std::to_string(server.outgoing.count));
		expectEqual("start", "client_out", text(start["client_out"]), std::to_string(server.outgoing.clientCount));
		expectChain("start", start, server.outgoing);
		{ PhaseTimer timer(timings["state_verification"]); expectState("start", start, *gameHandler); }
		writeTrace(-1, nullptr);

		replayRecords = &records;
		for(size_t index = 2; index < records.size(); index += 2)
		{
			const auto & input = records[index];
			if(input["kind"].String() != "input" || index + 1 >= records.size() || records[index + 1]["kind"].String() != "applied")
				throw std::runtime_error("Replay log must alternate input and applied records");
			const auto & applied = records[index + 1];
			for(const auto * field : {"seq", "type", "player", "request", "connection"})
				if(input[field].getType() != JsonNode::JsonType::DATA_INTEGER)
					throw std::runtime_error(std::string("Invalid replay input field: ") + field);
			if(applied["seq"].getType() != JsonNode::JsonType::DATA_INTEGER)
				throw std::runtime_error("Invalid applied sequence number");
			const auto sequence = input["seq"].Integer();
			const std::string stage = "input " + std::to_string(sequence);
			expectEqual(stage, "seq", std::to_string(inputs), std::to_string(sequence));
			expectEqual(stage, "out_before", text(input["out"]), std::to_string(server.outgoing.count));

			std::unique_ptr<CPack> decoded;
			try
			{
				PhaseTimer timer(timings["input_decode"]);
				decoded = decodePack(fromHex(input["pack"].String()), &gameHandler->gameInfo());
			}
			catch(const std::runtime_error &)
			{
				throw Divergence(stage, "pack", "a complete recorded pack", "undecodable bytes");
			}
			auto * pack = dynamic_cast<CPackForServer *>(decoded.get());
			if(!pack)
				throw Divergence(stage, "pack", "a pack for the server", "another pack type");
			expectEqual(stage, "type", text(input["type"]), std::to_string(CTypeList::getInstance().getTypeID(pack)));
			// The demonstration's viewpoint must belong to the decoded sender.
			expectEqual(stage, "player", text(input["player"]), std::to_string(pack->player.getNum()));
			expectEqual(stage, "request", text(input["request"]), std::to_string(pack->requestID));
			expectEqual(stage, "applied.seq", text(applied["seq"]), std::to_string(sequence));
			replayIndex = index;
			writeDemonstration(input, *pack);
#ifdef HEROES_CONTEXTUAL_REPLAY
			if(contextual) contextual->input(input);
#endif

			server.outgoing.clearFlags();
#ifdef HEROES_CONTEXTUAL_REPLAY
			const auto firstClientPacket = server.outgoing.clientCount + 1;
#endif
			{
				PhaseTimer timer(timings["native_transition_inclusive"]);
				gameHandler->handleReceivedPack(GameConnectionID(static_cast<int8_t>(input["connection"].Integer())), *pack);
			}
			++inputs;

			const char * boundary = boundaryAfter(*pack, gameHandler->lastPackResult, server.outgoing);
			const std::string after = "applied " + std::to_string(sequence);
			try
			{
				expectEqual(after, "blocked", text(applied["blocked"]), gameHandler->lastPackBlocked ? "true" : "false");
				expectEqual(after, "result", text(applied["result"]), gameHandler->lastPackResult ? "true" : "false");
				expectEqual(after, "out", text(applied["out"]), std::to_string(server.outgoing.count));
				expectEqual(after, "client_out", text(applied["client_out"]), std::to_string(server.outgoing.clientCount));
				expectChain(after, applied, server.outgoing);
				expectEqual(after, "boundary", text(applied["boundary"]), boundary ? boundary : "null");
			}
			catch(Divergence & divergence)
			{
				// The packs each run sent for this input (type:digest): the types show which mechanic differs.
				auto & recordedSent = divergence.details["recorded_sent"].Vector();
				recordedSent.clear();
				for(const auto & entry : applied["sent"].Vector())
				{
					JsonNode item;
					item.String() = std::to_string(entry[0].Integer()) + ":" + entry[1].String();
					recordedSent.push_back(item);
				}
				auto & replayedSent = divergence.details["replayed_sent"].Vector();
				replayedSent.clear();
				for(const auto & [type, digest] : server.outgoing.sent)
				{
					JsonNode item;
					item.String() = std::to_string(type) + ":" + digestHex(digest);
					replayedSent.push_back(item);
				}
				throw;
			}
			JsonNode replayedTerminals;
			replayedTerminals.Vector().clear();
			for(const auto & [player, victory] : server.outgoing.terminals)
			{
				JsonNode entry;
				entry["player"].Integer() = player;
				entry["victory"].Bool() = victory;
				replayedTerminals.Vector().push_back(entry);
			}
			expectEqual(after, "terminals", jsonLine(applied["terminals"]), jsonLine(replayedTerminals));
			if(boundary)
			{
				if(applied["digest"].isNull())
					throw Divergence(after, "digest", "null", digestHex(stateDigest(*gameHandler)));
				if(tolerateState)
				{
					PhaseTimer timer(timings["state_verification"]);
					const auto actual = digestHex(stateDigest(*gameHandler));
					if(applied["digest"].String() != actual)
					{
						if(stateMismatchCount < 100)
						{
							JsonNode entry;
							entry["stage"].String() = after;
							entry["boundary"].String() = boundary;
							entry["expected"].String() = applied["digest"].String();
							entry["actual"].String() = actual;
							entry["parts_differing"] = differingParts(applied, *gameHandler);
							stateMismatches.Vector().push_back(entry);
						}
						++stateMismatchCount;
					}
				}
				else
				{ PhaseTimer timer(timings["state_verification"]); expectState(after, applied, *gameHandler); }
#ifdef HEROES_CONTEXTUAL_REPLAY
				if(contextual && !prefix && index + 2 == records.size() && std::string(boundary) == "game_end"
					&& gameHandler->experimentTerminalBarrierSent())
					contextual->verifiedTerminalInput(*pack, sequence, firstClientPacket, server.outgoing.clientCount);
#endif
				++boundaries[boundary];
				for(const auto & entry : replayedTerminals.Vector())
					terminals.Vector().push_back(entry);
			}
			writeTrace(sequence, boundary);
		}

		if(!server.legacyRemovals.empty())
			throw std::runtime_error("Unused legacy removal order");
		const auto unreached = observations.upper_bound(server.outgoing.clientCount);
		if(unreached != observations.end() && !prefix)
			throw Divergence("observation p" + std::to_string(unreached->second.player) + " " + unreached->second.kind + " "
				+ std::to_string(unreached->second.number), "pack", std::to_string(unreached->first),
				"replay ended at client pack " + std::to_string(server.outgoing.clientCount));
		std::map<int, int64_t> unchecked;
		for(auto entry = unreached; entry != observations.end(); ++entry)
			++unchecked[entry->second.player];
		for(const auto & [player, loaded] : observationsLoaded)
			expectEqual("observations p" + std::to_string(player), "records checked or after the prefix", std::to_string(loaded),
				std::to_string(observationsChecked[player] + unchecked[player]));

		JsonNode summary;
		for(const auto & [name, seconds] : timings)
			summary["timing_seconds"][name].Float() = seconds;
		summary["inputs"].Integer() = inputs;
		summary["prefix"].Bool() = prefix;
		summary["observations_after_prefix"].Integer() = std::distance(unreached, observations.end());
		summary["packs_sent"].Integer() = server.outgoing.count;
		summary["client_packs"].Integer() = server.outgoing.clientCount;
		for(const auto & [kind, count] : boundaries)
			summary["boundaries"][kind].Integer() = count;
		for(const auto & [player, count] : observationsChecked)
			summary["observations_checked"][std::to_string(player)].Integer() = count;
		for(const auto & [player, count] : observationsLoaded)
		{
			summary["observations_loaded"][std::to_string(player)].Integer() = count;
			summary["observations_unchecked"][std::to_string(player)].Integer() = unchecked[player];
		}
		terminals.Vector();
		summary["terminals"] = terminals;
		if(stateMismatchCount > 0)
		{
			const auto & first = stateMismatches.Vector().front();
			Divergence divergence(first["stage"].String(), "digest (mismatches tolerated, diagnostic)",
				first["expected"].String(), first["actual"].String());
			divergence.details["replay_reached_end"].Bool() = true;
			throw divergence;
		}
		return summary;
	}

	JsonNode progress() const
	{
		JsonNode result;
		result["inputs"].Integer() = inputs;
		result["client_packs"].Integer() = server.outgoing.clientCount;
		for(const auto & [player, count] : observationsChecked)
			result["observations_checked"][std::to_string(player)].Integer() = count;
		for(const auto & [player, count] : observationsLoaded)
			result["observations_loaded"][std::to_string(player)].Integer() = count;
		return result;
	}
};

void writeReport(const std::string & path, const JsonNode & report)
{
	std::ofstream output(path, std::ios::out | std::ios::trunc);
	output << jsonLine(report) << '\n';
	if(!output)
		throw std::runtime_error("Cannot write " + path);
}
}

int replayMain(int argc, const char * argv[])
{
	std::string logPath;
	std::string observationDirectory;
	std::string reportPath;
	std::string tracePath;
	std::string demonstrationsPath;
	std::string legacyRemovalsPath;
	std::string contextualPath;
	bool allowPlatformMismatch = false;
	bool prefix = false;
	bool labels = false;
	bool tolerateState = false;
	for(int i = 1; i < argc; ++i)
	{
		const std::string argument = argv[i];
		auto value = [&]() -> std::string
		{
			if(i + 1 >= argc)
				throw std::runtime_error("Missing value for " + argument);
			return argv[++i];
		};
		if(argument == "--log")
			logPath = value();
		else if(argument == "--observations")
			observationDirectory = value();
		else if(argument == "--report")
			reportPath = value();
		else if(argument == "--trace")
			tracePath = value();
		else if(argument == "--demonstrations")
			demonstrationsPath = value();
		else if(argument == "--legacy-removals")
			legacyRemovalsPath = value();
		else if(argument == "--contextual")
			contextualPath = value();
		else if(argument == "--allow-platform-mismatch")
			allowPlatformMismatch = true;
		else if(argument == "--prefix")
			prefix = true;
		else if(argument == "--labels")
			labels = true;
		else if(argument == "--tolerate-state")
			tolerateState = true;
		else
		{
			std::cerr << "Unknown argument " << argument << "\n";
			return 2;
		}
	}
	if(logPath.empty() || reportPath.empty())
	{
		std::cerr << "Usage: vcmireplay --log replay.jsonl --report report.json [--observations dir] [--trace trace.jsonl]"
			" [--demonstrations demonstrations.jsonl [--labels]] [--legacy-removals orders.jsonl] [--prefix] [--tolerate-state]\n";
		return 2;
	}

	CConsoleHandler console;
	CBasicLogConfigurator logConfigurator(VCMIDirs::get().userLogsPath() / "VCMI_Replay_log.txt", &console);
	logConfigurator.configureDefault();
	JsonNode report;
	report["schema"].String() = contextualPath.empty() ? "heroes-replay-verification-v1" : "heroes-contextual-replay-verification-v1";
	report["log"].String() = logPath;
	report["verified"].Bool() = false;
	int status = 1;
	Replay replay;
	std::map<std::string, double> timings;
	const auto replayStart = Clock::now();
	try
	{
		// Malformed evidence fails before the game library loads.
		std::vector<JsonNode> records;
		{ PhaseTimer timer(timings["read_server_log"]); records = readLines(logPath); }
		if(!legacyRemovalsPath.empty())
		{
			report["legacy_removals"].String() = legacyRemovalsPath;
			replay.loadLegacyRemovals(legacyRemovalsPath, records.at(1));
		}
		std::vector<JsonNode> contextualTape;
#ifdef HEROES_CONTEXTUAL_REPLAY
		ContextualReplay contextual;
		if(!contextualPath.empty())
		{
			if(allowPlatformMismatch || !observationDirectory.empty())
				throw std::runtime_error("Contextual replay requires exact platform and its own ledger");
			contextualTape = readLines(contextualPath);
			if(contextualTape.empty()) throw std::runtime_error("Missing contextual replay header");
			ContextualReplay::configureControllers(contextualTape.front());
			if(contextualTape.front()["schema"].String() == "heroes-contextual-builtin-replay-v1")
				report["schema"].String() = "heroes-contextual-builtin-replay-verification-v1";
			setEnvironment("VCMI_EXPERIMENT_CONTEXTUAL_EVIDENCE", "1");
			setEnvironment("EXPLORER_RL_EPISODE", contextualTape.front()["episode"].String().c_str());
			setEnvironment("EXPLORER_RL_INTERFACE", contextualTape.front()["interface"].String().c_str());
			replay.setContextual(contextual);
		}
		else unsetEnvironment("VCMI_EXPERIMENT_CONTEXTUAL_EVIDENCE");
#else
		if(!contextualPath.empty()) throw std::runtime_error("This server-only build has no contextual client replay");
#endif
		if(!observationDirectory.empty())
			replay.loadObservations(observationDirectory);
		if(!LIBRARY)
		{
			PhaseTimer timer(timings["library_load"]);
			LIBRARY = new GameLibrary;
			LIBRARY->initializeFilesystem(false);
			logConfigurator.configure();
			LIBRARY->initializeLibrary();
		}
		else
		{
			timings["library_load"] = 0;
			logConfigurator.configure();
		}
		if(!tracePath.empty())
			replay.openTrace(tracePath);
		if(!demonstrationsPath.empty())
			replay.openDemonstrations(demonstrationsPath);
		if(labels)
		{
#ifdef HEROES_CONTEXTUAL_REPLAY
			if(demonstrationsPath.empty())
				throw std::runtime_error("--labels needs --demonstrations");
			replay.checkLabels();
#else
			throw std::runtime_error("This server-only build has no interface to check labels against");
#endif
		}
		if(tolerateState)
			replay.tolerateStateMismatches();
		report["summary"] = replay.run(records, allowPlatformMismatch, prefix,
			boost::filesystem::absolute(reportPath).parent_path().string());
#ifdef HEROES_CONTEXTUAL_REPLAY
		if(!contextualPath.empty())
		{
			auto serverSummary = report["summary"];
			{ PhaseTimer timer(timings["contextual_verification"]); report["summary"] = contextual.run(contextualTape, prefix); }
			report["summary"]["server"] = serverSummary;
		}
#endif
		report["verified"].Bool() = true;
		report["divergence"] = JsonNode();
		status = 0;
	}
	catch(const Divergence & divergence)
	{
		report["divergence"] = divergence.details;
		report["summary"] = replay.progress();
		if(tolerateState)
			report["state_mismatches"] = replay.stateMismatchReport();
	}
	catch(const std::exception & error)
	{
		report["error"].String() = error.what();
		report["summary"] = replay.progress();
		status = 3;
	}
	try
	{
		for(const auto & [name, seconds] : timings)
			report["timing_seconds"][name].Float() = seconds;
		report["timing_seconds"]["replay_total_before_report"].Float() = std::chrono::duration<double>(Clock::now() - replayStart).count();
		writeReport(reportPath, report);
	}
	catch(const std::exception & error)
	{
		std::cerr << error.what() << "\n";
		status = 3;
	}
	std::cout << jsonLine(report) << "\n";
	logConfigurator.deconfigure();
	return status;
}

int main(int argc, const char * argv[])
{
	if(argc > 1 && std::string(argv[1]) == "--experimental-worker")
		return replayWorker(argc, argv, replayMain);
	return replayMain(argc, argv);
}
