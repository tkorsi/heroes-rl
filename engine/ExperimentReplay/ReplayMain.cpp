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
#include "../lib/networkPacks/PacksForServer.h"
#include "../lib/mapObjects/CGHeroInstance.h"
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
/// interface's army windows and its army rules accept this operation, slots and quantity, see checkLabel);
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

/// The sent-pack chain, naming the first pack that differs when it does not match.
void expectChain(const std::string & stage, const JsonNode & record, const Outgoing & outgoing)
{
	if(record["chain"].String() == digestHex(outgoing.chain))
		return;
	const auto & recorded = record["sent"].Vector();
	for(size_t index = 0; index < std::max(recorded.size(), outgoing.sent.size()); ++index)
	{
		const std::string expected = index < recorded.size()
			? std::to_string(recorded[index][0].Integer()) + ":" + recorded[index][1].String() : "none";
		const std::string actual = index < outgoing.sent.size()
			? std::to_string(outgoing.sent[index].first) + ":" + digestHex(outgoing.sent[index].second) : "none";
		expectEqual(stage, "sent pack " + std::to_string(index) + " (type:digest)", expected, actual);
	}
	throw Divergence(stage, "chain", record["chain"].String(), digestHex(outgoing.chain));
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
			if(move->path.size() != 1)
				return verdict("move_to", "not_one_step");
			const int3 step = hero->convertToVisitablePos(move->path.front());
			if(step == hero->visitablePos())
				return verdict("move_to", "stay_or_teleport"); // move_to reports its hero's own tile as reached
			if(hero->inBoat())
				return verdict("move_to", "sailing"); // outside the interface's travel modes
			if(hero->movementPointsRemaining() == 0)
				return verdict("move_to", "no_movement_points");
			try
			{
				const auto plan = explorer_rl::planRoute(*callback, *hero, step);
				if(!plan.known)
					return verdict("move_to", "no_known_route");
				if(plan.steps.empty()) // the route's current-turn prefix does not end on land (or no movement left)
					return verdict("move_to", "no_landing_this_turn");
				if(plan.steps.size() != 1 || plan.steps.front().position != step)
					return verdict("move_to", "different_route");
				if(plan.steps.front().transit != move->transit)
					return verdict("move_to", "different_transit");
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
			if(dynamic_cast<const CTeleportDialogQuery *>(query.get()))
				return verdict(nullptr, "no_interface_type");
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
						blocking->bd.selection(), blocking->bd.cancel());
					result["family"].String() = dialog.panel["family"].String();
					const bool offered = reply->reply && vstd::contains(dialog.replies, *reply->reply);
					return verdict("choose_dialog", offered ? "exact" : "reply_not_offered");
				}
				catch(const std::exception &)
				{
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

		for(size_t index = 2; index < records.size(); index += 2)
		{
			const auto & input = records[index];
			if(input["kind"].String() != "input" || index + 1 >= records.size() || records[index + 1]["kind"].String() != "applied")
				throw std::runtime_error("Replay log must alternate input and applied records");
			const auto & applied = records[index + 1];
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
			" [--demonstrations demonstrations.jsonl [--labels]] [--prefix] [--tolerate-state]\n";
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
