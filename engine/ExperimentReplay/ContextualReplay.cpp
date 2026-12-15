#include "StdInc.h"
#include "ContextualReplay.h"
#include "RequestAccounting.h"

#include "../AI/ExplorerRL/ExplorerRL.h"
#include "../AI/ExplorerRL/ContextualEvidence.h"
#include "../client/Client.h"
#include "../client/CServerHandler.h"
#include "../client/GameInstance.h"
#include "../lib/CConfigHandler.h"
#include "../lib/GameLibrary.h"
#include "../lib/gameState/CGameState.h"
#include "../lib/networkPacks/PacksForServer.h"
#include "../lib/serializer/BinarySerializer.h"
#include "../lib/serializer/BinaryDeserializer.h"
#include "../lib/serializer/RegisterTypes.h"
#include "../lib/GameSettings.h"
#include "../lib/RiverHandler.h"
#include "../lib/RoadHandler.h"
#include "../lib/TerrainHandler.h"
#include "../lib/entities/hero/CHero.h"
#include "../lib/mapObjects/ObjectTemplate.h"
#include "../lib/mapping/CMapInfo.h"
#include "../lib/mapping/CCastleEvent.h"
#include "../lib/rmg/CMapGenOptions.h"
#include "../server/ExperimentReplay.h"
#include "../lib/callback/ExperimentHooks.h"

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

namespace
{
class Writer final : public IBinaryWriter
{
public:
	std::vector<std::byte> bytes;
	int write(const std::byte * data, unsigned size) override
	{
		bytes.insert(bytes.end(), data, data + size);
		return size;
	}
};

class Reader final : public IBinaryReader
{
	const std::vector<std::byte> & bytes;
	size_t cursor = 0;
public:
	explicit Reader(const std::vector<std::byte> & value) : bytes(value) {}
	int read(std::byte * data, unsigned size) override
	{
		if(size > bytes.size() - cursor) throw std::runtime_error("Replay initial state ended early");
		std::copy_n(bytes.begin() + cursor, size, data);
		cursor += size;
		return size;
	}
	bool complete() const { return cursor == bytes.size(); }
};

/// Battle choices are external, server-validated inputs just as in legacy
/// replay. Only adventure callbacks are replayed here. This avoids rerunning
/// stochastic BattleAI or manufacturing replacement battle choices.
class PassiveBattle final : public CBattleGameInterface
{
	std::shared_ptr<ExplorerRL> adventure;
public:
	explicit PassiveBattle(std::shared_ptr<ExplorerRL> value) : adventure(std::move(value))
	{
		human = true; // activeStack is synchronous and never unlocks an absent GUI lock.
	}
	void activeStack(const BattleID &, const CStack *) override {}
	void yourTacticPhase(const BattleID &, int) override {}
	void battleStart(const BattleID & id, const CCreatureSet * left, const CCreatureSet * right, int3 tile,
		const CGHeroInstance * hero1, const CGHeroInstance * hero2, BattleSide side, bool replayAllowed) override
	{
		adventure->battleStart(id, left, right, tile, hero1, hero2, side, replayAllowed);
	}
	void battleEnd(const BattleID & id, const BattleResult * result, QueryID query) override
	{
		adventure->battleEnd(id, result, query);
	}
};

/// Recorded opponent requests are external inputs. Never rerun Nullkiller or
/// invent its decisions, observations or memories during exact verification.
class PassiveOpponent final : public CGameInterface
{
public:
	PassiveOpponent() { human = true; }
	void activeStack(const BattleID &, const CStack *) override {}
	void yourTacticPhase(const BattleID &, int) override {}
	void heroGotLevel(const CGHeroInstance *, PrimarySkill, std::vector<SecondarySkill> &, QueryID) override {}
	void commanderGotLevel(const CCommanderInstance *, std::vector<ui32>, QueryID) override {}
	void showBlockingDialog(const std::string &, const std::vector<Component> &, QueryID, int, bool, bool, bool) override {}
	void showGarrisonDialog(const CArmedInstance *, const CGHeroInstance *, bool, QueryID, const MetaString &) override {}
	void showTeleportDialog(const CGHeroInstance *, TeleportChannelID, TTeleportExitsList, bool, QueryID) override {}
	void showMapObjectSelectDialog(QueryID, const Component &, const MetaString &, const MetaString &, const std::vector<ObjectInstanceID> &) override {}
	std::optional<BattleAction> makeSurrenderRetreatDecision(const BattleID &, const BattleStateInfoForRetreat &) override { return std::nullopt; }
};

/// Automatic requests may initialize the interface or choose a battle action.
/// Movement, turn ending, queries, building and recruitment must be regenerated
/// by the actual adapter and can never be relabelled automatic.
bool automaticAllowed(const CPack & pack, const std::string & operation)
{
	if(operation == "request") return dynamic_cast<const AdvInterfaceReady *>(&pack) != nullptr;
	if(operation == "packet") return dynamic_cast<const MakeAction *>(&pack) != nullptr;
	return false;
}

/// An engine told EXPLORER_RL_DECISION_OBSERVATION=0 sends each decision
/// without the copy of the observation that the same player's latest view
/// record delivered; older engines and unset ones send the copy. The setting
/// holds for a whole game, so the first recorded decision shows which form the
/// capture has. This only selects what the adapter regenerates: every record,
/// each later decision included, is still compared whole with its recording.
bool decisionsRepeatObservation(const std::vector<JsonNode> & tape)
{
	for(const auto & item : tape)
		if(item["kind"].String() == "message")
			for(const auto & record : item["message"]["records"].Vector())
				if(record["kind"].String() == "decision")
					return record.Struct().count("observation") != 0;
	return true; // no decision was recorded, so none is regenerated before the tape ends
}

/// An engine told EXPLORER_RL_REPEATED_MAP=0 leaves the tiles and objects out
/// of a view when they are those of the same player's previous view. A
/// capture with such a view was made that way. One without was made the other
/// way, or its map changed with every view, and then both ways regenerate it.
/// And one with a view that lists its changed tiles was made with
/// EXPLORER_RL_TILE_CHANGES=1; without such a view both ways regenerate it,
/// unless a view repeats a whole map that only changed, which shows it was not.
bool viewsListTileChanges(const std::vector<JsonNode> & tape)
{
	for(const auto & item : tape)
		if(item["kind"].String() == "message")
			for(const auto & record : item["message"]["records"].Vector())
				if(record["kind"].String() == "view" && record["observation"].Struct().count("tile_changes"))
					return true;
	return false;
}

bool viewsRepeatMap(const std::vector<JsonNode> & tape)
{
	for(const auto & item : tape)
		if(item["kind"].String() == "message")
			for(const auto & record : item["message"]["records"].Vector())
				if(record["kind"].String() == "view" && !record["observation"].Struct().count("tiles"))
					return false;
	return true;
}
}

void ContextualReplay::configureControllers(const JsonNode & header)
{
	unsetEnvironment("EXPLORER_RL_PLAYER");
	// The recorded contract selects regenerated observation fields. Do not inherit
	// a caller's opt-in when verifying an older capture without this extension.
	if(header.Struct().count("army_information"))
	{
		if(header["interface"].String() != "adventure-capabilities-v1" || !header["army_information"].isString()
			|| header["army_information"].String() != explorer_rl::ContextualEvidence::OWN_ARMY_INFORMATION)
			throw std::runtime_error("Unsupported contextual replay army information contract");
		setEnvironment("EXPLORER_RL_ARMY_INFORMATION", explorer_rl::ContextualEvidence::OWN_ARMY_INFORMATION);
	}
	else
		unsetEnvironment("EXPLORER_RL_ARMY_INFORMATION");
	if(header["schema"].String() == explorer_rl::ContextualEvidence::BUILTIN_SCHEMA)
	{
		const auto & players = header["controllers"]["explorer_players"];
		if((header["interface"].String() != "adventure-dialogs-v1" && header["interface"].String() != "adventure-capabilities-v1") || !players.isVector()
			|| players.Vector().size() != 1 || players[0].getType() != JsonNode::JsonType::DATA_INTEGER
			|| (players[0].Integer() != 0 && players[0].Integer() != 1))
			throw std::runtime_error("Invalid recorded built-in controller configuration");
		setEnvironment("EXPLORER_RL_BUILTIN_OPPONENT", "Nullkiller");
		setEnvironment("EXPLORER_RL_PLAYERS", players[0].Integer() == 0 ? "0" : "1");
		setEnvironment("VCMI_EXPERIMENT_CONTEXTUAL_EVIDENCE", "1");
		setEnvironment("EXPLORER_RL_INTERFACE", header["interface"].String().c_str());
		if(header["controllers"] != experimentBuiltinControllers())
			throw std::runtime_error("Recorded built-in controller fields differ from the supported mapping");
	}
	else
	{
		if(header["schema"].String() != explorer_rl::ContextualEvidence::SCHEMA || !header["controllers"].isNull())
			throw std::runtime_error("Unknown contextual controller mode");
		unsetEnvironment("EXPLORER_RL_BUILTIN_OPPONENT");
		setEnvironment("EXPLORER_RL_PLAYERS", "0,1");
	}
}

void ContextualReplay::initialize(CGameState & state)
{
	Writer writer;
	BinarySerializer serializer(&writer);
	serializer & state;
	initialState = std::move(writer.bytes);
}

void ContextualReplay::packet(const CPackForClient & pack)
{
	packets.push_back(experiment_replay::encodePack(pack));
}

void ContextualReplay::input(const JsonNode & record)
{
	inputs.push_back(record);
}

void ContextualReplay::verifiedTerminalInput(const CPackForServer & request, int64_t sequence,
	uint64_t firstClientPacket, uint64_t lastClientPacket)
{
	if(!terminalInput.isNull() || sequence < 0 || static_cast<uint64_t>(sequence) + 1 != inputs.size()
		|| firstClientPacket == 0 || firstClientPacket >= lastClientPacket || lastClientPacket != packets.size())
		throw std::runtime_error("Invalid independently verified terminal input range");
	terminalInput["input_seq"].Integer() = sequence;
	terminalInput["player"].Integer() = request.player.getNum();
	terminalInput["request_id"].Integer() = request.requestID;
	terminalInput["pack_type"].Integer() = CTypeList::getInstance().getTypeID(&request);
	terminalInput["first_client_packet"].Integer() = firstClientPacket;
	terminalInput["last_client_packet"].Integer() = lastClientPacket;
}

JsonNode ContextualReplay::run(const std::vector<JsonNode> & tape, bool prefix)
{
	if(initialState.empty()) throw std::runtime_error("Missing independently regenerated initial client state");
	if(tape.empty()) throw std::runtime_error("Missing contextual replay header");
	configureControllers(tape.front());
	auto evidence = std::make_shared<explorer_rl::ContextualEvidence>(tape, prefix);
	const auto & header = evidence->header();
	const int learner = experimentBuiltinLearner();
	setEnvironment("VCMI_EXPERIMENT_CONTEXTUAL_EVIDENCE", "1");
	setEnvironment("EXPLORER_RL_EPISODE", header["episode"].String().c_str());
	setEnvironment("EXPLORER_RL_INTERFACE", header["interface"].String().c_str());
	// The capture selects the form of its decisions, never the caller's
	// environment: set both ways, so a compact capture verifies from a shell
	// without the variable and an older one from a shell that still has it.
	const bool repeatedObservation = decisionsRepeatObservation(tape);
	setEnvironment("EXPLORER_RL_DECISION_OBSERVATION", repeatedObservation ? "1" : "0");
	const bool repeatedMap = viewsRepeatMap(tape);
	setEnvironment("EXPLORER_RL_REPEATED_MAP", repeatedMap ? "1" : "0");
	setEnvironment("EXPLORER_RL_TILE_CHANGES", viewsListTileChanges(tape) ? "1" : "0");
	unsetEnvironment("VCMI_EXPERIMENT_REPLAY");
	setExperimentEvidenceHooks(evidence);
	{
		Settings session = settings.write["session"];
		session["headless"].Bool() = true;
		session["spectate"].Bool() = false;
		session["onlyai"].Bool() = true;
		session["testmap"].String() = "contextual-replay";
	}

	Reader reader(initialState);
	auto state = std::make_shared<CGameState>();
	state->preInit(LIBRARY);
	BinaryDeserializer deserializer(&reader);
	deserializer.version = ESerializationVersion::CURRENT;
	deserializer.loadingGamestate = true;
	deserializer.cb = state.get();
	deserializer & *state;
	if(!reader.complete()) throw std::runtime_error("Trailing replay initial-state bytes");

	// Bind every send attempt. The only unapplied exception needs a final
	// terminal range established by the independent server replay above.
	const auto accounting = contextualRequestAccounting(tape, inputs, terminalInput, prefix, learner,
		[&state](const std::string & encoded)
		{
			return experiment_replay::decodePack(experiment_replay::fromHex(encoded), state.get());
		}, automaticAllowed);

	GAME = std::make_unique<GameInstance>();
	GAME->server().client = std::make_unique<CClient>();
	auto & client = *GAME->server().client;
	evidence->setAutomaticRequest([&client](const JsonNode & item)
	{
		auto decoded = experiment_replay::decodePack(experiment_replay::fromHex(item["pack"].String()), &client.gameInfo());
		const auto * request = dynamic_cast<const CPackForServer *>(decoded.get());
		if(!request) throw std::runtime_error("Automatic request is not a native server packet");
		client.acceptExperimentReplayAutomaticRequest(*request);
	});
	std::map<PlayerColor, std::shared_ptr<ExplorerRL>> interfaces;
	auto finish = [&]
	{
		evidence->check();
		for(const auto & [color, interface] : interfaces) interface->finish();
		auto result = evidence->summary(packets.size());
		result["decisions_repeat_observation"].Bool() = repeatedObservation;
		result["views_repeat_map"].Bool() = repeatedMap;
		if(learner >= 0) result["request_accounting"] = accounting;
		GAME.reset();
		setExperimentEvidenceHooks(nullptr);
		return result;
	};
	try
	{
		client.initExperimentReplay(state, [&](PlayerColor color) -> std::shared_ptr<CGameInterface>
		{
			if(learner >= 0 && color != PlayerColor(learner))
				return std::make_shared<PassiveOpponent>();
			auto interface = std::make_shared<ExplorerRL>();
			interfaces[color] = interface;
			return interface;
		});
		for(const auto & [color, interface] : interfaces)
			client.installNewBattleInterface(std::make_shared<PassiveBattle>(interface), color, false);
		size_t packetIndex = 0;
		while(!explorer_rl::ContextualEvidence::cancelled())
		{
			evidence->check();
			const auto next = evidence->nextTransaction();
			if(next && next->first == "client" && next->second == "packet")
			{
				if(packetIndex >= packets.size()) throw std::runtime_error("Contextual receipt has no regenerated server packet");
				auto decoded = experiment_replay::decodePack(packets[packetIndex++], &client.gameInfo());
				auto * packet = dynamic_cast<CPackForClient *>(decoded.get());
				if(!packet) throw std::runtime_error("Regenerated client packet has wrong direction");
				client.handlePack(*packet);
			}
			else if(next && next->first == "client" && next->second == "request")
				evidence->automaticTransaction();
			else
				evidence->waitForProgress();
		}
		return finish();
	}
	catch(const explorer_rl::ContextualPrefixFinished &)
	{
		return finish();
	}
	catch(...)
	{
		evidence->stop();
		for(const auto & [color, interface] : interfaces) interface->finish();
		GAME.reset();
		setExperimentEvidenceHooks(nullptr);
		throw;
	}
}
