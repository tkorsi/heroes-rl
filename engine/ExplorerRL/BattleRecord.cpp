#include "StdInc.h"
#include "ExplorerRL.h"
#include "SocketPolicyTransport.h"

#include "../../lib/CCreatureHandler.h"
#include "../../lib/CPlayerState.h"
#include "../../lib/battle/BattleInfo.h"
#include "../../lib/callback/CCallback.h"
#include "../../lib/entities/artifact/ArtSlotInfo.h"
#include "../../lib/entities/artifact/CArtifactInstance.h"
#include "../../lib/gameState/CGameState.h"
#include "../../lib/mapObjects/CGHeroInstance.h"
#include "../../lib/mapObjects/CGTownInstance.h"
#include "../../lib/mapObjects/army/CStackInstance.h"
#include "../../lib/networkPacks/PacksForClientBattle.h"
#include "../../lib/spells/CSpellHandler.h"

#include <algorithm>
#include <limits>

// The battle record (EXPLORER_RL_BATTLE_RECORD=1). For every battle of this seat it writes two JSON lines to
// $VCMI_EXPERIMENT_DIR/battles-p<player>.jsonl: "start" when the battle begins and "end" with its result. A start line
// gives both sides as the engine fights them (each stack's creature and count, the hero's skills, mana, combat spells
// and artifacts, the strength figures VCMI and Nullkiller use), the siege's town and fort level, and both baseline
// players' whole armies at that moment. It is read from the engine's own state, through the fog of war, and names
// engine ids, so it never enters the contextual history and never reaches a policy: what the policy is shown and does
// is the same with or without it. A battle is joined to the seat's history by its ordinal: the n-th start line with
// "delivered" true belongs to the n-th battle_start event the seat received. The seat's handles for the participants
// are looked up and never assigned, since assigning one would change the handles the policy is shown later.
//
// The same file gets a "day" line at the start of days 7, 14 and 28, or of every day with EXPLORER_RL_DAY_LINES=1:
// both baseline players' whole armies, as a start line's totals give them, with their hero and town counts, and
// ("economy") each player's resources, daily income, the weekly growth value of its built dwellings and its number
// of buildings (playerEconomy). The start of day D is the first turn start the server announces on that day
// (PlayerStartsTurn, which reaches every player's interface): the server has applied its new-day processing (income,
// creature growth, movement and mana) and the first player's turn-start events, and no request of day D has been
// applied yet. Every seat writes the same moment, whichever colour it plays. A day the game does not reach has no line.

namespace
{
constexpr std::array<int, 3> PARITY_DAYS{7, 14, 28};
}

namespace
{
int64_t clampToInteger(uint64_t value)
{
	return static_cast<int64_t>(std::min<uint64_t>(value, static_cast<uint64_t>(std::numeric_limits<int64_t>::max())));
}

JsonNode coordinates(const int3 & position)
{
	JsonNode node;
	for(const int value : {position.x, position.y, position.z})
		node.Vector().emplace_back(value);
	return node;
}

JsonNode stacksJson(const CCreatureSet & army)
{
	JsonNode node;
	node.Vector();
	for(const auto & [slot, stack] : army.Slots())
	{
		if(!stack)
			continue;
		JsonNode item;
		item["slot"].Integer() = slot.getNum();
		item["creature"].Integer() = stack->getCreatureID().getNum();
		item["count"].Integer() = stack->getCount();
		const auto * creature = stack->getCreature();
		item["ai_value"].Integer() = creature ? creature->getAIValue() : 0;
		// As the adventure map shows them before the battle; ownStackDetail reads them the same way.
		item["morale"].Integer() = stack->unaffectedByMorale() ? 0 : stack->moraleVal();
		item["luck"].Integer() = stack->hasBonusOfType(BonusType::NO_LUCK) ? 0 : stack->luckVal();
		node.Vector().push_back(std::move(item));
	}
	return node;
}

/// VCMI's own CGHeroInstance::getTotalStrength, the figure Nullkiller compares in isSafeToVisit, or null where its
/// magic term would divide by a zero mana limit.
JsonNode totalStrength(const CGHeroInstance & hero)
{
	if(hero.hasSpellbook() && hero.manaLimit() <= 0)
		return JsonNode();
	JsonNode node;
	node.Integer() = clampToInteger(hero.getTotalStrength());
	return node;
}

JsonNode heroJson(const CGHeroInstance & hero)
{
	JsonNode node;
	node["id"].Integer() = hero.id.getNum();
	node["type"].Integer() = hero.getHeroTypeID().getNum();
	node["level"].Integer() = hero.level;
	node["experience"].Integer() = hero.exp;
	// Totals of the hero's bonus tree: artifacts and other bonuses included.
	node["attack"].Integer() = hero.getPrimSkillLevel(PrimarySkill::ATTACK);
	node["defense"].Integer() = hero.getPrimSkillLevel(PrimarySkill::DEFENSE);
	node["spell_power"].Integer() = hero.getPrimSkillLevel(PrimarySkill::SPELL_POWER);
	node["knowledge"].Integer() = hero.getPrimSkillLevel(PrimarySkill::KNOWLEDGE);
	node["mana"].Integer() = hero.mana;
	node["mana_limit"].Integer() = hero.manaLimit();
	node["spellbook"].Bool() = hero.hasSpellbook();
	auto & spells = node["combat_spells"].Vector();
	for(const auto & spell : hero.getSpellsInSpellbook())
		if(const auto * known = spell.toSpell(); known && known->isCombat())
			spells.emplace_back(spell.getNum());
	auto & secondary = node["secondary_skills"].Vector();
	for(const auto & [skill, level] : hero.secSkills)
	{
		JsonNode item;
		item.Vector().emplace_back(skill.getNum());
		item.Vector().emplace_back(static_cast<int>(level));
		secondary.push_back(std::move(item));
	}
	auto & artifacts = node["artifacts"].Vector();
	for(const auto & [position, slot] : hero.artifactsWorn)
	{
		const auto * artifact = slot.getArt();
		if(!artifact || slot.locked)
			continue;
		JsonNode item;
		item.Vector().emplace_back(position.getNum());
		item.Vector().emplace_back(artifact->getTypeId().getNum());
		artifacts.push_back(std::move(item));
	}
	node["army_strength"].Integer() = clampToInteger(hero.getArmyStrength());
	node["total_strength"] = totalStrength(hero);
	return node;
}

/// One side of a battle as the engine fights it. The attacker of a siege also gets its strength against the walls,
/// as Nullkiller rates an assault (CCreatureSet::getArmyStrength with the town's fort level).
JsonNode sideJson(const CCreatureSet * army, const CGHeroInstance * hero, PlayerColor seat, int fortLevel)
{
	JsonNode node;
	const auto * object = dynamic_cast<const CGObjectInstance *>(army);
	node["id"] = object ? JsonNode(object->id.getNum()) : JsonNode();
	node["object"] = object ? JsonNode(object->ID.getNum()) : JsonNode();
	node["subtype"] = object ? JsonNode(object->getObjTypeIndex().getNum()) : JsonNode();
	node["owner"] = object ? JsonNode(object->getOwner().getNum()) : JsonNode();
	// As ExplorerRL::battleStart tells the opponent's kind: unowned armies and creature generators' guards are neutral.
	const bool unowned = object && (!object->getOwner().isValidPlayer() || object->ID == Obj::CREATURE_GENERATOR1
		|| object->ID == Obj::CREATURE_GENERATOR2 || object->ID == Obj::CREATURE_GENERATOR3 || object->ID == Obj::CREATURE_GENERATOR4);
	node["relation"].String() = unowned ? "neutral" : object && object->getOwner() == seat ? "self" : "opponent";
	node["kind"].String() = explorer_rl::opponentKind(hero != nullptr, dynamic_cast<const CGTownInstance *>(army) != nullptr, unowned);
	node["stacks"] = army ? stacksJson(*army) : JsonNode();
	node["army_strength"] = army ? JsonNode(clampToInteger(army->getArmyStrength())) : JsonNode();
	if(army && fortLevel > 0)
		node["army_strength_against_fort"].Integer() = clampToInteger(army->getArmyStrength(fortLevel));
	node["hero"] = hero ? heroJson(*hero) : JsonNode();
	return node;
}

/// A baseline player's whole army at this moment: every hero's army and every town's own garrison. A garrisoned
/// hero's army is the town's garrison, and is counted once, with the heroes.
JsonNode playerTotals(const CGameState & state, int player)
{
	JsonNode node;
	node["player"].Integer() = player;
	const auto found = state.players.find(PlayerColor(player));
	if(found == state.players.end())
	{
		node["heroes"] = JsonNode();
		return node;
	}
	int64_t heroes = 0, towns = 0;
	uint64_t heroArmy = 0, heroTotal = 0, garrisons = 0;
	bool totalKnown = true;
	for(const auto * hero : found->second.getHeroes())
	{
		if(!hero)
			continue;
		++heroes;
		heroArmy += hero->getArmyStrength();
		const auto total = totalStrength(*hero);
		if(total.isNull())
			totalKnown = false;
		else
			heroTotal += static_cast<uint64_t>(total.Integer());
	}
	for(const auto * town : found->second.getTowns())
	{
		if(!town)
			continue;
		++towns;
		garrisons += town->getArmyStrength();
	}
	node["heroes"].Integer() = heroes;
	node["towns"].Integer() = towns;
	node["hero_army_strength"].Integer() = clampToInteger(heroArmy);
	node["hero_total_strength"] = totalKnown ? JsonNode(clampToInteger(heroTotal)) : JsonNode();
	node["garrison_strength"].Integer() = clampToInteger(garrisons);
	return node;
}

/// A baseline player's economy at this moment, for the day line: its stock of the seven resources (wood, mercury,
/// ore, sulfur, crystal, gems, gold), the daily income of everything it owns (its towns, mines and other ownable
/// objects, summed as the server's new-day processing sums them before an AI player's bonus), the weekly growth of
/// its towns' built dwellings valued by the best creature each offers (growth times VCMI's AI value), and the number
/// of buildings its towns have.
JsonNode playerEconomy(const CGameState & state, int player)
{
	JsonNode node;
	node["player"].Integer() = player;
	const auto found = state.players.find(PlayerColor(player));
	if(found == state.players.end())
		return node;
	const PlayerState & owner = found->second;
	ResourceSet income;
	for(const auto * object : owner.getOwnedObjects())
		if(object && object->asOwnable())
			income += object->asOwnable()->dailyIncome();
	JsonNode resources, daily;
	resources.Vector();
	daily.Vector();
	for(size_t index = 0; index < 7; ++index)
	{
		resources.Vector().emplace_back(static_cast<int64_t>(owner.resources[index]));
		daily.Vector().emplace_back(static_cast<int64_t>(income[index]));
	}
	node["resources"] = resources;
	node["income"] = daily;
	uint64_t growthValue = 0;
	int64_t buildings = 0;
	for(const auto * town : owner.getTowns())
	{
		if(!town)
			continue;
		buildings += static_cast<int64_t>(town->getBuildings().size());
		for(size_t level = 0; level < town->creatures.size(); ++level)
		{
			if(town->creatures[level].second.empty())
				continue; // no dwelling of this level is built
			const int growth = town->creatureGrowth(static_cast<int>(level));
			const CCreature * creature = town->creatures[level].second.back().toCreature();
			if(growth > 0 && creature)
				growthValue += static_cast<uint64_t>(growth) * static_cast<uint64_t>(std::max(0, creature->getAIValue()));
		}
	}
	node["growth_value"].Integer() = clampToInteger(growthValue);
	node["buildings"].Integer() = buildings;
	return node;
}

JsonNode casualtiesJson(const std::map<CreatureID, si32> & casualties)
{
	JsonNode node;
	node.Vector();
	for(const auto & [creature, count] : casualties)
	{
		JsonNode item;
		item.Vector().emplace_back(creature.getNum());
		item.Vector().emplace_back(count);
		node.Vector().push_back(std::move(item));
	}
	return node;
}

const char * sideName(BattleSide side)
{
	return side == BattleSide::ATTACKER ? "attacker" : side == BattleSide::DEFENDER ? "defender" : nullptr;
}
}

void ExplorerRL::openBattleRecord()
{
	const char * directory = std::getenv("VCMI_EXPERIMENT_DIR");
	const std::string path = std::string(directory ? directory : "") + "/battles-p" + std::to_string(playerID.getNum()) + ".jsonl";
	std::lock_guard lock(stateMutex);
	battleOutput = directory && *directory ? std::fopen(path.c_str(), "w") : nullptr;
	if(!battleOutput)
		failure = "Cannot create the battle record " + path; // reported by the worker, as the replay ledger's
}

JsonNode ExplorerRL::battleHandles(const std::array<int, 4> & ids) const
{
	// Looked up, never assigned: ContextualState::handle would give the object the next handle the policy is shown.
	JsonNode node;
	for(const int id : ids)
	{
		const auto found = contextState.handles.find(id);
		node.Vector().push_back(id < 0 || found == contextState.handles.end() ? JsonNode() : JsonNode(found->second));
	}
	return node;
}

void ExplorerRL::writeBattleRecord(const JsonNode & record)
{
	if(!battleOutput)
		return;
	std::string line;
	if(!explorer_rl_json::appendLine(line, record))
	{
		// Every value here is an integer, a string, a boolean or null; this is only a guard.
		line = record.toCompactString();
		line.erase(std::remove_if(line.begin(), line.end(), [](char ch) { return ch == '\n' || ch == '\r' || ch == '\t'; }),
			line.end());
	}
	line += '\n';
	std::fwrite(line.data(), 1, line.size(), battleOutput);
	std::fflush(battleOutput);
}

void ExplorerRL::recordBattleStart(const BattleID & battleID, const CCreatureSet * army1, const CCreatureSet * army2, int3 tile,
	const CGHeroInstance * hero1, const CGHeroInstance * hero2, BattleSide side) noexcept
{
	if(!battleRecord)
		return;
	// The network thread applies this battle's start pack: the engine's state is stable while it is read here.
	JsonNode record;
	std::string failed;
	std::array<int, 4> ids{-1, -1, -1, -1}; // attacker's army and hero, then the defender's
	try
	{
		record["kind"].String() = "start";
		record["player"].Integer() = playerID.getNum();
		record["battle_id"].Integer() = battleID.getNum();
		record["day"].Integer() = callback->getDate(Date::DAY);
		record["side"].String() = sideName(side) ? sideName(side) : "unknown";
		record["tile"] = coordinates(tile);
		// CCallback keeps gameState() private to discourage reading through the fog; this record must, and never
		// reaches the policy, so it asks through the public interface CCallback implements.
		const CGameState & state = static_cast<const IGameInfoCallback &>(*callback).gameState();
		const BattleInfo * info = state.getBattle(battleID);
		const CGTownInstance * town = info ? info->getDefendedTown() : nullptr;
		const int fortLevel = town ? static_cast<int>(town->fortLevel()) : 0;
		record["terrain"] = info ? JsonNode(info->terrainType.getNum()) : JsonNode();
		record["battlefield"] = info ? JsonNode(info->battlefieldType.getNum()) : JsonNode();
		if(town)
		{
			auto & siege = record["siege"];
			siege["town"].Integer() = town->id.getNum();
			siege["fort_level"].Integer() = fortLevel;
			siege["garrison_strength"].Integer() = clampToInteger(town->getArmyStrength());
			siege["garrison_hero"] = town->getGarrisonHero() ? JsonNode(town->getGarrisonHero()->id.getNum()) : JsonNode();
			siege["visiting_hero"] = town->getVisitingHero() ? JsonNode(town->getVisitingHero()->id.getNum()) : JsonNode();
		}
		else
			record["siege"] = JsonNode();
		record["sides"].Vector().push_back(sideJson(army1, hero1, playerID, fortLevel));
		record["sides"].Vector().push_back(sideJson(army2, hero2, playerID, 0));
		for(const int player : {0, 1})
			record["totals"].Vector().push_back(playerTotals(state, player));
		const auto * first = dynamic_cast<const CGObjectInstance *>(army1);
		const auto * second = dynamic_cast<const CGObjectInstance *>(army2);
		ids = {first ? first->id.getNum() : -1, hero1 ? hero1->id.getNum() : -1,
			second ? second->id.getNum() : -1, hero2 ? hero2->id.getNum() : -1};
	}
	catch(const std::exception & error)
	{
		failed = error.what();
	}
	catch(...)
	{
		failed = "unknown";
	}
	try
	{
		std::lock_guard lock(stateMutex);
		const auto ordinal = ++battleOrdinal;
		if(!failed.empty())
		{
			// The recorder never ends the game; a battle it could not describe keeps its ordinal, so the join sees the gap.
			record = JsonNode();
			record["kind"].String() = "start";
			record["failure"].String() = failed;
		}
		record["ordinal"].Integer() = ordinal;
		// Whether this battle's battle_start entered the seat's history (contextualEvent drops events once stopping).
		record["delivered"].Bool() = !(contextual && stopping);
		if(failed.empty())
		{
			record["tile_shown"] = coordinates(contextState.shown(tile)); // the seat's frame, as the trace's positions
			record["handles"] = battleHandles(ids); // attacker's army and hero, defender's army and hero
		}
		openBattle = OpenBattle{ordinal, battleID.getNum(), side, ids};
		writeBattleRecord(record);
	}
	catch(...)
	{
	}
}

void ExplorerRL::playerStartsTurn(PlayerColor player)
{
	recordStartOfDay(player);
}

void ExplorerRL::recordStartOfDay(PlayerColor first) noexcept
{
	if(!battleRecord)
		return;
	try
	{
		// The network thread applies this turn start's pack: the engine's state is stable while it is read here.
		const int day = callback->getDate(Date::DAY);
		if(day == startOfDayChecked)
			return; // a later player's turn start of the same day
		startOfDayChecked = day;
		if(!dayLines && std::find(PARITY_DAYS.begin(), PARITY_DAYS.end(), day) == PARITY_DAYS.end())
			return;
		JsonNode record;
		record["kind"].String() = "day";
		record["player"].Integer() = playerID.getNum();
		record["day"].Integer() = day;
		record["first_player"].Integer() = first.getNum(); // whose turn start marks the start of the day
		try
		{
			const CGameState & state = static_cast<const IGameInfoCallback &>(*callback).gameState();
			for(const int player : {0, 1})
				record["totals"].Vector().push_back(playerTotals(state, player));
			try
			{
				for(const int player : {0, 1})
					record["economy"].Vector().push_back(playerEconomy(state, player));
			}
			catch(const std::exception & error)
			{
				// The armies stand without the economy: a failure here names itself and erases nothing else.
				record.Struct().erase("economy");
				record["economy_failure"].String() = error.what();
			}
		}
		catch(const std::exception & error)
		{
			// The recorder never ends the game; a day it could not measure is a line of its own, not a missing one.
			record.Struct().erase("totals");
			record["failure"].String() = error.what();
		}
		std::lock_guard lock(stateMutex);
		writeBattleRecord(record);
	}
	catch(...)
	{
	}
}

void ExplorerRL::recordBattleEnd(const BattleID & battleID, const BattleResult * result) noexcept
{
	if(!battleRecord)
		return;
	try
	{
		std::lock_guard lock(stateMutex);
		JsonNode record;
		record["kind"].String() = "end";
		record["battle_id"].Integer() = battleID.getNum();
		const bool known = openBattle && openBattle->battleID == battleID.getNum();
		record["ordinal"] = known ? JsonNode(openBattle->ordinal) : JsonNode();
		record["day"].Integer() = callback->getDate(Date::DAY);
		if(result)
		{
			record["result"].String() = result->result == EBattleResult::NORMAL ? "normal"
				: result->result == EBattleResult::ESCAPE ? "escape" : "surrender";
			const char * winner = sideName(result->winner);
			record["winner"] = winner ? JsonNode(winner) : JsonNode();
			record["won"] = winner && known ? JsonNode(result->winner == openBattle->side) : JsonNode();
			for(const auto battleSide : {BattleSide::ATTACKER, BattleSide::DEFENDER})
			{
				record["casualties"].Vector().push_back(casualtiesJson(result->casualties[battleSide]));
				record["experience"].Vector().emplace_back(static_cast<int64_t>(result->exp[battleSide]));
			}
		}
		else
			record["failure"].String() = "no_result";
		// Again at the end: a participant first shown during the battle has a handle by now.
		record["handles"] = battleHandles(known ? openBattle->ids : std::array<int, 4>{-1, -1, -1, -1});
		if(known)
			openBattle.reset();
		writeBattleRecord(record);
	}
	catch(...)
	{
	}
}
