#include "StdInc.h"
#include "ExplorerRL.h"
#include "SocketPolicyTransport.h"
#include "ContextualEvidence.h"
#include "KnowledgePlanner.h"
#include "Notice.h"
#include "VisibleWorld.h"

#include "../../lib/callback/CCallback.h"
#include "../../lib/entities/artifact/ArtifactUtils.h"
#include "../../lib/entities/artifact/CArtifactInstance.h"
#include "../../lib/entities/building/CBuilding.h"
#include "../../lib/mapObjects/CGCreature.h"
#include "../../lib/mapObjects/CGHeroInstance.h"
#include "../../lib/mapObjects/CGTownInstance.h"
#include "../../lib/mapObjects/army/CStackInstance.h"
#include "../../lib/mapping/TerrainTile.h"
#include "../../lib/CPlayerState.h"
#include "../../lib/callback/ExperimentHooks.h"
#include "../../lib/networkPacks/ArtifactLocation.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <set>
#include <unordered_map>

namespace
{
/// A neutral stack's threat level against a hero, as CGCreature::getPopupText names it with VCMI's interface
/// enhancements: the stack's strength over the hero's total strength, cut at the popup's limits, 0 "effortless" to
/// 11 "impossible". Returned one higher, so that 0 can stand for "not shown".
int threatLevel(uint64_t armyStrength, uint64_t heroStrength)
{
	const double ratio = static_cast<double>(armyStrength) / static_cast<double>(heroStrength);
	static constexpr double limits[] = {0.1, 0.25, 0.6, 0.9, 1.1, 1.3, 1.8, 2.5, 4, 8, 20};
	int choice = 0;
	while(choice < 11 && ratio >= limits[choice])
		++choice;
	return choice + 1;
}

/// A visible object's two fields that an army decides: a neutral stack's size band, as its hover text names it to
/// any player (CGCreature::getHoverText), and its threat level against a hero of strength ``strongestHero``, as
/// VCMI's popup names it (CGCreature::getPopupText). Each is 0 when it is not told, and for any other object.
std::pair<int, int> armyFields(const CGObjectInstance & object, bool sizes, bool threats, uint64_t strongestHero)
{
	int quantity = 0;
	int threat = 0;
	if(object.ID == Obj::MONSTER && (sizes || (threats && strongestHero > 0)))
		if(const auto * monster = dynamic_cast<const CGCreature *>(&object); monster && !monster->stacks.empty())
		{
			if(sizes)
				quantity = static_cast<int>(monster->stacks.begin()->second->getQuantityID());
			if(threats && strongestHero > 0)
				threat = threatLevel(monster->getArmyStrength(), strongestHero);
		}
	return {quantity, threat};
}

JsonNode coordinates(const int3 & position)
{
	JsonNode node;
	for(const int value : {position.x, position.y, position.z})
		node.Vector().emplace_back(value);
	return node;
}

JsonNode army(const CArmedInstance & object)
{
	JsonNode node;
	node.Vector();
	for(const auto & [slot, stack] : object.Slots())
	{
		JsonNode item;
		item["slot"].Integer() = slot.getNum();
		item["creature"].Integer() = stack->getCreatureID().getNum();
		item["count"].Integer() = stack->getCount();
		node.Vector().push_back(std::move(item));
	}
	return node;
}

JsonNode ownStackDetail(const SlotID & slot, const CStackInstance & stack)
{
	// Match CCreatureWindow's adventure-map popup convention: attack,
	// defense and damage use ranged mode for a shooter with shots. These
	// are current stack/hero bonuses, not the creature's unmodified base.
	const int shots = stack.valOfBonuses(BonusType::SHOTS);
	const bool shooter = stack.hasBonusOfType(BonusType::SHOOTER) && shots != 0;
	JsonNode item;
	item["slot"].Integer() = slot.getNum();
	item["creature"].Integer() = stack.getCreatureID().getNum();
	item["count"].Integer() = stack.getCount();
	item["name_text_id"].String() = stack.getCreature()->getNamePluralTextID();
	item["attack"].Integer() = stack.getAttack(shooter);
	item["defense"].Integer() = stack.getDefense(shooter);
	item["damage_min"].Integer() = stack.getMinDamage(shooter);
	item["damage_max"].Integer() = stack.getMaxDamage(shooter);
	item["health"].Integer() = stack.getMaxHealth();
	item["speed"].Integer() = stack.getMovementRange();
	item["shots"].Integer() = shooter ? shots : 0;
	item["casts"].Integer() = stack.valOfBonuses(BonusType::CASTS);
	// MoraleLuckBox suppresses these values even when a MAX_* bonus is
	// present, so apply its displayed immunity override explicitly.
	item["morale"].Integer() = stack.unaffectedByMorale() ? 0 : stack.moraleVal();
	item["luck"].Integer() = stack.hasBonusOfType(BonusType::NO_LUCK) ? 0 : stack.luckVal();
	item["shooter"].Bool() = shooter;
	item["flying"].Bool() = stack.hasBonusOfType(BonusType::FLYING);
	item["undead"].Bool() = stack.hasBonusOfType(BonusType::UNDEAD);
	return item;
}

JsonNode ownArmyDetails(const CArmedInstance & object, PlayerColor player, const std::string & subject, const char * role,
	explorer_rl::OwnStackDetails & known)
{
	// This opt-in view may read only the player's own callback-provided armies.
	// It intentionally has no path through visible enemy/neutral object handles.
	if(object.getOwner() != player)
		throw std::runtime_error("Passive army information requires an owned army");
	JsonNode result;
	result["subject"].String() = subject;
	result["role"].String() = role;
	result["slots"].Vector();
	for(const auto & [slot, stack] : object.Slots())
	{
		if(!slot.validSlot() || !stack || !stack->getCreature() || stack->getCount() <= 0
			|| stack->getCount() > std::numeric_limits<int32_t>::max())
			throw std::runtime_error("Unsupported owned army detail slot");
		// A view is captured after every pack, and almost every pack leaves an army as it was:
		// an entry is built again only when something it is read from differs (see OwnStackDetail).
		const int32_t version = stack->getTreeVersion(); // before the entry is built
		const int creature = stack->getCreatureID().getNum();
		const int64_t count = stack->getCount();
		if(known.size() > 1024)
			known.clear(); // stacks that no longer exist
		auto & detail = known[&*stack];
		if(detail.item.isNull() || detail.version != version || detail.slot != slot.getNum() || detail.creature != creature || detail.count != count)
		{
			detail.item = JsonNode(); // nothing of an older entry survives a failure below
			detail.item = ownStackDetail(slot, *stack);
			detail.version = version;
			detail.slot = slot.getNum();
			detail.creature = creature;
			detail.count = count;
		}
		result["slots"].Vector().push_back(detail.item);
	}
	std::sort(result["slots"].Vector().begin(), result["slots"].Vector().end(), [](const JsonNode & first, const JsonNode & second)
	{
		return first["slot"].Integer() < second["slot"].Integer();
	});
	return result;
}

/// An "own_armies" army as ownArmyDetails gives it, as the JSON the policy's writer makes of it, written again only
/// when a stack of it is not the one it was written from (see OwnArmyText). ``check`` also builds it anew, without
/// any kept entry, and compares.
const std::string & ownArmyText(const CArmedInstance & object, PlayerColor player, const std::string & subject, const char * role,
	explorer_rl::OwnStackDetails & known, explorer_rl::OwnArmyTexts & texts, bool check)
{
	auto & kept = texts[object.id.getNum()];
	// What ownArmyDetails keys each entry by, read before anything is built. An army it refuses is left to it.
	thread_local std::vector<const void *> stacks;
	thread_local std::vector<int64_t> numbers;
	stacks.clear();
	numbers.clear();
	bool accepted = object.getOwner() == player;
	for(const auto & [slot, stack] : object.Slots())
	{
		if(!slot.validSlot() || !stack || !stack->getCreature() || stack->getCount() <= 0
			|| stack->getCount() > std::numeric_limits<int32_t>::max())
		{
			accepted = false;
			break;
		}
		stacks.push_back(&*stack);
		for(const int64_t value : {int64_t(slot.getNum()), int64_t(stack->getTreeVersion()),
			int64_t(stack->getCreatureID().getNum()), int64_t(stack->getCount())})
			numbers.push_back(value);
	}
	if(!accepted || kept.text.empty() || kept.subject != subject || kept.role != role || kept.stacks != stacks || kept.numbers != numbers)
	{
		kept.text.clear(); // nothing of an older text survives a failure below
		const auto army = ownArmyDetails(object, player, subject, role, known);
		if(!explorer_rl_json::appendLine(kept.text, army))
		{
			kept.text.clear();
			throw std::runtime_error("An owned army holds a value the policy's JSON cannot carry");
		}
		kept.subject = subject;
		kept.role = role;
		kept.stacks = stacks;
		kept.numbers = numbers;
	}
	if(check)
	{
		JsonNode fresh;
		fresh["subject"].String() = subject;
		fresh["role"].String() = role;
		fresh["slots"].Vector();
		for(const auto & [slot, stack] : object.Slots())
			fresh["slots"].Vector().push_back(ownStackDetail(slot, *stack));
		std::sort(fresh["slots"].Vector().begin(), fresh["slots"].Vector().end(), [](const JsonNode & first, const JsonNode & second)
		{
			return first["slot"].Integer() < second["slot"].Integer();
		});
		std::string text;
		if(!explorer_rl_json::appendLine(text, fresh) || text != kept.text)
			throw std::runtime_error("Capture check: a kept own army differs from the one built now");
	}
	return kept.text;
}

std::atomic<uint64_t> typedArmyRevisions{0}; ///< OwnArmyTyped::revision, for every player of the process
std::atomic<uint64_t> typedArmyNumbers{0}; ///< TypedArmyLists numbers, likewise
constexpr size_t KEPT_ARMY_LISTS = 1024;

/// ownStackDetail as typed data: the same reads.
void ownStackTyped(const SlotID & slot, const CStackInstance & stack, explorer_rl::OwnStackTyped & out)
{
	const int shots = stack.valOfBonuses(BonusType::SHOTS);
	const bool shooter = stack.hasBonusOfType(BonusType::SHOOTER) && shots != 0;
	auto & item = out.stack;
	item = HeroesOwnStack{};
	item.slot = slot.getNum();
	item.creature = stack.getCreatureID().getNum();
	item.count = stack.getCount();
	out.name = stack.getCreature()->getNamePluralTextID();
	item.attack = stack.getAttack(shooter);
	item.defense = stack.getDefense(shooter);
	item.damage_min = stack.getMinDamage(shooter);
	item.damage_max = stack.getMaxDamage(shooter);
	item.health = stack.getMaxHealth();
	item.speed = stack.getMovementRange();
	item.shots = shooter ? shots : 0;
	item.casts = stack.valOfBonuses(BonusType::CASTS);
	item.morale = stack.unaffectedByMorale() ? 0 : stack.moraleVal();
	item.luck = stack.hasBonusOfType(BonusType::NO_LUCK) ? 0 : stack.luckVal();
	item.shooter = shooter;
	item.flying = stack.hasBonusOfType(BonusType::FLYING);
	item.undead = stack.hasBonusOfType(BonusType::UNDEAD);
}

/// ownArmyText as typed data: an army is built again exactly when ownArmyText would write it again, and its
/// stacks as ownArmyDetails keeps them; what those refuse is refused alike.
const explorer_rl::OwnArmyTyped & ownArmyTyped(const CArmedInstance & object, PlayerColor player, const std::string & subject,
	const char * role, explorer_rl::OwnStacksTyped & known, explorer_rl::OwnArmiesTyped & armies)
{
	auto & kept = armies[object.id.getNum()];
	thread_local std::vector<const void *> stacks;
	thread_local std::vector<int64_t> numbers;
	stacks.clear();
	numbers.clear();
	bool accepted = object.getOwner() == player;
	for(const auto & [slot, stack] : object.Slots())
	{
		if(!slot.validSlot() || !stack || !stack->getCreature() || stack->getCount() <= 0
			|| stack->getCount() > std::numeric_limits<int32_t>::max())
		{
			accepted = false;
			break;
		}
		stacks.push_back(&*stack);
		for(const int64_t value : {int64_t(slot.getNum()), int64_t(stack->getTreeVersion()),
			int64_t(stack->getCreatureID().getNum()), int64_t(stack->getCount())})
			numbers.push_back(value);
	}
	if(accepted && kept.revision && kept.subject == subject && kept.role == role && kept.stacks == stacks && kept.numbers == numbers)
		return kept;
	kept.revision = 0; // nothing of an older entry survives a failure below
	kept.items.clear();
	if(object.getOwner() != player)
		throw std::runtime_error("Passive army information requires an owned army");
	for(const auto & [slot, stack] : object.Slots())
	{
		if(!slot.validSlot() || !stack || !stack->getCreature() || stack->getCount() <= 0
			|| stack->getCount() > std::numeric_limits<int32_t>::max())
			throw std::runtime_error("Unsupported owned army detail slot");
		const int32_t version = stack->getTreeVersion(); // before the entry is built
		const int creature = stack->getCreatureID().getNum();
		const int64_t count = stack->getCount();
		if(known.size() > 1024)
			known.clear(); // stacks that no longer exist
		auto & detail = known[&*stack];
		if(!detail.built || detail.version != version || detail.slot != slot.getNum() || detail.creature != creature || detail.count != count)
		{
			detail.built = false;
			ownStackTyped(slot, *stack, detail);
			detail.version = version;
			detail.slot = slot.getNum();
			detail.creature = creature;
			detail.count = count;
			detail.built = true;
		}
		kept.items.push_back(detail);
	}
	std::stable_sort(kept.items.begin(), kept.items.end(), [](const auto & first, const auto & second)
	{
		return first.stack.slot < second.stack.slot;
	});
	kept.subject = subject;
	kept.role = role;
	kept.stacks = stacks;
	kept.numbers = numbers;
	kept.revision = typedArmyRevisions.fetch_add(1) + 1;
	return kept;
}

void fields(const JsonNode & value, const std::set<std::string> & allowed, const std::set<std::string> & required)
{
	if(!value.isStruct())
		throw std::runtime_error("Contextual response requires an object");
	for(const auto & [name, unused] : value.Struct())
		if(!allowed.count(name))
			throw std::runtime_error("Unknown contextual response field");
	for(const auto & name : required)
		if(!value.Struct().count(name))
			throw std::runtime_error("Missing contextual response field");
}

bool integer(const JsonNode & value)
{
	return value.getType() == JsonNode::JsonType::DATA_INTEGER;
}

JsonNode resultNode(const char * status, bool accepted)
{
	JsonNode result;
	result["status"].String() = status;
	result["accepted"].Bool() = accepted;
	result["position"] = JsonNode();
	result["movement"] = JsonNode();
	result["destination_reached"] = JsonNode();
	return result;
}
}

namespace explorer_rl
{
std::string ContextualState::handle(int engineID)
{
	if(const auto found = handles.find(engineID); found != handles.end())
		return found->second;
	const std::string value = "object-" + std::to_string(handles.size());
	handles.emplace(engineID, value);
	subjects.emplace(value, engineID);
	return value;
}

JsonNode ContextualState::contextJson() const
{
	JsonNode node;
	node["kind"].String() = context;
	node["subject"] = context == "map" ? JsonNode() : JsonNode(subject);
	if(context == "map" && otherLevel)
		node["other_level"].Bool() = true;
	if((context == "town" && !panel.empty()) || context == "stack" || context == "exchange" || context == "dialog" || context == "capability")
	{
		node["panel"] = panel.empty() ? JsonNode() : JsonNode(panel);
		node["selection"] = selection.empty() ? JsonNode() : JsonNode(selection);
	}
	return node;
}

JsonNode ContextualState::record(const char * kind, int day) const
{
	JsonNode node;
	node["kind"].String() = kind;
	node["day"].Integer() = day;
	return node;
}

void ContextualState::supersede(int day, const char * reason)
{
	if(!decision)
		return;
	auto node = record("superseded", day);
	node["decision_id"].Integer() = *decision;
	node["reason"].String() = reason;
	records.push_back(std::move(node));
	decision.reset();
	executing = false;
	issueArmed = false;
	routeInteractions.reset();
	executingHero.reset();
	requests.clear();
}
}

namespace
{
JsonNode tileJson(const explorer_rl::VisibleMap::Tile & tile, const explorer_rl::ContextualState & state)
{
	JsonNode item;
	item["position"] = coordinates(state.shown(int3(tile.x, tile.y, tile.z)));
	item["terrain"].Integer() = tile.terrain;
	item["road"].Integer() = tile.road;
	item["blocked"].Bool() = tile.blocked;
	item["visitable"].Bool() = tile.visitable;
	return item;
}

void writeObjects(JsonNode & observation, const explorer_rl::VisibleMap & map, explorer_rl::ContextualState & state)
{
	auto & objects = observation["objects"].Vector();
	objects.reserve(map.objects.size());
	for(const auto & object : map.objects)
	{
		JsonNode entry;
		entry["handle"].String() = state.handle(object.id);
		entry["position"] = coordinates(state.shown(int3(object.x, object.y, object.z)));
		entry["kind"].Integer() = object.kind;
		entry["subtype"].Integer() = object.subtype;
		entry["owner"].String() = object.owner == 0 ? "self" : object.owner == 1 ? "opponent" : "neutral";
		if(object.quantity)
			entry["quantity"].Integer() = object.quantity;
		if(object.threat)
			entry["threat"].Integer() = object.threat;
		objects.push_back(std::move(entry));
	}
}

/// The "tiles" and "objects" of an observation, written from the map they describe.
void writeVisibleMap(JsonNode & observation, const explorer_rl::VisibleMap & map, explorer_rl::ContextualState & state)
{
	auto & tiles = observation["tiles"].Vector();
	tiles.reserve(map.tiles.size());
	for(const auto & tile : map.tiles)
		tiles.push_back(tileJson(tile, state));
	writeObjects(observation, map, state);
}

/// A changed map as its difference from the map of the previous view: the
/// objects, and under "tile_changes" the tiles that are not what they were.
/// False, with nothing written, when another set of tiles is visible now.
bool writeMapChange(JsonNode & observation, const explorer_rl::VisibleMap & previous, const explorer_rl::VisibleMap & map,
	explorer_rl::ContextualState & state)
{
	if(previous.tiles.size() != map.tiles.size())
		return false;
	for(size_t index = 0; index < map.tiles.size(); ++index)
		if(previous.tiles[index].x != map.tiles[index].x || previous.tiles[index].y != map.tiles[index].y
			|| previous.tiles[index].z != map.tiles[index].z)
			return false;
	auto & changes = observation["tile_changes"].Vector();
	for(size_t index = 0; index < map.tiles.size(); ++index)
		if(!(previous.tiles[index] == map.tiles[index]))
			changes.push_back(tileJson(map.tiles[index], state));
	writeObjects(observation, map, state);
	return true;
}
}

void ExplorerRL::readVisibleMap(explorer_rl::VisibleMap & map)
{
	const auto size = callback->getMapSize();
	map.tiles.reserve((size_t)size.x * (size_t)size.y * (size_t)size.z);
	// per object id: whether it was met on a visitable tile, and what playerVisibleObject answered (by id, flat)
	std::vector<char> seen;
	// A capture runs after every pack and reads every tile. Whether the player sees a tile is its team's fog
	// (CGameState::isVisibleFor, which getTile and isVisible ask), read here once for the capture; whether it
	// sees an object is asked once per object (playerVisibleObject), not again for every tile the object is on.
	// The answers are those of the calls they replace, which a spectator or a neutral player still makes.
	const TeamState * team = playerID.isValidPlayer() && !playerID.isSpectator() ? callback->getPlayerTeam(playerID) : nullptr;
	// The tiles and the objects' visibility are read from the map and the team fog as the callback reads them.
	const explorer_rl::PlayerSight sight(*callback, captureCheck);
	std::vector<const CGObjectInstance *> answers;
	std::vector<char> asked;
	std::map<int, const CGObjectInstance *> negativeAnswers;  // ids below zero, which no tile should list
	std::set<int> negativeSeen;
	const uint64_t strongestHero = strongestHeroStrength();
	const auto visibleObject = [&](ObjectInstanceID id)
	{
		if(id.getNum() < 0)
		{
			const auto [entry, fresh] = negativeAnswers.try_emplace(id.getNum(), nullptr);
			if(fresh)
				entry->second = sight.visibleObject(id);
			return entry->second;
		}
		const size_t index = (size_t)id.getNum();
		if(index >= asked.size()) { asked.resize(index + 64, 0); answers.resize(index + 64, nullptr); }
		if(!asked[index])
		{
			asked[index] = 1;
			answers[index] = sight.visibleObject(id);
		}
		return answers[index];
	};
	const auto anyVisible = [&](const std::vector<ObjectInstanceID> & objects)
	{
		return std::any_of(objects.begin(), objects.end(), [&](const auto id) { return visibleObject(id) != nullptr; });
	};
	// The surface, then the underground on a map that has one: the order of the cells (policy.cell_index).
	for(int z = 0; z < size.z; ++z)
	for(int y = 0; y < size.y; ++y)
		for(int x = 0; x < size.x; ++x)
		{
			const int3 position(x, y, z);
			// getTile answers for a visible tile only; it tests what isVisible tests.
			const auto * tile = team ? (team->fogOfWarMap[position] ? sight.tileUnchecked(position) : nullptr)
				: callback->getTile(position, false);
			if(!tile)
			{
				if(!team && callback->isVisible(position))
					throw std::runtime_error("Visible contextual tile is unavailable");
				continue;
			}
			const explorer_rl::VisibleTile facts{tile->getTerrainID().getNum(), anyVisible(tile->blockingObjects),
				anyVisible(tile->visitableObjects)};
			map.tiles.push_back({x, y, z, facts.terrain, tile->getRoadID().getNum(), facts.blocked, facts.visitable});
			for(const auto id : tile->visitableObjects)
			{
				const auto * object = visibleObject(id);
				if(!object)
					continue;
				if(id.getNum() < 0)
				{
					if(!negativeSeen.insert(id.getNum()).second)
						continue;
				}
				else
				{
					const size_t index = (size_t)id.getNum();
					if(index >= seen.size()) seen.resize(index + 64, 0);
					if(seen[index])
						continue;
					seen[index] = 1;
				}
				// Handles are numbered in the order objects are first met, so
				// each one is taken here, not when the JSON is written.
				contextState.handle(id.getNum());
				const auto owner = object->getOwner();
				const auto [quantity, threat] = armyFields(*object, stackSizes, threatLevels, strongestHero);
				// This is a visible visitable tile, never an unseen footprint anchor.
				map.objects.push_back({id.getNum(), x, y, z, object->ID.getNum(), object->subID.getNum(),
					owner == playerID ? 0 : owner.isValidPlayer() ? 1 : 2, quantity, threat});
			}
		}
}

uint64_t ExplorerRL::strongestHeroStrength() const
{
	// The hero a neutral stack's threat level is told against (EXPLORER_RL_THREAT=1): the player's strongest, by
	// the total strength VCMI's popup compares (CGHeroInstance::getTotalStrength). Without a hero there is none.
	uint64_t strongest = 0;
	if(threatLevels)
		for(const auto * hero : callback->getHeroesInfo())
			strongest = std::max<uint64_t>(strongest, hero->getTotalStrength());
	return strongest;
}

bool ExplorerRL::keepsMap(uint16_t type) const
{
	return type != 0 && (std::find(neutralPackTypes.begin(), neutralPackTypes.end(), type) != neutralPackTypes.end()
		|| std::find(mapKeepingPackTypes.begin(), mapKeepingPackTypes.end(), type) != mapKeepingPackTypes.end());
}

bool ExplorerRL::mapStands() const
{
	// lastMap was read from the game when mapKnownAt packs had been applied. The game changes by packs alone, and
	// each is notified in turn (packApplied): the map stands when none notified since may have changed it and
	// the one applied but not yet notified, if any, is of a kind that does not.
	if(!keptMap || contextState.mapVersion == 0 || mapSpoiledAt > mapKnownAt)
		return false;
	const auto position = experimentPackPosition();
	return position.index == notifiedPacks || (position.index == notifiedPacks + 1 && keepsMap(position.type));
}

bool ExplorerRL::rereadArmyFields(explorer_rl::VisibleMap & map)
{
	if(!stackSizes && !threatLevels)
		return true;
	const uint64_t strongestHero = strongestHeroStrength();
	for(auto & object : map.objects)
	{
		if(object.kind != Obj::MONSTER)
			continue;
		const auto * seen = explorer_rl::playerVisibleObject(*callback, ObjectInstanceID(object.id));
		if(!seen)
			return false;
		std::tie(object.quantity, object.threat) = armyFields(*seen, stackSizes, threatLevels, strongestHero);
	}
	return true;
}

/// "hero_threats": each neutral stack of the latest view against each of the player's heroes on the map there, as
/// [the stack's handle, the hero's handle, 1 "effortless" to 12 "impossible"]: the level CGCreature::getPopupText
/// names with that hero selected, from their strengths as the decision finds them. A view is sent when what the
/// policy is shown changes, and a stack keeps its size band as it grows at a new week or loses creatures to a hero
/// who lost: on the decision, the levels are current at every decision and send no view of their own. A hero
/// without an army, who has just lost a battle, has no level. With townThreats, each neutral town of the view too,
/// as [the town's handle, the hero's handle, level]: the level of a neutral stack as strong as its garrison (an
/// empty one is "effortless"). The stacks' levels come with heroThreats only.
void ExplorerRL::writeHeroThreats(JsonNode & record)
{
	const auto & objects = contextState.lastMap.objects;
	std::vector<std::pair<int, uint64_t>> heroes; // object id, total strength
	for(const auto & object : objects)
		if(object.kind == Obj::HERO && object.owner == 0)
			if(const auto * hero = dynamic_cast<const CGHeroInstance *>(callback->getObj(ObjectInstanceID(object.id), false)))
				if(const uint64_t strength = hero->getTotalStrength(); strength > 0)
					heroes.emplace_back(object.id, strength);
	auto & threats = record["hero_threats"].Vector();
	for(const auto & object : objects)
	{
		std::optional<uint64_t> defence; // the army a hero would fight there, when the object is rated
		if(heroThreats && object.kind == Obj::MONSTER)
		{
			if(const auto * monster = dynamic_cast<const CGCreature *>(callback->getObj(ObjectInstanceID(object.id), false));
				monster && !monster->stacks.empty())
				defence = monster->getArmyStrength();
		}
		else if(townThreats && object.kind == Obj::TOWN && object.owner == 2)
		{
			if(const auto * town = dynamic_cast<const CGTownInstance *>(callback->getObj(ObjectInstanceID(object.id), false)))
				defence = town->getArmyStrength();
		}
		if(!defence)
			continue;
		for(const auto & [hero, strength] : heroes)
		{
			// Both are objects of the latest view, whose handles its map took.
			JsonNode entry;
			entry.Vector().emplace_back(contextState.handle(object.id));
			entry.Vector().emplace_back(contextState.handle(hero));
			entry.Vector().emplace_back(threatLevel(*defence, strength));
			threats.push_back(std::move(entry));
		}
	}
}

int ExplorerRL::movementLimit(const CGHeroInstance & hero)
{
	// TurnInfo(hero, 0) reads the hero's bonuses through caches keyed by its tree version, which changes with any
	// bonus of the hero, its army or a parent node; the limit is the land or the water one by inBoat().
	const int32_t version = hero.getTreeVersion();
	const bool onLand = !hero.inBoat();
	if(contextState.movementLimits.size() > 256)
		contextState.movementLimits.clear();
	auto & known = contextState.movementLimits[&hero];
	if(known.heroID == hero.id.getNum() && known.version == version && known.onLand == onLand)
	{
		if(captureCheck && known.value != hero.movementPointsLimit())
			throw std::runtime_error("Capture check: a remembered movement limit differs");
		return known.value;
	}
	known.value = hero.movementPointsLimit();
	known.version = version;
	known.onLand = onLand;
	known.heroID = hero.id.getNum();
	return known.value;
}

std::optional<explorer_rl::ViewPrint> ExplorerRL::mapViewPrint(explorer_rl::VisibleMap & map, bool mapRead)
{
	// Everything contextualObservation reads in the map context, in its order,
	// so that handles are taken in the order it takes them: the player's
	// heroes, the player's towns, the resources, then the map. A stack is in
	// the print as OwnStackDetail keys it. The garrison flag and the stacks are
	// in it whether or not this interface reports them: a print may differ where
	// the views do not, never the other way.
	const auto size = callback->getMapSize();
	if(size.z < 1 || size.z > 2 || size.x <= 0 || size.y <= 0)
		throw std::runtime_error("Contextual interface reads one or two map levels");
	explorer_rl::ViewPrint print;
	bool accepted = true;
	const auto stacks = [&](const CArmedInstance & object)
	{
		print.numbers.push_back(static_cast<int64_t>(object.Slots().size()));
		for(const auto & [slot, stack] : object.Slots())
		{
			if(!slot.validSlot() || !stack || !stack->getCreature() || stack->getCount() <= 0
				|| stack->getCount() > std::numeric_limits<int32_t>::max())
			{
				accepted = false;
				continue;
			}
			print.stacks.push_back(&*stack);
			for(const int64_t value : {int64_t(slot.getNum()), int64_t(stack->getTreeVersion()),
				int64_t(stack->getCreatureID().getNum()), int64_t(stack->getCount())})
				print.numbers.push_back(value);
		}
	};
	for(const auto * hero : callback->getHeroesInfo())
	{
		if(hero->getOwner() != playerID)
			continue;
		contextState.handle(hero->id.getNum());
		const auto position = hero->visitablePos();
		for(const int64_t value : {int64_t(hero->id.getNum()), int64_t(position.x), int64_t(position.y), int64_t(position.z),
			int64_t(hero->movementPointsRemaining()), int64_t(movementLimit(*hero)), int64_t(hero->isGarrisoned())})
			print.numbers.push_back(value);
		stacks(*hero);
	}
	print.numbers.push_back(-1); // the heroes end here
	for(const auto * town : callback->getTownsInfo())
	{
		if(town->getOwner() != playerID)
			continue;
		contextState.handle(town->id.getNum());
		const auto position = town->visitablePos();
		for(const int64_t value : {int64_t(town->id.getNum()), int64_t(position.x), int64_t(position.y), int64_t(position.z)})
			print.numbers.push_back(value);
		stacks(*town);
	}
	print.numbers.push_back(-1); // the towns end here
	for(int resource = 0; resource < 7; ++resource)
		print.numbers.push_back(callback->getResourceAmount(GameResID(resource)));
	if(!mapRead)
		readVisibleMap(map);
	if(!accepted)
		return std::nullopt;
	return print;
}

explorer_rl::TypedArmyLists::TypedArmyLists(int player)
	: player(player), typedSource{this, &TypedArmyLists::find, &TypedArmyLists::findRows}
{
}

bool explorer_rl::TypedArmyLists::holds(const List & list, const std::vector<const OwnArmyTyped *> & armies)
{
	const auto same = [](const char * data, size_t size, const std::string & text)
	{
		return size == text.size() && (size == 0 || std::memcmp(data, text.data(), size) == 0);
	};
	if(list.armies.size() != armies.size())
		return false;
	for(size_t index = 0; index < armies.size(); ++index)
	{
		const auto & kept = list.armies[index];
		const auto & army = *armies[index];
		if(!same(kept.subject, kept.subject_size, army.subject) || !same(kept.role, kept.role_size, army.role)
			|| kept.count != army.items.size())
			return false;
		for(size_t item = 0; item < kept.count; ++item)
		{
			const auto & first = kept.stacks[item];
			const auto & second = army.items[item].stack;
			if(first.slot != second.slot || first.creature != second.creature || first.count != second.count
				|| first.attack != second.attack || first.defense != second.defense || first.damage_min != second.damage_min
				|| first.damage_max != second.damage_max || first.health != second.health || first.speed != second.speed
				|| first.shots != second.shots || first.casts != second.casts || first.morale != second.morale
				|| first.luck != second.luck || first.shooter != second.shooter || first.flying != second.flying
				|| first.undead != second.undead || !same(first.name_text_id, first.name_size, army.items[item].name))
				return false;
		}
	}
	return true;
}

uint64_t explorer_rl::TypedArmyLists::number(const std::vector<const OwnArmyTyped *> & armies)
{
	std::lock_guard lock(mutex);
	if(!lists.empty())
	{
		auto & latest = *lists.back();
		bool same = latest.revisions.size() == armies.size();
		for(size_t index = 0; same && index < armies.size(); ++index)
			same = latest.revisions[index] == armies[index]->revision;
		if(!same && holds(latest, armies))
		{
			// Entries built again with what they held (a stack's bonus tree changed and nothing it shows):
			// the list keeps its number, as their JSON would be written as it was.
			for(size_t index = 0; index < armies.size(); ++index)
				latest.revisions[index] = armies[index]->revision;
			same = true;
		}
		if(same)
			return latest.view.number;
	}
	auto list = std::make_shared<List>();
	list->stacks.reserve(armies.size());
	list->armies.reserve(armies.size());
	for(const auto * army : armies)
	{
		if(!army->revision)
			throw std::logic_error("An own army without its typed entry");
		list->revisions.push_back(army->revision);
		const auto & subject = list->texts.emplace_back(army->subject);
		const auto & role = list->texts.emplace_back(army->role);
		auto & stacks = list->stacks.emplace_back();
		stacks.reserve(army->items.size());
		for(const auto & item : army->items)
		{
			const auto & name = list->texts.emplace_back(item.name);
			auto stack = item.stack;
			stack.name_text_id = name.data();
			stack.name_size = name.size();
			stacks.push_back(stack);
		}
		list->armies.push_back({subject.data(), subject.size(), role.data(), role.size(), stacks.data(), stacks.size()});
	}
	// The player in the low bits keeps numbers apart even if two players' plugins counted apart.
	list->view = {(typedArmyNumbers.fetch_add(1) + 1) * 16 + uint64_t(player & 15), list->armies.data(), list->armies.size()};
	lists.push_back(std::move(list));
	if(lists.size() > KEPT_ARMY_LISTS)
		lists.pop_front();
	return lists.back()->view.number;
}

const HeroesArmyList * explorer_rl::TypedArmyLists::find(void * context, uint64_t number)
{
	auto & self = *static_cast<TypedArmyLists *>(context);
	std::lock_guard lock(self.mutex);
	for(auto list = self.lists.rbegin(); list != self.lists.rend(); ++list)
		if((*list)->view.number == number)
		{
			self.reading = *list;
			return &self.reading->view;
		}
	return nullptr;
}

JsonNode explorer_rl::armyRowsJson(const HeroesRowList & list)
{
	JsonNode result;
	result.Vector();
	for(size_t index = 0; index < list.count; ++index)
	{
		const auto & row = list.rows[index];
		JsonNode view;
		view["ref"].String().assign(row.ref, row.ref_size);
		view["role"].String().assign(row.role, row.role_size);
		view["subject"].String().assign(row.subject, row.subject_size);
		view["requires_nonempty"].Bool() = row.requires_nonempty != 0;
		auto & slots = view["slots"].Vector();
		for(size_t slot = 0; slot < row.count; ++slot)
		{
			const auto & shown = row.slots[slot];
			JsonNode item;
			item["ref"].String().assign(shown.ref, shown.ref_size);
			item["slot"].Integer() = shown.slot;
			item["creature"] = shown.has_creature ? JsonNode(static_cast<int32_t>(shown.creature)) : JsonNode();
			item["count"].Integer() = shown.count;
			slots.push_back(std::move(item));
		}
		result.Vector().push_back(std::move(view));
	}
	return result;
}

bool explorer_rl::TypedArmyLists::holdsRows(const RowList & list, const std::vector<ArmyRowTyped> & rows)
{
	const auto same = [](const char * data, size_t size, const std::string & text)
	{
		return size == text.size() && (size == 0 || std::memcmp(data, text.data(), size) == 0);
	};
	if(list.rows.size() != rows.size())
		return false;
	for(size_t index = 0; index < rows.size(); ++index)
	{
		const auto & kept = list.rows[index];
		const auto & row = rows[index];
		if(!same(kept.ref, kept.ref_size, *row.ref) || kept.role_size != std::strlen(row.role)
			|| std::memcmp(kept.role, row.role, kept.role_size) != 0 || !same(kept.subject, kept.subject_size, row.subject)
			|| kept.requires_nonempty != uint8_t(row.requiresNonempty) || kept.count != row.slots.size())
			return false;
		for(size_t slot = 0; slot < kept.count; ++slot)
		{
			const auto & first = kept.slots[slot];
			const auto & second = row.slots[slot];
			if(!same(first.ref, first.ref_size, *second.ref) || first.slot != second.slot
				|| first.has_creature != uint8_t(second.hasCreature) || first.creature != (second.hasCreature ? second.creature : 0)
				|| first.count != second.count)
				return false;
		}
	}
	return true;
}

uint64_t explorer_rl::TypedArmyLists::rowNumber(const std::vector<ArmyRowTyped> & rows)
{
	std::lock_guard lock(mutex);
	// Equal contents keep the latest list's number, as the JSON of equal rows is the same text.
	if(!rowLists.empty() && holdsRows(*rowLists.back(), rows))
		return rowLists.back()->view.number;
	auto list = std::make_shared<RowList>();
	list->slots.reserve(rows.size());
	list->rows.reserve(rows.size());
	for(const auto & row : rows)
	{
		const auto & ref = list->texts.emplace_back(*row.ref);
		const auto & role = list->texts.emplace_back(row.role);
		const auto & subject = list->texts.emplace_back(row.subject);
		auto & slots = list->slots.emplace_back();
		slots.reserve(row.slots.size());
		for(const auto & slot : row.slots)
		{
			const auto & slotRef = list->texts.emplace_back(*slot.ref);
			slots.push_back({slotRef.data(), slotRef.size(), slot.slot, slot.hasCreature ? slot.creature : 0, slot.count,
				uint8_t(slot.hasCreature)});
		}
		list->rows.push_back({ref.data(), ref.size(), role.data(), role.size(), subject.data(), subject.size(),
			uint8_t(row.requiresNonempty), slots.data(), slots.size()});
	}
	list->view = {(typedArmyNumbers.fetch_add(1) + 1) * 16 + uint64_t(player & 15), list->rows.data(), list->rows.size()};
	rowLists.push_back(std::move(list));
	if(rowLists.size() > KEPT_ARMY_LISTS)
		rowLists.pop_front();
	return rowLists.back()->view.number;
}

const HeroesRowList * explorer_rl::TypedArmyLists::findRows(void * context, uint64_t number)
{
	auto & self = *static_cast<TypedArmyLists *>(context);
	std::lock_guard lock(self.mutex);
	for(auto list = self.rowLists.rbegin(); list != self.rowLists.rend(); ++list)
		if((*list)->view.number == number)
		{
			self.readingRows = *list;
			return &self.readingRows->view;
		}
	return nullptr;
}

std::shared_ptr<const HeroesRowList> explorer_rl::TypedArmyLists::rowList(uint64_t number) const
{
	std::lock_guard lock(mutex);
	for(auto list = rowLists.rbegin(); list != rowLists.rend(); ++list)
		if((*list)->view.number == number)
			return std::shared_ptr<const HeroesRowList>(*list, &(*list)->view);
	return nullptr;
}

bool ExplorerRL::ownArmiesAsText() const
{
	return keptText && ownArmyInformation && !explorer_rl::ContextualEvidence::recordsMessages();
}

void ExplorerRL::armiesAsValues(JsonNode & observation)
{
	const auto & window = std::as_const(observation)["window"];
	if(window.getType() == JsonNode::JsonType::DATA_STRUCT && (window["armies"].isString() || !window["armies_number"].isNull()))
	{
		// Typed window rows: their JSON from the kept list, whatever happened since; in the check mode, where the
		// JSON is there already, only the list's number beside it goes.
		auto & shown = observation["window"];
		shown.Struct().erase("armies_number");
		if(const auto rows = shownArmyRows(std::as_const(shown)["armies"]))
			shown["armies"] = explorer_rl::armyRowsJson(*rows);
	}
	if(!std::as_const(observation)["own_armies"].isString())
		return;
	JsonNode armies;
	armies.Vector();
	for(const auto * hero : callback->getHeroesInfo())
		if(hero->getOwner() == playerID)
			armies.Vector().push_back(ownArmyDetails(*hero, playerID, contextState.handle(hero->id.getNum()), "hero", contextState.ownStackDetails));
	for(const auto * town : callback->getTownsInfo())
		if(town->getOwner() == playerID)
			armies.Vector().push_back(ownArmyDetails(*town, playerID, contextState.handle(town->id.getNum()), "town_garrison", contextState.ownStackDetails));
	std::sort(armies.Vector().begin(), armies.Vector().end(), [](const JsonNode & first, const JsonNode & second)
	{
		return first["subject"].String() < second["subject"].String();
	});
	observation["own_armies"] = std::move(armies);
}

std::pair<uint64_t, uint64_t> ExplorerRL::stateName() const
{
	const auto position = experimentPackPosition();
	const bool unnotified = position.index != notifiedPacks;
	return {stateGeneration * 2 + (unnotified ? 1 : 0), unnotified ? position.index : 0};
}

JsonNode ExplorerRL::contextualObservation(explorer_rl::VisibleMap & map, bool mapRead, bool armiesAsText)
{
	// Caller holds a stable engine view and stateMutex. Historical observations
	// still require opened windows for armies; only the explicit owned-army
	// extension adds passive composition and popup statistics on the map path.
	// The tiles and objects go to ``map`` as numbers; writeVisibleMap turns
	// them into the observation's "tiles" and "objects" when a view needs them.
	const auto size = callback->getMapSize();
	if(size.z < 1 || size.z > 2 || size.x <= 0 || size.y <= 0)
		throw std::runtime_error("Contextual interface reads one or two map levels");
	JsonNode observation;
	observation["size"] = coordinates(size);
	for(const char * key : {"resources", "heroes", "towns"})
		observation[key].Vector();
	const bool policyText = armiesAsText; // a policy capture written as text: its window's rows may be typed
	armiesAsText = armiesAsText && ownArmyInformation;
	if(ownArmyInformation)
	{
		observation["army_information"].String() = explorer_rl::ContextualEvidence::OWN_ARMY_INFORMATION;
		if(!armiesAsText)
			observation["own_armies"].Vector();
	}
	// As text, each army is its kept JSON (ownArmyText) and "own_armies" their list in the order of their subjects,
	// as the list of values is sorted: the JSON a writer makes of that list, without building it.
	std::vector<std::pair<std::string, const std::string *>> armyTexts;
	if(armiesAsText && contextState.ownArmyTexts.size() > 256)
		contextState.ownArmyTexts.clear(); // armies that no longer exist; never while a capture holds their texts
	// Typed, each army is its kept typed entry (ownArmyTyped) and "own_armies" the number of their list in the
	// order of their subjects; the check mode writes the text as well and names the list beside it.
	const bool typed = armiesAsText && typedArmies;
	const bool asText = armiesAsText && (!typed || captureCheck);
	std::vector<std::pair<std::string, const explorer_rl::OwnArmyTyped *>> armyTyped;
	if(typed && contextState.ownArmiesTyped.size() > 256)
		contextState.ownArmiesTyped.clear();
	const CGHeroInstance * openHero = nullptr;
	const CGTownInstance * openTown = nullptr;
	for(const auto * hero : callback->getHeroesInfo())
	{
		if(hero->getOwner() != playerID)
			continue;
		JsonNode item;
		const auto handle = contextState.handle(hero->id.getNum());
		item["handle"].String() = handle;
		item["position"] = coordinates(contextState.shown(hero->visitablePos()));
		item["movement"].Integer() = hero->movementPointsRemaining();
		item["movement_max"].Integer() = movementLimit(*hero);
		if(armyManagement) item["in_garrison"].Bool() = hero->isGarrisoned();
		observation["heroes"].Vector().push_back(std::move(item));
		if(typed)
			armyTyped.emplace_back(handle, &ownArmyTyped(*hero, playerID, handle, "hero", contextState.ownStacksTyped,
				contextState.ownArmiesTyped));
		if(asText)
			armyTexts.emplace_back(handle, &ownArmyText(*hero, playerID, handle, "hero", contextState.ownStackDetails,
				contextState.ownArmyTexts, captureCheck));
		else if(!armiesAsText && ownArmyInformation)
			observation["own_armies"].Vector().push_back(ownArmyDetails(*hero, playerID, handle, "hero", contextState.ownStackDetails));
		if(contextState.context == "hero" && contextState.subject == handle)
			openHero = hero;
	}
	for(const auto * town : callback->getTownsInfo())
	{
		if(town->getOwner() != playerID)
			continue;
		JsonNode item;
		const auto handle = contextState.handle(town->id.getNum());
		item["handle"].String() = handle;
		item["position"] = coordinates(contextState.shown(town->visitablePos()));
		observation["towns"].Vector().push_back(std::move(item));
		// A garrison hero was already emitted with the owned heroes. Reading
		// the town itself, rather than getUpperArmy(), avoids duplicating it.
		if(typed)
			armyTyped.emplace_back(handle, &ownArmyTyped(*town, playerID, handle, "town_garrison", contextState.ownStacksTyped,
				contextState.ownArmiesTyped));
		if(asText)
			armyTexts.emplace_back(handle, &ownArmyText(*town, playerID, handle, "town_garrison", contextState.ownStackDetails,
				contextState.ownArmyTexts, captureCheck));
		else if(!armiesAsText && ownArmyInformation)
			observation["own_armies"].Vector().push_back(ownArmyDetails(*town, playerID, handle, "town_garrison", contextState.ownStackDetails));
		if(contextState.context == "town" && contextState.subject == handle)
			openTown = town;
	}
	if(typed)
	{
		std::sort(armyTyped.begin(), armyTyped.end(), [](const auto & first, const auto & second) { return first.first < second.first; });
		std::vector<const explorer_rl::OwnArmyTyped *> armies;
		armies.reserve(armyTyped.size());
		for(const auto & army : armyTyped)
			armies.push_back(army.second);
		std::string text(explorer_rl_json::RAW_JSON_MARK);
		text += std::to_string(typedArmyLists->number(armies));
		observation[captureCheck ? "own_armies_number" : "own_armies"].String() = std::move(text);
	}
	if(asText)
	{
		std::sort(armyTexts.begin(), armyTexts.end(), [](const auto & first, const auto & second) { return first.first < second.first; });
		std::string text(explorer_rl_json::RAW_JSON_MARK);
		text += '[';
		for(size_t index = 0; index < armyTexts.size(); ++index)
		{
			if(index)
				text += ',';
			text += *armyTexts[index].second;
		}
		text += ']';
		observation["own_armies"].String() = std::move(text);
	}
	else if(!armiesAsText && ownArmyInformation)
		std::sort(observation["own_armies"].Vector().begin(), observation["own_armies"].Vector().end(), [](const JsonNode & first, const JsonNode & second)
		{
			return first["subject"].String() < second["subject"].String();
		});
	for(int resource = 0; resource < 7; ++resource)
		observation["resources"].Vector().emplace_back(callback->getResourceAmount(GameResID(resource)));
	if(!mapRead)
		readVisibleMap(map);
	observation["window"] = contextualWindow(openHero, openTown, policyText);
	if(levelSwitch() && contextState.context == "map")
		observation["level_switch"].Bool() = contextState.otherLevel;
	return observation;
}

JsonNode ExplorerRL::contextualWindow(const CGHeroInstance * openHero, const CGTownInstance * openTown, bool policyText)
{
	// An observation's "window", null in the map context: everything of a view that the context decides. The rest
	// of an observation is read from the game state alone (see captureAtSameState). Caller holds a stable engine
	// view and stateMutex, and has found the open hero or town among the player's own, as contextualObservation does.
	const bool dialogModal = adventureDialogs && contextState.context == "dialog";
	const bool capabilityModal = expandedInterface && contextState.context == "capability";
	const bool armyModal = armyManagement && (contextState.context == "exchange" || contextState.context == "stack");
	if(contextState.context != "map" && !openHero && !openTown && !armyModal && !dialogModal && !capabilityModal)
	{
		const auto day = callback->getDate(Date::DAY);
		contextState.supersede(day, "subject_unavailable");
		contextState.context = "map";
		contextState.otherLevel = false; // a context change shows each hero's own level
		contextState.subject.clear();
		contextState.panel.clear();
		contextState.selection.clear();
		auto record = contextState.record("context_invalidated", day);
		record["context"] = contextState.contextJson();
		record["revision"].Integer() = ++contextState.revision;
		record["reason"].String() = "subject_unavailable";
		contextState.records.push_back(std::move(record));
	}
	JsonNode shown; // null without a window
	if(openHero || openTown || armyModal || dialogModal || capabilityModal)
	{
		JsonNode window;
		window["context"] = contextState.contextJson();
		for(const char * key : {"army", "primary_skills", "mana", "level", "buildings", "faction"})
			window[key] = JsonNode();
		if(openHero)
		{
			window["army"] = army(*openHero);
			for(int skill = 0; skill < 4; ++skill)
				window["primary_skills"].Vector().emplace_back(openHero->getPrimSkillLevel(PrimarySkill(skill)));
			window["mana"].Integer() = openHero->mana;
			window["level"].Integer() = openHero->level;
		}
		else if(openTown)
		{
			if(townEconomy && contextState.panel != "overview")
				window["army"] = JsonNode();
			else
			{
				window["army"] = army(*openTown->getUpperArmy());
				window["faction"].Integer() = openTown->getFactionID().getNum();
			}
			if(heroRecruitment && contextState.panel == "tavern")
			{
				auto & panel = window["town_panel"];
				panel["kind"].String() = "tavern";
				panel["controls"].Vector();
				panel["buildings"].Vector();
				panel["building"] = JsonNode();
				panel["tavern"] = tavernPanel(*openTown);
			}
			else if(townEconomy)
				window["town_panel"] = explorer_rl::townPanel(*callback, *openTown,
					contextState.panel, contextState.selection, contextState.economy);
			if(heroRecruitment && contextState.panel == "overview" && openTown->hasBuilt(BuildingID::TAVERN))
			{
				JsonNode control;
				control["panel"].String() = "tavern";
				control["ref"].String() = "panel-1";
				window["town_panel"]["controls"].Vector().push_back(std::move(control));
			}
			if(armyTransfer && contextState.panel == "overview")
				window["town_panel"]["armies"] = townArmyExchange(*openTown);
		}
		if(armyManagement)
		{
			if(policyText && typedRows)
			{
				// The rows as the number of their typed list (TypedArmyLists::rowNumber); the check mode writes
				// their JSON as well and names the list beside it. Built before the JSON, they take the handles
				// the JSON would take, in its order.
				const auto rows = contextualArmyRows();
				std::string number(explorer_rl_json::RAW_JSON_MARK);
				number += std::to_string(rows);
				if(captureCheck)
				{
					window["armies"] = contextualArmyViews();
					const auto list = typedArmyLists->rowList(rows);
					if(!list || explorer_rl::armyRowsJson(*list) != std::as_const(window)["armies"])
						throw std::runtime_error("Capture check: the typed window rows differ from their JSON");
					window["armies_number"].String() = std::move(number);
				}
				else
					window["armies"].String() = std::move(number);
			}
			else
				window["armies"] = contextualArmyViews();
			window["stack_panel"] = contextState.context == "stack" ? stackPanel() : JsonNode();
		}
		if(adventureDialogs) window["dialog_panel"] = dialogModal ? adventureDialogPanel() : JsonNode();
		shown = std::move(window);
	}
	if(expandedInterface && !shown.isNull())
	{
		shown["capability_controls"] = capabilityControls();
		shown["capability_panel"] = capabilityModal ? capabilityPanel() : JsonNode();
		if(capabilityModal && contextState.panel == "spellbook")
			shown["mana"].Integer() = callback->getHero(ObjectInstanceID(contextState.subjects.at(contextState.subject)))->mana;
	}
	return shown;
}

JsonNode ExplorerRL::teacherObservation()
{
	// The army teacher recorder: a stable game state (the recorded AI's shared lock) and stateMutex held.
	explorer_rl::VisibleMap map;
	auto observation = contextualObservation(map);
	writeVisibleMap(observation, map, contextState);
	return observation;
}

void ExplorerRL::captureContextual()
{
	std::lock_guard lock(stateMutex);
	captureContextualLocked();
}

explorer_rl::CaptureSignature ExplorerRL::captureSignature(int day) const
{
	// A pack applied but not yet notified makes the signature unique: it counts as a change until its
	// notification says otherwise (see packApplied).
	const auto position = experimentPackPosition();
	explorer_rl::CaptureSignature signature;
	signature.generation = stateGeneration * 2 + (position.index != notifiedPacks ? 1 : 0);
	if(position.index != notifiedPacks)
		signature.sizes.push_back(position.index);
	signature.day = day;
	const auto & state = contextState;
	signature.context = state.context;
	signature.otherLevel = state.otherLevel;
	signature.subject = state.subject;
	signature.panel = state.panel;
	signature.selection = state.selection;
	signature.selectedUpgradeRef = state.selectedUpgradeRef;
	signature.capabilityRef = state.capabilityRef;
	for(const size_t size : {state.handles.size(), state.subjects.size(), state.armyHandles.size(), state.armySlotHandles.size(),
		state.economy.buildingHandles.size(), state.economy.buildings.size(), state.economy.dwellingHandles.size(),
		state.economy.dwellings.size(), state.economy.recruitHandles.size(), state.economy.destinationHandles.size(),
		state.tavernHandles.size(), state.upgradeHandles.size()})
		signature.sizes.push_back(size);
	signature.selectedTavernIndex = state.selectedTavernIndex;
	signature.selectedRecruitIndex = state.economy.selectedRecruitIndex;
	signature.stackParentContext = state.stackParentContext;
	signature.capabilityParentContext = state.capabilityParentContext;
	signature.capabilityInspected = state.capabilityInspected;
	if(state.ownHeroExchange)
	{
		const auto & exchange = *state.ownHeroExchange;
		signature.exchange = {exchange.first, exchange.second, exchange.query, exchange.installed, exchange.joiningNeutral,
			exchange.objectGarrison, exchange.removableUnits, exchange.allied};
	}
	signature.dialogs = {state.adventureDialog.has_value(), state.capabilityDialog.has_value()};
	if(state.adventureDialog)
	{
		signature.dialogs.insert(signature.dialogs.end(), {state.adventureDialog->hero, state.adventureDialog->query,
			state.adventureDialog->installed});
		signature.adventurePanel = state.adventureDialog->panel;
		signature.adventureReplies = state.adventureDialog->replies;
	}
	if(state.capabilityDialog)
	{
		signature.dialogs.insert(signature.dialogs.end(), {state.capabilityDialog->hero, state.capabilityDialog->query,
			state.capabilityDialog->installed});
		signature.capabilityPanel = state.capabilityDialog->panel;
		signature.capabilityReplies = state.capabilityDialog->replies;
	}
	return signature;
}

namespace
{
uint64_t shapeOf(const JsonNode & node, uint64_t hash = 1469598103934665603ULL)
{
	const auto mix = [&hash](uint64_t value) { hash = (hash ^ value) * 1099511628211ULL; };
	const auto type = node.getType();
	mix(static_cast<uint64_t>(type));
	if(type == JsonNode::JsonType::DATA_STRUCT)
	{
		mix(node.Struct().size());
		for(const auto & entry : node.Struct())
			hash = shapeOf(entry.second, hash);
	}
	else if(type == JsonNode::JsonType::DATA_VECTOR)
	{
		mix(node.Vector().size());
		for(const auto & entry : node.Vector())
			hash = shapeOf(entry, hash);
	}
	return hash;
}
}

bool ExplorerRL::signatureMatches(const explorer_rl::CaptureSignature & last, int day) const
{
	// captureSignature(day) == last, field by field in its order, without building it: most captures are
	// skipped, and building copies strings, maps and JSON.
	const auto position = experimentPackPosition();
	const bool unnotified = position.index != notifiedPacks;
	if(last.generation != stateGeneration * 2 + (unnotified ? 1 : 0) || last.day != day)
		return false;
	const auto & state = contextState;
	if(last.context != state.context || last.subject != state.subject || last.panel != state.panel || last.selection != state.selection
		|| last.selectedUpgradeRef != state.selectedUpgradeRef || last.capabilityRef != state.capabilityRef)
		return false;
	const size_t sizes[] = {state.handles.size(), state.subjects.size(), state.armyHandles.size(), state.armySlotHandles.size(),
		state.economy.buildingHandles.size(), state.economy.buildings.size(), state.economy.dwellingHandles.size(),
		state.economy.dwellings.size(), state.economy.recruitHandles.size(), state.economy.destinationHandles.size(),
		state.tavernHandles.size(), state.upgradeHandles.size()};
	const size_t first = unnotified ? 1 : 0;
	if(last.sizes.size() != first + std::size(sizes) || (unnotified && last.sizes[0] != position.index))
		return false;
	for(size_t i = 0; i < std::size(sizes); ++i)
		if(last.sizes[first + i] != sizes[i])
			return false;
	if(last.selectedTavernIndex != state.selectedTavernIndex || last.selectedRecruitIndex != state.economy.selectedRecruitIndex
		|| last.stackParentContext != state.stackParentContext || last.capabilityParentContext != state.capabilityParentContext
		|| last.capabilityInspected != state.capabilityInspected)
		return false;
	if(state.ownHeroExchange)
	{
		const auto & exchange = *state.ownHeroExchange;
		const int64_t fields[] = {exchange.first, exchange.second, exchange.query, exchange.installed, exchange.joiningNeutral,
			exchange.objectGarrison, exchange.removableUnits, exchange.allied};
		if(last.exchange.size() != std::size(fields) || !std::equal(last.exchange.begin(), last.exchange.end(), fields))
			return false;
	}
	else if(!last.exchange.empty())
		return false;
	std::vector<int64_t>::const_iterator dialog = last.dialogs.begin();
	const auto next = [&](int64_t value) { return dialog != last.dialogs.end() && *dialog++ == value; };
	if(!next(state.adventureDialog.has_value()) || !next(state.capabilityDialog.has_value()))
		return false;
	static const JsonNode nothing;
	static const std::map<std::string, int> none;
	if(state.adventureDialog)
	{
		if(!next(state.adventureDialog->hero) || !next(state.adventureDialog->query) || !next(state.adventureDialog->installed)
			|| last.adventurePanel != state.adventureDialog->panel || last.adventureReplies != state.adventureDialog->replies)
			return false;
	}
	else if(last.adventurePanel != nothing || last.adventureReplies != none)
		return false;
	if(state.capabilityDialog)
	{
		if(!next(state.capabilityDialog->hero) || !next(state.capabilityDialog->query) || !next(state.capabilityDialog->installed)
			|| last.capabilityPanel != state.capabilityDialog->panel || last.capabilityReplies != state.capabilityDialog->replies)
			return false;
	}
	else if(last.capabilityPanel != nothing || last.capabilityReplies != none)
		return false;
	return dialog == last.dialogs.end();
}

void ExplorerRL::checkSkippedCapture(int day)
{
	const auto records = contextState.records.size();
	explorer_rl::VisibleMap map;
	const bool mapRead = contextState.context == "map";
	if(mapRead)
		mapViewPrint(map);
	const auto observation = contextualObservation(map, mapRead, ownArmiesAsText());
	if(contextState.records.size() != records || contextState.lastObservation.isNull() || !(map == contextState.lastMap)
		|| observation != contextState.lastObservation || day != contextState.lastDay)
		throw std::runtime_error(unseenMoveAt != 0 && unseenMoveAt == notifiedPacks
			? "Capture check: a hero's move this player was not told of changed its view"
			: "A skipped capture would have found a changed view");
}

JsonNode & explorer_rl::touchObservation(explorer_rl::ContextualState & state)
{
	if(!state.observationTouched)
	{
		state.lastShape = shapeOf(state.lastObservation);
		state.observationTouched = true;
	}
	return state.lastObservation;
}

bool ExplorerRL::levelSwitch() const
{
	return nativeCommands && callback && callback->getMapSize().z == 2;
}

bool ExplorerRL::captureAtSameState(int day, explorer_rl::CaptureSignature & signature)
{
	// A signature's generation names the game state: the packs applied that can change it and, while one waits for
	// its notification, that pack's index (captureSignature). With the generation of the latest capture, on its
	// day, the game state is the one that capture read. Everything of an observation outside "window" is read from
	// the game state and from routing tables that only grow, and so are the tiles and objects: they are what that
	// capture left in lastObservation and lastMap. Only the window is built, then, and a view, when the window
	// differs, is the latest one with this window. An observation that an action's read may have marked is left
	// to the capture that builds everything, as before.
	auto & state = contextState;
	if(!sameStateCapture || !state.lastSignature || state.lastObservation.isNull() || day != state.lastDay)
		return false;
	// The level switch stands outside "window" but follows the context: such views are captured in full.
	if(levelSwitch())
		return false;
	const auto & last = *state.lastSignature;
	if(last.generation != signature.generation)
		return false;
	if((signature.generation & 1) && (last.sizes.empty() || signature.sizes.empty() || last.sizes.front() != signature.sizes.front()))
		return false;
	if(state.observationTouched && !(state.lastShape && shapeOf(state.lastObservation) == *state.lastShape))
		return false;
	// The open subject as contextualObservation finds it among the player's own, their handles taken in its order.
	const CGHeroInstance * openHero = nullptr;
	const CGTownInstance * openTown = nullptr;
	for(const auto * hero : callback->getHeroesInfo())
		if(hero->getOwner() == playerID && state.handle(hero->id.getNum()) == state.subject && state.context == "hero")
			openHero = hero;
	for(const auto * town : callback->getTownsInfo())
		if(town->getOwner() == playerID && state.handle(town->id.getNum()) == state.subject && state.context == "town")
			openTown = town;
	auto window = contextualWindow(openHero, openTown, ownArmiesAsText());
	const bool changed = window != std::as_const(state.lastObservation)["window"];
	if(changed)
	{
		if(!state.executing)
			state.supersede(day, "visible_state_changed");
		// No hero is lost: the heroes are those of the latest view. Its map is this view's too, written as a view
		// with an unchanged map carries it.
		auto record = state.record("view", day);
		JsonNode mapFields;
		if(repeatedMap)
			writeVisibleMap(mapFields, state.lastMap, state);
		JsonNode & shown = state.lastObservation["window"];
		shown = std::move(window);
		std::string written(explorer_rl_json::RAW_JSON_MARK);
		bool raw = !explorer_rl::ContextualEvidence::recordsMessages();
		const size_t baseKept = raw && mapFields.isNull() ? state.lastBaseText.size() : 0; // 0 when written now
		if(raw && mapFields.isNull())
		{
			// The latest view's JSON up to its window, written once for as long as that part stands.
			if(state.lastBaseText.empty() && !explorer_rl_json::appendBeforeWindow(state.lastBaseText, std::as_const(state.lastObservation)))
			{
				state.lastBaseText.clear();
				raw = explorer_rl_json::appendMerged(written, std::as_const(state.lastObservation), mapFields);
			}
			else
			{
				written += state.lastBaseText;
				raw = explorer_rl_json::appendLine(written, std::as_const(shown));
				written += '}';
			}
		}
		else if(raw)
			raw = explorer_rl_json::appendMerged(written, std::as_const(state.lastObservation), mapFields);
		if(raw && !captureCountsPath.empty())
		{
			counts.viewBytes += written.size();
			counts.baseBytes += state.lastBaseText.empty() ? 0 : baseKept;
		}
		if(raw)
			record["observation"].String() = std::move(written);
		else
		{
			record["observation"] = std::as_const(state.lastObservation);
			armiesAsValues(record["observation"]);
			if(mapFields.getType() == JsonNode::JsonType::DATA_STRUCT)
				for(auto & [key, value] : mapFields.Struct())
					record["observation"][key] = std::move(value);
		}
		state.records.push_back(std::move(record));
		state.lastShape.reset();
		// A print is of a view captured in the map context after a comparison in full: the next one makes it again.
		state.lastPrint.reset();
	}
	// As the capture that builds everything leaves them: known as built, with this capture's signature. A print
	// that stood still stands: the view is the one it was made of, and no action has run.
	state.lastSignature = std::move(signature);
	state.observationTouched = false;
	if(captureCheck)
	{
		// Built in full, as a capture without this path builds it: the same map and observation, no record more,
		// no handle that this path had not taken, and the same JSON for a view.
		const auto count = state.records.size();
		const auto handles = state.handles.size();
		explorer_rl::VisibleMap map;
		const auto full = contextualObservation(map, false, ownArmiesAsText());
		if(state.records.size() != count || state.handles.size() != handles || !(map == state.lastMap)
			|| full != std::as_const(state.lastObservation))
			throw std::runtime_error("A capture at an unchanged game state differs from the one built in full");
		if(changed)
		{
			JsonNode fields;
			if(repeatedMap)
				writeVisibleMap(fields, map, state);
			const auto & sent = std::as_const(state.records.back())["observation"];
			std::string expected(explorer_rl_json::RAW_JSON_MARK);
			if(sent.isString() && !(explorer_rl_json::appendMerged(expected, full, fields) && sent.String() == expected))
				throw std::runtime_error("A view at an unchanged game state was written differently from the one built in full");
		}
	}
	return true;
}

void ExplorerRL::captureContextualLocked()
{
	const int day = callback->getDate(Date::DAY);
	if(day < 1)
		return;
	const bool counting = !captureCountsPath.empty();
	if(counting)
		++counts.captures;
	// The same signature as the capture before it: nothing the observation is built from has changed since,
	// and that capture left lastObservation, lastMap and lastDay as this one would.
	// Untouched since a capture knew it, lastObservation has the shape that capture left; touched, its shape is
	// compared with the one recorded before the first read.
	if(contextState.lastSignature && signatureMatches(*contextState.lastSignature, day)
		&& (!contextState.observationTouched
			|| (contextState.lastShape && shapeOf(contextState.lastObservation) == *contextState.lastShape)))
	{
		if(captureCheck)
		{
			if(!(*contextState.lastSignature == captureSignature(day)))
				throw std::runtime_error("A skipped capture's signature differs from the one it was compared with");
			checkSkippedCapture(day);
		}
		if(counting)
			++counts.skipped;
		return;
	}
	auto signature = captureSignature(day);
	const auto recordsBefore = contextState.records.size();
	if(captureAtSameState(day, signature))
	{
		if(counting)
		{
			++counts.sameState;
			counts.sameStateViews += contextState.records.size() != recordsBefore ? 1 : 0;
		}
		return;
	}
	explorer_rl::VisibleMap map;
	// Most packs change armies, resources or movement points and no tile or object: after only such packs the
	// map is the latest view's, with the two fields an army decides read again (mapStands), and its 1,296 tiles
	// are not read. The capture goes on as with a map read now.
	const uint64_t applied = experimentPackPosition().index; // stands while the capture holds the game state
	bool mapKept = false;
	if(mapStands())
	{
		map = contextState.lastMap;
		mapKept = rereadArmyFields(map);
		if(!mapKept)
			map = explorer_rl::VisibleMap();
	}
	if(counting)
		++(mapKept ? counts.mapsKept : counts.mapsRead);
	const auto checkKeptMap = [&]
	{
		// Where the map would have been read: the same tiles and objects, and no handle that reading takes.
		if(!mapKept || !captureCheck)
			return;
		const auto handles = contextState.handles.size();
		explorer_rl::VisibleMap read;
		readVisibleMap(read);
		if(!(read == map) || contextState.handles.size() != handles)
			throw std::runtime_error("Capture check: a map kept through packs that change no tile differs from the one read now");
	};
	// A view is captured after every pack, and most packs change nothing this player sees. In the map
	// context the view is a function of its print and its map (see ViewPrint): finding both as the
	// latest view had them, on its day, is finding the observation equal, without building it.
	std::optional<explorer_rl::ViewPrint> print;
	const bool mapContext = contextState.context == "map";
	if(mapContext)
	{
		print = mapViewPrint(map, mapKept);
		checkKeptMap();
		if(print && contextState.lastPrint && *print == *contextState.lastPrint && !contextState.lastObservation.isNull()
			&& map == contextState.lastMap && day == contextState.lastDay)
		{
			// lastPrint is kept only while no action has run since the full comparison that set it: unmarked.
			contextState.observationTouched = false;
			contextState.lastSignature = std::move(signature);
			if(!mapKept)
				mapKnownAt = applied;
			if(counting)
				++counts.printEqual;
			return;
		}
	}
	auto observation = contextualObservation(map, mapContext || mapKept, ownArmiesAsText());
	if(!mapContext)
		checkKeptMap();
	// No view was sent yet while lastObservation is null: the first one always carries its map.
	const bool sameMap = !contextState.lastObservation.isNull() && map == contextState.lastMap;
	if(sameMap && !mapKept)
		mapKnownAt = applied;
	if(sameMap && observation == contextState.lastObservation && day == contextState.lastDay)
	{
		// Equal to a view built just now: whatever reads left in it changed nothing.
		contextState.observationTouched = false;
		contextState.lastSignature = std::move(signature);
		contextState.lastPrint = std::move(print); // of an observation equal to lastObservation; empty outside the map context
		if(counting)
			++counts.builtEqual;
		return;
	}
	if(!contextState.executing)
		contextState.supersede(day, "visible_state_changed");
	if(!contextState.lastObservation.isNull())
		for(const auto & previous : std::as_const(contextState.lastObservation)["heroes"].Vector())
		{
			const auto & heroes = observation["heroes"].Vector();
			if(std::none_of(heroes.begin(), heroes.end(), [&](const auto & hero) { return hero["handle"] == previous["handle"]; }))
			{
				auto lost = contextState.record("event", day);
				lost["event"]["kind"].String() = "hero_lost";
				lost["event"]["subject"] = previous["handle"];
				contextState.records.push_back(std::move(lost));
			}
		}
	auto record = contextState.record("view", day);
	// Told EXPLORER_RL_REPEATED_MAP=0, a view whose tiles and objects are those
	// of this player's previous view leaves both out; the reader keeps them.
	// Told EXPLORER_RL_TILE_CHANGES=1 as well, a view that changed the map
	// without revealing or hiding a tile carries only the tiles that changed.
	JsonNode mapFields; // "tiles", "objects", "tile_changes": keys the observation itself never has
	if(repeatedMap || contextState.lastObservation.isNull())
		writeVisibleMap(mapFields, map, contextState);
	else if(!sameMap && !(tileChanges && writeMapChange(mapFields, contextState.lastMap, map, contextState)))
		writeVisibleMap(mapFields, map, contextState);
	// The record carries the observation as the JSON its message will hold, written now, so the observation
	// itself is kept as lastObservation without a copy; a recorder that keeps messages gets the JSON values.
	// Without a map it is written in two parts, the second its window: the first is kept, and is the first part of
	// every view of this game state in another context (captureAtSameState).
	std::string written(explorer_rl_json::RAW_JSON_MARK);
	contextState.lastBaseText.clear();
	bool raw = !explorer_rl::ContextualEvidence::recordsMessages();
	if(raw && mapFields.isNull() && explorer_rl_json::appendBeforeWindow(contextState.lastBaseText, observation))
	{
		written += contextState.lastBaseText;
		raw = explorer_rl_json::appendLine(written, std::as_const(observation)["window"]);
		written += '}';
		if(captureCheck && raw)
		{
			std::string whole(explorer_rl_json::RAW_JSON_MARK);
			if(!explorer_rl_json::appendMerged(whole, observation, mapFields) || whole != written)
				throw std::runtime_error("A view written in two parts differs from the one written whole");
		}
	}
	else if(raw)
	{
		contextState.lastBaseText.clear();
		written.assign(explorer_rl_json::RAW_JSON_MARK);
		raw = explorer_rl_json::appendMerged(written, observation, mapFields);
	}
	if(raw && counting)
		counts.viewBytes += written.size();
	if(raw)
		record["observation"].String() = std::move(written);
	else
	{
		contextState.lastBaseText.clear();
		record["observation"] = observation;
		armiesAsValues(record["observation"]);
		if(mapFields.getType() == JsonNode::JsonType::DATA_STRUCT)
			for(auto & [key, value] : mapFields.Struct())
				record["observation"][key] = std::move(value);
	}
	contextState.records.push_back(std::move(record));
	contextState.lastObservation = std::move(observation);
	contextState.lastMap = std::move(map);
	++contextState.mapVersion;
	if(!mapKept)
		mapKnownAt = applied;
	contextState.lastDay = day;
	contextState.lastPrint = std::move(print);
	contextState.lastSignature = std::move(signature);
	contextState.lastShape.reset();
	contextState.observationTouched = false;
	if(counting)
		++counts.views;
}

JsonNode ExplorerRL::takeContextualRecords()
{
	auto envelope = message("contextual");
	std::lock_guard lock(stateMutex);
	envelope["records"].Vector() = std::move(contextState.records);
	contextState.records.clear();
	return envelope;
}

void ExplorerRL::contextualEvent(JsonNode event)
{
	const int day = callback->getDate(Date::DAY);
	std::lock_guard lock(stateMutex);
	if(stopping)
		return;
	if(!contextState.executing)
		contextState.supersede(day, "visible_event");
	const auto & kind = event["kind"].String();
	if(kind == "visit" || kind == "battle_start" || kind == "battle_complete" || kind == "notice")
		++contextState.interactions;
	auto record = contextState.record("event", day);
	record["event"] = std::move(event);
	contextState.records.push_back(std::move(record));
}

void ExplorerRL::contextualTerminal(const char * outcome)
{
	const int day = callback->getDate(Date::DAY);
	{
		std::lock_guard lock(stateMutex);
		contextState.supersede(day, "terminal");
		contextState.ownHeroExchange.reset();
		contextState.adventureDialog.reset();
		contextState.capabilityDialog.reset();
		contextState.executingHero.reset();
		contextState.stackParentContext = JsonNode();
		contextState.selectedUpgradeRef.clear();
		if(contextState.context != "map")
		{
			contextState.context = "map";
			contextState.otherLevel = false; // a context change shows each hero's own level
			contextState.subject.clear();
			contextState.panel.clear();
			contextState.selection.clear();
			auto record = contextState.record("context_invalidated", day);
			record["context"] = contextState.contextJson();
			record["revision"].Integer() = ++contextState.revision;
			record["reason"].String() = "terminal";
			contextState.records.push_back(std::move(record));
		}
	}
	captureContextual();
	{
		std::lock_guard lock(stateMutex);
		auto record = contextState.record("terminal", day);
		record["outcome"].String() = outcome;
		contextState.records.push_back(std::move(record));
	}
	writeMessage(takeContextualRecords());
}

JsonNode ExplorerRL::contextualResultRecords(JsonNode result, int64_t decision)
{
	captureContextual();
	{
		std::lock_guard lock(stateMutex);
		if(contextState.decision == decision && !terminal)
		{
			auto record = contextState.record("result", callback->getDate(Date::DAY));
			record["decision_id"].Integer() = decision;
			// In the HotA runs every action the interface or the engine refused is logged, so that a policy that
			// repeats a refused action can be seen and counted.
			if(delegation && result["accepted"].isBool() && !result["accepted"].Bool())
				logGlobal->info("Experiment refused: player=%d day=%d status=%s kind=%s", playerID.getNum(),
					callback->getDate(Date::DAY), result["status"].String(), refusalKind);
			record["result"] = std::move(result);
			contextState.records.push_back(std::move(record));
			contextState.decision.reset();
			contextState.executing = false;
			contextState.executingHero.reset();
			contextState.routeInteractions.reset();
		}
	}
	return takeContextualRecords();
}

void ExplorerRL::contextualResult(JsonNode result, int64_t decision)
{
	buildAndSend([&]
	{
		const auto gameLock = readGameState();
		return contextualResultRecords(std::move(result), decision);
	});
}

void ExplorerRL::acknowledgeWithResult(int requestID, bool accepted)
{
	// The server acknowledges a request last of all it sends for it. What comes after the acknowledgement comes of
	// another request: the next player's turn, which the server has started before it acknowledges the end of
	// this one, or the next move of the player whose turn it is, when this was an answer given out of turn. The
	// worker, woken by the acknowledgement, would write the result while that already happens: what the result
	// sees, and where it stands among this player's records of what follows, would be the scheduler's choice. A
	// policy answering over a socket is slow enough for the worker to come first every time; one called in this
	// process is not. So a result that the acknowledgement alone decides is written here, by the thread that
	// applies the packs and at the acknowledgement itself: the state is the one the acknowledgement left, as it
	// is for a worker that wakes at once, and nothing of what follows stands before it.
	std::lock_guard sendLock(sendMutex);
	std::optional<explorer_rl::ContextualState::AcknowledgedResult> result;
	{
		std::lock_guard lock(stateMutex);
		// The acknowledgement's own record, as acknowledgeRequest makes it; the worker hears of it last.
		const auto found = contextState.requests.find(requestID);
		if(found != contextState.requests.end())
		{
			if(contextState.decision == found->second.decision && !terminal)
			{
				auto record = contextState.record("acknowledged", callback->getDate(Date::DAY));
				record["decision_id"].Integer() = found->second.decision;
				record["command_index"].Integer() = found->second.command;
				record["accepted"].Bool() = accepted;
				contextState.records.push_back(std::move(record));
			}
			contextState.requests.erase(found);
		}
		if(accepted && contextState.resultAtAcknowledgement && contextState.decision == contextState.resultAtAcknowledgement->decision
			&& !terminal && !stopping && failure.empty())
			result = contextState.resultAtAcknowledgement;
		contextState.resultAtAcknowledgement.reset();
	}
	if(result)
	{
		if(result->event)
		{
			JsonNode event;
			event["kind"].String() = result->event;
			contextualEvent(std::move(event));
		}
		writeMessage(contextualResultRecords(resultNode(result->status, true), result->decision));
	}
	std::lock_guard lock(stateMutex);
	if(result)
		contextState.resultWritten = result->decision;
	acknowledgements[requestID] = accepted;
}

bool ExplorerRL::resultWrittenAtAcknowledgement(int64_t decision)
{
	std::lock_guard lock(stateMutex);
	const bool written = contextState.resultWritten == decision;
	contextState.resultAtAcknowledgement.reset();
	contextState.resultWritten.reset();
	return written;
}

void ExplorerRL::runContextualTurn(QueryID queryID, bool modalOnly)
{
	if(queryID != QueryID(-1) && !executeRequest([this, queryID] { callback->selectionMade(0, queryID); }))
	{
		if(!ended())
			throw std::runtime_error("Engine rejected turn acknowledgement");
		return;
	}
	while(!ended())
	{
		if(modalOnly)
		{
			std::lock_guard lock(stateMutex);
			if(!contextState.capabilityDialog) return;
		}
		int64_t decision = -1;
		int64_t revision = -1;
		if(!buildAndSend([&]
		{
			const auto gameLock = readGameState();
			{
				std::lock_guard lock(stateMutex);
				installOwnHeroExchange();
				installAdventureDialog();
				installCapabilityDialog();
			}
			captureContextual();
			{
				std::lock_guard lock(stateMutex);
				if(contextState.decision)
					throw std::logic_error("Previous contextual action has not completed");
				decision = contextState.nextDecision++;
				contextState.decision = decision;
				revision = ++contextState.revision;
				auto record = contextState.record("decision", callback->getDate(Date::DAY));
				record["decision_id"].Integer() = decision;
				record["revision"].Integer() = revision;
				// The observation of a decision is always that of this player's
				// latest view record, which is in this message or an earlier one.
				if(decisionObservation)
				{
					record["observation"] = contextState.lastObservation;
					armiesAsValues(record["observation"]);
					writeVisibleMap(record["observation"], contextState.lastMap, contextState);
				}
				if(heroThreats || townThreats)
				{
					// The levels are read from the latest view's map and the game state: at the state and with the
					// map of the decision before, they are that decision's, and its JSON is carried again.
					const auto name = stateName();
					const bool asText = keptText && !explorer_rl::ContextualEvidence::recordsMessages();
					const bool known = asText && !contextState.threatsText.empty() && contextState.threatsState == name
						&& contextState.threatsMap == contextState.mapVersion;
					if(!known || captureCheck)
					{
						writeHeroThreats(record);
						std::string text(explorer_rl_json::RAW_JSON_MARK);
						const bool written = asText && explorer_rl_json::appendLine(text, std::as_const(record)["hero_threats"]);
						if(known && !(written && text == contextState.threatsText))
							throw std::runtime_error("Capture check: the kept hero threats differ from the ones read now");
						if(written)
						{
							contextState.threatsText = std::move(text);
							contextState.threatsState = name;
							contextState.threatsMap = contextState.mapVersion;
						}
						else
							contextState.threatsText.clear();
					}
					if(asText && !contextState.threatsText.empty())
						record["hero_threats"].String() = contextState.threatsText;
				}
				contextState.records.push_back(std::move(record));
			}
			return takeContextualRecords();
		}))
			return;
		const auto response = receiveMessage();
		if(ended())
			return;
		fields(response, {"protocol_version", "type", "episode", "player", "decision_id", "revision", "action"},
			{"protocol_version", "type", "episode", "player", "decision_id", "revision", "action"});
		if(!integer(response["protocol_version"]) || response["protocol_version"].Integer() != (expandedInterface ? 10 : adventureDialogs ? 9 : armyManagement ? 8 : heroRecruitment ? 7 : armyTransfer ? 6 : townEconomy ? 5 : 4)
			|| response["type"].String() != "context_action" || response["episode"].String() != episode
			|| !integer(response["player"]) || response["player"].Integer() != playerID.getNum()
			|| !integer(response["decision_id"]) || response["decision_id"].Integer() != decision
			|| !integer(response["revision"]) || response["revision"].Integer() != revision)
			throw std::runtime_error("Contextual response identity or revision mismatch");
		const bool consumed = executeContextualAction(response["action"], decision);
		if(consumed && response["action"]["kind"].String() == "end_turn")
			return;
	}
}

bool ExplorerRL::executeTownAction(const JsonNode & action, int64_t decision)
{
	const auto kind = action["kind"].String();
	const bool constructing = kind == "construct";
	if(!action["subject"].isString() || !action["x"].isNull() || !action["y"].isNull()
		|| !action["count"].isNull() || !action["destination"].isNull())
		throw std::runtime_error("Incorrect town action parameters");
	if(kind == "open_panel")
	{
		if(!action["panel"].isString() || action["panel"].String() != "hall" || !action["selection"].isNull())
			throw std::runtime_error("Unsupported town panel selection");
	}
	else if(!action["panel"].isNull() || (kind == "back" ? !action["selection"].isNull() : !action["selection"].isString()))
		throw std::runtime_error("Incorrect building selection");
	const auto subject = action["subject"].String();
	const auto selection = action["selection"].isString() ? action["selection"].String() : std::string();
	ObjectInstanceID townID(-1);
	BuildingID buildingID(-1);
	std::array<int64_t, 7> beforeResources{}, price{};
	int beforeBuilt = 0;

	// These helpers run only with both stable game state and stateMutex held.
	const auto activeTown = [&]() -> const CGTownInstance *
	{
		if(contextState.context != "town" || contextState.subject != subject)
			throw std::runtime_error("Town action does not match the active context");
		const auto handle = contextState.subjects.find(subject);
		if(handle == contextState.subjects.end())
			throw std::runtime_error("Unknown town subject");
		for(const auto * town : callback->getTownsInfo())
			if(town->id.getNum() == handle->second && town->getOwner() == playerID)
				return town;
		throw std::runtime_error("Active town is no longer owned");
	};
	const auto validate = [&](const CGTownInstance & town)
	{
		if(kind == "open_panel")
		{
			if(contextState.panel != "overview")
				throw std::runtime_error("Hall entry requires town overview");
		}
		else if(kind == "open_building")
		{
			if(contextState.panel != "hall")
				throw std::runtime_error("Building selection requires hall");
			const auto & choices = touchObservation(contextState)["window"]["town_panel"]["buildings"].Vector();
			if(std::none_of(choices.begin(), choices.end(), [&](const auto & entry) { return entry["ref"].String() == selection; }))
				throw std::runtime_error("Building was not displayed in this hall");
			contextState.economy.resolveBuilding(town, selection);
		}
		else if(kind == "back")
		{
			if(contextState.panel != "hall" && contextState.panel != "building")
				throw std::runtime_error("Back requires a supported town overlay");
		}
		else if(constructing)
		{
			if(contextState.panel != "building" || contextState.selection != selection)
				throw std::runtime_error("Construction requires the selected building detail");
			const auto id = contextState.economy.resolveBuilding(town, selection);
			const auto & building = *town.getTown()->buildings.at(id);
			if(building.mode != CBuilding::BUILD_NORMAL
				|| callback->canBuildStructure(&town, id) != EBuildingState::ALLOWED)
				throw std::runtime_error("Construction control is disabled");
		}
	};
	const auto consume = [&]()
	{
		contextState.executing = true;
		contextState.commands = 0;
		contextState.routeInteractions.reset();
		auto record = contextState.record("consumed", callback->getDate(Date::DAY));
		record["decision_id"].Integer() = decision;
		record["consumer"].String() = constructing ? "engine" : "adapter";
		contextState.records.push_back(std::move(record));
	};
	const auto changePanel = [&](const std::string & panel, const std::string & selected)
	{
		contextState.panel = panel;
		contextState.selection = selected;
		auto record = contextState.record("context", callback->getDate(Date::DAY));
		record["decision_id"].Integer() = decision;
		record["context"] = contextState.contextJson();
		record["revision"].Integer() = ++contextState.revision;
		contextState.records.push_back(std::move(record));
	};
	{
		const auto gameLock = readGameState();
		captureContextual();
		std::lock_guard lock(stateMutex);
		if(contextState.decision != decision || terminal || stopping) return false;
		if(!failure.empty()) throw std::runtime_error(failure);
		const auto * town = activeTown();
		validate(*town);
		if(!constructing)
		{
			consume();
			if(kind == "open_panel")
			{
				if(explorer_rl::hallHasGrailPrompt(*town))
					throw std::runtime_error("Unsupported scenario interaction: unsupported_interaction: hall Grail prompt");
				changePanel("hall", "");
			}
			else if(kind == "open_building") changePanel("building", selection);
			else changePanel(contextState.panel == "building" ? "hall" : "overview", "");
		}
	}
	if(!constructing)
	{
		contextualResult(resultNode(kind == "back" ? "closed" : "opened", true), decision);
		return true;
	}

	bool issued = false;
	const bool accepted = executeRequest([&]
	{
		const auto * town = activeTown();
		if(town->id != townID || !callback->buildBuilding(town, buildingID))
			throw std::runtime_error("Revalidated construction did not issue a native request");
		// CBuildWindow::buyFunc pops detail and hall immediately after sending,
		// even if the later server acknowledgement rejects the request. Holding
		// the read/state locks ensures no incoming change refreshes closed detail.
		changePanel("overview", "");
	}, true, decision, &issued, [&]
	{
		// A changed held decision is superseded before consumption, under the
		// same read/state locks that protect the actual send and requestSent.
		captureContextualLocked();
		if(contextState.decision != decision) return false;
		const auto * town = activeTown();
		validate(*town);
		townID = town->id;
		buildingID = contextState.economy.resolveBuilding(*town, selection);
		const auto & cost = town->getTown()->buildings.at(buildingID)->resources;
		beforeBuilt = town->built;
		for(int resource = 0; resource < 7; ++resource)
		{
			beforeResources[resource] = callback->getResourceAmount(GameResID(resource));
			price[resource] = cost[resource];
		}
		consume();
		contextState.issueArmed = true;
		return true;
	});
	if(ended()) return true;
	if(!issued) return false;
	{
		const auto gameLock = readGameState();
		std::lock_guard lock(stateMutex);
		const auto * town = activeTown();
		if(town->id != townID || town->hasBuilt(buildingID) != accepted
			|| town->built != beforeBuilt + (accepted ? 1 : 0))
			throw std::runtime_error("Construction acknowledgement does not match the observed building effect");
		for(int resource = 0; resource < 7; ++resource)
			if(beforeResources[resource] - callback->getResourceAmount(GameResID(resource)) != (accepted ? price[resource] : 0))
				throw std::runtime_error("Construction acknowledgement does not match the observed resource effect");
	}
	contextualResult(resultNode(accepted ? "built" : "rejected", accepted), decision);
	return true;
}

bool ExplorerRL::executeContextualAction(const JsonNode & action, int64_t decision)
{
	{
		// An action reads the latest view to find what it names, and such a read may leave a mark in it.
		std::lock_guard lock(stateMutex);
		contextState.lastPrint.reset();
		if(delegation)  // the refusal log names the action (a word of the action schema, or "other")
		{
			const std::string & named = action["kind"].isString() ? action["kind"].String() : std::string();
			const bool word = !named.empty() && named.size() <= 40
				&& std::all_of(named.begin(), named.end(), [](char c) { return (c >= 'a' && c <= 'z') || c == '_'; });
			refusalKind = word ? named : std::string("other");
		}
		if(!captureCountsPath.empty())
		{
			const std::string & named = action["kind"].String();
			const bool word = !named.empty() && named.size() <= 40
				&& std::all_of(named.begin(), named.end(), [](char c) { return (c >= 'a' && c <= 'z') || c == '_'; });
			++counts.actions[word ? named : std::string("other")];
		}
	}
	fields(action, townEconomy ? std::set<std::string>{"schema", "kind", "subject", "x", "y", "panel", "selection", "count", "destination"}
		: std::set<std::string>{"schema", "kind", "subject", "x", "y"}, {"schema", "kind"});
	if(action["schema"].String() != (expandedInterface ? "heroes-context-actions-v8" : adventureDialogs ? "heroes-context-actions-v7" : armyManagement ? "heroes-context-actions-v6" : heroRecruitment ? "heroes-context-actions-v5" : armyTransfer ? "heroes-context-actions-v4" : townEconomy ? "heroes-context-actions-v3" : "heroes-context-actions-v2") || !action["kind"].isString())
		throw std::runtime_error("Unsupported contextual action schema");
	const std::string kind = action["kind"].String();
	if(expandedInterface)
	{
		bool active;
		{ std::lock_guard lock(stateMutex); active = contextState.context == "capability"; }
		if(active || kind == "open_capability") return executeCapabilityAction(action, decision);
	}
	if(adventureDialogs)
	{
		bool activeDialog;
		{ std::lock_guard lock(stateMutex); activeDialog = contextState.context == "dialog"; }
		if(activeDialog || kind == "choose_dialog") return executeDialogAction(action, decision);
	}
	if(armyManagement)
	{
		bool stackBack = false, exchangeClose = false;
		{
			std::lock_guard lock(stateMutex);
			stackBack = kind == "back" && contextState.context == "stack";
			exchangeClose = kind == "close" && contextState.context == "exchange";
		}
		if(kind == "split_stack" || kind == "merge_stacks" || kind == "swap_stacks")
			return executeArmyAction(action, decision);
		if(kind == "open_stack" || kind == "select_upgrade" || kind == "upgrade_stack" || (kind == "dismiss_stack" && nativeCommands)
			|| stackBack)
			return executeStackAction(action, decision);
		if(kind == "swap_garrison") return executeGarrisonAction(action, decision);
		if(exchangeClose) return executeExchangeClose(action, decision);
	}
	if(heroRecruitment)
	{
		bool tavernBack = false;
		if(kind == "back")
		{
			std::lock_guard lock(stateMutex);
			tavernBack = contextState.context == "town" && contextState.panel == "tavern";
		}
		if(kind == "select_hero" || kind == "hire_hero" || tavernBack
			|| (kind == "open_panel" && action["panel"].isString() && action["panel"].String() == "tavern"))
			return executeTavernAction(action, decision);
	}
	if(armyTransfer && kind == "transfer_stack")
		return executeTransferAction(action, decision);
	if(townEconomy)
	{
		bool recruitmentBack = false;
		if(kind == "back")
		{
			std::lock_guard lock(stateMutex);
			recruitmentBack = contextState.context == "town" && contextState.panel == "recruitment";
		}
		if(kind == "select_recruit" || kind == "recruit" || recruitmentBack
			|| (kind == "open_panel" && action["panel"].isString() && action["panel"].String() == "recruitment"))
			return executeRecruitmentAction(action, decision);
	}
	if(townEconomy && (kind == "open_panel" || kind == "open_building" || kind == "back" || kind == "construct"))
		return executeTownAction(action, decision);
	if(townEconomy)
		for(const char * key : {"panel", "selection", "count", "destination"})
			if(!action[key].isNull()) throw std::runtime_error("Unused town action parameter");
	const bool switching = kind == "switch_level" && levelSwitch();
	const bool navigation = kind == "open_hero" || kind == "open_town" || kind == "close" || switching;
	if(!navigation && kind != "move_to" && kind != "end_turn")
		throw std::runtime_error("Unsupported contextual action");
	const bool needsSubject = kind == "open_hero" || kind == "open_town" || kind == "move_to";
	if(needsSubject ? !action["subject"].isString() : !action["subject"].isNull())
		throw std::runtime_error("Incorrect contextual subject");
	if(kind == "move_to" ? (!integer(action["x"]) || !integer(action["y"])) : (!action["x"].isNull() || !action["y"].isNull()))
		throw std::runtime_error("Incorrect contextual coordinates");
	ObjectInstanceID subject(-1);
	int3 destination(-1, -1, -1);
	int64_t interactions = 0;
	{
		const auto gameLock = readGameState();
		captureContextual();
		std::lock_guard lock(stateMutex);
		if(contextState.decision != decision || terminal || stopping)
			return false; // The held decision was explicitly superseded; never consume its late reply.
		if(!failure.empty())
			throw std::runtime_error(failure);
		if((contextState.context == "map") == (kind == "close"))
			throw std::runtime_error("Action is unavailable in the current context");
		if(contextState.context != "map" && kind != "close")
			throw std::runtime_error("Only closing is supported in a window");
		if(townEconomy && kind == "close" && contextState.context == "town" && contextState.panel != "overview")
			throw std::runtime_error("Town overlay requires back before close");
		if(needsSubject)
		{
			const auto & own = touchObservation(contextState)[kind == "open_town" ? "towns" : "heroes"].Vector();
			if(std::none_of(own.begin(), own.end(), [&](const auto & item) { return item["handle"] == action["subject"]; }))
				throw std::runtime_error("Contextual subject was not offered");
			subject = ObjectInstanceID(contextState.subjects.at(action["subject"].String()));
			if(armyManagement && kind == "move_to" && callback->getHero(subject)->isGarrisoned())
				throw std::runtime_error("A garrisoned hero has no map movement control");
		}
		if(kind == "move_to")
		{
			const auto size = callback->getMapSize();
			if(action["x"].Integer() < 0 || action["x"].Integer() >= size.x || action["y"].Integer() < 0 || action["y"].Integer() >= size.y)
				throw std::runtime_error("Destination outside public map bounds");
			// A destination is on the level the hero stands on, or with the level switch on its other level (the
			// map of two levels), as the adventure map shows it after the hero is selected and the level switched.
			const auto * mover = callback->getHero(subject);
			if(!mover)
				throw std::runtime_error("Unknown moving hero");
			const int level = contextState.otherLevel ? 1 - mover->visitablePos().z : mover->visitablePos().z;
			destination = contextState.actual(int3(static_cast<int>(action["x"].Integer()), static_cast<int>(action["y"].Integer()),
				level));
		}
		contextState.executing = true;
		contextState.commands = 0;
		interactions = contextState.interactions;
		contextState.executingHero = adventureDialogs && kind == "move_to" ? std::optional<int>(subject.getNum()) : std::nullopt;
		contextState.routeInteractions = kind == "move_to" ? std::optional<int64_t>(interactions) : std::nullopt;
		auto consumed = contextState.record("consumed", callback->getDate(Date::DAY));
		consumed["decision_id"].Integer() = decision;
		consumed["consumer"].String() = navigation ? "adapter" : "engine";
		contextState.records.push_back(std::move(consumed));
		if(kind == "move_to" && contextState.otherLevel)
		{
			// The adventure map follows the moving hero: the view returns to its level before the first command.
			contextState.otherLevel = false;
			auto change = contextState.record("context", callback->getDate(Date::DAY));
			change["decision_id"].Integer() = decision;
			change["context"] = contextState.contextJson();
			change["revision"].Integer() = ++contextState.revision;
			contextState.records.push_back(std::move(change));
		}
		if(switching)
		{
			contextState.otherLevel = !contextState.otherLevel; // the map's context, shown on its other level
			auto change = contextState.record("context", callback->getDate(Date::DAY));
			change["decision_id"].Integer() = decision;
			change["context"] = contextState.contextJson();
			change["revision"].Integer() = ++contextState.revision;
			contextState.records.push_back(std::move(change));
		}
		else if(navigation)
		{
			contextState.context = kind == "close" ? "map" : kind == "open_hero" ? "hero" : "town";
			contextState.otherLevel = false; // a context change shows each hero's own level
			contextState.subject = needsSubject ? action["subject"].String() : "";
			contextState.panel = townEconomy && kind == "open_town" ? "overview" : "";
			contextState.selection.clear();
			auto change = contextState.record("context", callback->getDate(Date::DAY));
			change["decision_id"].Integer() = decision;
			change["context"] = contextState.contextJson();
			change["revision"].Integer() = ++contextState.revision;
			contextState.records.push_back(std::move(change));
		}
	}
	if(navigation)
	{
		contextualResult(resultNode(kind == "close" ? "closed" : "opened", true), decision);
		return true;
	}
	if(kind == "end_turn")
	{
		{
			std::lock_guard lock(stateMutex);
			contextState.issueArmed = true;
			contextState.resultAtAcknowledgement = explorer_rl::ContextualState::AcknowledgedResult{decision, "turn_ended", "turn_end"};
			contextState.resultWritten.reset();
		}
		bool issued = false;
		bool accepted = false;
		try
		{
			accepted = executeRequest([this] { callback->endTurn(); }, true, decision, &issued);
		}
		catch(...)
		{
			resultWrittenAtAcknowledgement(decision);
			throw;
		}
		const bool written = resultWrittenAtAcknowledgement(decision);
		if(!issued || ended())
		{
			if(ended())
				return true;
			throw std::runtime_error("Contextual end-turn was not issued");
		}
		if(!accepted)
			throw std::runtime_error("Engine rejected contextual turn ending");
		// The acknowledgement wrote the turn's end and its result (acknowledgeWithResult).
		if(written)
			return true;
		JsonNode event;
		event["kind"].String() = "turn_end";
		{
			const auto gameLock = readGameState();
			contextualEvent(std::move(event));
		}
		contextualResult(resultNode("turn_ended", true), decision);
		return true;
	}
	std::vector<explorer_rl::RouteStep> steps;
	std::string status;
	int3 expected;
	{
		const auto gameLock = readGameState();
		const auto * hero = callback->getHero(subject);
		if(!hero || hero->getOwner() != playerID)
			status = "hero_unavailable";
		else
		{
			expected = hero->visitablePos();
			// The native visit-object command: the player's own view lists an object besides the hero on its tile.
			if(expected == destination && nativeCommands && callback->getVisitableObjs(expected).size() > 1)
				steps.push_back({destination, false});
			else if(expected == destination)
				status = "reached";
			else if(hero->movementPointsRemaining() == 0 && !nativeCommands)
				status = "movement_limit";
			else
			{
				const auto start = std::chrono::steady_clock::now();
				const auto plan = explorer_rl::planRoute(*callback, *hero, destination, captureCheck, nativeCommands);
				if(timeoutSeconds > 0 && std::chrono::steady_clock::now() - start > std::chrono::seconds(timeoutSeconds))
					throw std::runtime_error("Knowledge route planning timed out");
				steps = plan.steps;
				// With no movement left only the teleport the hero stands on can be taken (the native visit command,
				// answered with the stored path's next node); nothing else moves.
				if(hero->movementPointsRemaining() == 0)
				{
					steps.clear();
					if(plan.known && plan.nextTeleport)
						steps.push_back({*plan.nextTeleport, false, true});
				}
				if(!plan.known)
					status = "no_route_known";
				else if(steps.empty())
					status = "movement_limit";
			}
		}
	}
	const auto routeStart = std::chrono::steady_clock::now();
	for(size_t index = 0; index < steps.size(); ++index)
	{
		const auto & routeStep = steps[index];
		const auto & step = routeStep.position;
		if(ended())
			return true;
		if(timeoutSeconds > 0 && std::chrono::steady_clock::now() - routeStart > std::chrono::seconds(timeoutSeconds))
			throw std::runtime_error("Contextual route execution timed out");
		const bool visit = step == expected && step == destination && steps.size() == 1 && nativeCommands;
		// A teleport step (native commands only) leaves from the entrance the hero stands on with the native visit
		// command, as HeroMovementController::sendMovementRequest does; a step onto an entrance that the route leaves
		// by teleport names that exit for the dialog's answer (showTeleportDialog).
		const bool teleport = routeStep.teleport && nativeCommands;
		const std::optional<int3> exit = teleport ? std::optional<int3>(step)
			: index + 1 < steps.size() && steps[index + 1].teleport && nativeCommands ? std::optional<int3>(steps[index + 1].position)
			: std::nullopt;
		if(!teleport && (step.z != expected.z || std::abs(step.x - expected.x) > 1 || std::abs(step.y - expected.y) > 1
			|| (step == expected && !visit)))
			throw std::runtime_error("Knowledge route contains a non-adjacent command");
		{
			std::lock_guard lock(stateMutex);
			if(contextState.interactions != interactions)
			{
				status = contextState.commands > 0 ? "interaction" : "interrupted";
				break;
			}
			contextState.issueArmed = true;
		}
		bool issued = false;
		{
			std::lock_guard lock(stateMutex);
			teleportExit = exit;
		}
		const bool accepted = executeRequest([&, this]
		{
			const auto * hero = callback->getHero(subject);
			if(!hero || hero->getOwner() != playerID || hero->visitablePos() != expected)
				throw std::runtime_error("Contextual route changed before native issue");
			callback->moveHero(hero, hero->convertFromVisitablePos(teleport ? expected : step), routeStep.transit);
		}, true, decision, &issued);
		{
			std::lock_guard lock(stateMutex);
			teleportExit.reset();
		}
		if(!issued || ended())
		{
			if(ended())
				return true;
			std::lock_guard lock(stateMutex);
			status = contextState.commands > 0 ? "interaction" : "interrupted";
			break;
		}
		{
			const auto gameLock = readGameState();
			captureContextual();
			const auto * hero = callback->getHero(subject);
			if(!hero || hero->getOwner() != playerID)
				status = "hero_unavailable";
			else
			{
				std::lock_guard lock(stateMutex);
				if(!accepted)
					status = "interrupted";
				else if(contextState.interactions != interactions)
					status = "interaction";
				else if(!teleport && exit && hero->visitablePos() == *exit)
					++index; // the entrance step's visit already took the teleport step
				else if(hero->visitablePos() != step)
					status = "interrupted";
				expected = hero->visitablePos();
			}
		}
		if(!status.empty())
			break;
	}
	JsonNode result;
	{
		const auto gameLock = readGameState();
		const auto * hero = callback->getHero(subject);
		if(!hero || hero->getOwner() != playerID)
			result = resultNode("hero_unavailable", true);
		else
		{
			const bool arrived = hero->visitablePos() == destination;
			if(status.empty())
				status = arrived ? "reached" : "movement_limit";
			result = resultNode(status.c_str(), true);
			result["position"] = coordinates(contextState.shown(hero->visitablePos()));
			result["movement"].Integer() = hero->movementPointsRemaining();
			result["destination_reached"].Bool() = arrived;
		}
	}
	contextualResult(std::move(result), decision);
	return true;
}

void ExplorerRL::showStructuredInfoDialog(EInfoWindowMode mode, const MetaString & text, const std::vector<Component> & components, int sound)
{
	if(!contextual)
	{
		CAdventureAI::showStructuredInfoDialog(mode, text, components, sound);
		return;
	}
	try
	{
		std::set<std::string> names;
		for(const auto * hero : callback->getHeroesInfo())
			if(hero->getOwner() == playerID)
				names.insert(hero->getNameTextID());
		JsonNode event;
		event["kind"].String() = "notice";
		event["notice"] = explorer_rl::normalizeNotice(mode, text, components, playerID, names, adventureDialogs, expandedInterface);
		contextualEvent(std::move(event));
	}
	catch(const explorer_rl::UnsupportedNotice & error)
	{
		// With delegation the notice is not shown to the policy (an observation gap, no control).
		if(delegate(QueryID(-1), 0, "notice-unshown"))
			return;
		// The refusal's reason, the display mode, the component types and the start of the native text go into the
		// failure message for diagnosis only; the policy never sees them.
		std::string shown = text.toString();
		if(shown.size() > 160)
			shown.resize(160);
		std::string kinds;
		for(const auto & component : components)
			kinds += (kinds.empty() ? "" : ",") + std::to_string(static_cast<int>(component.type));
		unsupported("unsupported_interaction: informational notice (" + std::string(error.what()) + "; mode "
			+ std::to_string(static_cast<int>(mode)) + "; components [" + kinds + "]; text: " + shown + ")");
	}
}

void ExplorerRL::showInfoDialog(EInfoWindowMode mode, const std::string & text, const std::vector<Component> & components, int sound)
{
	if(contextual)
	{
		if(!delegate(QueryID(-1), 0, "notice-unshown"))
			unsupported("unsupported_interaction: unstructured informational notice");
	}
	else
		CAdventureAI::showInfoDialog(mode, text, components, sound);
}

// These inherited notifications normally default to no-ops for an AI. The
// contextual contract requires a visible unsupported stop, including windows
// without a query identifier. Preserve the legacy interface's behavior.
// With delegation these windows, which have no query, are left unanswered as an AI's defaults leave them: nothing is
// bought, upgraded or shown to the policy.

void ExplorerRL::showPuzzleMap() { if(contextual && !delegate(QueryID(-1), 0, "puzzle-map-ignored")) unsupported("unsupported_interaction: puzzle map"); }
void ExplorerRL::viewWorldMap() { if(contextual && !delegate(QueryID(-1), 0, "world-map-ignored")) unsupported("unsupported_interaction: world map"); }
void ExplorerRL::showHillFortWindow(const CGObjectInstance *, const CGHeroInstance *) { if(contextual && !delegate(QueryID(-1), 0, "hill-fort-ignored")) unsupported("unsupported_interaction: hill fort"); }
void ExplorerRL::showThievesGuildWindow(const CGObjectInstance *) { if(contextual && !delegate(QueryID(-1), 0, "thieves-guild-ignored")) unsupported("unsupported_interaction: thieves guild"); }
void ExplorerRL::showQuestLog() { if(contextual && !delegate(QueryID(-1), 0, "quest-log-ignored")) unsupported("unsupported_interaction: quest log"); }
void ExplorerRL::askToAssembleArtifact(const ArtifactLocation & location)
{
	if(!contextual || expandedInterface)
		return;
	// PutArtifact/BulkMoveArtifacts also deliver this hint for ordinary trophies
	// that cannot be assembled. Match ArtifactsUIController::askToAssemble:
	// only a present artifact on an owned hero with an equipped combination
	// opens a prompt. No artifact details enter observations and no reply is sent.
	const auto * hero = callback->getHero(location.artHolder);
	if(!hero || hero->getOwner() != playerID)
		return;
	const auto * artifact = hero->getArt(location.slot);
	if(!artifact)
		return;
	if(!ArtifactUtils::assemblyPossibilities(hero, artifact->getTypeId(), true).empty())
		unsupported("unsupported_interaction: artifact assembly");
}
