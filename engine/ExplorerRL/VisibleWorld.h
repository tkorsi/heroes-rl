#pragma once

#include "../../lib/CPlayerState.h"
#include "../../lib/callback/CCallback.h"
#include "../../lib/gameState/CGameState.h"
#include "../../lib/mapObjects/CGHeroInstance.h"
#include "../../lib/mapObjects/CGTownInstance.h"
#include "../../lib/mapObjects/army/CStackInstance.h"
#include "../../lib/mapping/CMap.h"
#include "../../lib/mapping/TerrainTile.h"
#include "VisibleState.h"

/// The player-visible world as one player's callback reports it. ExplorerRL
/// captures through it, and the replay verifier recomputes the same captures
/// from the replayed authoritative state, so both use exactly this code.
namespace explorer_rl
{
/// An object the player can see, or null. Event objects are hidden from
/// players even on visible tiles, as in CGameInfoCallback::getVisitableObjs.
inline const CGObjectInstance * playerVisibleObject(const CCallback & callback, ObjectInstanceID objectID)
{
	const auto * object = callback.getObj(objectID, false);
	return object && object->ID != Obj::EVENT && callback.isVisible(object) ? object : nullptr;
}

/// What one player's callback answers about the map (isInTheMap, isVisible and getTile for a tile,
/// getTileUnchecked, and playerVisibleObject), read from the map and the player's team fog directly. The callback
/// reaches the map through two virtual calls for every tile, finds the team again for every tile it tests, and
/// tests an object's whole footprint twice (getObj, then isVisible); a capture asks it about every tile and every
/// object of the map, a route plan about every tile again. The answers follow CGameState::isVisibleFor line by
/// line. Only a callback whose player is a valid one, neither neutral nor a spectator, is read directly; any other
/// is asked. With check, every direct answer is compared with the callback's own.
class PlayerSight
{
public:
	explicit PlayerSight(const CCallback & callback, bool check = false)
		: callback(callback), check(check)
	{
		const auto player = callback.getPlayerID();
		if(!player || !player->isValidPlayer() || player->isSpectator())
			return;
		color = *player;
		// The team CGameState::isVisibleFor finds (CGameInfoCallback::getPlayerTeam answers the player's own team
		// with the same object), and the map MapInfoCallback::isInTheMap and getTile read.
		team = callback.getPlayerTeam(color);
		if(team)
			map = &static_cast<const IGameInfoCallback &>(callback).gameState().getMap();
	}

	/// MapInfoCallback::isInTheMap
	bool inTheMap(const int3 & position) const
	{
		if(!map)
			return callback.isInTheMap(position);
		const bool answer = map->isInTheMap(position);
		if(check && answer != callback.isInTheMap(position))
			differs("isInTheMap");
		return answer;
	}

	/// CGameInfoCallback::isVisible for a tile: CGameState::isVisibleFor(position, player)
	bool tileVisible(const int3 & position) const
	{
		if(!map)
			return callback.isVisible(position);
		const bool answer = map->isInTheMap(position) && team->fogOfWarMap[position];
		if(check && answer != callback.isVisible(position))
			differs("isVisible");
		return answer;
	}

	/// CGameInfoCallback::getTile(position, false)
	const TerrainTile * visibleTile(const int3 & position) const
	{
		if(!map)
			return callback.getTile(position, false);
		const TerrainTile * answer = map->isInTheMap(position) && team->fogOfWarMap[position] ? &map->getTile(position) : nullptr;
		if(check && answer != callback.getTile(position, false))
			differs("getTile");
		return answer;
	}

	/// CGameInfoCallback::getTileUnchecked
	const TerrainTile * tileUnchecked(const int3 & position) const
	{
		if(!map)
			return callback.getTileUnchecked(position);
		const TerrainTile * answer = map->isInTheMap(position) ? &map->getTile(position) : nullptr;
		if(check && answer != callback.getTileUnchecked(position))
			differs("getTileUnchecked");
		return answer;
	}

	/// playerVisibleObject(callback, id): MapInfoCallback::getObj's object, which CGameInfoCallback::getObj keeps
	/// when CGameState::isVisibleFor(object, player) says so, then the event test and isVisible, which asks that
	/// again
	const CGObjectInstance * visibleObject(ObjectInstanceID id) const
	{
		if(!map)
			return playerVisibleObject(callback, id);
		const CGObjectInstance * answer = nullptr;
		if(id.hasValue())
		{
			const auto * object = map->getObject(id);
			if(object && sees(*object) && object->ID != Obj::EVENT)
				answer = object;
		}
		if(check && answer != playerVisibleObject(callback, id))
			differs("playerVisibleObject");
		return answer;
	}

private:
	const CCallback & callback;
	bool check;
	PlayerColor color;
	const TeamState * team = nullptr;
	const CMap * map = nullptr;

	/// CGameState::isVisibleFor(object, player) for this player, who is not neutral: an object is seen when it is
	/// the player's own or when a tile of its footprint is in the map, covered by it and seen
	bool sees(const CGObjectInstance & object) const
	{
		if(color == object.tempOwner)
			return true;
		for(int fy = 0; fy < object.getHeight(); ++fy)
			for(int fx = 0; fx < object.getWidth(); ++fx)
			{
				const int3 position = object.anchorPos() + int3(-fx, -fy, 0);
				if(map->isInTheMap(position) && object.coveringAt(position) && team->fogOfWarMap[position])
					return true;
			}
		return false;
	}

	[[noreturn]] static void differs(const char * call)
	{
		throw std::runtime_error(std::string("Capture check: the player's sight differs from the callback's ") + call);
	}
};

/// Terrain and flags of a tile the player sees, from the objects it can see there.
inline VisibleTile visibleTileFacts(const CCallback & callback, const TerrainTile & tile)
{
	auto anyVisible = [&callback](const std::vector<ObjectInstanceID> & objects)
	{
		return std::any_of(objects.begin(), objects.end(), [&callback](const auto objectID)
		{
			return playerVisibleObject(callback, objectID) != nullptr;
		});
	};
	return {tile.getTerrainID().getNum(), anyVisible(tile.blockingObjects), anyVisible(tile.visitableObjects)};
}

/// The player's own callback as a VisibleState world. Objects are listed only
/// for tiles its team sees, and only when the callback reports them visible.
struct CallbackWorld
{
	const CCallback & callback;
	PlayerColor player;
	int3 size;

	int width() const { return size.x; }
	int height() const { return size.y; }
	int levels() const { return size.z; }
	bool tileVisible(int x, int y, int z) const { return callback.isVisible(int3(x, y, z)); }

	VisibleTile tileFacts(int x, int y, int z) const
	{
		const auto * tile = callback.getTile(int3(x, y, z), false);
		if(!tile)
			throw std::runtime_error("A visible tile has no terrain");
		return visibleTileFacts(callback, *tile);
	}

	void visibleObjectsAt(int x, int y, int z, std::vector<VisibleObject> & out) const
	{
		const auto * tile = callback.getTile(int3(x, y, z), false);
		if(!tile)
			return;
		for(const auto objectID : tile->visitableObjects)
			if(const auto * object = playerVisibleObject(callback, objectID))
				out.push_back({object->id.getNum(), x, y, z, object->ID.getNum(), object->subID.getNum(), object->getOwner().getNum()});
	}

	OwnState ownState() const
	{
		OwnState own;
		for(int resource = 0; resource < GameConstants::RESOURCE_QUANTITY; ++resource)
			own.resources.push_back(callback.getResourceAmount(GameResID(resource)));
		for(const auto * hero : callback.getHeroesInfo())
		{
			if(hero->getOwner() != player)
				continue;
			const auto position = hero->visitablePos();
			own.hero = std::array<int, 3>{position.x, position.y, position.z};
			own.movement = hero->movementPointsRemaining();
			own.movementMax = hero->movementPointsLimit();
			for(const auto & [slot, stack] : hero->Slots())
				own.army.push_back({slot.getNum(), stack->getCreatureID().getNum(), stack->getCount()});
			break;
		}
		for(const auto * town : callback.getTownsInfo())
			if(town->getOwner() == player)
			{
				const auto position = town->visitablePos();
				own.towns.push_back({position.x, position.y, position.z});
			}
		std::sort(own.towns.begin(), own.towns.end());
		for(const auto * object : callback.getMyObjects())
			if(object->getOwner() == player && object->ID == Obj::MINE)
				++own.mines;
		return own;
	}
};
}
