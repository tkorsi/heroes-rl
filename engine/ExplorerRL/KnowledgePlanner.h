#pragma once

#include "KnowledgeGrid.h"

#include "../../lib/int3.h"

#include <memory>
#include <optional>
#include <vector>

VCMI_LIB_NAMESPACE_BEGIN
class CCallback;
class CGHeroInstance;
VCMI_LIB_NAMESPACE_END

namespace explorer_rl
{
/// One native adjacent move. Transit follows the native pathfinder layer:
/// flying/water-walking steps bypass visits, and landing resumes normal visits.
/// This command metadata is internal to execution, never a policy input.
struct RouteStep
{
	int3 position;
	bool transit = false;
	/// native-commands-v1: the hero reaches position through the teleport it stands on (the step before entered it).
	bool teleport = false;
};

/// A route the player's own knowledge supports. Only the current-turn prefix is
/// kept: the contextual interface never executes, reports or exposes the rest.
struct RoutePlan
{
	bool known = false; ///< a route exists over known tiles in the supported travel modes
	std::vector<RouteStep> steps; ///< current-turn moves, origin excluded, ending on land
	bool complete = false; ///< the prefix ends at the destination
	/// native-commands-v1: the path's first node when it is a teleport exit (the hero stands on its entrance), whatever
	/// its turn. With no movement left the native pathfinder counts that exit in the next turn, yet the native visit
	/// command leaves by it: HeroMovementController::showTeleportDialog answers with the stored path's next node.
	std::optional<int3> nextTeleport;
};

/// Plans an owned hero's land route, including active flight/water walking,
/// to a destination visitable tile
/// with VCMI's own pathfinder, fed only what the player's callback reveals:
/// tiles its team has explored, objects it can see on them, its own hero and
/// public rules. Unknown tiles are impassable rock, guards come from visible
/// monsters only, and towns and garrisons are judged by ownership, never by
/// their hidden garrisons. Native movement bonuses, costs, layer transitions
/// and same-turn landing rules apply. Implicit spell casts are outside the
/// travel modes, and so are boats and teleports unless native is set. The caller must hold the game-state read
/// lock, and handles the hero's own tile and an empty movement pool first. With check, every answer about the
/// map read directly (PlayerSight) is compared with the callback's own.
/// native (native-commands-v1): also the native client's sailing (embarking onto a visible boat, sailing,
/// disembarking) and teleport routing over the channels the player's callback reveals (visible entrances and exits).
RoutePlan planRoute(const CCallback & player, const CGHeroInstance & hero, const int3 & destination, bool check = false,
	bool native = false);

/// planRoute's answers for every destination at once, from one pathfinder pass over the same knowledge: plan(d)
/// equals planRoute(player, hero, d, check, native) in the state it was made in. reachableNow lists the destinations
/// whose own path ends in the current turn (the tiles a move_to reaches today).
class RouteMap
{
public:
	RouteMap(const CCallback & player, const CGHeroInstance & hero, bool check = false, bool native = false);
	~RouteMap();
	RouteMap(const RouteMap &) = delete;
	RouteMap & operator=(const RouteMap &) = delete;
	RoutePlan plan(const int3 & destination) const;
	std::vector<int3> reachableNow() const;

private:
	struct Paths;
	std::unique_ptr<Paths> paths;
	int3 origin;
	int3 size;
};
}
