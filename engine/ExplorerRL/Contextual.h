#pragma once

#include "../../lib/int3.h"
#include "../../lib/json/JsonNode.h"
#include "SocketPolicyTransport.h"
#include "TownEconomy.h"

#include <array>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace explorer_rl
{
/// What the tiles and objects of an observation are written from, as plain
/// numbers. Two of them are equal exactly when the JSON written from them is,
/// so a capture that changed nothing on the map is found without building the
/// JSON of every visible tile.
struct VisibleMap
{
	struct Tile
	{
		int x, y, z, terrain, road;
		bool blocked, visitable;
		bool operator==(const Tile &) const = default;
	};
	struct Object
	{
		int id, x, y, z, kind, subtype;
		int owner; ///< 0 self, 1 opponent, 2 neutral: the relative owner the policy is told
		/// A neutral stack's size band as its hover text names it (CCreature::CreatureQuantityId, 1 "few" to 9
		/// "legion") when EXPLORER_RL_STACK_SIZE=1, else 0 and not written.
		int quantity = 0;
		/// A neutral stack's threat level against the player's strongest hero, as VCMI's popup names it with its
		/// interface enhancements (CGCreature::getPopupText), 1 "effortless" to 12 "impossible", when
		/// EXPLORER_RL_THREAT=1; else 0 and not written. Also 0 while the player has no hero.
		int threat = 0;
		bool operator==(const Object &) const = default;
	};
	std::vector<Tile> tiles; ///< level by level and row by row, as the observation lists them
	std::vector<Object> objects; ///< in the order their tiles were met
	bool operator==(const VisibleMap &) const = default;
};

/// One stack's entry of an "own_armies" army, kept for as long as nothing it
/// was read from has changed. Every figure in it but the creature and the
/// count is an answer of the stack's bonus node, and the engine keeps those
/// answers itself for as long as the node's tree version stands
/// (CBonusSystemNode::getAllBonuses). The same stack in the same slot with
/// the same creature, count and version therefore has the entry it had.
struct OwnStackDetail
{
	int32_t version = -1; ///< the stack's bonus tree version, read before the entry was built
	int slot = -1;
	int creature = -1;
	int64_t count = -1;
	JsonNode item; ///< null until built
};
using OwnStackDetails = std::unordered_map<const void *, OwnStackDetail>; ///< by the stack's address
/// One "own_armies" army as JSON text, kept for as long as its stacks are the ones it was written from: the same
/// stack objects in the same slots with the same creatures, counts and bonus tree versions. Each entry of it is
/// then the one OwnStackDetail keeps, so the army is written as it was.
struct OwnArmyText
{
	std::vector<const void *> stacks; ///< the stacks' addresses, in slot order
	std::vector<int64_t> numbers; ///< per stack: slot, bonus tree version (read before anything was built), creature, count
	std::string subject, role;
	std::string text; ///< empty until written
};
using OwnArmyTexts = std::unordered_map<int, OwnArmyText>; ///< by the army object's id
/// An owned stack's statistics as typed data (contract.OwnArmyStack), kept by the keys OwnStackDetail keeps them by.
struct OwnStackTyped
{
	int32_t version = -1; ///< the stack's bonus tree version, read before the entry was built
	int slot = -1;
	int creature = -1;
	int64_t count = -1;
	bool built = false;
	HeroesOwnStack stack{}; ///< its name is ``name``, pointed at where the list holding it is made
	std::string name;
};
using OwnStacksTyped = std::unordered_map<const void *, OwnStackTyped>; ///< by the stack's address
/// An owned army as typed data (contract.OwnArmy), kept for as long as OwnArmyText would keep its text.
struct OwnArmyTyped
{
	std::vector<const void *> stacks; ///< the stacks' addresses, in slot order
	std::vector<int64_t> numbers; ///< per stack: slot, bonus tree version (read before anything was built), creature, count
	std::string subject, role;
	std::vector<OwnStackTyped> items; ///< in slot order
	uint64_t revision = 0; ///< names what it holds, never reused in the process; 0 until built
};
using OwnArmiesTyped = std::unordered_map<int, OwnArmyTyped>; ///< by the army object's id
/// A slot of a row of the open army window as typed data (contract.ArmySlot), as slotView writes it.
struct ArmySlotTyped
{
	const std::string * ref = nullptr; ///< its handle in armySlotHandles, which only grows
	int slot = 0;
	bool hasCreature = false; ///< else an empty slot: creature None, count 0
	int creature = 0;
	int64_t count = 0;
};
/// A row of the open army window as typed data (contract.ArmyView), as contextualArmyViews writes it.
struct ArmyRowTyped
{
	const std::string * ref = nullptr; ///< its handle in armyHandles, which only grows
	const char * role = "";
	std::string subject;
	bool requiresNonempty = false;
	std::array<ArmySlotTyped, 7> slots{};
};
/// The JSON of the rows in a typed list, as contextualArmyViews writes the rows the list was made from.
JsonNode armyRowsJson(const HeroesRowList & list);

/// The lists of own armies a hosted seat is handed by number (HeroesTypedSource). A list is copied when it is
/// made and never changes; its number is never given to other contents in the process. The latest lists are
/// kept, many more than the views a message can carry.
class TypedArmyLists
{
public:
	explicit TypedArmyLists(int player);
	/// The number of the list of these armies, in this order: the latest list's while they hold what it holds,
	/// else a new list's. Like the kept JSON text of the armies, which a capture is compared by with the latest
	/// view, it stays the same while the contents do, whenever their entries were built: every list numbered
	/// between two views is that of the earlier one or becomes that of the later one.
	uint64_t number(const std::vector<const OwnArmyTyped *> & armies);
	/// The number of the list of these window rows, in this order: the latest row list's while they hold what it
	/// holds, else a new list's, as number() numbers own armies (the rows have no entries kept between captures).
	uint64_t rowNumber(const std::vector<ArmyRowTyped> & rows);
	/// The row list of this number, alive while the pointer is held; null once it is no longer kept.
	std::shared_ptr<const HeroesRowList> rowList(uint64_t number) const;
	const HeroesTypedSource * source() const { return &typedSource; }
private:
	struct List
	{
		HeroesArmyList view{};
		std::vector<uint64_t> revisions;
		std::deque<std::string> texts; ///< subjects, roles and names, where the views point
		std::vector<std::vector<HeroesOwnStack>> stacks;
		std::vector<HeroesOwnArmy> armies;
	};
	struct RowList
	{
		HeroesRowList view{};
		std::deque<std::string> texts; ///< handles, roles and subjects, where the views point
		std::vector<std::vector<HeroesArmySlot>> slots;
		std::vector<HeroesArmyRow> rows;
	};
	static const HeroesArmyList * find(void * context, uint64_t number);
	static const HeroesRowList * findRows(void * context, uint64_t number);
	static bool holds(const List & list, const std::vector<const OwnArmyTyped *> & armies); ///< the same contents
	static bool holdsRows(const RowList & list, const std::vector<ArmyRowTyped> & rows); ///< the same contents
	int player;
	mutable std::mutex mutex;
	std::deque<std::shared_ptr<List>> lists; ///< oldest first
	std::shared_ptr<List> reading; ///< the list ``find`` gave last, alive while the seat reads it
	std::deque<std::shared_ptr<RowList>> rowLists; ///< oldest first
	std::shared_ptr<RowList> readingRows; ///< the list ``findRows`` gave last, alive while the seat reads it
	HeroesTypedSource typedSource;
};
/// A hero's movement limit with what VCMI computes it from: its bonus tree version (TurnInfo's own caches,
/// the lowest creature speed among them, are keyed by it) and whether it stands in a boat.
struct MovementLimit
{
	int32_t version = 0;
	bool onLand = true;
	int heroID = -1;
	int value = 0;
};
using MovementLimits = std::unordered_map<const void *, MovementLimit>; ///< by the hero's address

/// What a view in the map context is written from besides its tiles and
/// objects: the player's heroes and towns with their places, movement and
/// stacks (as OwnStackDetail knows a stack), and the resources. Two views in
/// the map context with equal prints and equal maps are the same JSON, so a
/// capture that finds the print and the map of the latest view again need not
/// build its observation to learn that nothing changed.
struct ViewPrint
{
	std::vector<int64_t> numbers;
	std::vector<const void *> stacks;
	bool operator==(const ViewPrint &) const = default;
};

/// Everything a capture's observation can depend on besides the game state, with the game state's
/// generation: a capture whose signature equals the one of the capture before it would build the
/// same observation (see ExplorerRL::captureSignature).
struct CaptureSignature
{
	uint64_t generation = 0; ///< packs applied that can change the game state
	int day = 0;
	std::string context, subject, panel, selection, selectedUpgradeRef, capabilityRef;
	bool otherLevel = false; ///< ContextualState::otherLevel
	/// Of the routing tables, which only grow: equal sizes of one table are equal tables. The tavern's and the
	/// upgrades' handles are among them; their maps are not copied into every signature.
	std::vector<size_t> sizes;
	size_t selectedTavernIndex = 0, selectedRecruitIndex = 0;
	JsonNode stackParentContext, capabilityParentContext;
	std::optional<int> capabilityInspected;
	std::vector<int64_t> exchange; ///< ownHeroExchange's fields, empty without one
	std::vector<int64_t> dialogs; ///< adventure and capability dialogs' heroes, queries, installed flags
	JsonNode adventurePanel, capabilityPanel;
	std::map<std::string, int> adventureReplies, capabilityReplies;
	bool operator==(const CaptureSignature &) const = default;
};

/// Per-player adapter bookkeeping. All access is protected by ExplorerRL's
/// state mutex; engine identifiers never leave these routing tables.
struct ContextualState
{
	std::map<int, std::string> handles;
	std::map<std::string, int> subjects;
	std::vector<JsonNode> records;
	JsonNode lastObservation; ///< of the latest view, without its tiles and objects
	VisibleMap lastMap; ///< the tiles and objects of the latest view
	OwnStackDetails ownStackDetails; ///< entries of the "own_armies" stacks seen last; a miss only builds one again
	OwnArmyTexts ownArmyTexts; ///< the "own_armies" armies as last written; a miss only writes one again
	OwnStacksTyped ownStacksTyped; ///< the typed "own_armies" stacks seen last (typed armies)
	OwnArmiesTyped ownArmiesTyped; ///< the typed "own_armies" armies as last built (typed armies)
	uint64_t mapVersion = 0; ///< counts the maps lastMap has held
	/// A decision's "hero_threats" as JSON, with the game state (ExplorerRL::stateName) and the map it was read
	/// from: the next decision at that state with that map carries the same.
	std::string threatsText;
	std::pair<uint64_t, uint64_t> threatsState{0, 0};
	uint64_t threatsMap = 0;
	MovementLimits movementLimits; ///< heroes' movement limits as last computed (movementLimit)
	/// The print of lastObservation while that was captured in the map context
	/// and no action has run since (an action reads the latest view and may
	/// leave a mark in it); otherwise empty, and the next capture compares in full.
	std::optional<ViewPrint> lastPrint;
	/// The signature of the latest capture, while nothing that the signature leaves out can have
	/// changed lastObservation since (reset where lastPrint is reset); otherwise empty.
	std::optional<CaptureSignature> lastSignature;
	/// The shape (node types and sizes) of lastObservation when it was last known to be as a capture left it.
	/// Reading it through JsonNode's non-const accessors can only insert members or change a node's type,
	/// both of which change the shape; an action reads it so (see executeContextualAction).
	std::optional<uint64_t> lastShape;
	/// Whether lastObservation was read through touchObservation since a capture last knew it as built; lastShape
	/// is then its shape before that read. A capture needs to compare shapes only after such a read.
	bool observationTouched = false;
	/// lastObservation's JSON up to its window (explorer_rl_json::appendBeforeWindow), for as long as its members
	/// outside "window" stand; empty when not written. A view of the same game state in another context is this
	/// text and its window (ExplorerRL::captureAtSameState).
	std::string lastBaseText;
	int lastDay = 0;
	std::string context = "map";
	/// native-commands-v1, map context: the level switch shows each hero's other level (move_to names its tiles).
	/// Every context change clears it.
	bool otherLevel = false;
	std::string subject;
	std::string panel; ///< empty outside the opt-in v3 town context
	std::string selection;
	TownEconomyState economy;
	std::map<int, std::string> tavernHandles; ///< private offered HeroTypeID routing
	size_t selectedTavernIndex = 0;
	std::map<std::pair<int, int>, std::string> armyHandles;
	std::map<std::tuple<int, int, int>, std::string> armySlotHandles;
	JsonNode stackParentContext; ///< exact opened parent; never refreshed while stack is open
	std::string selectedUpgradeRef;
	std::map<int, std::string> upgradeHandles; ///< private CreatureID routing
	struct OwnHeroExchange
	{
		int first;
		int second;
		int query;
		bool installed = false;
		bool joiningNeutral = false;
		bool objectGarrison = false;
		bool removableUnits = true;
		bool allied = false;
	};
	std::optional<OwnHeroExchange> ownHeroExchange; ///< private native query, never policy input
	struct AdventureDialog
	{
		int hero;
		int query;
		JsonNode panel;
		std::map<std::string, int> replies;
		bool installed = false;
	};
	std::optional<AdventureDialog> adventureDialog; ///< private query/reply routing
	struct CapabilityDialog
	{
		int hero;
		int query;
		JsonNode panel;
		std::map<std::string, int> replies;
		bool installed = false;
	};
	std::optional<CapabilityDialog> capabilityDialog;
	JsonNode capabilityParentContext;
	std::string capabilityRef;
	std::optional<int> capabilityInspected;
	uint64_t nextCapability = 0;
	std::optional<int> executingHero; ///< own subject of current move or dialog answer
	uint64_t nextDialog = 0;
	int64_t revision = -1;
	int64_t nextDecision = 0;
	std::optional<int64_t> decision;
	bool executing = false;
	bool issueArmed = false;
	/// A result that the acknowledgement itself writes (requestRealized): the decision whose request, once the
	/// server has accepted it, has this result whatever comes next, with the event that goes before it, if any.
	/// From the request's issue until its acknowledgement, which names the decision in ``resultWritten`` for the
	/// worker.
	struct AcknowledgedResult { int64_t decision; const char * status; const char * event; };
	std::optional<AcknowledgedResult> resultAtAcknowledgement;
	std::optional<int64_t> resultWritten;
	int64_t commands = 0;
	int64_t interactions = 0;
	std::optional<int64_t> routeInteractions;
	struct Request { int64_t decision; int64_t command; };
	std::map<int, Request> requests;
	/// How this player is shown the map: one of the eight symmetries of the map's grid. x is mirrored left to right
	/// (EXPLORER_RL_MIRROR_<player>=1, or "x" in EXPLORER_RL_VIEW_<player>), y top to bottom ("y"), and then x and y
	/// swap places ("s", a square map only). Every position the policy is shown passes through shown(), a position it
	/// names is mapped back by actual(), and the engine's own state keeps the true coordinates.
	struct View
	{
		int width = 0; ///< the map's size, set with any symmetry but the identity
		int height = 0;
		bool mirrorX = false;
		bool mirrorY = false;
		bool swap = false;
	};
	View view;
	int3 shown(const int3 & position) const
	{
		const int x = view.mirrorX ? view.width - 1 - position.x : position.x;
		const int y = view.mirrorY ? view.height - 1 - position.y : position.y;
		return view.swap ? int3(y, x, position.z) : int3(x, y, position.z);
	}
	int3 actual(const int3 & position) const
	{
		const int x = view.swap ? position.y : position.x;
		const int y = view.swap ? position.x : position.y;
		return int3(view.mirrorX ? view.width - 1 - x : x, view.mirrorY ? view.height - 1 - y : y, position.z);
	}

	std::string handle(int engineID);
	JsonNode contextJson() const;
	JsonNode record(const char * kind, int day) const;
	void supersede(int day, const char * reason);
};

/// lastObservation for an action's reads through JsonNode's non-const accessors, which can insert members or change
/// a node's type: the first such read since a capture knew the observation records its shape first.
JsonNode & touchObservation(ContextualState & state);
}
