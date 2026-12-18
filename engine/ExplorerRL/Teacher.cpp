#include "StdInc.h"
#include "ExplorerRL.h"
#include "SocketPolicyTransport.h"

#include "../../lib/callback/CCallback.h"
#include "../../lib/mapObjects/CGHeroInstance.h"
#include "../../lib/mapObjects/CGTownInstance.h"
#include "../../lib/mapObjects/army/CStackInstance.h"
#include "../../lib/networkPacks/PacksForServer.h"

#include <algorithm>
#include <cstdlib>

// The army teacher recorder (EXPLORER_RL_TEACHER=1). It sits on the built-in opponent's seat of an evaluation game
// and never acts: CClient::sendRequest hands it each request of that seat before it leaves. For an army request it
// writes one JSON line to $VCMI_EXPERIMENT_DIR/teacher-p<player>.jsonl: the request, and when our action interface
// can make exactly that request in one of the seat's own town windows, the observation our policy would have at each
// step of it in that window, with the action of the step. The observations come from the adapter's own code with the
// recorded seat's callback, so they show that seat's fog of war and nothing else. Everything a step's action names is
// a handle of the same observation. A request it cannot make exactly is written with its reason only.

namespace
{
/// A request our action interface cannot make exactly; written with this reason and never trained on.
struct Unrepresentable : std::runtime_error
{
	using std::runtime_error::runtime_error;
};

JsonNode stepAction(const char * kind, const std::string & subject)
{
	JsonNode result;
	result["kind"].String() = kind;
	result["subject"].String() = subject;
	for(const char * field : {"panel", "selection", "count", "destination"})
		result[field] = JsonNode();
	return result;
}

int environmentFlag(const char * key)
{
	const char * value = std::getenv(key);
	if(!value || !*value || std::string(value) == "0")
		return 0;
	if(std::string(value) != "1")
		throw std::runtime_error(std::string(key) + " must be 0 or 1");
	return 1;
}
}

void ExplorerRL::initArmyTeacher(std::shared_ptr<CCallback> CB)
{
	callback = std::move(CB);
	cbc = callback;
	const auto callbackPlayer = callback->getPlayerID();
	if(!callbackPlayer)
		throw std::runtime_error("The army teacher recorder requires a player-specific callback");
	playerID = *callbackPlayer;
	evidenceActor = "teacher" + std::to_string(playerID.getNum());
	readInterfaceProfile();
	if(!expandedInterface || !armyManagement || !townEconomy)
		throw std::runtime_error("The army teacher recorder writes the expanded adventure interface only");
	callback->waitTillRealize = false;
	human = false;
	teacherMirror = environmentFlag("EXPLORER_RL_TEACHER_MIRROR") == 1;
	const char * directory = std::getenv("VCMI_EXPERIMENT_DIR");
	if(!directory || !*directory)
		throw std::runtime_error("The army teacher recorder needs VCMI_EXPERIMENT_DIR");
	const std::string path = std::string(directory) + "/teacher-p" + std::to_string(playerID.getNum()) + ".jsonl";
	std::lock_guard lock(stateMutex);
	teacherOutput = std::fopen(path.c_str(), "w");
	if(!teacherOutput)
		throw std::runtime_error("Cannot create the army teacher record " + path);
}

void ExplorerRL::beforeRequest(const CPackForServer & request)
{
	// Only the adventure army requests are read; a battle request (BattleAI's thread, no game-state lock) or any other
	// request leaves at once, untouched.
	if(!dynamic_cast<const RecruitCreatures *>(&request) && !dynamic_cast<const ArrangeStacks *>(&request)
		&& !dynamic_cast<const DisbandCreature *>(&request) && !dynamic_cast<const UpgradeCreature *>(&request)
		&& !dynamic_cast<const BulkMoveArmy *>(&request) && !dynamic_cast<const BulkSplitStack *>(&request)
		&& !dynamic_cast<const BulkMergeStacks *>(&request) && !dynamic_cast<const BulkSplitAndRebalanceStack *>(&request))
		return;
	std::lock_guard lock(stateMutex);
	if(!teacherOutput)
		return;
	JsonNode record;
	try
	{
		record = teacherRecord(request);
	}
	catch(...)
	{
		// The recorder never ends the game; what it could not describe is a line of its own.
		record = JsonNode();
		record["representable"].Bool() = false;
		record["reason"].String() = "recorder_failure";
	}
	std::string line;
	if(!explorer_rl_json::appendLine(line, record))
	{
		// A float is left to VCMI's writer, which breaks lines between values (never inside a string).
		line = record.toCompactString();
		line.erase(std::remove_if(line.begin(), line.end(), [](char ch) { return ch == '\n' || ch == '\r' || ch == '\t'; }),
			line.end());
	}
	line += '\n';
	std::fwrite(line.data(), 1, line.size(), teacherOutput);
	std::fflush(teacherOutput);
}

JsonNode ExplorerRL::teacherRecord(const CPackForServer & request)
{
	JsonNode record;
	record["day"].Integer() = callback->getDate(Date::DAY);
	record["player"].Integer() = playerID.getNum();
	record["index"].Integer() = teacherRequests++;
	auto & described = record["request"];
	const auto * recruit = dynamic_cast<const RecruitCreatures *>(&request);
	const auto * arrange = dynamic_cast<const ArrangeStacks *>(&request);
	if(recruit)
	{
		described["kind"].String() = "recruit";
		described["dwelling"].Integer() = recruit->tid.getNum();
		described["destination"].Integer() = recruit->dst.getNum();
		described["creature"].Integer() = recruit->crid.getNum();
		described["amount"].Integer() = recruit->amount;
		described["level"].Integer() = recruit->level;
	}
	else if(arrange)
	{
		described["kind"].String() = arrange->what == 1 ? "swap" : arrange->what == 2 ? "merge" : arrange->what == 3 ? "split" : "arrange";
		described["source"].Integer() = arrange->id1.getNum();
		described["destination"].Integer() = arrange->id2.getNum();
		described["source_slot"].Integer() = arrange->p1.getNum();
		described["destination_slot"].Integer() = arrange->p2.getNum();
		described["value"].Integer() = arrange->val;
	}
	else
		described["kind"].String() = dynamic_cast<const DisbandCreature *>(&request) ? "dismiss"
			: dynamic_cast<const UpgradeCreature *>(&request) ? "upgrade" : "bulk";

	// A fresh window state per request: its handles name only what this record's observations show.
	const auto openTown = [&](const CGTownInstance & town)
	{
		contextState = explorer_rl::ContextualState{};
		if(teacherMirror)
		{
			contextState.view.width = callback->getMapSize().x;
			contextState.view.height = callback->getMapSize().y;
			contextState.view.mirrorX = true;
		}
		contextState.context = "town";
		contextState.otherLevel = false; // a context change shows each hero's own level
		contextState.subject = contextState.handle(town.id.getNum());
		contextState.panel = "overview";
		contextState.selection.clear();
	};
	JsonNode steps;
	steps.Vector();
	const auto step = [&](JsonNode observation, JsonNode action)
	{
		if(!steps.Vector().empty())
		{
			// The map cannot change between the steps of one request: only the first step carries it.
			observation.Struct().erase("tiles");
			observation.Struct().erase("objects");
		}
		JsonNode item;
		item["observation"] = std::move(observation);
		item["action"] = std::move(action);
		steps.Vector().push_back(std::move(item));
	};
	try
	{
		if(recruit)
		{
			const auto * town = dynamic_cast<const CGTownInstance *>(callback->getObj(recruit->tid, false));
			if(!town)
				throw Unrepresentable("recruit_outside_town");
			if(town->getOwner() != playerID)
				throw Unrepresentable("recruit_in_foreign_town");
			const auto * upper = town->getUpperArmy();
			if(!upper || recruit->dst != upper->id)
				throw Unrepresentable(town->getVisitingHero() && recruit->dst == town->getVisitingHero()->id
					? "recruit_into_visiting_hero" : "recruit_other_destination");
			const int level = recruit->level;
			if(level < 0 || level >= static_cast<int>(town->creatures.size()))
				throw Unrepresentable("recruit_level_unknown");
			const auto & pool = town->creatures[level].second;
			const auto found = std::find(pool.begin(), pool.end(), recruit->crid);
			if(found == pool.end())
				throw Unrepresentable("recruit_creature_not_in_dwelling");
			// The panel lists the variants in reverse and shows card zero first (TownEconomy.cpp).
			const auto card = static_cast<size_t>(pool.size() - 1 - std::distance(pool.begin(), found));
			openTown(*town);
			auto overview = teacherObservation();
			const auto dwelling = contextState.economy.dwellingHandle(*town, level);
			auto open = stepAction("open_panel", contextState.subject);
			open["panel"].String() = "recruitment";
			open["selection"].String() = dwelling;
			step(std::move(overview), std::move(open));
			contextState.panel = "recruitment";
			contextState.selection = dwelling;
			contextState.economy.selectedRecruitIndex = 0;
			auto panel = teacherObservation();
			const auto offer = contextState.economy.recruitHandle(*town, level, recruit->crid);
			if(card != 0)
			{
				auto select = stepAction("select_recruit", contextState.subject);
				select["selection"].String() = offer;
				step(std::move(panel), std::move(select));
				contextState.economy.selectedRecruitIndex = card;
				panel = teacherObservation();
			}
			auto buy = stepAction("recruit", contextState.subject);
			buy["selection"].String() = offer;
			buy["count"].Integer() = recruit->amount;
			buy["destination"].String() = contextState.economy.destinationHandle(*town);
			step(std::move(panel), std::move(buy));
			record["category"].String() = "recruit";
		}
		else if(arrange && arrange->what >= 1 && arrange->what <= 3)
		{
			const auto * first = dynamic_cast<const CArmedInstance *>(callback->getObj(arrange->id1, false));
			const auto * second = dynamic_cast<const CArmedInstance *>(callback->getObj(arrange->id2, false));
			if(!first || !second)
				throw Unrepresentable("stack_army_unknown");
			const CGTownInstance * window = nullptr;
			for(const auto * town : callback->getTownsInfo())
			{
				if(town->getOwner() != playerID)
					continue;
				const CArmedInstance * upper = town->getUpperArmy();
				const CArmedInstance * visiting = town->getVisitingHero();
				const auto shown = [&](const CArmedInstance * army) { return army == upper || (visiting && army == visiting); };
				if(shown(first) && shown(second))
				{
					window = town;
					break;
				}
			}
			if(!window)
				throw Unrepresentable("stack_move_outside_town");
			openTown(*window);
			auto overview = teacherObservation();
			const auto slotRef = [&](const CArmedInstance & army, int slot)
			{
				const auto subject = contextState.handle(army.id.getNum());
				for(const auto & row : overview["window"]["armies"].Vector())
					if(row["subject"].String() == subject && slot >= 0 && slot < static_cast<int>(row["slots"].Vector().size()))
						return row["slots"].Vector()[slot]["ref"].String();
				throw Unrepresentable("stack_row_not_displayed");
			};
			const auto source = slotRef(*first, arrange->p1.getNum());
			const auto destination = slotRef(*second, arrange->p2.getNum());
			auto move = stepAction(arrange->what == 1 ? "swap_stacks" : arrange->what == 2 ? "merge_stacks" : "split_stack",
				contextState.subject);
			move["selection"].String() = source;
			move["destination"].String() = destination;
			if(arrange->what == 3)
			{
				// The native split names the destination's total afterwards; our split names what moves.
				const int64_t moved = static_cast<int64_t>(arrange->val) - second->getStackCount(arrange->p2);
				if(moved < 1)
					throw Unrepresentable("split_without_increase");
				move["count"].Integer() = moved;
			}
			step(std::move(overview), std::move(move));
			record["category"].String() = first == second ? "within_army"
				: second == window->getVisitingHero() ? "to_visiting_hero" : "to_garrison";
		}
		else
			throw Unrepresentable(std::string("not_in_interface_") + described["kind"].String());
		record["representable"].Bool() = true;
		record["steps"] = std::move(steps);
	}
	catch(const Unrepresentable & reason)
	{
		record["representable"].Bool() = false;
		record["reason"].String() = reason.what();
	}
	catch(const std::exception & error)
	{
		// An observation the adapter refuses (an unsupported interaction) is no example either.
		record["representable"].Bool() = false;
		record["reason"].String() = std::string("observation_refused: ") + error.what();
	}
	contextState = explorer_rl::ContextualState{};
	return record;
}
