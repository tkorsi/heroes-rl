/*
 * MapGenMain.cpp, part of the Heroes experiment's VCMI tools
 *
 * License: GNU General Public License v2.0 or later
 *
 */
// vcmimapgen writes one map made by VCMI's own random map generator (lib/rmg) to a .vmap file, the way the map
// editor's "Generate random map" does, from a seed and options given on the command line. It starts no game.
//
//   vcmimapgen --seed N --out map.vmap [--size 36] [--levels 1] [--players 2] [--template ID] [--faction castle|random]
//              [--water none|normal|islands|random] [--monsters weak|normal|strong|random]
//              [--ban-categories bonus,dwelling,...] [--ban-objects seerHut,...] [--town-factions castle,...]
//              [--report report.json]
//   vcmimapgen --list-templates [same options]
//
// The generator fills its zones one job at a time in a fixed order (its single-thread mode) rather than on a thread
// pool, so the same seed and options always give the same map. Every player gets a main town of --faction.
// --ban-categories and --ban-objects (comma-separated, with --template) add the template format's own
// "customObjects" bans to every zone: the generator's treasure pool then leaves out those categories (bonus,
// dwelling, creatureBank, resource, resourceGenerator, spellScroll, randomArtifact, pandorasBox, questArtifact,
// seerHut, other) and object types. They do not reach what the generator places outside that pool: towns, mines,
// guards, and the monolith pairs it uses for connections it cannot lay as passages. --town-factions (with --template)
// sets every zone's allowed town types, the template format's "townTypes", so neutral towns are of those factions too.
#include "StdInc.h"

#include "../lib/CConsoleHandler.h"
#include "../lib/GameLibrary.h"
#include "../lib/VCMIDirs.h"
#include "../lib/callback/EditorCallback.h"
#include "../lib/json/JsonNode.h"
#include "../lib/filesystem/ResourcePath.h"
#include "../lib/logging/CBasicLogConfigurator.h"
#include "../lib/entities/faction/CFaction.h"
#include "../lib/mapObjects/CGTownInstance.h"
#include "../lib/mapping/CMap.h"
#include "../lib/mapping/CMapService.h"
#include "../lib/modding/IdentifierStorage.h"
#include "../lib/rmg/CMapGenOptions.h"
#include "../lib/rmg/CMapGenerator.h"
#include "../lib/rmg/CRmgTemplate.h"
#include "../lib/rmg/CRmgTemplateStorage.h"
#include "../lib/rmg/ObjectConfig.h"
#include "../lib/serializer/JsonDeserializer.h"

#include <fstream>
#include <iostream>
#include <sstream>

namespace
{
const CRmgTemplate * findTemplate(const std::string & name)
{
	for(const auto * candidate : LIBRARY->tplh->getTemplates())
		if(candidate->getId() == name || candidate->getName() == name)
			return candidate;
	return nullptr;
}

// VCMI ships Ring outside the default template pool. Its file combines
// all eight start slots. Ring for two players only uses the first pair
// of start zones and their two shared treasure zones.
std::unique_ptr<CRmgTemplate> ringDuel()
{
	const JsonNode definitions(JsonPath::builtin("config/rmg/heroes3unused/ring.json"));
	JsonNode data = definitions["Ring"];
	auto & zones = data["zones"].Struct();
	auto & connections = data["connections"].Vector();
	std::erase_if(zones, [](const auto & zone) { return std::stoi(zone.first) > 4; });
	std::erase_if(connections, [&](const JsonNode & link)
	{
		return !zones.count(link["a"].String()) || !zones.count(link["b"].String());
	});
	if(zones.size() != 4 || connections.size() != 5)
		throw std::runtime_error("Unexpected two-player Ring topology");

	data["minSize"].String() = "l";
	data["maxSize"].String() = "l";
	data["players"].String() = "2";
	data.setModScope("vcmi");
	auto result = std::make_unique<CRmgTemplate>();
	JsonDeserializer reader(nullptr, data);
	result->setId("heroes:Ring");
	result->serializeJson(reader);
	result->setName("Ring");
	result->validate();
	result->afterLoad();
	return result;
}

EWaterContent::EWaterContent water(const std::string & value)
{
	static const std::map<std::string, EWaterContent::EWaterContent> names = {
		{"random", EWaterContent::RANDOM}, {"none", EWaterContent::NONE}, {"normal", EWaterContent::NORMAL},
		{"islands", EWaterContent::ISLANDS}};
	if(!names.count(value))
		throw std::runtime_error("Unknown --water " + value);
	return names.at(value);
}

EMonsterStrength::EMonsterStrength monsters(const std::string & value)
{
	static const std::map<std::string, EMonsterStrength::EMonsterStrength> names = {
		{"random", EMonsterStrength::RANDOM}, {"weak", EMonsterStrength::GLOBAL_WEAK},
		{"normal", EMonsterStrength::GLOBAL_NORMAL}, {"strong", EMonsterStrength::GLOBAL_STRONG}};
	if(!names.count(value))
		throw std::runtime_error("Unknown --monsters " + value);
	return names.at(value);
}

JsonNode position(const int3 & tile)
{
	JsonNode node;
	for(int value : {tile.x, tile.y, tile.z})
		node.Vector().emplace_back(static_cast<si64>(value));
	return node;
}

std::vector<std::string> items(const std::string & list)
{
	std::vector<std::string> result;
	std::string item;
	std::istringstream stream(list);
	while(std::getline(stream, item, ','))
		if(!item.empty())
			result.push_back(item);
	return result;
}

/// Adds the bans to every zone of the chosen template, as a template's "customObjects" would. A zone that already
/// has custom objects of its own is refused rather than merged.
JsonNode banObjects(const CRmgTemplate & chosen, const std::string & categories, const std::string & objects)
{
	JsonNode config;
	config["bannedCategories"].Vector();
	for(const auto & name : items(categories))
		config["bannedCategories"].Vector().emplace_back(name);
	config["bannedObjects"].Struct();
	for(const auto & name : items(objects))
		config["bannedObjects"][name].Bool() = true;
	ObjectConfig bans;
	JsonDeserializer handler(nullptr, config);
	bans.serializeJson(handler);
	if(bans.getBannedObjectCategories().size() != config["bannedCategories"].Vector().size())
		throw std::runtime_error("Unknown object category in --ban-categories " + categories);
	if(items(objects).size() && bans.getBannedObjects().empty())
		throw std::runtime_error("No object type of --ban-objects " + objects + " is known");
	for(const auto & [id, zone] : chosen.getZones())
	{
		const auto existing = zone->getCustomObjects();
		if(!existing.getBannedObjects().empty() || !existing.getBannedObjectCategories().empty()
			|| !existing.getConfiguredObjects().empty() || !existing.getRequiredObjects().empty())
			throw std::runtime_error("Zone " + std::to_string(id) + " of the template has custom objects already");
		zone->setCustomObjects(bans);
	}
	return config;
}

/// Sets the allowed town types of every zone of the chosen template, as a template's "townTypes" would.
JsonNode restrictTowns(const CRmgTemplate & chosen, const std::string & factions)
{
	std::set<FactionID> allowed;
	JsonNode names;
	for(auto name : items(factions))
	{
		if(name.rfind("core:", 0) == 0)
			name = name.substr(5);
		const auto faction = LIBRARY->identifiers()->getIdentifier("core", "faction", name);
		if(!faction)
			throw std::runtime_error("Unknown faction in --town-factions " + factions);
		allowed.insert(FactionID(*faction));
		names.Vector().emplace_back(name);
	}
	if(allowed.empty())
		throw std::runtime_error("--town-factions names no faction");
	for(const auto & [id, zone] : chosen.getZones())
		zone->setTownTypes(allowed);
	return names;
}

int usage()
{
	std::cerr << "Usage: vcmimapgen --seed N --out map.vmap [--size 36] [--levels 1] [--players 2] [--template ID]\n"
		"                  [--faction castle|random] [--water none|normal|islands|random]\n"
		"                  [--monsters weak|normal|strong|random] [--ban-categories LIST] [--ban-objects LIST]\n"
		"                  [--town-factions LIST] [--report report.json]\n"
		"       vcmimapgen --list-templates [the same options]\n";
	return 2;
}
}

int main(int argc, const char * argv[])
{
	std::map<std::string, std::string> options = {{"size", "36"}, {"levels", "1"}, {"players", "2"},
		{"faction", "castle"}, {"water", "none"}, {"monsters", "normal"}};
	bool list = false;
	for(int i = 1; i < argc; ++i)
	{
		const std::string argument = argv[i];
		if(argument == "--list-templates")
			list = true;
		else if(argument.rfind("--", 0) == 0 && i + 1 < argc)
			options[argument.substr(2)] = argv[++i];
		else
			return usage();
	}
	if(!list && (!options.count("seed") || !options.count("out")))
		return usage();

	CConsoleHandler console;
	CBasicLogConfigurator logConfigurator(VCMIDirs::get().userLogsPath() / "VCMI_MapGen_log.txt", &console);
	logConfigurator.configureDefault();
	int status = 1;
	try
	{
		LIBRARY = new GameLibrary;
		LIBRARY->initializeFilesystem(false);
		logConfigurator.configure();
		LIBRARY->initializeLibrary();

		const int size = std::stoi(options.at("size"));
		const int levels = std::stoi(options.at("levels"));
		const int players = std::stoi(options.at("players"));
		std::string factionName = options.at("faction");
		if(factionName.rfind("core:", 0) == 0)
			factionName = factionName.substr(5);
		// "random" leaves each player's town to the generator, as a game's random-map setup does.
		const bool randomFaction = factionName == "random";
		const auto faction = randomFaction ? std::optional<si32>()
			: LIBRARY->identifiers()->getIdentifier("core", "faction", factionName);
		if(!randomFaction && !faction)
			throw std::runtime_error("Unknown --faction " + options.at("faction"));

		std::unique_ptr<CRmgTemplate> ring;
		if(options.count("template") && options.at("template") == "heroes:Ring")
		{
			if(size != 108 || levels != 1 || players != 2)
				throw std::runtime_error("heroes:Ring requires --size 108 --levels 1 --players 2");
			ring = ringDuel();
		}
		CMapGenOptions mapOptions;
		mapOptions.setWidth(size);
		mapOptions.setHeight(size);
		mapOptions.setLevels(levels);
		mapOptions.setHumanOrCpuPlayerCount(players);
		mapOptions.setCompOnlyPlayerCount(0);
		mapOptions.setWaterContent(water(options.at("water")));
		mapOptions.setMonsterStrength(monsters(options.at("monsters")));
		if(options.count("template"))
		{
			const auto * chosen = ring ? ring.get() : findTemplate(options.at("template"));
			if(!chosen)
				throw std::runtime_error("No template " + options.at("template"));
			mapOptions.setMapTemplate(chosen);
			if(mapOptions.getWidth() != size || mapOptions.getHeight() != size || mapOptions.getLevels() != levels
				|| mapOptions.getHumanOrCpuPlayerCount() != players || mapOptions.getCompOnlyPlayerCount() != 0)
				throw std::runtime_error("Template " + options.at("template") + " does not allow these options");
		}
		if(!randomFaction)
			for(const auto & player : mapOptions.getPlayersSettings())
				mapOptions.setStartingTownForPlayer(player.first, FactionID(*faction));
		JsonNode bans;
		JsonNode townFactions;
		if(options.count("town-factions"))
		{
			if(!options.count("template"))
				throw std::runtime_error("--town-factions needs --template");
			townFactions = restrictTowns(*mapOptions.getMapTemplate(), options.at("town-factions"));
		}
		if(options.count("ban-categories") || options.count("ban-objects"))
		{
			if(!options.count("template"))
				throw std::runtime_error("--ban-categories and --ban-objects need --template");
			bans = banObjects(*mapOptions.getMapTemplate(), options.count("ban-categories") ? options.at("ban-categories") : "",
				options.count("ban-objects") ? options.at("ban-objects") : "");
		}

		if(list)
		{
			for(const auto * candidate : mapOptions.getPossibleTemplates())
				std::cout << candidate->getId() << "\t" << candidate->getName() << "\n";
			status = 0;
		}
		else
		{
			const int seed = std::stoi(options.at("seed"));
			EditorCallback callback(nullptr);
			CMapGenerator generator(mapOptions, &callback, seed);
			// The configuration comes from config/randomMap.json, where singleThread is false. Its thread pool fills
			// zones in an order that depends on timing; the single-thread queue's order depends on the seed alone.
			const_cast<CMapGenerator::Config &>(generator.getConfig()).singleThread = true;
			auto map = generator.generate();
			callback.setMap(map.get());
			CMapService().saveMap(map, options.at("out"));

			JsonNode report;
			report["schema"].String() = "heroes-random-map-v1";
			report["seed"].Integer() = seed;
			report["out"].String() = options.at("out");
			report["template"].String() = generator.getMapGenOptions().getMapTemplate()->getId();
			report["size"].Integer() = size;
			report["levels"].Integer() = levels;
			report["players"].Integer() = players;
			report["faction"].String() = factionName;
			report["water"].String() = options.at("water");
			report["monsters"].String() = options.at("monsters");
			report["single_thread"].Bool() = true;
			report["zone_bans"] = bans;
			report["town_factions"] = townFactions;
			report["objects"].Integer() = static_cast<si64>(map->objects.size());
			for(size_t index = 0; index < map->players.size(); ++index)
			{
				const auto & info = map->players[index];
				if(!info.canHumanPlay && !info.canComputerPlay)
					continue;
				JsonNode player;
				player["color"].Integer() = static_cast<si64>(index);
				player["has_main_town"].Bool() = info.hasMainTown;
				player["main_town"] = position(info.posOfMainTown);
				player["can_human_play"].Bool() = info.canHumanPlay;
				player["can_computer_play"].Bool() = info.canComputerPlay;
				report["player_info"].Vector().push_back(player);
			}
			for(const auto & id : map->getAllTowns())
			{
				const auto * town = dynamic_cast<const CGTownInstance *>(map->getObject(id));
				if(!town)
					continue;
				JsonNode entry;
				entry["faction"].String() = town->getFaction()->getJsonKey();
				entry["owner"].Integer() = town->getOwner().getNum();
				entry["position"] = position(town->anchorPos());
				report["towns"].Vector().push_back(entry);
			}
			report["map_levels"].Integer() = map->levels();
			const auto line = report.toCompactString();
			std::cout << line << "\n";
			if(options.count("report"))
				std::ofstream(options.at("report")) << report.toString() << "\n";
			status = 0;
		}
	}
	catch(const std::exception & error)
	{
		std::cerr << "vcmimapgen: " << error.what() << "\n";
		status = 3;
	}
	logConfigurator.deconfigure();
	return status;
}
