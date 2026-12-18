#include "StdInc.h"
#include "Dialog.h"

#include "../../lib/CCreatureHandler.h"
#include "../../lib/GameLibrary.h"
#include "../../lib/mapObjectConstructors/AObjectTypeHandler.h"
#include "../../lib/mapObjectConstructors/CObjectClassesHandler.h"
#include "../../lib/texts/TextIdentifier.h"

#include <array>
#include <limits>
#include <regex>
#include <type_traits>

namespace explorer_rl
{
namespace
{
[[noreturn]] void unsupported()
{
	throw UnsupportedDialog("Unsupported adventure dialog template or payload");
}

// Pinned MetaString serialization. Read every pool without localization or
// flattening local-family/index pairs, and reject all unused pool entries.
enum Operation { APPEND_RAW, APPEND_LOCAL, APPEND_TEXT, APPEND_NUMBER,
	REPLACE_RAW, REPLACE_LOCAL, REPLACE_TEXT, REPLACE_NUMBER, REPLACE_POSITIVE, NEWLINE };
struct Token { int operation; std::string text; int64_t number = 0; };
struct Pools
{
	int field = 0;
	std::vector<std::string> raw, ids;
	std::vector<std::pair<EMetaText, ui32>> local;
	std::vector<int> messages;
	std::vector<int64_t> numbers;
	template<typename Values> Pools & operator&(Values & values)
	{
		if(values.size() > 8) unsupported();
		if constexpr(std::is_same_v<Values, std::vector<std::string>>)
		{
			if(field == 0) raw = values;
			else if(field == 2) ids = values;
			else unsupported();
		}
		else if constexpr(std::is_same_v<Values, std::vector<std::pair<EMetaText, ui32>>>)
		{
			if(field != 1) unsupported();
			local = values;
		}
		else if constexpr(std::is_same_v<Values, std::vector<int64_t>>)
		{
			if(field != 4) unsupported();
			numbers = values;
		}
		else
		{
			static_assert(std::is_enum_v<typename Values::value_type>);
			if(field != 3) unsupported();
			for(const auto operation : values) messages.push_back(static_cast<int>(operation));
		}
		++field;
		return *this;
	}
};
template<typename T> const T & take(const std::vector<T> & values, size_t & index)
{
	if(index >= values.size()) unsupported();
	return values[index++];
}
/// CGObjectInstance::getObjectName backwards: the name text ID of the one object type whose displayed name is name
/// (a subtype's own name, else its class's), or empty when none or several types display it.
std::string objectNameID(const std::string & name)
{
	static const auto names = []
	{
		std::map<std::string, std::set<std::string>> found;
		if(!LIBRARY || !LIBRARY->objtypeh)
			return found;
		const auto & handler = *LIBRARY->objtypeh;
		for(const auto type : handler.knownObjects())
			for(const auto subtype : handler.knownSubObjects(type))
			{
				const auto object = handler.getHandlerFor(type, subtype);
				if(object && object->hasNameTextID())
					found[object->getNameTranslated()].insert(object->getNameTextID());
				else
				{
					const auto key = handler.getJsonKey(type);
					const auto colon = key.find(':');
					if(colon == std::string::npos)
						continue;
					found[handler.getObjectName(type, subtype)].insert(
						TextIdentifier("object", key.substr(0, colon), key.substr(colon + 1), "name").get());
				}
			}
		return found;
	}();
	const auto entry = names.find(name);
	return entry != names.end() && entry->second.size() == 1 ? *entry->second.begin() : std::string();
}
/// rawNames (native-commands-v1): a raw replacement is read only as an object type's displayed name, which a creature
/// bank's prompt substitutes (CRewardableObject::initializeGuards), and becomes that name's text ID.
std::vector<Token> read(const MetaString & text, bool rawNames = false)
{
	Pools pools;
	auto copy = text;
	copy.serialize(pools);
	if(pools.field != 5 || (!pools.raw.empty() && !rawNames)) unsupported();
	size_t local = 0, ids = 0, numbers = 0, raw = 0;
	std::vector<Token> tokens;
	for(const auto operation : pools.messages)
	{
		Token token{operation, {}};
		if(operation == APPEND_LOCAL || operation == REPLACE_LOCAL)
		{
			// Adventure-object templates; native-commands-v1 also reads a general-text template and an array-text
			// substitution (the guarded dwelling's quantity word). normalizeDialog refuses the latter two without it.
			const auto & pair = take(pools.local, local);
			if(operation == APPEND_LOCAL && pair.first == EMetaText::ADVOB_TXT)
				token.text = "core.advevent." + std::to_string(pair.second);
			else if(operation == APPEND_LOCAL && pair.first == EMetaText::GENERAL_TXT)
				token.text = "core.genrltxt." + std::to_string(pair.second);
			else if(operation == REPLACE_LOCAL && pair.first == EMetaText::ARRAY_TXT)
				token.text = "core.arraytxt." + std::to_string(pair.second);
			else unsupported();
		}
		else if(operation == REPLACE_TEXT || operation == APPEND_TEXT)
		{
			// Both take the next text ID in message order (MetaString::toString).
			token.text = take(pools.ids, ids);
			if(token.text.size() > 128) unsupported();
		}
		else if(operation == REPLACE_NUMBER) token.number = take(pools.numbers, numbers);
		else if(operation == REPLACE_RAW && rawNames)
		{
			token.text = objectNameID(take(pools.raw, raw));
			if(token.text.empty()) unsupported();
			token.operation = REPLACE_TEXT;
		}
		else unsupported();
		tokens.push_back(std::move(token));
	}
	if(local != pools.local.size() || ids != pools.ids.size() || numbers != pools.numbers.size() || raw != pools.raw.size())
		unsupported();
	return tokens;
}
bool templateID(const Token & token, int index)
{
	return token.operation == APPEND_LOCAL && token.text == "core.advevent." + std::to_string(index);
}
/// A template appended either as an adventure-object local string or by its text ID: the same delivered text.
bool appendedText(const Token & token, const std::string & id)
{
	return (token.operation == APPEND_LOCAL || token.operation == APPEND_TEXT) && token.text == id;
}
bool dwellingName(const Token & token)
{
	static const std::regex name("mapObject\\.[a-z][a-z0-9_]*(\\.[A-Za-z][A-Za-z0-9_]{0,63}){1,4}\\.name");
	return token.operation == REPLACE_TEXT && std::regex_match(token.text, name);
}
bool creatureName(const Token & token, bool pluralOnly = false)
{
	static const std::regex any("creatures\\.[a-z][a-z0-9_]*(\\.[a-z][a-z0-9_]*){0,3}\\.[A-Za-z0-9][A-Za-z0-9_]{0,63}\\.name\\.(singular|plural)");
	static const std::regex plural("creatures\\.[a-z][a-z0-9_]*(\\.[a-z][a-z0-9_]*){0,3}\\.[A-Za-z0-9][A-Za-z0-9_]{0,63}\\.name\\.plural");
	return token.operation == REPLACE_TEXT && std::regex_match(token.text, pluralOnly ? plural : any);
}
bool gold(const Component & component)
{
	return component.type == ComponentType::RESOURCE && component.subType == ComponentSubType(GameResID(GameResID::GOLD))
		&& component.value && *component.value > 0;
}
bool primary(const Component & component, int skill, int amount)
{
	return component.type == ComponentType::PRIM_SKILL && component.subType == ComponentSubType(PrimarySkill(skill))
		&& component.value && *component.value == amount;
}
/// A creature shown with its count (the native window prints "count name"), of a static core definition.
bool creature(const Component & component)
{
	if(component.type != ComponentType::CREATURE || !component.value || *component.value < 1 || !LIBRARY)
		return false;
	const auto id = component.subType.as<CreatureID>();
	if(component.subType != ComponentSubType(id) || id.getNum() < 0 || static_cast<size_t>(id.getNum()) >= LIBRARY->creh->size())
		return false;
	// A static definition of the base game or a mod (its scope up to four parts, as text IDs use).
	static const std::regex scoped("[a-z][a-z0-9_]*(\\.[a-z][a-z0-9_]*){0,3}:[A-Za-z][A-Za-z0-9_]{0,63}");
	return std::regex_match(LIBRARY->creh->getById(id)->getJsonKey(), scoped);
}
JsonNode componentJSON(const Component & component)
{
	JsonNode result;
	for(const char * key : {"resource", "amount", "skill"}) result[key] = JsonNode();
	result["amount"].Integer() = *component.value;
	if(component.type == ComponentType::LEVEL) result["kind"].String() = "level";
	else if(component.type == ComponentType::RESOURCE && *component.value < 0)
	{
		// A price the window shows as a negative amount: its resource and the amount paid.
		result["kind"].String() = "resource_cost";
		result["resource"].String() = component.subType == ComponentSubType(GameResID(GameResID::GEMS)) ? "gems" : "gold";
		result["amount"].Integer() = -*component.value;
	}
	else if(component.type == ComponentType::CREATURE)
	{
		// content_id is written for creatures only, so the other components' payloads stay as they were.
		result["kind"].String() = "creature";
		result["content_id"].String() = LIBRARY->creh->getById(component.subType.as<CreatureID>())->getJsonKey();
	}
	else if(component.type == ComponentType::RESOURCE)
	{
		result["kind"].String() = "resource";
		result["resource"].String() = "gold";
	}
	else if(component.type == ComponentType::EXPERIENCE) result["kind"].String() = "experience";
	else
	{
		static const std::array<const char *, 4> names{"attack", "defence", "spellpower", "knowledge"};
		result["kind"].String() = "primary_skill";
		result["skill"].String() = names.at(component.subType.as<PrimarySkill>().getNum());
	}
	return result;
}
}

NormalizedDialog normalizeDialog(const MetaString & text, const std::vector<Component> & components,
	bool selection, bool cancel, bool nativeCommands)
{
	const auto tokens = read(text, nativeCommands);
	if(tokens.empty() || components.size() > 4) unsupported();
	// Only a creature bank's prompt lists more than two components (its guards, one per creature).
	const bool guards = std::all_of(components.begin(), components.end(), creature);
	if(!nativeCommands && std::any_of(tokens.begin(), tokens.end(), [](const Token & token)
		{
			return token.operation == APPEND_TEXT || token.operation == REPLACE_LOCAL
				|| (token.operation == APPEND_LOCAL && token.text.rfind("core.advevent.", 0) != 0);
		}))
		unsupported(); // the base v8 interface reads adventure-object local strings only
	std::string family;
	// A creature bank's prompt (CRewardableObject::onHeroVisit): its template, appended as an adventure-object string
	// or by text ID, the bank's displayed name, and its guards with their counts when shown (showGuardsComposition).
	static const std::regex bankPrompt("core\\.advevent\\.(32|41|47|119|122)"
		"|mapObject\\.hota\\.mapobjects\\.creatureBank\\.[A-Za-z][A-Za-z0-9_]{0,63}\\.onGuarded");
	static const std::regex objectName("(mapObject\\.[a-z][a-z0-9_]*(\\.[A-Za-z][A-Za-z0-9_]{0,63}){1,4}"
		"|object\\.[a-z][a-z0-9_]*\\.[A-Za-z][A-Za-z0-9_]{0,63})\\.name");
	if(nativeCommands && !selection && cancel && guards && tokens.size() == 2
		&& (tokens[0].operation == APPEND_LOCAL || tokens[0].operation == APPEND_TEXT) && std::regex_match(tokens[0].text, bankPrompt)
		&& tokens[1].operation == REPLACE_TEXT && std::regex_match(tokens[1].text, objectName))
		family = "creature_bank";
	// The Tree of Knowledge (advevent 148 free, 149 for 2000 gold, 151 for 10 gems): its name, one level, its price.
	const auto level = [](const Component & component)
	{
		return component.type == ComponentType::LEVEL && component.subType == ComponentSubType() && component.value
			&& *component.value == 1;
	};
	const auto price = [](const Component & component, GameResID resource, int amount)
	{
		return component.type == ComponentType::RESOURCE && component.subType == ComponentSubType(resource) && component.value
			&& *component.value == -amount;
	};
	if(nativeCommands && !selection && cancel && tokens.size() == 2 && tokens[0].operation == APPEND_LOCAL
		&& tokens[1].operation == REPLACE_TEXT && std::regex_match(tokens[1].text, objectName) && !components.empty()
		&& level(components[0])
		&& ((templateID(tokens[0], 148) && components.size() == 1)
			|| (templateID(tokens[0], 149) && components.size() == 2 && price(components[1], GameResID(GameResID::GOLD), 2000))
			|| (templateID(tokens[0], 151) && components.size() == 2 && price(components[1], GameResID(GameResID::GEMS), 10))))
		family = "tree_of_knowledge";
	if(family.empty() && components.size() > 2) unsupported();
	if(std::any_of(components.begin(), components.end(), creature) && family.empty()) unsupported();
	if(nativeCommands && !selection && cancel && components.empty())
	{
		// {dwelling}\n\nWould you like to recruit {creatures}?, appended by text ID or as advevent 35.
		if(tokens.size() == 3 && appendedText(tokens[0], "core.advevent.35") && dwellingName(tokens[1])
			&& creatureName(tokens[2], true))
			family = "dwelling_recruit";
		if(tokens.size() == 1 && appendedText(tokens[0], "core.advevent.14"))
			family = "pandora_box";
		if(tokens.size() == 1 && appendedText(tokens[0], "core.advevent.157"))
			family = "war_machine_factory";
		// CGDwelling: Much to your dismay, the {dwelling} is guarded by {quantity word} {creatures}. Fight?
		static const std::regex quantity("core\\.arraytxt\\.(173|176|179|182|185|188|191|194|197)");
		if(tokens.size() == 4 && tokens[0].operation == APPEND_LOCAL && tokens[0].text == "core.genrltxt.421"
			&& dwellingName(tokens[1]) && tokens[2].operation == REPLACE_LOCAL && std::regex_match(tokens[2].text, quantity)
			&& creatureName(tokens[3]))
			family = "dwelling_guarded";
	}
	if(nativeCommands && selection && cancel && tokens.size() == 1 && components.size() == 2
		&& tokens[0].operation == APPEND_TEXT && tokens[0].text == "mapObject.core.arena.arena.onSelect"
		&& primary(components[0], 0, 2) && primary(components[1], 1, 2))
		family = "arena_choice";
	if(nativeCommands && selection && cancel && tokens.size() == 1 && components.size() == 2
		&& tokens[0].operation == APPEND_TEXT
		&& tokens[0].text == "mapObject.hota.mapobjects.colosseumOfTheMagi.colosseumOfTheMagi.onSelect"
		&& primary(components[0], 2, 2) && primary(components[1], 3, 2))
		family = "colosseum";
	if(!selection && cancel)
	{
		if(tokens.size() == 1 && components.empty() && (templateID(tokens[0], 84) || templateID(tokens[0], 187)))
			family = "guarded_mine";
		if(tokens.size() == 2 && components.empty() && creatureName(tokens[1]))
		{
			if(templateID(tokens[0], 86)) family = "neutral_free_join";
			if(templateID(tokens[0], 91)) family = "neutral_flee";
		}
		if(tokens.size() == 4 && templateID(tokens[0], 90) && tokens[1].operation == REPLACE_NUMBER
			&& tokens[1].number > 0 && tokens[1].number <= std::numeric_limits<int32_t>::max()
			&& tokens[2].operation == REPLACE_NUMBER && creatureName(tokens[3], true)
			&& components.size() == 1 && gold(components[0]) && tokens[2].number == *components[0].value)
			family = "neutral_paid_join";
	}
	if(selection && tokens.size() == 1 && components.size() == 2)
	{
		if(!cancel && templateID(tokens[0], 146) && gold(components[0])
			&& components[1].type == ComponentType::EXPERIENCE && components[1].subType == ComponentSubType()
			&& components[1].value && *components[1].value > 0) family = "chest";
		if(!cancel && templateID(tokens[0], 0) && primary(components[0], 0, 2) && primary(components[1], 1, 2)) family = "arena";
		if(cancel && templateID(tokens[0], 71) && primary(components[0], 2, 1) && primary(components[1], 3, 1)) family = "school_magic";
		if(cancel && templateID(tokens[0], 158) && primary(components[0], 0, 1) && primary(components[1], 1, 1)) family = "school_war";
	}
	if(family.empty()) unsupported();
	NormalizedDialog result;
	auto & panel = result.panel;
	panel["family"].String() = family;
	panel["selection"].Bool() = selection;
	panel["cancel"].Bool() = cancel;
	for(const auto & token : tokens)
	{
		JsonNode value;
		for(const char * key : {"text_id", "number", "owner"}) value[key] = JsonNode();
		value["op"].String() = token.operation == APPEND_LOCAL || token.operation == APPEND_TEXT ? "append_text"
			: token.operation == REPLACE_TEXT || token.operation == REPLACE_LOCAL ? "replace_text" : "replace_number";
		if(token.operation == REPLACE_NUMBER) value["number"].Integer() = token.number;
		else value["text_id"].String() = token.text;
		panel["text"].Vector().push_back(std::move(value));
	}
	panel["components"].Vector();
	for(const auto & component : components) panel["components"].Vector().push_back(componentJSON(component));
	const auto choice = [&](const char * kind, int index, int reply)
	{
		JsonNode value;
		value["kind"].String() = kind;
		value["component_index"] = index < 0 ? JsonNode() : JsonNode(index);
		panel["choices"].Vector().push_back(std::move(value));
		result.replies.push_back(reply);
	};
	if(selection)
	{
		for(size_t i = 0; i < components.size(); ++i) choice("select_component", i, i + 1);
		if(cancel) choice("cancel", -1, 0);
	}
	else
	{
		choice(family == "neutral_flee" ? "pursue" : "accept", -1, 1);
		choice(family == "neutral_flee" ? "let_flee" : "decline", -1, 0);
	}
	return result;
}
}
