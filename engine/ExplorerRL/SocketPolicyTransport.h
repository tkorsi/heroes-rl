#pragma once
#include "../../nativesession/PolicyTransport.h"
/// Legacy loopback TCP backend. OS-specific descriptors stay behind the seam.
std::shared_ptr<native_session::PolicyTransport> makeSocketPolicyTransport(int port, int timeoutSeconds);
/// The same backend over a local (Unix) stream socket at ``path``: no TCP processing on either side.
std::shared_ptr<native_session::PolicyTransport> makeLocalSocketPolicyTransport(const std::string & path, int timeoutSeconds);

/// The policy of a hosted game, in the engine's own process: in place of a socket, two functions of the host.
/// ``deliver`` is given a message as the line the socket would carry, without its newline. ``decide`` writes the
/// answer line to the open decision, without a newline, into ``answer`` (``capacity`` bytes) and its length into
/// ``size``. Either returns nonzero once the policy takes and answers nothing more; the engine's call then waits
/// for close() as it would on a socket whose peer stays silent, and ends as a disconnected socket ends it.
/// Between working its answer out and giving it, ``decide`` asks ``hold(holder, 0)`` whether the answer must be
/// held; if that is nonzero it calls ``hold(holder, 1)``, holding nothing that the engine's threads need, and the
/// engine returns from it when the answer may be given: when nothing a seat asked of the server is still being
/// done, or the game has ended. An answer over a socket takes that long to come; one worked out in the engine's
/// own process would otherwise come before the end of the game it follows.
/// Typed parts of a message for a seat in this process (a table of "HEROES03"). A view may name the list of the
/// player's own armies by its number ("own_armies": N) instead of holding their JSON; while the message is
/// delivered the seat asks ``source`` for a list it has not read. A list's contents never change, and its number
/// is never given to other contents in the process. The fields are those of contract.OwnArmyStack and OwnArmy.
struct HeroesOwnStack
{
	int64_t slot, creature, count, attack, defense, damage_min, damage_max, health, speed, shots, casts, morale, luck;
	uint8_t shooter, flying, undead;
	const char * name_text_id;
	size_t name_size;
};
struct HeroesOwnArmy
{
	const char * subject;
	size_t subject_size;
	const char * role;
	size_t role_size;
	const HeroesOwnStack * stacks;
	size_t count;
};
struct HeroesArmyList
{
	uint64_t number;
	const HeroesOwnArmy * armies;
	size_t count;
};
/// A table of "HEROES04" also reads the rows of the open army window as typed data: a view's window may name the
/// list of its rows by its number ("armies": N) instead of holding their JSON. The fields are those of
/// contract.ArmyView and ArmySlot; a slot without a creature has ``has_creature`` 0, and its creature is None.
struct HeroesArmySlot
{
	const char * ref;
	size_t ref_size;
	int64_t slot, creature, count;
	uint8_t has_creature;
};
struct HeroesArmyRow
{
	const char * ref;
	size_t ref_size;
	const char * role;
	size_t role_size;
	const char * subject;
	size_t subject_size;
	uint8_t requires_nonempty;
	const HeroesArmySlot * slots;
	size_t count;
};
struct HeroesRowList
{
	uint64_t number;
	const HeroesArmyRow * rows;
	size_t count;
};
struct HeroesTypedSource
{
	void * context;
	const HeroesArmyList * (*armies)(void * context, uint64_t number); ///< null for a list it no longer holds
	const HeroesRowList * (*rows)(void * context, uint64_t number); ///< read by a table of HEROES04 only; the same
};

struct HeroesPolicyCallbacks
{
	uint64_t magic; ///< HEROES_POLICY_CALLBACKS_MAGIC or ..._TYPED_MAGIC: the table is what the address was said to be
	void * context;
	int (*deliver)(void * context, const char * data, size_t size);
	int (*decide)(void * context, char * answer, size_t capacity, size_t * size, int (*hold)(void * holder, int wait), void * holder);
	/// Only in a table of HEROES_POLICY_CALLBACKS_TYPED_MAGIC: ``deliver`` for a message that may name typed parts.
	int (*deliverTyped)(void * context, const char * data, size_t size, const HeroesTypedSource * source);
};
constexpr uint64_t HEROES_POLICY_CALLBACKS_MAGIC = 0x4845524f45533032ULL; // "HEROES02"
constexpr uint64_t HEROES_POLICY_CALLBACKS_TYPED_MAGIC = 0x4845524f45533033ULL; // "HEROES03": with deliverTyped
constexpr uint64_t HEROES_POLICY_CALLBACKS_ROWS_MAGIC = 0x4845524f45533034ULL; // "HEROES04": and typed window rows
/// Whether the table at ``table`` reads typed parts (a table of HEROES03 or HEROES04).
bool callbackTableTyped(const HeroesPolicyCallbacks * table);
/// Whether it also reads typed window rows (a table of HEROES04).
bool callbackTableRows(const HeroesPolicyCallbacks * table);
/// The backend over such a table, which must outlive the transport. The line it delivers and the answer it reads
/// are the socket backend's, byte for byte. With ``source`` (only for a typed table) every message is delivered
/// through deliverTyped and may name the source's typed parts.
std::shared_ptr<native_session::PolicyTransport> makeCallbackPolicyTransport(const HeroesPolicyCallbacks * table,
	const HeroesTypedSource * source = nullptr);

class JsonNode;
namespace explorer_rl_json
{
/// A string value that starts with this is JSON already written: the writer copies the rest as it is.
extern const char RAW_JSON_MARK[];
/// ``first`` and ``second``, two objects without a key in common, written as one object, keys in order as a
/// JsonNode holding both would have them; false (``out`` unusable) for a float, which the writer leaves to VCMI.
bool appendMerged(std::string & out, const JsonNode & first, const JsonNode & second);
/// ``node`` as one line of JSON, appended to ``out`` as the policy socket writes it; false (``out`` unusable) for a
/// float, which the writer leaves to VCMI.
bool appendLine(std::string & out, const JsonNode & node);
/// The object ``observation`` as appendMerged writes it alone, up to the value of its last member, which must be
/// "window": every other member, then that member's name and colon. The window's JSON and a closing brace complete
/// it. False (``out`` unusable) for a float, or when "window" is not the last member.
bool appendBeforeWindow(std::string & out, const JsonNode & observation);
}
