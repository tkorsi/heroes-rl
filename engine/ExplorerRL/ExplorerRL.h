#pragma once

#include "../../lib/callback/CAdventureAI.h"
#include "../../lib/json/JsonNode.h"
#include "VisibleState.h"
#include "Contextual.h"
#include "../../nativesession/PolicyTransport.h"
#include "../../lib/callback/ExperimentHooks.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>

/// A restricted adventure interface, not an adventure strategy.
/// The external learner selects every movement attempt and end-turn action.
class ExplorerRL final : public CAdventureAI, public ExperimentArmyTeacher
{
public:
	~ExplorerRL() override;
	/// A recorder on a built-in AI seat (EXPLORER_RL_TEACHER=1), never that seat's interface: no worker, no policy
	/// transport. Before each of the seat's army requests it writes the request and, when our action interface can
	/// make exactly that request in one of the seat's own town windows, the observations our policy would have in
	/// that window and the action of each step (Teacher.cpp).
	void initArmyTeacher(std::shared_ptr<CCallback> callback) override;
	void beforeRequest(const CPackForServer & request) override;
	void initGameInterface(std::shared_ptr<Environment> ENV, std::shared_ptr<CCallback> CB) override;
	std::string getBattleAIName() const override { return "BattleAI"; }
	void yourTurn(QueryID queryID) override;
	/// Every player's turn start, on the network thread. Only the battle record's start-of-day line reads it.
	void playerStartsTurn(PlayerColor player) override;
	void finish() override;
	void requestSent(const CPackForServer * pack, int requestID) override;
	void requestRealized(PackageApplied * pack) override;
	void playerBlocked(int reason, bool start) override;
	void battleStart(const BattleID & battleID, const CCreatureSet * army1, const CCreatureSet * army2, int3 tile, const CGHeroInstance * hero1, const CGHeroInstance * hero2, BattleSide side, bool replayAllowed) override;
	void battleEnd(const BattleID & battleID, const BattleResult * result, QueryID queryID) override;
	void battleEnded() override;
	void heroVisit(const CGHeroInstance *, const CGObjectInstance *, bool) override;
	/// A hero's move this player is told of, and tiles its side has had revealed or hidden: on the network thread,
	/// within the pack that did it and before packApplied. The client tells a player of a move when the player sees
	/// the tile the hero left or the one it reached, and tells the mover's side of the tiles the move revealed
	/// (ApplyClientNetPackVisitor). Nothing of them is forwarded: they only mark the pack as seen (sightAt).
	void heroMoved(const TryMoveHero & details, bool verbose = true) override;
	void tileRevealed(const FowTilesType & tiles) override;
	void tileHidden(const FowTilesType & tiles) override;
	void gameOver(PlayerColor player, const EVictoryLossCheckResult & result) override;
	void heroGotLevel(const CGHeroInstance *, PrimarySkill, std::vector<SecondarySkill> &, QueryID) override;
	void commanderGotLevel(const CCommanderInstance *, std::vector<ui32>, QueryID) override;
	void showStructuredBlockingDialog(const MetaString &, const std::vector<Component> &, QueryID, int, bool, bool, bool) override;
	void showBlockingDialog(const std::string &, const std::vector<Component> &, QueryID, int, bool, bool, bool) override;
	void showStructuredInfoDialog(EInfoWindowMode, const MetaString &, const std::vector<Component> &, int) override;
	void showInfoDialog(EInfoWindowMode, const std::string &, const std::vector<Component> &, int) override;
	void showGarrisonDialog(const CArmedInstance *, const CGHeroInstance *, bool, QueryID, const MetaString &) override;
	void showTeleportDialog(const CGHeroInstance *, TeleportChannelID, TTeleportExitsList, bool, QueryID) override;
	void showMapObjectSelectDialog(QueryID, const Component &, const MetaString &, const MetaString &, const std::vector<ObjectInstanceID> &) override;
	void showRecruitmentDialog(const CGDwelling *, const CArmedInstance *, int, QueryID) override;
	void showShipyardDialog(const IShipyard *) override;
	void showPuzzleMap() override;
	void viewWorldMap() override;
	void showWorldViewEx(const std::vector<ObjectPosInfo> &, bool) override;
	void showHillFortWindow(const CGObjectInstance *, const CGHeroInstance *) override;
	void showThievesGuildWindow(const CGObjectInstance *) override;
	void showQuestLog() override;
	void askToAssembleArtifact(const ArtifactLocation &) override;
	void showMarketWindow(const IMarket *, const CGHeroInstance *, QueryID) override;
	void showUniversityWindow(const IMarket *, const CGHeroInstance *, QueryID) override;
	void showTavernWindow(const CGObjectInstance *, const CGHeroInstance *, QueryID) override;
	void heroExchangeStarted(ObjectInstanceID, ObjectInstanceID, QueryID) override;
	std::optional<BattleAction> makeSurrenderRetreatDecision(const BattleID &, const BattleStateInfoForRetreat &) override;

	/// Captures the player-visible and own state after every applied pack, so
	/// a transient sighting between two decisions is never skipped. Raw
	/// notifications such as heroMoved and objectRemoved stay unhandled and are
	/// never forwarded: a move can name a hidden endpoint and some removals
	/// are hidden.
	void packApplied() override;
	/// Packs whose application changes no game state (no GameStatePackVisitor case): PackageApplied,
	/// PackageReceived and PlayerBlocked. Their notifications run the same capture as any pack.
	std::array<uint16_t, 3> neutralPackTypes{};
	/// Pack types that leave every player's tiles and objects as they were, but for a neutral stack's size band and
	/// threat level: the seven that change armies, and those that set a player's resources, a dwelling's creatures,
	/// a hero's movement points, or who is acting (GameStatePackVisitor). After only such packs the visible map is
	/// the latest view's with those two fields read again (mapStands, rereadArmyFields).
	std::vector<uint16_t> mapKeepingPackTypes;
	bool keepsMap(uint16_t type) const;
	/// The applied packs when lastMap was last read from the game, or found equal to such a read; stateMutex.
	uint64_t mapKnownAt = 0;
	/// The latest notified pack that may have changed tiles or objects, or whose type is not known; stateMutex.
	uint64_t mapSpoiledAt = 0;
	bool keptMap = true; ///< HEROES_KEPT_MAP=0 reads the map at every capture that needs one, as before
	/// Stable game state and stateMutex held: whether every pack applied since mapKnownAt keeps the map.
	bool mapStands() const;
	/// ``map``'s fields that an army decides, read again as readVisibleMap reads them; false when an object of it
	/// is no longer visible, which no map-keeping pack does: the caller then reads the map.
	bool rereadArmyFields(explorer_rl::VisibleMap & map);
	uint64_t strongestHeroStrength() const; ///< what a threat level is told against; 0 when levels are not told
	/// A hero's move of which this player is told nothing changes nothing it sees. The move takes the hero, and a
	/// boat it boards or leaves, off the one tile each stands on and puts it on another, and reveals tiles to the
	/// mover's side alone (GameStatePackVisitor::visitTryMoveHero; both footprints have one visitable and blocking
	/// tile); the client tells every player that sees either tile, unless the player has neither hero nor town.
	/// So a TryMoveHero within which a player that has one was told of no move and of no tile leaves its tiles, its
	/// objects and everything else an observation is built from as they were: it counts as a pack that changes no
	/// game state for this player (packApplied). HEROES_UNSEEN_MOVES=0 counts every move as a change, as before.
	bool unseenMoves = true;
	uint16_t heroMovePackType = 0; ///< TryMoveHero's, 0 when the type list does not know it
	uint64_t sightAt = 0; ///< the pack within which this player was last told of a move or of tiles; network thread only
	uint64_t unseenMoveAt = 0; ///< the latest pack taken as a move this player was not told of (stateMutex)
	/// HEROES_CAPTURE_COUNTS=FILE: how the packs notified and the captures made went, appended to FILE as a JSON line
	/// every 8192 packs and at the end, cumulative for this player (diagnostics; nothing reads them back).
	struct CaptureCounts
	{
		uint64_t packs = 0, neutral = 0, unseenMoves = 0, keepingMap = 0, gaps = 0;
		uint64_t captures = 0, skipped = 0, sameState = 0, sameStateViews = 0, mapsKept = 0, mapsRead = 0;
		uint64_t printEqual = 0, builtEqual = 0, views = 0;
		uint64_t viewBytes = 0, baseBytes = 0; ///< the views' JSON as written; of it, text kept from the view before
		uint64_t requests = 0; ///< requests sent to the server
		uint64_t heldAnswers = 0, heldMicros = 0; ///< answers that waited for a request in flight, and how long
		/// The server's marks of a game's end, the time the applying thread waited at them for the seats to come to
		/// rest, and the marks at which that wait ran out (kept by the first seat: they are the game's).
		uint64_t endMarks = 0, endGateMicros = 0, endGateUnrested = 0;
		std::map<uint16_t, uint64_t> spoilers; ///< packs after which the map is read again, by type
		std::map<std::string, uint64_t> actions; ///< the policy's actions executed, by kind
	};
	CaptureCounts counts; ///< stateMutex
	std::atomic<uint64_t> sentMessages{0}; ///< messages to the policy, and their bytes on the wire
	std::atomic<uint64_t> sentBytes{0};
	std::atomic<uint64_t> receivedMessages{0}; ///< the policy's answers
	std::string captureCountsPath;
	void writeCaptureCounts(int day); ///< stateMutex held
	uint64_t notifiedPacks = 0; ///< the pack index at the latest packApplied (stateMutex)
	uint64_t stateGeneration = 0; ///< notified packs that may have changed the game state (stateMutex)
	bool captureCheck = false; ///< HEROES_CAPTURE_CHECK=1: every skipped capture is built anyway and compared
	/// A capture at the game state of the latest one builds only the window (captureAtSameState);
	/// HEROES_SAME_STATE_CAPTURE=0 builds everything, as before.
	bool sameStateCapture = true;
	/// The player's own armies and a decision's hero threats are kept as the JSON text they were last written as
	/// (OwnArmyText, ContextualState::threatsText); HEROES_KEPT_TEXT=0 builds and writes them every time, as before.
	bool keptText = true;
	bool ownArmiesAsText() const; ///< whether a policy capture's "own_armies" is kept text: never for a recorder
	/// A hosted seat that reads typed parts (HEROES03) is handed the own armies of a view as a numbered typed list
	/// (TypedArmyLists) where they would be kept text; HEROES_TYPED_ARMIES=0 keeps the text. Chosen in
	/// initGameInterface, before the seat is registered for captures: every view of a game is written alike.
	bool typedArmies = false;
	/// A hosted seat that also reads typed window rows (HEROES04) is handed the open army window's rows as a
	/// numbered typed list (TypedArmyLists::rowNumber) instead of their JSON; HEROES_TYPED_ROWS=0 keeps the JSON.
	/// Only with typedArmies; set with it.
	bool typedRows = false;
	/// Stable game state and stateMutex held. ``observation``, built now, as JSON values throughout, for a record
	/// that is not written as text where it is made: an "own_armies" kept as text becomes the list it is the JSON of.
	void armiesAsValues(JsonNode & observation);
	/// The game state's name, as a signature's generation holds it: the notified packs that may have changed it,
	/// doubled, plus one while a pack waits for its notification, and then that pack's index (else 0). stateMutex held.
	std::pair<uint64_t, uint64_t> stateName() const;
	explorer_rl::CaptureSignature captureSignature(int day) const;
	bool signatureMatches(const explorer_rl::CaptureSignature & last, int day) const; ///< captureSignature(day) == last, built for nothing
	void checkSkippedCapture(int day);

private:
	std::shared_ptr<CCallback> callback;
	std::thread worker;
	// Atomic shared_ptr free functions also work on libc++ without atomic<shared_ptr>.
	std::unique_ptr<explorer_rl::TypedArmyLists> typedArmyLists; ///< before the transport, which points at it
	std::shared_ptr<native_session::PolicyTransport> policyTransport;
	std::mutex stateMutex;
	std::mutex sendMutex;
	std::condition_variable changed;
	struct Decision
	{
		QueryID query;
		JsonNode payload;
		/// A delegated answer (EXPLORER_RL_DELEGATION): sent as it is, never asked of the policy.
		std::optional<int> automatic = std::nullopt;
	};
	std::deque<QueryID> turns;
	std::deque<Decision> decisions;
	std::vector<JsonNode> events;
	std::unordered_map<int, bool> acknowledgements;
	/// The worker waits for no request of either seat to be in flight (the note at requestsInFlight in ExplorerRL.cpp).
	std::atomic<bool> awaitsFlight{false};
	uint64_t restRound = 0; ///< the round of a game's end that the worker had seen when it last came to rest
	bool workerExited = false; ///< the worker's thread has left run()
	bool terminalWritten = false; ///< the terminal's records are written, or never will be
	bool stopping = false;
	bool terminal = false;
	bool moving = false;
	bool inBattle = false;
	int pendingRequest = -1;
	std::string failure;
	std::string episode;
	int timeoutSeconds = 30;
	int snapshotEvery = 1; ///< observations carry the visible tile list every N decisions, never when 0
	int64_t observations = 0;
	int64_t actionID = 0;
	int64_t submittedActionID = -1; ///< the last policy action issued to the server, protected by stateMutex
	int64_t decisionID = 0;
	int64_t completedBattles = 0;
	bool contextual = false;
	bool expandedInterface = false; ///< opt-in protocol-10 native adventure capabilities
	bool ownArmyInformation = false; ///< opt-in v8 passive owned-army composition and popup statistics
	bool nativeCommands = false; ///< opt-in v8 native-commands-v1: move_to on the hero's own tile visits what it stands on
	/// native-commands-v1 on a map of two levels: the adventure map's level switch (switch_level) is shown.
	bool levelSwitch() const;
	/// native-commands-v1: the exit a route's teleport step names, for the dialog's answer (stateMutex).
	std::optional<int3> teleportExit;
	std::string evidenceActor;
	bool townEconomy = false; ///< separate protocol-5 profile; never changes v2
	bool heroRecruitment = false; ///< opt-in protocol-7 owned-town tavern and multiple heroes
	bool armyTransfer = false; ///< opt-in protocol-6 overview armies and exact transfers
	bool adventureDialogs = false; ///< opt-in protocol-9 explicit native adventure choices
	/// EXPLORER_RL_DELEGATION=native-rules-v1: windows and dialogs the policy's interface has no action for are
	/// answered by a fixed rule (ExplorerRL::delegate) instead of failing the game; each one is logged with its rule.
	bool delegation = false;
	std::string refusalKind; // the kind of the action being executed, for the refusal log (stateMutex)
	bool armyManagement = false; ///< opt-in protocol-8 explicit army operations and exchange queries
	bool contextualIssueLockHeld = false; ///< worker thread only, during request()/requestSent()
	explorer_rl::ContextualState contextState; ///< protected by stateMutex
	explorer_rl::VisibleTracker visibleTracker; ///< protected by stateMutex
	int64_t visibleSequence = 0; ///< protected by stateMutex
	std::optional<BattleSide> battleSide; ///< own side in the current battle, protected by stateMutex
	std::optional<bool> battleWon; ///< protected by stateMutex
	bool profile = false;
	/// EXPLORER_RL_DECISION_OBSERVATION=0 sends a contextual decision without the
	/// copy of the observation its latest view record already delivered.
	bool decisionObservation = true;
	/// EXPLORER_RL_REPEATED_MAP=0 sends a contextual view without its tiles and
	/// objects when they are those of the same player's previous view.
	bool repeatedMap = true;
	/// EXPLORER_RL_TILE_CHANGES=1, with the switch above: a view that changed
	/// the map while the same tiles stayed visible sends only the changed ones.
	bool tileChanges = false;
	/// EXPLORER_RL_STACK_SIZE=1: each visible neutral stack's object carries its size band, the "few" to "legion"
	/// of its hover text (CGCreature::getHoverText), as "quantity". Off by default; set before the first pack.
	bool stackSizes = false;
	/// EXPLORER_RL_THREAT=1: each visible neutral stack's object carries its threat level against the player's
	/// strongest hero, the "effortless" to "impossible" of VCMI's popup with its interface enhancements
	/// (CGCreature::getPopupText), as "threat" 1 to 12. Off by default; set before the first pack.
	bool threatLevels = false;
	/// EXPLORER_RL_HERO_THREAT=1: each decision record carries each visible neutral stack's threat level against each
	/// of the player's heroes on the map, as VCMI's popup names it with that hero selected (CGCreature::getPopupText)
	/// (writeHeroThreats). For the policy's guard (its fights rule), which refuses moves into fights a hero cannot
	/// win; the policy is not shown them. Off by default; set before the first pack.
	bool heroThreats = false;
	/// EXPLORER_RL_TOWN_THREAT=1: each decision record's "hero_threats" also carries each visible neutral town's level
	/// against each of the player's heroes on the map: the level VCMI's popup would name for a neutral stack as strong
	/// as the town's garrison (writeHeroThreats). For the policy's guard (its towns rule); the policy is not shown
	/// them. Off by default; set before the first pack.
	bool townThreats = false;
	int64_t visibleCaptureMicros = 0; ///< since the last profiled message, protected by stateMutex
	int64_t visibleCaptures = 0; ///< protected by stateMutex
	/// Engine-side replay evidence (VCMI_EXPERIMENT_REPLAY=1): the pack position
	/// and digest of each reported capture and of each policy message. It names
	/// engine IDs and counts opponent packs, so it never reaches a policy.
	bool ledgerEnabled = false;
	std::FILE * observationLedger = nullptr; ///< protected by stateMutex
	struct Capture
	{
		uint64_t pack;
		uint16_t packType;
		uint64_t digest;
	};
	std::optional<Capture> lastCapture; ///< protected by stateMutex
	int64_t ledgerMessages = 0; ///< protected by stateMutex
	int64_t lastEncodeMicros = 0; ///< protected by sendMutex
	int64_t lastSendMicros = 0; ///< protected by sendMutex
	int64_t lastMessageBytes = 0; ///< protected by sendMutex

	std::FILE * teacherOutput = nullptr; ///< the army teacher record, protected by stateMutex
	bool teacherMirror = false; ///< the recorded seat is shown the map mirrored (EXPLORER_RL_TEACHER_MIRROR=1)
	int64_t teacherRequests = 0; ///< army requests recorded, protected by stateMutex
	void readInterfaceProfile(); ///< EXPLORER_RL_INTERFACE and EXPLORER_RL_ARMY_INFORMATION
	/// Stable game state and stateMutex held: the full observation of the current contextState, map included.
	JsonNode teacherObservation();
	/// Stable game state and stateMutex held: one army request of the recorded seat as a record line.
	JsonNode teacherRecord(const CPackForServer & request);

	/// The battle record (EXPLORER_RL_BATTLE_RECORD=1, BattleRecord.cpp): a "start" and an "end" line per battle of this
	/// seat in $VCMI_EXPERIMENT_DIR/battles-p<player>.jsonl, with both sides' armies and both players' totals read from
	/// the engine's own state. It names engine ids and reads through the fog of war, so it never reaches the policy.
	bool battleRecord = false; ///< set before the game's first pack, read-only afterwards
	std::FILE * battleOutput = nullptr; ///< protected by stateMutex
	int64_t battleOrdinal = 0; ///< battle starts recorded, protected by stateMutex
	struct OpenBattle
	{
		int64_t ordinal;
		int battleID;
		BattleSide side;
		std::array<int, 4> ids; ///< engine ids of the attacker's army and hero, then the defender's; -1 for none
	};
	std::optional<OpenBattle> openBattle; ///< the battle whose start was recorded last, protected by stateMutex
	void openBattleRecord(); ///< in initGameInterface; a file it cannot create is the worker's failure
	/// Network thread, never throws: the start line of a battle, numbered by its ordinal.
	void recordBattleStart(const BattleID & battleID, const CCreatureSet * army1, const CCreatureSet * army2, int3 tile,
		const CGHeroInstance * hero1, const CGHeroInstance * hero2, BattleSide side) noexcept;
	void recordBattleEnd(const BattleID & battleID, const BattleResult * result) noexcept; ///< network thread, never throws
	JsonNode battleHandles(const std::array<int, 4> & ids) const; ///< stateMutex held; looks handles up, never assigns one
	void writeBattleRecord(const JsonNode & record); ///< stateMutex held
	int startOfDayChecked = 0; ///< the last day whose first turn start was seen; network thread only
	/// EXPLORER_RL_DAY_LINES=1 (with the battle record): the record's "day" line at the start of every day instead
	/// of days 7, 14 and 28 alone. Set before the game's first pack, read-only afterwards.
	bool dayLines = false;
	/// Network thread, never throws: at the first turn start of days 7, 14 and 28, or of every day with dayLines, a
	/// "day" line with both players' whole armies.
	void recordStartOfDay(PlayerColor first) noexcept;
	void run() noexcept;
	void runTurn(QueryID queryID);
	void connectPolicy();
	/// Builds and writes one message under sendMutex unless the episode has
	/// ended, and returns whether it did. See the definition for the ordering.
	bool buildAndSend(const std::function<JsonNode()> & build);
	void writeMessage(const JsonNode & message); ///< requires sendMutex
	JsonNode receiveMessage();
	/// Before a seat's answer is given: waits until no request of either seat is in flight, or the episode has ended
	/// and its last record is written. See the note at requestsInFlight in ExplorerRL.cpp.
	void settleRequests();
	/// The worker is about to wait, holding stateMutex: it comes to rest at the round of a game's end that it read
	/// before it read what it waits for.
	void rest(uint64_t round);
	/// Wakes the workers of this process's seats: all of them, or those waiting for no request to be in flight.
	static void wakeSeats(bool flightWaitersOnly);
	/// The applying thread at the server's mark of a game's end, holding nothing a worker needs: it announces the end
	/// to the seats and waits until every seat's worker is at rest.
	static void gameEndMarked();
	JsonNode message(const std::string & type) const;
	/// A shared lock on the game state that refuses to nest on one thread:
	/// std::shared_mutex is not recursive, and a nested read queued behind a
	/// waiting writer would deadlock.
	class GameStateRead
	{
		ExperimentEventGuard event;
		std::shared_lock<std::shared_mutex> lock;

	public:
		explicit GameStateRead(const char * actor);
		~GameStateRead();
		GameStateRead(const GameStateRead &) = delete;
		GameStateRead & operator=(const GameStateRead &) = delete;
	};

	/// A stable view for worker-thread reads. Network callbacks run on the only
	/// thread that applies packets and read without it.
	GameStateRead readGameState() const;
	JsonNode observation(std::array<bool, 9> & mask, ObjectInstanceID & heroID, int3 & position);
	JsonNode playerState();
	JsonNode takeEvents();
	JsonNode takeProfile(); ///< requires sendMutex
	void noteVisibleChanges();
	/// Records the capture a message's events end at; requires the game-state read view.
	void noteLedgerMessage(const char * type);
	void visibleChangeTrigger() noexcept;
	void enqueueDecision(QueryID query, JsonNode payload);
	void handleDecision(Decision decision);
	/// Issues one request and waits for its acknowledgement. A policy action passes its ID: it is issued, and
	/// becomes the terminal's consumption watermark, only while this player's game is in progress; otherwise
	/// nothing is issued and `issued` stays false.
	bool executeRequest(const std::function<void()> & request, bool waitForAdventure = true, int64_t policyActionID = -1,
		bool * issued = nullptr, const std::function<bool()> & beforeIssue = {});
	bool ended();
	void unsupported(const std::string & operation);
	/// With delegation on: log the rule and, for a query, queue its fixed reply; false (nothing done) without it.
	bool delegate(QueryID query, int reply, const char * rule);
	void runContextualTurn(QueryID queryID, bool modalOnly = false);
	void captureContextual(); ///< stable game state; acquires stateMutex
	void captureContextualLocked(); ///< stable game state and stateMutex held
	/// Stable game state and stateMutex held. Everything but the tiles and objects, which go to ``map``
	/// unless ``mapRead`` says that readVisibleMap has filled it for this capture already.
	/// With ``armiesAsText`` its "own_armies" is the JSON already written (a string the policy's writer copies).
	JsonNode contextualObservation(explorer_rl::VisibleMap & map, bool mapRead = false, bool armiesAsText = false);
	/// Stable game state and stateMutex held. An observation's "window", null in the map context, for the open hero
	/// or town found among the player's own; a context whose subject is gone is invalidated here. For a policy
	/// capture written as text (``policyText``) to a seat that reads typed rows, its "armies" names a typed list.
	JsonNode contextualWindow(const CGHeroInstance * openHero, const CGTownInstance * openTown, bool policyText = false);
	/// Stable game state and stateMutex held. The capture of a game state that the latest capture read already,
	/// which only the context can show differently: true when it was made here, with ``signature`` kept as its own.
	bool captureAtSameState(int day, explorer_rl::CaptureSignature & signature);
	/// Stable game state and stateMutex held. The visible tiles and objects, taking the objects' handles.
	void readVisibleMap(explorer_rl::VisibleMap & map);
	/// Stable game state and stateMutex held, heroThreats or townThreats on. A decision record's "hero_threats".
	void writeHeroThreats(JsonNode & record);
	/// Stable game state and stateMutex held, map context. Fills ``map``; empty when a stack is not one
	/// contextualObservation accepts, which is then left to refuse it.
	/// With ``mapRead`` the caller has put the visible map in ``map`` already.
	std::optional<explorer_rl::ViewPrint> mapViewPrint(explorer_rl::VisibleMap & map, bool mapRead = false);
	/// hero->movementPointsLimit(), computed again only when its bonus tree or boat changed (state lock held)
	int movementLimit(const CGHeroInstance & hero);
	JsonNode takeContextualRecords(); ///< acquires stateMutex
	void contextualEvent(JsonNode event); ///< stable game state; acquires stateMutex
	void contextualTerminal(const char * outcome); ///< network thread, under sendMutex
	bool executeContextualAction(const JsonNode & action, int64_t decision);
	bool executeTownAction(const JsonNode & action, int64_t decision);
	bool executeRecruitmentAction(const JsonNode & action, int64_t decision);
	JsonNode tavernPanel(const CGTownInstance & town); ///< only the explicitly opened v5 tavern
	bool executeTavernAction(const JsonNode & action, int64_t decision);
	JsonNode townArmyExchange(const CGTownInstance & town); ///< only the explicit v4 overview
	bool executeTransferAction(const JsonNode & action, int64_t decision);
	JsonNode contextualArmyViews(); ///< only the current explicitly displayed owned rows
	/// contextualArmyViews as the number of a typed list (TypedArmyLists::rowNumber), taking the same handles in the
	/// same order. Stable game state and stateMutex held; only with typedRows.
	uint64_t contextualArmyRows();
	/// The typed list a window's "armies" names (a string of RAW_JSON_MARK and a number), alive while it is held;
	/// null for rows written as JSON. Throws for a list no longer kept.
	std::shared_ptr<const HeroesRowList> shownArmyRows(const JsonNode & armies) const;
	JsonNode stackPanel(); ///< only the opened stack or selected upgrade confirmation
	bool executeArmyAction(const JsonNode & action, int64_t decision);
	bool executeStackAction(const JsonNode & action, int64_t decision);
	bool executeGarrisonAction(const JsonNode & action, int64_t decision);
	bool activeOwnHeroExchange(int firstEngineID, int secondEngineID) const; ///< stateMutex held
	void installOwnHeroExchange(); ///< stable game state and stateMutex held, no pending action
	bool executeExchangeClose(const JsonNode & action, int64_t decision);
	void installAdventureDialog(); ///< stable game state and stateMutex held, parent action finished
	JsonNode adventureDialogPanel() const; ///< immutable received payload only, stateMutex held
	bool executeDialogAction(const JsonNode & action, int64_t decision);
	JsonNode capabilityControls(); ///< only controls in the explicitly opened parent
	JsonNode capabilityPanel(); ///< player-visible native contents and legal typed controls
	bool executeCapabilityAction(const JsonNode & action, int64_t decision);
	void installCapabilityDialog(); ///< state/read locks held
	void receiveLevelUp(const CGHeroInstance *, PrimarySkill, const std::vector<SecondarySkill> &, QueryID);
	void receiveGarrison(const CArmedInstance *, const CGHeroInstance *, bool, QueryID);
	void contextualResult(JsonNode result, int64_t decision);
	/// The records of a result: a view of the state as it is, the result, the decision closed. A stable game state.
	JsonNode contextualResultRecords(JsonNode result, int64_t decision);
	void acknowledgeRequest(PackageApplied * pack); ///< acquires stateMutex
	void acknowledgeWithResult(int requestID, bool accepted); ///< the applying thread
	/// After a request whose result the acknowledgement may write: whether it wrote the decision's result.
	bool resultWrittenAtAcknowledgement(int64_t decision);
};
