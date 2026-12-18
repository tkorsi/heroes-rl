// Semantic trees in native code: the trees heroes.model.policy builds from an observation, as a DAG with one node
// for each distinct content, encoded through fastnet's functions with a memo per node.
//
// policy.py stays the definition. Every tree here is the one policy._semantic / _observation_semantics builds
// (tests and tools compare the two), built from the same contract objects: the field plan of a dataclass is
// policy._field_plan's, the types kept by identity are policy._KEPT_TYPES. A tree's children are sorted by the
// repr of the Python tuple it stands for (policy._set), which is built here from the reprs Python gives the
// leaves; the UTF-8 bytes of two reprs order as their code points do, as Python's string order does.
//
// Numbers are told apart by their bits: 0.0 and -0.0 are two nodes, so each encodes from its own value, as
// fastnet does for the trees policy calls not exact (those never reach a memo there).
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cerrno>
#include <dlfcn.h>
#include <pthread.h>
#include <sys/socket.h>
#include <poll.h>

#include <arm_neon.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <iostream>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <tuple>
#include <functional>
#include <memory>
#include <array>
#include <deque>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

typedef long (*TextFn)(void *, const unsigned char *, long);
typedef long (*NumberFn)(void *, float, float);
typedef long (*NodeFn)(void *, long, const int *, long, int);

enum Kind : uint8_t { TEXT = 0, NUMBER = 1, NODE = 2, ORDERED = 3 };

struct Node {
    Kind kind;
    bool exact;
    int32_t tag = -1;          // the text node of a NODE's or ORDERED's tag
    double number = 0.0;       // NUMBER
    std::string text;          // TEXT, UTF-8
    std::string text_repr;     // TEXT: repr() of the str itself
    std::vector<int32_t> children;
    std::string repr;          // repr() of the tuple the node stands for, once asked
    bool has_repr = false;
    PyObject *python = nullptr;  // the Python tree, once asked (owned)
};

struct Held {  // a Python object kept alive while an entry refers to it by address
    std::unordered_map<PyObject *, int32_t> map;
    size_t limit;
    explicit Held(size_t limit) : limit(limit) {}
    int32_t find(PyObject *key) const {
        auto found = map.find(key);
        return found == map.end() ? -1 : found->second;
    }
    void put(PyObject *key, int32_t value) {
        if (map.size() >= limit) clear();
        Py_INCREF(key);
        map.emplace(key, value);
    }
    void clear() {
        for (auto &entry : map) Py_DECREF(entry.first);
        map.clear();
    }
};

struct Plan {
    struct Field { PyObject *name; int32_t tag; bool absent_skipped, category, amount, as_set; };
    std::vector<Field> fields;
    int32_t type_tag = -1;
    bool kept = false;
    bool dataclass = false;
};

// -- state of this process ---------------------------------------------------------------------------------------
// Elements never move as the stores grow (a deque): code may hold a node or a value, or iterate its items, while
// new nodes and values are made.
std::deque<Node> nodes;
uint64_t node_generation = 0;  // advanced whenever the nodes are emptied (clear_nodes): memos naming nodes check it
std::unordered_map<std::string, int32_t> texts;
std::unordered_map<uint64_t, int32_t> numbers;
// Ids by the hash of their content, open addressing; the content itself is compared by the caller's test.
struct IdTable {
    std::vector<uint64_t> slots;  // (hash's high 32 bits << 32) | (id + 1); 0 is empty
    size_t used = 0;
    void clear() { slots.clear(); used = 0; }
    template <class Same> int32_t find(uint64_t hash, Same same) const {
        if (slots.empty()) return -1;
        const size_t mask = slots.size() - 1;
        const uint64_t mark = hash & 0xffffffff00000000ULL;
        for (size_t i = (size_t)hash & mask;; i = (i + 1) & mask) {
            const uint64_t slot = slots[i];
            if (!slot) return -1;
            if ((slot & 0xffffffff00000000ULL) == mark) {
                const int32_t id = (int32_t)(slot & 0xffffffffULL) - 1;
                if (same(id)) return id;
            }
        }
    }
    void insert(uint64_t hash, int32_t id) {
        if ((used + 1) * 2 > slots.size()) grow();
        place(hash, id);
        used++;
    }
    void place(uint64_t hash, int32_t id) {
        const size_t mask = slots.size() - 1;
        size_t i = (size_t)hash & mask;
        while (slots[i]) i = (i + 1) & mask;
        slots[i] = (hash & 0xffffffff00000000ULL) | (uint64_t)(uint32_t)(id + 1);
    }
    void grow();  // needs the hashes again: defined by each table's owner below
    std::function<uint64_t(int32_t)> rehash;
};
void IdTable::grow() {
    std::vector<uint64_t> old;
    old.swap(slots);
    slots.assign(old.empty() ? 1024 : old.size() * 2, 0);
    for (uint64_t slot : old) if (slot) { const int32_t id = (int32_t)(slot & 0xffffffffULL) - 1; place(rehash(id), id); }
}

inline uint64_t mix64(uint64_t h) { h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ULL; h ^= h >> 33; return h; }
inline uint64_t hash_ints(uint64_t h, const int32_t *items, size_t count) {
    for (size_t i = 0; i < count; i++) h = (h ^ (uint32_t)items[i]) * 0x100000001b3ULL;
    return mix64(h);
}

IdTable interior;  // interior nodes by kind, tag and children
Held kept_values(65536), observations(8192);
std::unordered_map<PyTypeObject *, Plan> plans;
struct HandleIndex { PyObject *heroes = nullptr, *towns = nullptr, *objects = nullptr, *index = nullptr; } handles;

PyObject *field_plan, *kept_types, *kept_class;
PyTypeObject *recruitment_panel, *tavern_panel, *stack_panel, *dialog_panel, *dialog_choice, *notice_type;
PyObject *s_hashed, *s_exact, *s_text_attr, *s_kind, *s_world_object, *s_dataclass_fields, *s_name;
PyObject *s_window, *s_capability_panel, *s_items, *s_choices, *s_subject, *s_destination, *s_inspected_subject;
PyObject *s_size, *s_resources, *s_heroes, *s_towns, *s_objects, *s_context, *s_armies, *s_stack_panel;
PyObject *s_parent_context, *s_selection, *s_own_armies, *s_handle, *s_offers, *s_ref, *s_selected_offer_ref;
PyObject *s_selected_upgrade_ref, *s_stock, *s_unit_cost, *s_slider_max, *s_selected_detail, *s_gold_cost;
PyObject *s_recruit_status, *s_source, *s_total_cost, *s_affordable, *s_family, *s_components, *s_cancel;
PyObject *s_component_index, *s_display_mode, *s_exchange, *s_select_component;
TextFn text_fn;
NumberFn number_fn;
NodeFn node_fn;

// slots of nodes in one network's arena, valid for one epoch of it (FastPolicy._begin starts a new one)
void *slot_net = nullptr;
long slot_epoch = -1;
std::vector<int32_t> slots;

struct Fail {};  // a Python error is set

// -- nodes -------------------------------------------------------------------------------------------------------
int32_t text_node(const char *bytes, Py_ssize_t size) {
    std::string key(bytes, (size_t)size);
    auto found = texts.find(key);
    if (found != texts.end()) return found->second;
    PyObject *value = PyUnicode_DecodeUTF8(bytes, size, "strict");
    if (!value) throw Fail();
    PyObject *repr = PyObject_Repr(value);
    Py_DECREF(value);
    if (!repr) throw Fail();
    Py_ssize_t length;
    const char *chars = PyUnicode_AsUTF8AndSize(repr, &length);
    if (!chars) { Py_DECREF(repr); throw Fail(); }
    Node node;
    node.kind = TEXT;
    node.exact = true;
    node.text = key;
    node.text_repr.assign(chars, (size_t)length);
    Py_DECREF(repr);
    const int32_t index = (int32_t)nodes.size();
    nodes.push_back(std::move(node));
    texts.emplace(std::move(key), index);
    return index;
}

int32_t text_node(const char *ascii) {  // the node of a C string: cached by its address, the hit checked by its text
    struct Entry { const char *address; int32_t node; uint64_t generation; };
    static Entry cache[512];
    Entry &entry = cache[((uintptr_t)ascii >> 3) & 511];
    if (entry.address == ascii && entry.generation == node_generation && entry.node >= 0
        && std::strcmp(nodes[(size_t)entry.node].text.c_str(), ascii) == 0)
        return entry.node;
    const int32_t made = text_node(ascii, (Py_ssize_t)strlen(ascii));
    entry = Entry{ascii, made, node_generation};
    return made;
}

int32_t text_node(PyObject *unicode) {
    Py_ssize_t size;
    const char *bytes = PyUnicode_AsUTF8AndSize(unicode, &size);
    if (!bytes) throw Fail();
    return text_node(bytes, size);
}

int32_t number_node(double value) {
    uint64_t bits;
    memcpy(&bits, &value, sizeof bits);
    auto found = numbers.find(bits);
    if (found != numbers.end()) return found->second;
    Node node;
    node.kind = NUMBER;
    node.number = value;
    node.exact = !(value != value) && !(value == 0.0 && std::signbit(value));
    const int32_t index = (int32_t)nodes.size();
    nodes.push_back(std::move(node));
    numbers.emplace(bits, index);
    return index;
}

uint64_t interior_hash(Kind kind, int32_t tag, const int32_t *children, size_t count) {
    return hash_ints(((uint64_t)kind * 0x9E3779B97F4A7C15ULL) ^ (uint32_t)tag ^ ((uint64_t)count << 40), children, count);
}

int32_t interior_node(Kind kind, int32_t tag, const int32_t *children, size_t count) {
    const uint64_t hash = interior_hash(kind, tag, children, count);
    const int32_t known = interior.find(hash, [&](int32_t id) {
        const Node &item = nodes[(size_t)id];
        return item.kind == kind && item.tag == tag && item.children.size() == count
               && std::equal(children, children + count, item.children.begin());
    });
    if (known >= 0) return known;
    if (!interior.rehash) interior.rehash = [](int32_t id) { const Node &item = nodes[(size_t)id]; return interior_hash(item.kind, item.tag, item.children.data(), item.children.size()); };
    Node node;
    node.kind = kind;
    node.tag = tag;
    node.children.assign(children, children + count);
    node.exact = true;
    for (size_t i = 0; i < count; i++) node.exact = node.exact && nodes[(size_t)children[i]].exact;
    const int32_t index = (int32_t)nodes.size();
    nodes.push_back(std::move(node));
    interior.insert(hash, index);
    return index;
}

int32_t interior_node(Kind kind, int32_t tag, const std::vector<int32_t> &children) {
    return interior_node(kind, tag, children.data(), children.size());
}
// A node's children as a braced list need no vector (std::initializer_list is preferred for them); a vector is read.
int32_t node(const char *tag, std::initializer_list<int32_t> children = {}) {
    return interior_node(NODE, text_node(tag), children.begin(), children.size());
}
int32_t node(const char *tag, const std::vector<int32_t> &children) { return interior_node(NODE, text_node(tag), children.data(), children.size()); }
int32_t node(int32_t tag, std::initializer_list<int32_t> children = {}) { return interior_node(NODE, tag, children.begin(), children.size()); }
int32_t node(int32_t tag, const std::vector<int32_t> &children) { return interior_node(NODE, tag, children.data(), children.size()); }


void float_repr(double value, std::string &out) {
    char *text = PyOS_double_to_string(value, 'r', 0, Py_DTSF_ADD_DOT_0, nullptr);
    if (!text) throw Fail();
    out += text;
    PyMem_Free(text);
}

// The repr of a node's tree, as Python writes the tuple, produced piece by piece: two trees are ordered by their
// reprs (policy._set) without either repr being built. A number's repr is kept on its node.
struct ReprStream {
    struct Frame { int32_t node; int32_t step; };  // step: -1 not started, i >= 0 next child, children.size() closing
    std::vector<Frame> stack;
    std::string_view piece;
    size_t offset = 0;

    ReprStream() = default;
    explicit ReprStream(int32_t root) { start(root); }
    void start(int32_t root) { stack.clear(); stack.push_back({root, -1}); advance(); }  // keeps the stack's memory

    static std::string_view number_repr(int32_t index) {
        Node &item = nodes[(size_t)index];
        if (!item.has_repr) {
            std::string out = "('number', ";
            float_repr(item.number, out);
            out += ")";
            item.repr = std::move(out);
            item.has_repr = true;
        }
        return item.repr;
    }

    void advance() {  // the next nonempty piece, or an empty piece at the end
        offset = 0;
        while (!stack.empty()) {
            Frame &top = stack.back();
            const Node &item = nodes[(size_t)top.node];
            if (item.kind == TEXT) {
                if (top.step == -1) { top.step = 0; piece = "('text', "; return; }
                if (top.step == 0) { top.step = 1; piece = item.text_repr; if (!piece.empty()) return; continue; }
                stack.pop_back(); piece = ")"; return;
            }
            if (item.kind == NUMBER) { const int32_t index = top.node; stack.pop_back(); piece = number_repr(index); return; }
            const int32_t count = (int32_t)item.children.size();
            if (top.step == -1) { top.step = -2; piece = item.kind == NODE ? "('node', " : "('ordered', "; return; }
            if (top.step == -2) { top.step = -3; piece = nodes[(size_t)item.tag].text_repr; if (!piece.empty()) return; continue; }
            if (top.step == -3) { top.step = 0; piece = ", ("; return; }
            if (top.step < count) {
                const int32_t child = item.children[(size_t)top.step];
                const bool comma = top.step > 0;
                top.step++;
                stack.push_back({child, -1});
                if (comma) { piece = ", "; return; }
                continue;
            }
            const bool single = count == 1;
            stack.pop_back();
            piece = single ? ",))" : "))";
            return;
        }
        piece = std::string_view();
    }
};

bool repr_less(int32_t a, int32_t b) {  // repr(tree a) < repr(tree b), by bytes as Python compares their UTF-8
    if (a == b) return false;
    static ReprStream x, y;  // reused: a sort asks thousands of times, and the seats run one at a time
    x.start(a);
    y.start(b);
    while (true) {
        if (x.piece.empty() || y.piece.empty()) return x.piece.empty() && !y.piece.empty();
        const size_t n = std::min(x.piece.size() - x.offset, y.piece.size() - y.offset);
        const int c = std::memcmp(x.piece.data() + x.offset, y.piece.data() + y.offset, n);
        if (c != 0) return c < 0;
        x.offset += n; y.offset += n;
        if (x.offset == x.piece.size()) x.advance();
        if (y.offset == y.piece.size()) y.advance();
    }
}

// Sorted sets by their tag and children as given: nodes never change, so the same children in the same order
// sort to the same node (most views repeat most sets of the view before). Emptied with the nodes (clear_nodes).
struct SortedSet { std::vector<int32_t> key; int32_t node; };
std::unordered_map<uint64_t, SortedSet> sorted_sets;

int32_t sorted_set(int32_t tag, std::vector<int32_t> children) {
    uint64_t hash = mix64(0x51ed27ULL ^ (uint64_t)(uint32_t)tag ^ ((uint64_t)children.size() << 32));
    for (int32_t child : children) hash = mix64(hash ^ (uint64_t)(uint32_t)child);
    auto found = sorted_sets.find(hash);
    if (found != sorted_sets.end() && found->second.key.size() == children.size() + 1 && found->second.key[0] == tag
        && std::equal(children.begin(), children.end(), found->second.key.begin() + 1))
        return found->second.node;
    std::vector<int32_t> key;
    key.reserve(children.size() + 1);
    key.push_back(tag);
    key.insert(key.end(), children.begin(), children.end());
    std::stable_sort(children.begin(), children.end(), repr_less);
    const int32_t made = interior_node(NODE, tag, children);
    if (sorted_sets.size() > 65536) sorted_sets.clear();
    sorted_sets[hash] = SortedSet{std::move(key), made};
    return made;
}

int32_t sorted_set(const char *tag, std::vector<int32_t> children) { return sorted_set(text_node(tag), std::move(children)); }

// -- Python objects ----------------------------------------------------------------------------------------------
struct Ref {  // an owned reference
    PyObject *p;
    explicit Ref(PyObject *p) : p(p) { if (!p) throw Fail(); }
    ~Ref() { Py_XDECREF(p); }
    Ref(const Ref &) = delete;
    Ref &operator=(const Ref &) = delete;
    PyObject *get() const { return p; }
};

PyObject *attr(PyObject *object, PyObject *name) {  // new reference
    PyObject *value = PyObject_GetAttr(object, name);
    if (!value) throw Fail();
    return value;
}

int32_t semantic(PyObject *value);

int32_t number_of(PyObject *value) {  // policy._number: ("number", float(value))
    if (PyFloat_CheckExact(value)) return number_node(PyFloat_AS_DOUBLE(value));
    const double number = PyFloat_AsDouble(value);
    if (number == -1.0 && PyErr_Occurred()) throw Fail();
    return number_node(number);
}

bool equal(PyObject *a, PyObject *b) {
    const int result = PyObject_RichCompareBool(a, b, Py_EQ);
    if (result < 0) throw Fail();
    return result;
}

int32_t truth(bool value) { return text_node(value ? "true" : "false"); }

std::vector<int32_t> each(PyObject *sequence, int32_t (*build)(PyObject *)) {
    Ref items(PySequence_Fast(sequence, "expected a sequence"));
    const Py_ssize_t count = PySequence_Fast_GET_SIZE(items.get());
    std::vector<int32_t> out;
    out.reserve((size_t)count);
    for (Py_ssize_t i = 0; i < count; i++) out.push_back(build(PySequence_Fast_GET_ITEM(items.get(), i)));
    return out;
}

Plan &plan_of(PyTypeObject *type) {
    auto found = plans.find(type);
    if (found != plans.end()) return found->second;
    Plan plan;
    const int kept = PySet_Contains(kept_types, (PyObject *)type);
    if (kept < 0) throw Fail();
    plan.kept = kept;
    plan.dataclass = PyObject_HasAttr((PyObject *)type, s_dataclass_fields);
    if (plan.dataclass) {
        Ref name(attr((PyObject *)type, s_name));
        plan.type_tag = text_node(name.get());
        Ref entries(PyObject_CallOneArg(field_plan, (PyObject *)type));
        Ref fast(PySequence_Fast(entries.get(), "field plan"));
        for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(fast.get()); i++) {
            PyObject *entry = PySequence_Fast_GET_ITEM(fast.get(), i);
            Plan::Field field;
            field.name = PyTuple_GET_ITEM(entry, 0);
            Py_INCREF(field.name);
            PyUnicode_InternInPlace(&field.name);
            field.tag = text_node(field.name);
            field.absent_skipped = PyObject_IsTrue(PyTuple_GET_ITEM(entry, 1));
            field.category = PyObject_IsTrue(PyTuple_GET_ITEM(entry, 2));
            field.amount = PyObject_IsTrue(PyTuple_GET_ITEM(entry, 3));
            field.as_set = PyObject_IsTrue(PyTuple_GET_ITEM(entry, 4));
            plan.fields.push_back(field);
        }
    }
    return plans.emplace(type, std::move(plan)).first->second;
}

int32_t category(PyObject *item) {  // f"category:{item}" of an int
    Ref text(PyObject_Str(item));
    Py_ssize_t size;
    const char *chars = PyUnicode_AsUTF8AndSize(text.get(), &size);
    if (!chars) throw Fail();
    std::string out = "category:";
    out.append(chars, (size_t)size);
    return text_node(out.data(), (Py_ssize_t)out.size());
}

int32_t cards(PyObject *panel, PyObject *selected_name, const char *card_tag) {
    Ref offers(attr(panel, s_offers));
    Ref selected(attr(panel, selected_name));
    Ref items(PySequence_Fast(offers.get(), "offers"));
    std::vector<int32_t> out;
    const int32_t tag = text_node(card_tag);
    for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(items.get()); i++) {
        PyObject *card = PySequence_Fast_GET_ITEM(items.get(), i);
        Ref ref(attr(card, s_ref));
        out.push_back(node(tag, {semantic(card), truth(equal(ref.get(), selected.get()))}));
    }
    return sorted_set(strcmp(card_tag, "upgrade") == 0 ? "offers" : "cards", out);
}

int32_t dialog_choice_of(PyObject *panel, PyObject *choice) {  // policy._dialog_choice
    Ref kind(attr(choice, s_kind));
    int32_t component;
    if (equal(kind.get(), s_select_component)) {
        Ref components(attr(panel, s_components));
        Ref index(attr(choice, s_component_index));
        Ref item(PyObject_GetItem(components.get(), index.get()));
        component = semantic(item.get());
    } else {
        component = semantic(Py_None);
    }
    return node("dialog_choice", {text_node(kind.get()), component});
}

int32_t special(PyObject *value, PyTypeObject *type) {  // -1 when not one of policy._semantic's special types
    if (type == recruitment_panel) {
        int32_t set = cards(value, s_selected_offer_ref, "card");
        Ref stock(attr(value, s_stock)), cost(attr(value, s_unit_cost)), most(attr(value, s_slider_max)),
            destination(attr(value, s_destination));
        return node("recruitment", {set, node("stock", {number_of(stock.get())}), node("unit_cost", {semantic(cost.get())}),
                                    node("slider_max", {number_of(most.get())}), semantic(destination.get())});
    }
    if (type == tavern_panel) {
        int32_t set = cards(value, s_selected_offer_ref, "card");
        Ref detail(attr(value, s_selected_detail)), gold(attr(value, s_gold_cost)), status(attr(value, s_recruit_status));
        return node("tavern", {set, node("selected_detail", {semantic(detail.get())}), node("gold_cost", {number_of(gold.get())}),
                               node("recruit_status", {text_node(status.get())})});
    }
    if (type == stack_panel) {
        Ref parent(attr(value, s_parent_context)), source(attr(value, s_source));
        const int32_t first = semantic(parent.get()), second = semantic(source.get());
        int32_t set = cards(value, s_selected_upgrade_ref, "upgrade");
        Ref total(attr(value, s_total_cost)), affordable(attr(value, s_affordable));
        return node("stack_panel", {first, second, set, node("total_cost", {semantic(total.get())}),
                                    node("affordable", {semantic(affordable.get())})});
    }
    if (type == dialog_panel) {
        Ref family(attr(value, s_family)), text(attr(value, s_text_attr)), components(attr(value, s_components));
        const int32_t family_node = text_node(family.get()), text_tree = semantic(text.get());
        int32_t component_set = sorted_set("components", each(components.get(), semantic));
        Ref selection(attr(value, s_selection)), cancel(attr(value, s_cancel)), choices(attr(value, s_choices));
        const int32_t selection_node = node("selection", {semantic(selection.get())});
        const int32_t cancel_node = node("cancel", {semantic(cancel.get())});
        Ref items(PySequence_Fast(choices.get(), "choices"));
        std::vector<int32_t> out;
        for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(items.get()); i++)
            out.push_back(dialog_choice_of(value, PySequence_Fast_GET_ITEM(items.get(), i)));
        return node("dialog_panel", {family_node, text_tree, component_set, selection_node, cancel_node, sorted_set("choices", out)});
    }
    if (type == dialog_choice) {
        PyErr_SetString(PyExc_ValueError, "Dialog choice requires its displayed component binding");
        throw Fail();
    }
    if (type == notice_type) {
        Ref mode(attr(value, s_display_mode)), text(attr(value, s_text_attr)), components(attr(value, s_components));
        const int32_t mode_node = text_node(mode.get());
        const int32_t ordered = interior_node(ORDERED, text_node("notice_text"), each(text.get(), semantic));
        return node("notice", {mode_node, ordered, sorted_set("components", each(components.get(), semantic))});
    }
    return -1;
}

int32_t semantic(PyObject *value) {  // policy._semantic
    PyTypeObject *type = Py_TYPE(value);
    if (value == Py_None) return node("absent");
    if (PyBool_Check(value)) return truth(value == Py_True);
    if (PyFloat_CheckExact(value) || PyLong_CheckExact(value)) return number_of(value);
    if (PyUnicode_CheckExact(value)) return text_node(value);
    if (PyTuple_CheckExact(value)) return interior_node(ORDERED, text_node("tuple"), each(value, semantic));
    const int32_t found = special(value, type);
    if (found >= 0) return found;
    Plan &plan = plan_of(type);
    if (!plan.dataclass) {
        PyErr_SetString(PyExc_ValueError, "Unsupported model semantic payload");
        throw Fail();
    }
    if (plan.kept) {
        const int32_t known = kept_values.find(value);
        if (known >= 0) return known;
    }
    std::vector<int32_t> children;
    children.reserve(plan.fields.size());
    for (const Plan::Field &field : plan.fields) {
        Ref item(attr(value, field.name));
        PyObject *raw = item.get();
        if (field.absent_skipped && raw == Py_None) continue;
        int32_t encoded;
        if (field.category && PyLong_CheckExact(raw)) {
            encoded = category(raw);
        } else if (field.amount && PyLong_CheckExact(raw)) {
            Ref kind(attr(value, s_kind));
            encoded = equal(kind.get(), s_world_object) ? category(raw) : semantic(raw);
        } else if (field.as_set && PyTuple_CheckExact(raw)) {
            encoded = sorted_set(field.tag, each(raw, semantic));
        } else {
            encoded = semantic(raw);
        }
        children.push_back(node(field.tag, {encoded}));
    }
    const int32_t tree = node(plan.type_tag, children);
    if (plan.kept) kept_values.put(value, tree);
    return tree;
}

PyObject *handle_index(PyObject *observation) {  // borrowed: policy._handles
    Ref heroes(attr(observation, s_heroes)), towns(attr(observation, s_towns)), objects(attr(observation, s_objects));
    if (handles.index && heroes.get() == handles.heroes && towns.get() == handles.towns && objects.get() == handles.objects)
        return handles.index;
    PyObject *index = PyDict_New();
    if (!index) throw Fail();
    for (PyObject *group : {heroes.get(), towns.get(), objects.get()}) {
        Ref items(PySequence_Fast(group, "entries"));
        for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(items.get()); i++) {
            PyObject *entry = PySequence_Fast_GET_ITEM(items.get(), i);
            PyObject *handle = PyObject_GetAttr(entry, s_handle);
            if (!handle) { Py_DECREF(index); throw Fail(); }
            PyObject *previous = PyDict_SetDefault(index, handle, entry);
            Py_DECREF(handle);
            if (!previous) { Py_DECREF(index); throw Fail(); }
        }
    }
    Py_XDECREF(handles.heroes); Py_XDECREF(handles.towns); Py_XDECREF(handles.objects); Py_XDECREF(handles.index);
    handles.heroes = heroes.get(); Py_INCREF(handles.heroes);
    handles.towns = towns.get(); Py_INCREF(handles.towns);
    handles.objects = objects.get(); Py_INCREF(handles.objects);
    handles.index = index;
    return index;
}

int32_t subject(PyObject *observation, PyObject *ref) {  // policy._subject
    if (ref == Py_None || observation == Py_None) return node("unresolved_reference");
    PyObject *entry = PyDict_GetItemWithError(handle_index(observation), ref);
    if (entry) return semantic(entry);
    if (PyErr_Occurred()) throw Fail();
    return node("unresolved_reference");
}

int32_t window_tree(PyObject *observation) {  // policy._window_semantic
    Ref window(attr(observation, s_window));
    const int32_t ordinary = semantic(window.get());
    if (window.get() == Py_None) return ordinary;
    Ref panel(attr(window.get(), s_capability_panel));
    if (panel.get() == Py_None) return ordinary;
    Ref items(attr(panel.get(), s_items)), choices(attr(panel.get(), s_choices));
    std::vector<int32_t> owned, bound;
    {
        Ref fast(PySequence_Fast(items.get(), "items"));
        const int32_t tag = text_node("owned_item");
        for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(fast.get()); i++) {
            PyObject *item = PySequence_Fast_GET_ITEM(fast.get(), i);
            Ref owner(attr(item, s_subject));
            const int32_t first = semantic(item);
            owned.push_back(node(tag, {first, subject(observation, owner.get())}));
        }
    }
    {
        Ref fast(PySequence_Fast(choices.get(), "choices"));
        for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(fast.get()); i++) {
            PyObject *choice = PySequence_Fast_GET_ITEM(fast.get(), i);
            Ref actor(attr(choice, s_subject)), recipient(attr(choice, s_destination));
            const int32_t first = semantic(choice);
            const int32_t second = node("actor", {subject(observation, actor.get())});
            const int32_t third = recipient.get() != Py_None ? node("recipient", {subject(observation, recipient.get())})
                                                             : node("no_recipient");
            bound.push_back(node("capability_choice", {first, second, third}));
        }
    }
    const int32_t owned_set = sorted_set("bound_items", owned);
    const int32_t bound_set = sorted_set("bound_choices", bound);
    Ref inspected(attr(panel.get(), s_inspected_subject));
    return node("capability_window", {ordinary, owned_set, bound_set, node("inspected_object", {subject(observation, inspected.get())})});
}

int32_t observation_tree(PyObject *observation) {  // policy._observation_semantics
    const int32_t known = observations.find(observation);
    if (known >= 0) return known;
    Ref size(attr(observation, s_size)), resources(attr(observation, s_resources));
    Ref heroes(attr(observation, s_heroes)), towns(attr(observation, s_towns));
    const int32_t size_node = node("size", {semantic(size.get())});
    const int32_t resource_node = node("resources", {semantic(resources.get())});
    const int32_t hero_set = sorted_set("heroes", each(heroes.get(), semantic));
    const int32_t town_set = sorted_set("towns", each(towns.get(), semantic));
    const int32_t window_node = window_tree(observation);
    Ref context(attr(observation, s_context));
    Ref current(attr(context.get(), s_subject));
    const int32_t subject_node = node("current_window_subject", {subject(observation, current.get())});
    int32_t own = node("observation", {size_node, resource_node, hero_set, town_set, window_node, subject_node});
    Ref window(attr(observation, s_window));
    if (window.get() != Py_None) {
        Ref armies(attr(window.get(), s_armies));
        if (armies.get() != Py_None) {
            std::vector<int32_t> bindings;
            Ref fast(PySequence_Fast(armies.get(), "armies"));
            const int32_t tag = text_node("displayed_army");
            for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(fast.get()); i++) {
                PyObject *army = PySequence_Fast_GET_ITEM(fast.get(), i);
                Ref owner(attr(army, s_subject));
                const int32_t first = semantic(army);
                bindings.push_back(node(tag, {first, subject(observation, owner.get())}));
            }
            Ref stack(attr(window.get(), s_stack_panel));
            if (stack.get() != Py_None) {
                Ref parent(attr(stack.get(), s_parent_context));
                Ref parent_subject(attr(parent.get(), s_subject)), parent_kind(attr(parent.get(), s_kind));
                const int32_t first = subject(observation, parent_subject.get());
                int32_t second;
                if (equal(parent_kind.get(), s_exchange)) {
                    Ref selection(attr(parent.get(), s_selection));
                    second = subject(observation, selection.get());
                } else {
                    second = node("absent");
                }
                bindings.push_back(node("stack_parent", {first, second}));
            }
            Ref window_context(attr(window.get(), s_context));
            Ref kind(attr(window_context.get(), s_kind));
            if (equal(kind.get(), s_exchange)) {
                Ref selection(attr(window_context.get(), s_selection));
                bindings.push_back(node("exchange_partner", {subject(observation, selection.get())}));
            }
            own = node("management_observation", {own, sorted_set("army_bindings", bindings)});
        }
    }
    Ref armies(attr(observation, s_own_armies));
    if (armies.get() != Py_None) {
        std::vector<int32_t> bindings;
        Ref fast(PySequence_Fast(armies.get(), "own armies"));
        const int32_t tag = text_node("own_army");
        for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(fast.get()); i++) {
            PyObject *army = PySequence_Fast_GET_ITEM(fast.get(), i);
            Ref owner(attr(army, s_subject));
            const int32_t first = semantic(army);
            bindings.push_back(node(tag, {first, subject(observation, owner.get())}));
        }
        own = node("passive_army_observation", {own, sorted_set("own_army_bindings", bindings)});
    }
    observations.put(observation, own);
    return own;
}

// -- the Python tree of a node, and its encoding -----------------------------------------------------------------
PyObject *python_tree(int32_t index) {  // borrowed (owned by the node)
    Node *item = &nodes[(size_t)index];
    if (item->python) return item->python;
    PyObject *tree;
    if (item->kind == TEXT) {
        Ref value(PyUnicode_DecodeUTF8(item->text.data(), (Py_ssize_t)item->text.size(), "strict"));
        tree = Py_BuildValue("(sO)", "text", value.get());
        if (!tree) throw Fail();
    } else if (item->kind == NUMBER) {
        tree = Py_BuildValue("(sd)", "number", item->number);
        if (!tree) throw Fail();
    } else {
        const std::vector<int32_t> children = item->children;
        Ref tuple(PyTuple_New((Py_ssize_t)children.size()));
        for (size_t i = 0; i < children.size(); i++) {
            PyObject *child = python_tree(children[i]);
            Py_INCREF(child);
            PyTuple_SET_ITEM(tuple.get(), (Py_ssize_t)i, child);
        }
        item = &nodes[(size_t)index];
        const Node &tag = nodes[(size_t)item->tag];
        Ref tag_value(PyUnicode_DecodeUTF8(tag.text.data(), (Py_ssize_t)tag.text.size(), "strict"));
        Ref plain(Py_BuildValue("(sOO)", item->kind == NODE ? "node" : "ordered", tag_value.get(), tuple.get()));
        tree = PyObject_CallOneArg(kept_class, plain.get());  // policy._keep: a _Kept with its hash and exactness
        if (!tree) throw Fail();
        const Py_hash_t hash = PyObject_Hash(plain.get());
        if (hash == -1 && PyErr_Occurred()) { Py_DECREF(tree); throw Fail(); }
        Ref hashed(PyLong_FromSsize_t(hash));
        if (PyObject_SetAttr(tree, s_hashed, hashed.get()) || PyObject_SetAttr(tree, s_exact, item->exact ? Py_True : Py_False)) {
            Py_DECREF(tree);
            throw Fail();
        }
    }
    nodes[(size_t)index].python = tree;
    return tree;
}

long encode(void *net, int32_t index) {
    if ((size_t)index < slots.size() && slots[(size_t)index] >= 0) return slots[(size_t)index];
    const Node &item = nodes[(size_t)index];
    long slot;
    if (item.kind == TEXT) {
        slot = text_fn(net, (const unsigned char *)item.text.data(), (long)item.text.size());
    } else if (item.kind == NUMBER) {
        const double number = item.number;
        slot = number_fn(net, (float)std::copysign(std::log1p(std::fabs(number)), number), number == 0.0 ? 1.0f : 0.0f);
    } else {
        const std::vector<int32_t> children = item.children;
        const int32_t tag = item.tag;
        const bool ordered = item.kind == ORDERED;
        std::vector<int> child_slots(children.size());
        for (size_t i = 0; i < children.size(); i++) {
            const long child = encode(net, children[i]);
            if (child < 0) return child;
            child_slots[i] = (int)child;
        }
        const long tag_slot = encode(net, tag);
        if (tag_slot < 0) return tag_slot;
        slot = node_fn(net, tag_slot, child_slots.data(), (long)child_slots.size(), ordered ? 1 : 0);
    }
    if (slot < 0) {
        PyErr_SetString(PyExc_MemoryError, "The arena of tree encodings is full");
        throw Fail();
    }
    if ((size_t)index >= slots.size()) slots.resize(nodes.size() + 1024, -1);
    slots[(size_t)index] = (int32_t)slot;
    return slot;
}

// A long game meets millions of distinct trees; past this many nodes every table starts again (a miss only builds
// a tree again), and so do the memos that name nodes.
const size_t NODE_LIMIT = 4000000;

void clear_value_trees();  // the memos of trees made from values, which name nodes

int live_recorders = 0;  // recorders hold node ids across frames: no reset while one is open

void clear_nodes() {  // every node, and every memo that names nodes (plans hold the nodes of their tags)
    clear_value_trees();
    plans.clear();
    for (Node &item : nodes) Py_XDECREF(item.python);
    nodes.clear();
    node_generation++;
    texts.clear();
    numbers.clear();
    interior.clear();
    kept_values.clear();
    observations.clear();
    slots.clear();
    sorted_sets.clear();
    slot_net = nullptr;
}

void reset_if_large() {
    if (nodes.size() < NODE_LIMIT || live_recorders > 0) return;
    clear_nodes();
}

PyObject *intern_name(const char *name) {
    PyObject *value = PyUnicode_InternFromString(name);
    if (!value) throw Fail();
    return value;
}

// -- the module --------------------------------------------------------------------------------------------------
PyObject *py_configure(PyObject *, PyObject *args) {
    PyObject *policy, *contract;
    unsigned long long text_address, number_address, node_address;
    if (!PyArg_ParseTuple(args, "OOKKK", &policy, &contract, &text_address, &number_address, &node_address)) return nullptr;
    try {
        field_plan = attr(policy, intern_name("_field_plan"));
        kept_types = attr(policy, intern_name("_KEPT_TYPES"));
        kept_class = attr(policy, intern_name("_Kept"));
        recruitment_panel = (PyTypeObject *)attr(contract, intern_name("RecruitmentPanel"));
        tavern_panel = (PyTypeObject *)attr(contract, intern_name("TavernPanel"));
        stack_panel = (PyTypeObject *)attr(contract, intern_name("StackPanel"));
        dialog_panel = (PyTypeObject *)attr(contract, intern_name("DialogPanel"));
        dialog_choice = (PyTypeObject *)attr(contract, intern_name("DialogChoice"));
        notice_type = (PyTypeObject *)attr(contract, intern_name("Notice"));
        s_hashed = intern_name("hashed"); s_exact = intern_name("exact"); s_text_attr = intern_name("text");
        s_kind = intern_name("kind"); s_world_object = intern_name("world_object");
        s_dataclass_fields = intern_name("__dataclass_fields__"); s_name = intern_name("__name__");
        s_window = intern_name("window"); s_capability_panel = intern_name("capability_panel");
        s_items = intern_name("items"); s_choices = intern_name("choices"); s_subject = intern_name("subject");
        s_destination = intern_name("destination"); s_inspected_subject = intern_name("inspected_subject");
        s_size = intern_name("size"); s_resources = intern_name("resources"); s_heroes = intern_name("heroes");
        s_towns = intern_name("towns"); s_objects = intern_name("objects"); s_context = intern_name("context");
        s_armies = intern_name("armies"); s_stack_panel = intern_name("stack_panel");
        s_parent_context = intern_name("parent_context"); s_selection = intern_name("selection");
        s_own_armies = intern_name("own_armies"); s_handle = intern_name("handle"); s_offers = intern_name("offers");
        s_ref = intern_name("ref"); s_selected_offer_ref = intern_name("selected_offer_ref");
        s_selected_upgrade_ref = intern_name("selected_upgrade_ref"); s_stock = intern_name("stock");
        s_unit_cost = intern_name("unit_cost"); s_slider_max = intern_name("slider_max");
        s_selected_detail = intern_name("selected_detail"); s_gold_cost = intern_name("gold_cost");
        s_recruit_status = intern_name("recruit_status"); s_source = intern_name("source");
        s_total_cost = intern_name("total_cost"); s_affordable = intern_name("affordable"); s_family = intern_name("family");
        s_components = intern_name("components"); s_cancel = intern_name("cancel");
        s_component_index = intern_name("component_index"); s_display_mode = intern_name("display_mode");
        s_exchange = intern_name("exchange"); s_select_component = intern_name("select_component");
    } catch (Fail &) {
        return nullptr;
    }
    text_fn = (TextFn)(uintptr_t)text_address;
    number_fn = (NumberFn)(uintptr_t)number_address;
    node_fn = (NodeFn)(uintptr_t)node_address;
    Py_RETURN_NONE;
}

PyObject *py_observation_tree(PyObject *, PyObject *observation) {
    try {
        reset_if_large();
        PyObject *tree = python_tree(observation_tree(observation));
        Py_INCREF(tree);
        return tree;
    } catch (Fail &) {
        return nullptr;
    }
}

PyObject *py_semantic_tree(PyObject *, PyObject *value) {
    try {
        reset_if_large();
        PyObject *tree = python_tree(semantic(value));
        Py_INCREF(tree);
        return tree;
    } catch (Fail &) {
        return nullptr;
    }
}

// observation_slot(net, epoch, observation): the arena slot of the observation's tree in that network
PyObject *py_observation_slot(PyObject *, PyObject *const *args, Py_ssize_t count) {
    if (count != 3) { PyErr_SetString(PyExc_TypeError, "observation_slot(net, epoch, observation)"); return nullptr; }
    void *net = PyLong_AsVoidPtr(args[0]);
    const long epoch = PyLong_AsLong(args[1]);
    if (PyErr_Occurred()) return nullptr;
    if (net != slot_net || epoch != slot_epoch) {
        slots.assign(slots.size(), -1);
        slot_net = net;
        slot_epoch = epoch;
    }
    try {
        reset_if_large();
        return PyLong_FromLong(encode(net, observation_tree(args[2])));
    } catch (Fail &) {
        return nullptr;
    }
}

PyObject *py_stats(PyObject *, PyObject *) {
    return Py_BuildValue("{s:n,s:n,s:n,s:n,s:n}", "nodes", (Py_ssize_t)nodes.size(), "texts", (Py_ssize_t)texts.size(),
                         "numbers", (Py_ssize_t)numbers.size(), "kept", (Py_ssize_t)kept_values.map.size(),
                         "observations", (Py_ssize_t)observations.map.size());
}


// == contract values ==============================================================================================
// Every decoded contract value as one node per distinct content: equal values have one id, so comparing two
// observations, windows or armies is comparing two numbers. The schema is the contract's dataclasses, given by
// native.py at configure: each type's fields in order with their kinds, and the defaults of absent fields.

enum VKind : uint8_t { V_NONE = 0, V_BOOL = 1, V_INT = 2, V_STR = 3, V_TUPLE = 4, V_RECORD = 5 };

struct Val {
    VKind kind;
    int32_t type = -1;      // V_RECORD: the type's index
    int64_t number = 0;     // V_BOOL, V_INT
    int32_t string = -1;    // V_STR: the string's index
    std::vector<int32_t> items;  // V_TUPLE: elements; V_RECORD: fields in schema order
    PyObject *python = nullptr;  // the Python value, once asked (owned)
};

enum SKind : uint8_t { S_STR, S_INT, S_BOOL, S_OPTIONAL, S_TUPLE, S_FIXED, S_RECORD };

struct Spec {
    SKind kind;
    int32_t type = -1;            // S_RECORD
    std::vector<int32_t> inner;   // S_OPTIONAL, S_TUPLE: one spec; S_FIXED: one per element (indices into specs)
};

struct VField {
    std::string name;
    PyObject *python_name = nullptr;  // interned
    int32_t spec;
    int32_t fallback = -1;            // value id of the default, -1 when the field is required
};

struct VType {
    std::string name;
    PyObject *python = nullptr;   // the dataclass
    std::vector<VField> fields;
    std::unordered_map<std::string, int32_t> by_name;
    // The fields in the byte order of their names: the first, and the one after each (fields.size() after the last).
    size_t sorted_first = 0;
    std::vector<size_t> sorted_next;
};

std::deque<Val> vals;
IdTable val_index;   // values by kind, type, scalar and items
std::deque<std::string> strings;  // a deque: str() references stay valid as strings are added
std::vector<PyObject *> string_objects;               // the Python str of each string, once asked
IdTable string_index;  // strings by the hash of their bytes
std::vector<Spec> specs;
std::vector<VType> vtypes;
std::unordered_map<std::string, int32_t> vtype_index;
int32_t v_none = -1, v_true = -1, v_false = -1, v_empty = -1;
size_t base_values = 0;  // values made by configure_values (constants, field defaults): they outlive every game
uint64_t value_generation = 0;  // advanced when the values of the games so far are dropped (reset_values)
int live_producers = 0, live_seats = 0;
// A memo whose keys or contents name values is emptied when the generation advances.
#define FRESH(table) do { static uint64_t seen_generation = 0; if (seen_generation != value_generation) { (table).clear(); seen_generation = value_generation; } } while (0)

inline uint64_t string_hash(const char *bytes, size_t size) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (size * 0xff51afd7ed558ccdULL);
    size_t i = 0;
    for (; i + 8 <= size; i += 8) { uint64_t v; std::memcpy(&v, bytes + i, 8); h = (h ^ v) * 0xff51afd7ed558ccdULL; h ^= h >> 29; }
    uint64_t tail = 0;
    std::memcpy(&tail, bytes + i, size - i);
    return mix64((h ^ tail) * 0xc4ceb9fe1a85ec53ULL);
}

int32_t string_id(const char *bytes, size_t size) {  // no allocation for a string met before
    const uint64_t hash = string_hash(bytes, size);
    const int32_t known = string_index.find(hash, [&](int32_t id) {
        const std::string &item = strings[(size_t)id];
        return item.size() == size && std::memcmp(item.data(), bytes, size) == 0;
    });
    if (known >= 0) return known;
    if (!string_index.rehash) string_index.rehash = [](int32_t id) { const std::string &item = strings[(size_t)id]; return string_hash(item.data(), item.size()); };
    const int32_t index = (int32_t)strings.size();
    strings.emplace_back(bytes, size);
    string_objects.push_back(nullptr);
    string_index.insert(hash, index);
    return index;
}

uint64_t val_hash_parts(VKind kind, int32_t type, int64_t number, int32_t string, const int32_t *items, size_t count) {
    uint64_t h = ((uint64_t)kind * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)(uint32_t)type << 8) ^ ((uint64_t)(uint32_t)string << 24);
    h = (h ^ (uint64_t)number) * 0x100000001b3ULL;
    return hash_ints(h ^ ((uint64_t)count << 48), items, count);
}

uint64_t val_hash(const Val &value) {
    return val_hash_parts(value.kind, value.type, value.number, value.string, value.items.data(), value.items.size());
}

int32_t intern_val(Val &&value) {
    const uint64_t hash = val_hash(value);
    const int32_t known = val_index.find(hash, [&](int32_t id) {
        const Val &item = vals[(size_t)id];
        return item.kind == value.kind && item.type == value.type && item.number == value.number && item.string == value.string
               && item.items == value.items;
    });
    if (known >= 0) return known;
    if (!val_index.rehash) val_index.rehash = [](int32_t id) { return val_hash(vals[(size_t)id]); };
    const int32_t index = (int32_t)vals.size();
    vals.push_back(std::move(value));
    val_index.insert(hash, index);
    return index;
}

int32_t v_scalar(VKind kind, int64_t number, int32_t string = -1) {
    Val value;
    value.kind = kind;
    value.number = number;
    value.string = string;
    return intern_val(std::move(value));
}

// The value of a record or tuple given by a span of its items (no number, no string): found without a vector, made
// with one when new, as intern_val makes it.
int32_t v_items_span(VKind kind, int32_t type, const int32_t *items, size_t count) {
    const uint64_t hash = val_hash_parts(kind, type, 0, -1, items, count);
    const int32_t known = val_index.find(hash, [&](int32_t id) {
        const Val &item = vals[(size_t)id];
        return item.kind == kind && item.type == type && item.number == 0 && item.string == -1 && item.items.size() == count
               && std::equal(items, items + count, item.items.begin());
    });
    if (known >= 0) return known;
    if (!val_index.rehash) val_index.rehash = [](int32_t id) { return val_hash(vals[(size_t)id]); };
    const int32_t index = (int32_t)vals.size();
    Val value;
    value.kind = kind;
    value.type = type;
    value.items.assign(items, items + count);
    vals.push_back(std::move(value));
    val_index.insert(hash, index);
    return index;
}

int32_t v_items(VKind kind, int32_t type, std::vector<int32_t> items) {
    Val value;
    value.kind = kind;
    value.type = type;
    value.items = std::move(items);
    return intern_val(std::move(value));
}

struct JsonError {};


// Decoded JSON subtrees by their bytes: a view repeats most of the view before it (objects, heroes, towns, armies,
// panels), and a repeated stretch of at least SUBTREE_MIN bytes is found by a skip, a hash and a byte compare
// instead of being decoded and interned again. Equal bytes decode to the equal value; entries name values, so
// the memo is emptied with the values (FRESH) and when it holds too many bytes.
const size_t SUBTREE_MIN = 64, SUBTREE_BYTES = 64u << 20;
struct SubtreeEntry { int32_t spec; int32_t value; std::string bytes; };
std::unordered_map<uint64_t, SubtreeEntry> subtrees;
size_t subtree_bytes = 0;

inline uint64_t hash_bytes(const char *data, size_t size) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (size * 0xff51afd7ed558ccdULL);
    size_t i = 0;
    for (; i + 8 <= size; i += 8) { uint64_t v; std::memcpy(&v, data + i, 8); h = (h ^ v) * 0xff51afd7ed558ccdULL; h ^= h >> 29; }
    uint64_t tail = 0;
    std::memcpy(&tail, data + i, size - i);
    h = (h ^ tail) * 0xc4ceb9fe1a85ec53ULL;
    return mix64(h);
}

// The containers of the message being ingested: for each '{' or '[' at offset i of the message, closes[i] is the
// offset of the bracket that closes it. One scan builds it (strings stepped over as skip_string steps over them),
// so skip() jumps over a container instead of reading it again at every depth of the subtree memo. Every byte a
// jump passes over is either decoded afterwards (which checks it) or equal to bytes decoded before (a memo hit).
// A message whose brackets do not pair up gets no index, and skip() reads it as before.
inline uint64_t byte_nibbles(uint8x16_t equal) {  // four bits per byte, 0xF where the byte matched
    return vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(equal), 4)), 0);
}

struct MessageIndex {
    const char *base = nullptr, *end = nullptr;
    std::vector<uint32_t> closes, opens;
    bool bracket(const char *data, size_t i) {  // a bracket outside strings
        const char c = data[i];
        if (c == '{' || c == '[') { opens.push_back((uint32_t)i); return true; }
        if (opens.empty()) return false;
        const uint32_t open = opens.back();
        if ((data[open] == '{') != (c == '}')) return false;
        opens.pop_back();
        closes[open] = (uint32_t)i;
        return true;
    }
    bool byte(const char *data, size_t i, bool &in_string, bool &escaped) {  // one byte, as the blocks read it
        const char c = data[i];
        if (escaped) { escaped = false; return true; }
        if (in_string) { if (c == '\\') escaped = true; else if (c == '"') in_string = false; return true; }
        if (c == '"') { in_string = true; return true; }
        if (c == '{' || c == '[' || c == '}' || c == ']') return bracket(data, i);
        return true;
    }
    // Sixteen bytes at a time: where the quotes are, which bytes lie inside strings (a running parity of quotes),
    // and the brackets outside them; a block with a backslash, or after one, is read byte by byte.
    bool build(const char *data, size_t size) {
        base = end = nullptr;
        if (size >= UINT32_MAX) return false;
        if (closes.size() < size) closes.resize(size + size / 2 + 64);
        opens.clear();
        bool in_string = false, escaped = false;
        size_t i = 0;
        const uint8x16_t quote = vdupq_n_u8('"'), slash = vdupq_n_u8('\\'), brace = vdupq_n_u8('{'), unbrace = vdupq_n_u8('}'),
                         bracket_open = vdupq_n_u8('['), bracket_close = vdupq_n_u8(']');
        for (; i + 16 <= size; i += 16) {
            const uint8x16_t v = vld1q_u8((const uint8_t *)data + i);
            if (escaped || byte_nibbles(vceqq_u8(v, slash))) {
                for (size_t k = i; k < i + 16; k++) if (!byte(data, k, in_string, escaped)) return false;
                continue;
            }
            uint64_t inside = byte_nibbles(vceqq_u8(v, quote));
            inside ^= inside << 4; inside ^= inside << 8; inside ^= inside << 16; inside ^= inside << 32;
            if (in_string) inside = ~inside;
            in_string = (inside >> 63) != 0;
            uint64_t marks = byte_nibbles(vorrq_u8(vorrq_u8(vceqq_u8(v, brace), vceqq_u8(v, unbrace)),
                                                   vorrq_u8(vceqq_u8(v, bracket_open), vceqq_u8(v, bracket_close)))) & ~inside;
            while (marks) {
                const int bit = __builtin_ctzll(marks);
                if (!bracket(data, i + (size_t)(bit >> 2))) return false;
                marks &= ~(0xFULL << (bit & ~3));
            }
        }
        for (; i < size; i++) if (!byte(data, i, in_string, escaped)) return false;
        if (in_string || escaped || !opens.empty()) return false;
        base = data;
        end = data + size;
        return true;
    }
};
MessageIndex message_index;

struct IndexScope {  // the index stands for one ingest_message call, also when it throws
    IndexScope(const char *data, size_t size) { message_index.build(data, size); }
    ~IndexScope() { message_index.base = message_index.end = nullptr; }
};

// A window's rows may be typed (the typed parts below): its "armies" then names a list, and in the check mode
// "armies_number" names the list beside their JSON. Window is typed_window_type once the contract's types are read.
struct Json;
struct HeroesTypedSource;
extern thread_local const HeroesTypedSource *typed_source;
int32_t typed_window_type = -1;
size_t typed_window_member(Json &reader, const std::string &key, std::vector<int32_t> &items, int32_t &checked);
void typed_window_check(const std::vector<int32_t> &items, int32_t checked);

struct Json {  // a strict JSON reader over one message, decoding by the contract's specs
    const char *p, *end;
    std::string scratch;

    void fail(const char *what) {
        if (!PyErr_Occurred()) PyErr_Format(PyExc_ValueError, "Engine message: %s", what);
        throw JsonError();
    }
    void ws() { while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++; }
    bool take(char c) { ws(); if (p < end && *p == c) { p++; return true; } return false; }
    void expect(char c) { if (!take(c)) fail("unexpected character"); }
    bool literal(const char *word) {
        ws();
        const size_t n = strlen(word);
        if ((size_t)(end - p) >= n && memcmp(p, word, n) == 0) { p += n; return true; }
        return false;
    }
    static void utf8(std::string &out, uint32_t code) {
        if (code < 0x80) out.push_back((char)code);
        else if (code < 0x800) { out.push_back((char)(0xC0 | (code >> 6))); out.push_back((char)(0x80 | (code & 0x3F))); }
        else if (code < 0x10000) { out.push_back((char)(0xE0 | (code >> 12))); out.push_back((char)(0x80 | ((code >> 6) & 0x3F)));
                                   out.push_back((char)(0x80 | (code & 0x3F))); }
        else { out.push_back((char)(0xF0 | (code >> 18))); out.push_back((char)(0x80 | ((code >> 12) & 0x3F)));
               out.push_back((char)(0x80 | ((code >> 6) & 0x3F))); out.push_back((char)(0x80 | (code & 0x3F))); }
    }
    uint32_t hex4() {
        if (end - p < 4) fail("short escape");
        uint32_t value = 0;
        for (int i = 0; i < 4; i++) {
            const char c = *p++;
            value <<= 4;
            if (c >= '0' && c <= '9') value |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') value |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') value |= (uint32_t)(c - 'A' + 10);
            else fail("bad escape");
        }
        return value;
    }
    const std::string &string() {  // into scratch, UTF-8
        ws();
        if (p >= end || *p != '"') fail("expected a string");
        p++;
        scratch.clear();
        {   // the common case: no escape before the closing quote, copied at once
            const char *quote = (const char *)memchr(p, '"', (size_t)(end - p));
            if (quote && !memchr(p, '\\', (size_t)(quote - p))) {
                for (const char *c = p; c < quote; c++) if ((unsigned char)*c < 0x20) fail("control character in string");
                scratch.assign(p, (size_t)(quote - p));
                p = quote + 1;
                return scratch;
            }
        }
        while (true) {
            if (p >= end) fail("unterminated string");
            const char c = *p++;
            if (c == '"') break;
            if ((unsigned char)c < 0x20) fail("control character in string");
            if (c != '\\') { scratch.push_back(c); continue; }
            if (p >= end) fail("bad escape");
            const char e = *p++;
            switch (e) {
                case '"': scratch.push_back('"'); break;
                case '\\': scratch.push_back('\\'); break;
                case '/': scratch.push_back('/'); break;
                case 'b': scratch.push_back('\b'); break;
                case 'f': scratch.push_back('\f'); break;
                case 'n': scratch.push_back('\n'); break;
                case 'r': scratch.push_back('\r'); break;
                case 't': scratch.push_back('\t'); break;
                case 'u': {
                    uint32_t code = hex4();
                    if (code >= 0xD800 && code < 0xDC00 && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                        const char *mark = p;
                        p += 2;
                        const uint32_t low = hex4();
                        if (low >= 0xDC00 && low < 0xE000) code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                        else p = mark;
                    }
                    if (code >= 0xD800 && code < 0xE000) fail("lone surrogate");  // json would keep it; no engine sends one
                    utf8(scratch, code);
                    break;
                }
                default: fail("bad escape");
            }
        }
        return scratch;
    }
    int64_t integer() {
        ws();
        const char *start = p;
        if (p < end && *p == '-') p++;
        if (p >= end || *p < '0' || *p > '9') fail("expected an integer");
        if (*p == '0' && p + 1 < end && p[1] >= '0' && p[1] <= '9') fail("leading zero");
        while (p < end && *p >= '0' && *p <= '9') p++;
        if (p < end && (*p == '.' || *p == 'e' || *p == 'E')) fail("expected an integer, not a float");
        if (p - start > 18) fail("integer out of range");
        // At most 18 characters, so at most 18 digits: the value fits, and is the one strtoll gives.
        const bool negative = *start == '-';
        int64_t value = 0;
        for (const char *digit = start + negative; digit < p; digit++) value = value * 10 + (*digit - '0');
        return negative ? -value : value;
    }
    void skip_string() {  // a string, not kept
        if (p >= end || *p != '"') fail("expected a string");
        p++;
        while (true) {
            const char *quote = (const char *)memchr(p, '"', (size_t)(end - p));
            if (!quote) fail("unterminated string");
            const char *back = quote;  // a quote preceded by an odd number of backslashes is escaped
            while (back > p && back[-1] == '\\') back--;
            p = quote + 1;
            if (((quote - back) & 1) == 0) return;
        }
    }
    void skip() {  // any value
        ws();
        if (p >= end) fail("unexpected end");
        const char c = *p;
        if ((c == '{' || c == '[') && p >= message_index.base && p < message_index.end) {
            p = message_index.base + message_index.closes[(size_t)(p - message_index.base)] + 1;
            return;
        }
        if (c == '{') { p++; if (take('}')) return; do { ws(); skip_string(); expect(':'); skip(); } while (take(',')); expect('}'); }
        else if (c == '[') { p++; if (take(']')) return; do { skip(); } while (take(',')); expect(']'); }
        else if (c == '"') skip_string();
        else if (literal("true") || literal("false") || literal("null")) return;
        else { if (*p == '-') p++; while (p < end && (std::isdigit((unsigned char)*p) || *p == '.' || *p == 'e' || *p == 'E' || *p == '+' || *p == '-')) p++; }
    }

    int32_t value(int32_t spec_index) {
        const Spec &spec = specs[(size_t)spec_index];
        if ((spec.kind == S_TUPLE || spec.kind == S_RECORD) && end - p >= (long)SUBTREE_MIN  ) {
            ws();
            const char *start = p;
            skip();
            const size_t size = (size_t)(p - start);
            if (size >= SUBTREE_MIN) {
                FRESH(subtrees);
                if (subtrees.empty()) subtree_bytes = 0;
                const uint64_t key = hash_bytes(start, size) ^ ((uint64_t)(uint32_t)spec_index * 0x9E3779B97F4A7C15ULL);
                auto found = subtrees.find(key);
                if (found != subtrees.end() && found->second.spec == spec_index && found->second.bytes.size() == size
                    && std::memcmp(found->second.bytes.data(), start, size) == 0) {
                    return found->second.value;  // p is past it already
                }
                p = start;
                const int32_t decoded = decode(spec);
                if (subtree_bytes + size > SUBTREE_BYTES) { subtrees.clear(); subtree_bytes = 0; }
                SubtreeEntry &entry = subtrees[key];
                subtree_bytes += size - entry.bytes.size();
                entry.spec = spec_index; entry.value = decoded; entry.bytes.assign(start, size);
                return decoded;
            }
            p = start;
        }
        return decode(spec);
    }

    int32_t decode(const Spec &spec) {
        switch (spec.kind) {
            case S_OPTIONAL: if (literal("null")) return v_none; return value(spec.inner[0]);
            case S_STR: { const std::string &text = string(); return v_scalar(V_STR, 0, string_id(text.data(), text.size())); }
            case S_INT: return v_scalar(V_INT, integer());
            case S_BOOL: if (literal("true")) return v_true; if (literal("false")) return v_false; fail("expected a boolean");
            case S_TUPLE: {
                expect('[');
                std::vector<int32_t> items;
                if (!take(']')) { do items.push_back(value(spec.inner[0])); while (take(',')); expect(']'); }
                return items.empty() ? v_empty : v_items(V_TUPLE, -1, std::move(items));
            }
            case S_FIXED: {
                expect('[');
                std::vector<int32_t> items;
                for (size_t i = 0; i < spec.inner.size(); i++) { if (i) expect(','); items.push_back(value(spec.inner[i])); }
                expect(']');
                return v_items(V_TUPLE, -1, std::move(items));
            }
            case S_RECORD: return record(spec.type);
        }
        fail("bad spec");
        return -1;
    }

    int32_t record(int32_t type_index) {
        const VType &type = vtypes[(size_t)type_index];
        std::vector<int32_t> items(type.fields.size(), -1);
        const bool typed_window = type_index == typed_window_type && typed_source;
        int32_t checked = -1;  // the typed rows the check mode names beside their JSON
        expect('{');
        if (!take('}')) {
            // Fields come in the byte order of their names (the engine's sorted objects) or in the schema's (Python):
            // the next one in each order is tried before a search.
            size_t sorted_guess = type.sorted_first, guess = 0;
            const size_t count = type.fields.size();
            do {
                const std::string &key = string();
                if (typed_window && (key == "armies" || key == "armies_number")) {
                    const size_t read = typed_window_member(*this, key, items, checked);
                    guess = read + 1;
                    sorted_guess = type.sorted_next[read];
                    continue;
                }
                size_t index = count;
                if (sorted_guess < count && type.fields[sorted_guess].name == key) index = sorted_guess;
                else if (guess < count && type.fields[guess].name == key) index = guess;
                else for (size_t i = 0; i < count; i++) if (type.fields[i].name == key) { index = i; break; }
                if (index == count) {
                    PyErr_Format(PyExc_ValueError, "Unknown fields in %s", type.name.c_str());
                    fail("unknown field");
                }
                guess = index + 1;
                sorted_guess = type.sorted_next[index];
                expect(':');
                items[index] = value(type.fields[index].spec);
            } while (take(','));
            expect('}');
        }
        for (size_t i = 0; i < items.size(); i++) {
            if (items[i] >= 0) continue;
            if (type.fields[i].fallback < 0) {
                PyErr_Format(PyExc_ValueError, "Missing or invalid %s fields", type.name.c_str());
                fail("missing field");
            }
            items[i] = type.fields[i].fallback;
        }
        if (checked >= 0) typed_window_check(items, checked);
        return v_items(V_RECORD, type_index, std::move(items));
    }
};

PyObject *string_object(int32_t index) {  // borrowed
    PyObject *&slot = string_objects[(size_t)index];
    if (!slot) {
        slot = PyUnicode_DecodeUTF8(strings[(size_t)index].data(), (Py_ssize_t)strings[(size_t)index].size(), "strict");
        if (!slot) throw Fail();
        PyUnicode_InternInPlace(&slot);
    }
    return slot;
}

PyObject *python_value(int32_t index) {  // borrowed: the contract object this value stands for
    Val *value = &vals[(size_t)index];
    if (value->python) return value->python;
    PyObject *made = nullptr;
    switch (value->kind) {
        case V_NONE: made = Py_None; Py_INCREF(made); break;
        case V_BOOL: made = value->number ? Py_True : Py_False; Py_INCREF(made); break;
        case V_INT: made = PyLong_FromLongLong(value->number); break;
        case V_STR: made = string_object(value->string); Py_INCREF(made); break;
        case V_TUPLE: {
            const std::vector<int32_t> items = value->items;
            made = PyTuple_New((Py_ssize_t)items.size());
            if (!made) throw Fail();
            for (size_t i = 0; i < items.size(); i++) {
                PyObject *item = python_value(items[i]);
                Py_INCREF(item);
                PyTuple_SET_ITEM(made, (Py_ssize_t)i, item);
            }
            break;
        }
        case V_RECORD: {
            const std::vector<int32_t> items = value->items;
            const VType &type = vtypes[(size_t)value->type];
            Ref arguments(PyTuple_New(0));
            Ref keywords(PyDict_New());
            for (size_t i = 0; i < items.size(); i++)
                if (PyDict_SetItem(keywords.get(), type.fields[i].python_name, python_value(items[i]))) throw Fail();
            made = PyObject_Call(type.python, arguments.get(), keywords.get());
            break;
        }
    }
    if (!made) throw Fail();
    vals[(size_t)index].python = made;
    return made;
}

// configure_values(types, specs): types = [(name, dataclass, [(field, spec index, default or a marker)])],
// specs = [(kind, type index, [inner spec indices])]; the defaults are Python values of the schema.
int32_t value_of_python(PyObject *object, int32_t spec_index);

int32_t value_of_python(PyObject *object, int32_t spec_index) {
    const Spec spec = specs[(size_t)spec_index];
    switch (spec.kind) {
        case S_OPTIONAL: return object == Py_None ? v_none : value_of_python(object, spec.inner[0]);
        case S_STR: { Py_ssize_t size; const char *chars = PyUnicode_AsUTF8AndSize(object, &size); if (!chars) throw Fail();
                      return v_scalar(V_STR, 0, string_id(chars, (size_t)size)); }
        case S_INT: { const long long number = PyLong_AsLongLong(object); if (number == -1 && PyErr_Occurred()) throw Fail();
                      return v_scalar(V_INT, number); }
        case S_BOOL: return object == Py_True ? v_true : v_false;
        case S_TUPLE: case S_FIXED: {
            Ref fast(PySequence_Fast(object, "tuple"));
            std::vector<int32_t> items;
            for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(fast.get()); i++)
                items.push_back(value_of_python(PySequence_Fast_GET_ITEM(fast.get(), i),
                                                spec.kind == S_TUPLE ? spec.inner[0] : spec.inner[(size_t)i]));
            return spec.kind == S_TUPLE && items.empty() ? v_empty : v_items(V_TUPLE, -1, std::move(items));
        }
        case S_RECORD: {
            const VType &type = vtypes[(size_t)spec.type];
            std::vector<int32_t> items;
            for (const VField &field : type.fields) {
                Ref item(attr(object, field.python_name));
                items.push_back(value_of_python(item.get(), field.spec));
            }
            return v_items(V_RECORD, spec.type, std::move(items));
        }
    }
    return -1;
}

PyObject *py_configure_values(PyObject *, PyObject *args) {
    PyObject *type_list, *spec_list, *missing;
    if (!PyArg_ParseTuple(args, "OOO", &type_list, &spec_list, &missing)) return nullptr;
    try {
        specs.clear();
        for (Py_ssize_t i = 0; i < PyList_GET_SIZE(spec_list); i++) {
            PyObject *entry = PyList_GET_ITEM(spec_list, i);
            Spec spec;
            spec.kind = (SKind)PyLong_AsLong(PyTuple_GET_ITEM(entry, 0));
            spec.type = (int32_t)PyLong_AsLong(PyTuple_GET_ITEM(entry, 1));
            PyObject *inner = PyTuple_GET_ITEM(entry, 2);
            for (Py_ssize_t j = 0; j < PyList_GET_SIZE(inner); j++) spec.inner.push_back((int32_t)PyLong_AsLong(PyList_GET_ITEM(inner, j)));
            specs.push_back(spec);
        }
        vtypes.clear();
        vtype_index.clear();
        for (Py_ssize_t i = 0; i < PyList_GET_SIZE(type_list); i++) {
            PyObject *entry = PyList_GET_ITEM(type_list, i);
            VType type;
            Py_ssize_t size;
            const char *name = PyUnicode_AsUTF8AndSize(PyTuple_GET_ITEM(entry, 0), &size);
            type.name.assign(name, (size_t)size);
            type.python = PyTuple_GET_ITEM(entry, 1);
            Py_INCREF(type.python);
            vtype_index[type.name] = (int32_t)i;
            vtypes.push_back(std::move(type));
        }
        v_none = v_scalar(V_NONE, 0);
        v_true = v_scalar(V_BOOL, 1);
        v_false = v_scalar(V_BOOL, 0);
        v_empty = v_items(V_TUPLE, -1, {});
        for (Py_ssize_t i = 0; i < PyList_GET_SIZE(type_list); i++) {  // fields after every type exists (defaults)
            PyObject *fields = PyTuple_GET_ITEM(PyList_GET_ITEM(type_list, i), 2);
            VType &type = vtypes[(size_t)i];
            for (Py_ssize_t j = 0; j < PyList_GET_SIZE(fields); j++) {
                PyObject *field_entry = PyList_GET_ITEM(fields, j);
                VField field;
                Py_ssize_t size;
                const char *name = PyUnicode_AsUTF8AndSize(PyTuple_GET_ITEM(field_entry, 0), &size);
                field.name.assign(name, (size_t)size);
                field.python_name = PyTuple_GET_ITEM(field_entry, 0);
                Py_INCREF(field.python_name);
                PyUnicode_InternInPlace(&field.python_name);
                field.spec = (int32_t)PyLong_AsLong(PyTuple_GET_ITEM(field_entry, 1));
                type.by_name[field.name] = (int32_t)type.fields.size();
                type.fields.push_back(field);
            }
            std::vector<size_t> order(type.fields.size());
            for (size_t k = 0; k < order.size(); k++) order[k] = k;
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return type.fields[a].name < type.fields[b].name; });
            type.sorted_first = order.empty() ? 0 : order[0];
            type.sorted_next.assign(type.fields.size(), type.fields.size());
            for (size_t k = 0; k + 1 < order.size(); k++) type.sorted_next[order[k]] = order[k + 1];
        }
        for (Py_ssize_t i = 0; i < PyList_GET_SIZE(type_list); i++) {
            PyObject *fields = PyTuple_GET_ITEM(PyList_GET_ITEM(type_list, i), 2);
            for (Py_ssize_t j = 0; j < PyList_GET_SIZE(fields); j++) {
                PyObject *fallback = PyTuple_GET_ITEM(PyList_GET_ITEM(fields, j), 2);
                if (fallback != missing)
                    vtypes[(size_t)i].fields[(size_t)j].fallback = value_of_python(fallback, vtypes[(size_t)i].fields[(size_t)j].spec);
            }
        }
    } catch (Fail &) {
        return nullptr;
    }
    base_values = vals.size();
    Py_RETURN_NONE;
}

// decode(bytes, type name): the value of one JSON document of that contract type (tests)
PyObject *py_decode(PyObject *, PyObject *args) {
    Py_buffer buffer;
    const char *type_name;
    if (!PyArg_ParseTuple(args, "y*s", &buffer, &type_name)) return nullptr;
    auto found = vtype_index.find(type_name);
    if (found == vtype_index.end()) { PyBuffer_Release(&buffer); PyErr_SetString(PyExc_KeyError, type_name); return nullptr; }
    Json reader{(const char *)buffer.buf, (const char *)buffer.buf + buffer.len, {}};
    int32_t result;
    try {
        result = reader.record(found->second);
        reader.ws();
        if (reader.p != reader.end) reader.fail("trailing data");
    } catch (JsonError &) {
        PyBuffer_Release(&buffer);
        return nullptr;
    } catch (Fail &) {
        PyBuffer_Release(&buffer);
        return nullptr;
    }
    PyBuffer_Release(&buffer);
    return PyLong_FromLong(result);
}

PyObject *py_python_value(PyObject *, PyObject *index) {
    const long value = PyLong_AsLong(index);
    if (value == -1 && PyErr_Occurred()) return nullptr;
    if (value < 0 || (size_t)value >= vals.size()) { PyErr_SetString(PyExc_IndexError, "no such value"); return nullptr; }
    try {
        PyObject *made = python_value((int32_t)value);
        Py_INCREF(made);
        return made;
    } catch (Fail &) {
        return nullptr;
    }
}


// == the producer: one seat's stream of engine messages as frames ==================================================
// protocol.Producer.ingest, for the training interface: each record of a contextual message becomes a frame of the
// contract's Frame shape, its payloads values of the contract's types (decision ids made frame numbers, a decision
// without an observation holding its view's, a view without its map holding the previous view's, tile changes laid
// on the previous tiles). Its frames turn into contract Frames for the Python path and for checks.

enum FKind : int8_t { F_DECISION, F_VIEW, F_EVENT, F_CONSUMED, F_ISSUED, F_ACKNOWLEDGED, F_RESULT, F_CONTEXT,
                      F_CONTEXT_INVALIDATED, F_CONTEXT_OPENED, F_SUPERSEDED, F_TERMINAL, F_SUBMITTED, F_KINDS };
const char *KIND_NAMES[F_KINDS] = {"decision", "view", "event", "consumed", "issued", "acknowledged", "result", "context",
                                   "context_invalidated", "context_opened", "superseded", "terminal", "submitted"};

struct NFrame {
    FKind kind;
    int32_t seq = 0, day = 0;
    int32_t observation = -1, context = -1, offers = -1, action = -1, result = -1, event = -1;  // values
    int32_t decision_seq = -1;
    int64_t revision = -1, command_index = -1;
    bool has_revision = false, has_command = false;
    int32_t consumer = -1, reason = -1, outcome = -1;  // strings
    int8_t accepted = -1;
    int32_t hero_threats = -1;  // a decision's per-hero threat levels (Frame.hero_threats): a tuple of (stack, hero, level), -1 for None
};

struct Producer {
    PyObject_HEAD
    std::vector<NFrame> *frames;
    std::unordered_map<int64_t, int32_t> *decision_ids;
    std::string *episode;
    int64_t player = 0, protocol = 0, current_id = -1;
    int32_t view = -1, terminal = -1, gold_mine_captures = 0;
    bool ready = false, has_current = false;
    std::string *interface, *history_schema, *action_schema, *army_information;
    PyObject *python_frames;  // list: contract Frames made so far (frames before ``made`` are converted)
};

int32_t type_named(const char *name) {
    auto found = vtype_index.find(name);
    if (found == vtype_index.end()) { PyErr_Format(PyExc_KeyError, "contract type %s", name); throw Fail(); }
    return found->second;
}

int32_t field_of_name(int32_t type, const char *name);

int32_t field_of(int32_t type, const char *name) {  // name is a literal: its address names it
    static std::unordered_map<uint64_t, int32_t> cache;
    const uint64_t key = ((uint64_t)(uint32_t)type << 48) ^ (uint64_t)(uintptr_t)name;
    auto hit = cache.find(key);
    if (hit != cache.end()) return hit->second;
    const int32_t index = field_of_name(type, name);
    cache.emplace(key, index);
    return index;
}

int32_t field_of_name(int32_t type, const char *name) {
    const VType &found = vtypes[(size_t)type];
    auto entry = found.by_name.find(name);
    if (entry == found.by_name.end()) { PyErr_Format(PyExc_KeyError, "field %s.%s", found.name.c_str(), name); throw Fail(); }
    return entry->second;
}

struct Types {  // indices of the types and fields the producer reads
    int32_t observation, offers, context, action, result, event, window, hero, town, tile;
    int32_t o_size, o_tiles, o_objects, o_heroes, o_towns, o_window, o_own_armies;
    int32_t w_context, w_town_panel, w_armies, w_stack_panel, w_dialog_panel, w_capability_controls, w_capability_panel;
    int32_t c_kind, h_handle, h_in_garrison, t_handle, tile_position;
    int32_t event_kind, event_notice;
    bool ready = false;
} T;

void prepare_types() {
    if (T.ready) return;
    T.observation = type_named("Observation"); T.offers = type_named("Offers"); T.context = type_named("Context");
    T.action = type_named("Action"); T.result = type_named("Result"); T.event = type_named("VisibleEvent");
    T.window = type_named("Window"); T.hero = type_named("Hero"); T.town = type_named("Town"); T.tile = type_named("Tile");
    T.o_size = field_of(T.observation, "size"); T.o_tiles = field_of(T.observation, "tiles");
    T.o_objects = field_of(T.observation, "objects"); T.o_heroes = field_of(T.observation, "heroes");
    T.o_towns = field_of(T.observation, "towns"); T.o_window = field_of(T.observation, "window");
    T.o_own_armies = field_of(T.observation, "own_armies");
    T.w_context = field_of(T.window, "context"); T.w_town_panel = field_of(T.window, "town_panel");
    T.w_armies = field_of(T.window, "armies"); T.w_stack_panel = field_of(T.window, "stack_panel");
    T.w_dialog_panel = field_of(T.window, "dialog_panel"); T.w_capability_controls = field_of(T.window, "capability_controls");
    T.w_capability_panel = field_of(T.window, "capability_panel");
    typed_window_type = T.window;
    T.c_kind = field_of(T.context, "kind"); T.h_handle = field_of(T.hero, "handle"); T.h_in_garrison = field_of(T.hero, "in_garrison");
    T.t_handle = field_of(T.town, "handle"); T.tile_position = field_of(T.tile, "position");
    T.event_kind = field_of(T.event, "kind"); T.event_notice = field_of(T.event, "notice");
    T.ready = true;
}

inline const Val &V(int32_t index) { return vals[(size_t)index]; }
inline int32_t field(int32_t value, int32_t index) { return V(value).items[(size_t)index]; }
inline bool str_is_text(int32_t value, const char *text) {  // a value is this str (text not a literal)
    const Val &item = V(value);
    return item.kind == V_STR && strings[(size_t)item.string] == text;
}
inline bool str_is_id(int32_t value, int32_t id) {
    const Val &item = V(value);
    return item.kind == V_STR && item.string == id;
}
// The string id of a literal, interned once per place it is written (strings are never dropped); and a value
// compared with a literal by that id. ``"" lit`` admits only literals.
#define LIT_ID(lit) ([]() -> int32_t { static const int32_t lit_id = string_id("" lit, sizeof(lit) - 1); return lit_id; }())
#define str_is(value, lit) str_is_id((value), LIT_ID(lit))

int32_t default_context() {  // Context()
    static int32_t made = -1;
    static uint64_t made_generation = 0;
    if (made_generation != value_generation) { made = -1; made_generation = value_generation; }
    if (made < 0) {
        std::vector<int32_t> items;
        for (const VField &item : vtypes[(size_t)T.context].fields) items.push_back(item.fallback);
        made = v_items(V_RECORD, T.context, items);
    }
    return made;
}

int32_t record_of(int32_t type, std::vector<std::pair<const char *, int32_t>> given) {
    const VType &found = vtypes[(size_t)type];
    std::vector<int32_t> items;
    for (const VField &item : found.fields) items.push_back(item.fallback);
    for (auto &entry : given) items[(size_t)field_of(type, entry.first)] = entry.second;
    for (int32_t item : items) if (item < 0) { PyErr_Format(PyExc_ValueError, "Missing %s fields", found.name.c_str()); throw Fail(); }
    return v_items(V_RECORD, type, items);
}

int32_t other_level_context() {  // Context(other_level=True): the map shown on each hero's other level
    static int32_t made = -1;
    static uint64_t made_generation = 0;
    if (made_generation != value_generation) { made = -1; made_generation = value_generation; }
    if (made < 0) made = record_of(T.context, {{"other_level", v_true}});
    return made;
}

int32_t level_switch_of(int32_t observation) {  // Observation.level_switch: v_none, v_false or v_true
    return field(observation, field_of(T.observation, "level_switch"));
}

int32_t map_context(int32_t observation) {  // Observation.context without a window
    return level_switch_of(observation) == v_true ? other_level_context() : default_context();
}

int32_t str_value(const std::string &text) { return v_scalar(V_STR, 0, string_id(text.data(), text.size())); }

int32_t offers_of(int32_t observation, const std::string &action_schema) {  // Offers.from_observation (v8 profile)
    static std::unordered_map<int64_t, int32_t> built;
    FRESH(built);
    const int64_t key = ((int64_t)observation << 20) ^ (int64_t)string_id(action_schema.data(), action_schema.size());
    auto found = built.find(key);
    if (found != built.end()) return found->second;
    const int32_t window = field(observation, T.o_window);
    const bool windowed = V(window).kind == V_RECORD;
    const int32_t context = windowed ? field(window, T.w_context) : map_context(observation);
    const bool map = str_is(field(context, T.c_kind), "map");
    std::vector<int32_t> movable;
    if (map)
        for (int32_t hero : V(field(observation, T.o_heroes)).items)
            if (V(field(hero, T.h_in_garrison)).kind != V_BOOL || !V(field(hero, T.h_in_garrison)).number) movable.push_back(field(hero, T.h_handle));
    std::vector<std::pair<const char *, int32_t>> given = {
        {"context", context}, {"size", field(observation, T.o_size)}, {"schema", str_value(action_schema)},
        {"armies", windowed ? field(window, T.w_armies) : v_empty},
        {"stack_panel", windowed ? field(window, T.w_stack_panel) : v_none},
        {"movable_hero_refs", movable.empty() ? v_empty : v_items(V_TUPLE, -1, movable)},
        {"dialog_panel", windowed ? field(window, T.w_dialog_panel) : v_none},
        {"capability_controls", windowed ? field(window, T.w_capability_controls) : v_empty},
        {"capability_panel", windowed ? field(window, T.w_capability_panel) : v_none}};
    if (!map) {
        given.push_back({"panel", field(window, T.w_town_panel)});
    } else {
        std::vector<int32_t> heroes, towns;
        for (int32_t hero : V(field(observation, T.o_heroes)).items) heroes.push_back(field(hero, T.h_handle));
        for (int32_t town : V(field(observation, T.o_towns)).items) towns.push_back(field(town, T.t_handle));
        given.push_back({"hero_refs", heroes.empty() ? v_empty : v_items(V_TUPLE, -1, heroes)});
        given.push_back({"town_refs", towns.empty() ? v_empty : v_items(V_TUPLE, -1, towns)});
        if (level_switch_of(observation) != v_none) given.push_back({"level_switch", v_true});
    }
    const int32_t offers = record_of(T.offers, given);
    built.emplace(key, offers);
    return offers;
}

std::unordered_map<int32_t, std::unordered_map<int32_t, int32_t>> tile_places;  // tile tuple -> position value -> place

int32_t changed_tiles(int32_t previous, const std::vector<int32_t> &changes) {  // contract._changed_tiles
    if (changes.empty()) return previous;
    std::unordered_map<int32_t, int32_t> places;  // a copy: the table below is changed before this function ends
    {
        auto known = tile_places.find(previous);
        if (known != tile_places.end()) places = known->second;
        else for (size_t place = 0; place < V(previous).items.size(); place++)
            places.emplace(field(V(previous).items[place], T.tile_position), (int32_t)place);
    }
    std::vector<int32_t> items = V(previous).items;
    std::vector<bool> replaced(items.size(), false);
    for (int32_t tile : changes) {
        auto found = places.find(field(tile, T.tile_position));
        if (found == places.end() || replaced[(size_t)found->second] || items[(size_t)found->second] == tile) {
            PyErr_SetString(PyExc_ValueError, "A changed tile must replace a different tile of the previous view, once");
            throw Fail();
        }
        replaced[(size_t)found->second] = true;
        items[(size_t)found->second] = tile;
    }
    const int32_t made = v_items(V_TUPLE, -1, items);
    if (tile_places.size() > 64) tile_places.clear();
    tile_places[made] = std::move(places);  // a changed tile keeps its position
    return made;
}

struct Envelope {
    int64_t protocol = -1, player = -1;
    std::string type, episode, interface, history_schema, action_schema, army_information, message;
    bool has_army_information = false;
};

// == typed own armies (the table SocketPolicyTransport.h declares as "HEROES03") ====================================
// A hosted engine in this process may name a view's own armies by the number of a list it holds as typed data
// ("own_armies": N) instead of writing them as JSON. While its message is folded the seat asks for a list it has
// not built and builds the value the JSON decoder would build from the same armies: the same scalars, records in
// the schema's field order with their defaults, the same tuples. Values are interned, so the value is that one.
// A list's number is never given to other contents in the engine's process, so a view's text names its contents.

struct HeroesOwnStack {  // contract.OwnArmyStack
    int64_t slot, creature, count, attack, defense, damage_min, damage_max, health, speed, shots, casts, morale, luck;
    uint8_t shooter, flying, undead;
    const char *name_text_id;
    size_t name_size;
};
struct HeroesOwnArmy {  // contract.OwnArmy
    const char *subject;
    size_t subject_size;
    const char *role;
    size_t role_size;
    const HeroesOwnStack *stacks;
    size_t count;
};
struct HeroesArmyList { uint64_t number; const HeroesOwnArmy *armies; size_t count; };
// A table of "HEROES04" also reads the open army window's rows as typed data: a window's "armies" may name the
// number of a list of them (contract.ArmyView and ArmySlot; a slot without a creature has has_creature 0).
struct HeroesArmySlot {
    const char *ref;
    size_t ref_size;
    int64_t slot, creature, count;
    uint8_t has_creature;
};
struct HeroesArmyRow {
    const char *ref;
    size_t ref_size;
    const char *role;
    size_t role_size;
    const char *subject;
    size_t subject_size;
    uint8_t requires_nonempty;
    const HeroesArmySlot *slots;
    size_t count;
};
struct HeroesRowList { uint64_t number; const HeroesArmyRow *rows; size_t count; };
struct HeroesTypedSource {
    void *context;
    const HeroesArmyList *(*armies)(void *context, uint64_t number);
    const HeroesRowList *(*rows)(void *context, uint64_t number);
};

thread_local const HeroesTypedSource *typed_source = nullptr;  // while this thread folds a message naming typed parts
std::unordered_map<int64_t, int32_t> typed_armies;  // list number -> value, for typed_generation
std::unordered_map<int64_t, int32_t> typed_rows;  // row list number -> value, for typed_generation
uint64_t typed_generation = 0;

void typed_fresh() {  // the values a cache names stand only for the generation they were made in
    if (typed_generation == value_generation) return;
    typed_armies.clear();
    typed_rows.clear();
    typed_generation = value_generation;
}

enum StackField { SF_NONE, SF_SLOT, SF_CREATURE, SF_COUNT, SF_NAME, SF_ATTACK, SF_DEFENSE, SF_DAMAGE_MIN, SF_DAMAGE_MAX,
                  SF_HEALTH, SF_SPEED, SF_SHOTS, SF_CASTS, SF_MORALE, SF_LUCK, SF_SHOOTER, SF_FLYING, SF_UNDEAD };

void typed_complete(int32_t type_index, std::vector<int32_t> &items) {  // the defaults record() gives a missing field
    const VType &type = vtypes[(size_t)type_index];
    for (size_t i = 0; i < items.size(); i++) {
        if (items[i] >= 0) continue;
        if (type.fields[i].fallback < 0) {
            PyErr_Format(PyExc_ValueError, "Missing or invalid %s fields", type.name.c_str());
            throw Fail();
        }
        items[i] = type.fields[i].fallback;
    }
}

int32_t typed_own_armies(int64_t number) {
    typed_fresh();
    auto found = typed_armies.find(number);
    if (found != typed_armies.end()) return found->second;
    const HeroesArmyList *list = typed_source && number >= 0 ? typed_source->armies(typed_source->context, (uint64_t)number) : nullptr;
    if (!list || list->number != (uint64_t)number) {
        PyErr_SetString(PyExc_ValueError, "A view names own armies its engine does not hold");
        throw Fail();
    }
    static int32_t t_army = -1, t_stack = -1, f_subject = -1, f_role = -1, f_slots = -1;
    static std::vector<StackField> stack_fields;
    if (t_army < 0) {
        t_stack = type_named("OwnArmyStack");
        const int32_t army = type_named("OwnArmy");
        static const std::pair<const char *, StackField> names[] = {
            {"slot", SF_SLOT}, {"creature", SF_CREATURE}, {"count", SF_COUNT}, {"name_text_id", SF_NAME},
            {"attack", SF_ATTACK}, {"defense", SF_DEFENSE}, {"damage_min", SF_DAMAGE_MIN}, {"damage_max", SF_DAMAGE_MAX},
            {"health", SF_HEALTH}, {"speed", SF_SPEED}, {"shots", SF_SHOTS}, {"casts", SF_CASTS}, {"morale", SF_MORALE},
            {"luck", SF_LUCK}, {"shooter", SF_SHOOTER}, {"flying", SF_FLYING}, {"undead", SF_UNDEAD}};
        for (const VField &field : vtypes[(size_t)t_stack].fields) {
            StackField code = SF_NONE;
            for (const auto &[name, which] : names) if (field.name == name) code = which;
            stack_fields.push_back(code);
        }
        const VType &type = vtypes[(size_t)army];
        for (size_t i = 0; i < type.fields.size(); i++) {
            if (type.fields[i].name == "subject") f_subject = (int32_t)i;
            else if (type.fields[i].name == "role") f_role = (int32_t)i;
            else if (type.fields[i].name == "slots") f_slots = (int32_t)i;
        }
        if (f_subject < 0 || f_role < 0 || f_slots < 0) { PyErr_SetString(PyExc_ValueError, "OwnArmy fields"); throw Fail(); }
        t_army = army;
    }
    std::vector<int32_t> armies;
    armies.reserve(list->count);
    for (size_t a = 0; a < list->count; a++) {
        const HeroesOwnArmy &army = list->armies[a];
        std::vector<int32_t> stacks;
        stacks.reserve(army.count);
        for (size_t k = 0; k < army.count; k++) {
            const HeroesOwnStack &stack = army.stacks[k];
            std::vector<int32_t> items(stack_fields.size(), -1);
            for (size_t i = 0; i < stack_fields.size(); i++) {
                int64_t number_value = 0;
                switch (stack_fields[i]) {
                    case SF_NONE: continue;
                    case SF_NAME: items[i] = v_scalar(V_STR, 0, string_id(stack.name_text_id, stack.name_size)); continue;
                    case SF_SHOOTER: items[i] = stack.shooter ? v_true : v_false; continue;
                    case SF_FLYING: items[i] = stack.flying ? v_true : v_false; continue;
                    case SF_UNDEAD: items[i] = stack.undead ? v_true : v_false; continue;
                    case SF_SLOT: number_value = stack.slot; break;
                    case SF_CREATURE: number_value = stack.creature; break;
                    case SF_COUNT: number_value = stack.count; break;
                    case SF_ATTACK: number_value = stack.attack; break;
                    case SF_DEFENSE: number_value = stack.defense; break;
                    case SF_DAMAGE_MIN: number_value = stack.damage_min; break;
                    case SF_DAMAGE_MAX: number_value = stack.damage_max; break;
                    case SF_HEALTH: number_value = stack.health; break;
                    case SF_SPEED: number_value = stack.speed; break;
                    case SF_SHOTS: number_value = stack.shots; break;
                    case SF_CASTS: number_value = stack.casts; break;
                    case SF_MORALE: number_value = stack.morale; break;
                    case SF_LUCK: number_value = stack.luck; break;
                }
                items[i] = v_scalar(V_INT, number_value);
            }
            typed_complete(t_stack, items);
            stacks.push_back(v_items(V_RECORD, t_stack, std::move(items)));
        }
        std::vector<int32_t> fields(vtypes[(size_t)t_army].fields.size(), -1);
        fields[(size_t)f_subject] = v_scalar(V_STR, 0, string_id(army.subject, army.subject_size));
        fields[(size_t)f_role] = v_scalar(V_STR, 0, string_id(army.role, army.role_size));
        fields[(size_t)f_slots] = stacks.empty() ? v_empty : v_items(V_TUPLE, -1, std::move(stacks));
        typed_complete(t_army, fields);
        armies.push_back(v_items(V_RECORD, t_army, std::move(fields)));
    }
    const int32_t value = armies.empty() ? v_empty : v_items(V_TUPLE, -1, std::move(armies));
    if (typed_armies.size() > 4096) typed_armies.clear();
    typed_armies.emplace(number, value);
    return value;
}

// The value of a window's "armies" that names the typed list ``number``: a tuple of ArmyView records, each with its
// tuple of ArmySlot records, as the JSON decoder builds them from the same rows.
int32_t typed_window_rows(int64_t number) {
    typed_fresh();
    auto found = typed_rows.find(number);
    if (found != typed_rows.end()) return found->second;
    const HeroesRowList *list = typed_source && typed_source->rows && number >= 0
        ? typed_source->rows(typed_source->context, (uint64_t)number) : nullptr;
    if (!list || list->number != (uint64_t)number) {
        PyErr_SetString(PyExc_ValueError, "A view names window rows its engine does not hold");
        throw Fail();
    }
    static int32_t t_view = -1, t_slot = -1, v_ref, v_role, v_subject, v_requires, v_slots, s_ref, s_slot, s_creature, s_count;
    if (t_view < 0) {
        t_slot = type_named("ArmySlot");
        s_ref = field_of(t_slot, "ref"); s_slot = field_of(t_slot, "slot");
        s_creature = field_of(t_slot, "creature"); s_count = field_of(t_slot, "count");
        const int32_t view = type_named("ArmyView");
        v_ref = field_of(view, "ref"); v_role = field_of(view, "role"); v_subject = field_of(view, "subject");
        v_requires = field_of(view, "requires_nonempty"); v_slots = field_of(view, "slots");
        t_view = view;
    }
    std::vector<int32_t> views;
    views.reserve(list->count);
    for (size_t r = 0; r < list->count; r++) {
        const HeroesArmyRow &row = list->rows[r];
        std::vector<int32_t> slots;
        slots.reserve(row.count);
        for (size_t k = 0; k < row.count; k++) {
            const HeroesArmySlot &slot = row.slots[k];
            std::vector<int32_t> items(vtypes[(size_t)t_slot].fields.size(), -1);
            items[(size_t)s_ref] = v_scalar(V_STR, 0, string_id(slot.ref, slot.ref_size));
            items[(size_t)s_slot] = v_scalar(V_INT, slot.slot);
            items[(size_t)s_creature] = slot.has_creature ? v_scalar(V_INT, slot.creature) : v_none;
            items[(size_t)s_count] = v_scalar(V_INT, slot.count);
            typed_complete(t_slot, items);
            slots.push_back(v_items(V_RECORD, t_slot, std::move(items)));
        }
        std::vector<int32_t> fields(vtypes[(size_t)t_view].fields.size(), -1);
        fields[(size_t)v_ref] = v_scalar(V_STR, 0, string_id(row.ref, row.ref_size));
        fields[(size_t)v_role] = v_scalar(V_STR, 0, string_id(row.role, row.role_size));
        fields[(size_t)v_subject] = v_scalar(V_STR, 0, string_id(row.subject, row.subject_size));
        fields[(size_t)v_requires] = row.requires_nonempty ? v_true : v_false;
        fields[(size_t)v_slots] = slots.empty() ? v_empty : v_items(V_TUPLE, -1, std::move(slots));
        typed_complete(t_view, fields);
        views.push_back(v_items(V_RECORD, t_view, std::move(fields)));
    }
    const int32_t value = views.empty() ? v_empty : v_items(V_TUPLE, -1, std::move(views));
    if (typed_rows.size() > 4096) typed_rows.clear();
    typed_rows.emplace(number, value);
    return value;
}

// A window's "armies" or "armies_number" while a typed source is given (Json::record): the member read after its
// key; answers the field it read (armies). "armies" names a list or holds the rows' JSON; "armies_number" names
// the list the check mode compares with that JSON (typed_window_check).
size_t typed_window_member(Json &reader, const std::string &key, std::vector<int32_t> &items, int32_t &checked) {
    const bool number_key = key == "armies_number";
    reader.expect(':');
    reader.ws();
    const bool named = reader.p < reader.end && *reader.p >= '0' && *reader.p <= '9';
    if (number_key) checked = typed_window_rows(reader.integer());
    else if (named) items[(size_t)T.w_armies] = typed_window_rows(reader.integer());
    else items[(size_t)T.w_armies] = reader.value(vtypes[(size_t)T.window].fields[(size_t)T.w_armies].spec);
    return (size_t)T.w_armies;
}

void typed_window_check(const std::vector<int32_t> &items, int32_t checked) {
    if (items[(size_t)T.w_armies] != checked) {
        PyErr_SetString(PyExc_ValueError, "Capture check: typed window rows differ from their JSON");
        throw Fail();
    }
}

// One observation object: the fields of Observation, a missing map taken from the previous view, tile changes
// laid on the previous view's tiles (decode_observation with unchanged_map).
// A field of the observation whose text is one met before for it decodes to the value decoded then, so it is not
// decoded again: the views alternate between the players, and a player's towns, map size, army information and
// resources repeat in nearly every view (a field under SUBTREE_MIN bytes escapes Json::value's memo). Two texts are
// kept a field, one for each player's views mostly; a reset of the values (value_generation) empties them. The text
// met again must be followed by what ends a value, so a number is never taken for a longer one.
struct FieldText { std::string text; int32_t value = -1; };
std::vector<std::array<FieldText, 2>> observation_fields;
std::vector<uint8_t> observation_field_next;
uint64_t observation_fields_generation = UINT64_MAX;

int32_t observation_field(Json &reader, size_t index, int32_t spec) {
    if (observation_fields_generation != value_generation) {
        observation_fields.clear();
        observation_field_next.clear();
        observation_fields_generation = value_generation;
    }
    if (observation_fields.size() <= index) {
        observation_fields.resize(index + 1);
        observation_field_next.resize(index + 1, 0);
    }
    reader.ws();
    const char *start = reader.p;
    const size_t left = (size_t)(reader.end - start);
    for (const FieldText &known : observation_fields[index]) {
        const size_t size = known.text.size();
        if (known.value < 0 || size >= left || std::memcmp(start, known.text.data(), size) != 0) continue;
        const char after = start[size];
        if (after == ',' || after == '}' || after == ' ' || after == '\n' || after == '\r' || after == '\t') {
            reader.p = start + size;
            return known.value;
        }
    }
    const int32_t value = reader.value(spec);
    FieldText &slot = observation_fields[index][observation_field_next[index]];
    observation_field_next[index] ^= 1;
    slot.text.assign(start, (size_t)(reader.p - start));
    slot.value = value;
    return value;
}

int32_t parse_observation(Json &reader, int32_t previous) {
    const VType &type = vtypes[(size_t)T.observation];
    std::vector<int32_t> items(type.fields.size(), -1);
    bool has_changes = false;
    std::vector<int32_t> changes;
    static int32_t own_index = -1;
    if (own_index < 0) {
        auto own = type.by_name.find("own_armies");
        if (own == type.by_name.end()) { PyErr_SetString(PyExc_ValueError, "Observation own_armies"); throw Fail(); }
        own_index = own->second;
    }
    int32_t checked = -1;  // the typed own armies the check mode names beside their JSON
    size_t sorted_guess = type.sorted_first;  // the engine writes the fields in the byte order of their names
    const size_t count = type.fields.size();
    reader.expect('{');
    if (!reader.take('}')) {
        do {
            const std::string key = reader.string();
            reader.expect(':');
            if (typed_source && (key == "own_armies" || key == "own_armies_number")) {
                reader.ws();
                if (key == "own_armies_number" || (reader.p < reader.end && *reader.p >= '0' && *reader.p <= '9')) {
                    const int32_t typed = typed_own_armies(reader.integer());
                    if (key == "own_armies") items[(size_t)own_index] = typed; else checked = typed;
                    sorted_guess = type.sorted_next[(size_t)own_index];
                    continue;
                }
            }
            if (key == "tile_changes") {
                has_changes = true;
                reader.expect('[');
                if (!reader.take(']')) { do changes.push_back(reader.record(T.tile)); while (reader.take(',')); reader.expect(']'); }
                continue;
            }
            size_t index = count;
            if (sorted_guess < count && type.fields[sorted_guess].name == key) index = sorted_guess;
            else if (auto found = type.by_name.find(key); found != type.by_name.end()) index = (size_t)found->second;
            if (index == count) { PyErr_SetString(PyExc_ValueError, "Unknown fields in Observation"); reader.fail("unknown field"); }
            items[index] = observation_field(reader, index, type.fields[index].spec);
            sorted_guess = type.sorted_next[index];
        } while (reader.take(','));
        reader.expect('}');
    }
    const bool has_tiles = items[(size_t)T.o_tiles] >= 0, has_objects = items[(size_t)T.o_objects] >= 0;
    if (has_changes) {
        if (previous < 0 || has_tiles || !has_objects) {
            PyErr_SetString(PyExc_ValueError, "Tile changes need the previous view's tiles and this view's objects");
            throw Fail();
        }
        items[(size_t)T.o_tiles] = changed_tiles(field(previous, T.o_tiles), changes);
    } else if (!has_tiles && !has_objects && previous >= 0) {
        items[(size_t)T.o_tiles] = field(previous, T.o_tiles);
        items[(size_t)T.o_objects] = field(previous, T.o_objects);
    }
    for (size_t i = 0; i < items.size(); i++) {
        if (items[i] >= 0) continue;
        if (type.fields[i].fallback < 0) { PyErr_SetString(PyExc_ValueError, "Incomplete observation"); throw Fail(); }
        items[i] = type.fields[i].fallback;
    }
    if (checked >= 0 && items[(size_t)own_index] != checked) {
        PyErr_SetString(PyExc_ValueError, "Capture check: typed own armies differ from their JSON");
        throw Fail();
    }
    return v_items(V_RECORD, T.observation, items);
}

// CGMine::flagMine sends this notice to the player taking ownership (protocol.Producer.ingest).
bool gold_mine_notice(int32_t event) {
    static int32_t notice_type = -1, n_mode, n_text, n_components, t_op, t_text_id, c_kind, c_resource;
    if (notice_type < 0) {
        notice_type = type_named("Notice");
        n_mode = field_of(notice_type, "display_mode"); n_text = field_of(notice_type, "text");
        n_components = field_of(notice_type, "components");
        const int32_t token = type_named("NoticeToken"), component = type_named("NoticeComponent");
        t_op = field_of(token, "op"); t_text_id = field_of(token, "text_id");
        c_kind = field_of(component, "kind"); c_resource = field_of(component, "resource");
    }
    if (!str_is(field(event, T.event_kind), "notice")) return false;
    const int32_t notice = field(event, T.event_notice);
    if (V(notice).kind != V_RECORD || !str_is(field(notice, n_mode), "auto")) return false;
    const std::vector<int32_t> &text = V(field(notice, n_text)).items;
    const std::vector<int32_t> &components = V(field(notice, n_components)).items;
    return text.size() == 1 && str_is(field(text[0], t_op), "append_text") && str_is(field(text[0], t_text_id), "core.mineevnt.6")
        && components.size() == 1 && str_is(field(components[0], c_kind), "resource_per_day")
        && str_is(field(components[0], c_resource), "gold");
}

// The raw text of an observation decodes to one value given the view before it when it names no map of its own,
// and to one value regardless of it otherwise: a text met again is not decoded again. The texts met again are
// recent ones (in whole games no hit was older than 64 texts), so the last TEXT_MEMO texts are kept, in a ring
// whose slots keep their strings' storage: a game no longer keeps every view's text (a quarter of a gigabyte).
struct TextMemo { uint64_t hash = 0; std::string text; int32_t previous = -1; int32_t value = -1; };
const size_t TEXT_MEMO = 64;
std::array<TextMemo, TEXT_MEMO> observation_texts;
size_t observation_text_next = 0;

int32_t observation_from_text(Json &reader, int32_t previous) {
    reader.ws();
    const char *start = reader.p;
    Json probe{reader.p, reader.end, {}};
    probe.skip();
    const size_t size = (size_t)(probe.p - start);
    uint64_t hash = 0x9E3779B97F4A7C15ULL ^ size;
    size_t i = 0;
    for (; i + 8 <= size; i += 8) {
        uint64_t word;
        memcpy(&word, start + i, 8);
        hash = (hash ^ word) * 0xff51afd7ed558ccdULL;
        hash ^= hash >> 32;
    }
    for (; i < size; i++) hash = (hash ^ (uint8_t)start[i]) * 1099511628211ULL;
    const std::string_view text(start, size);
    const int32_t context = previous;  // a view without its own map takes the previous view's
    hash ^= (uint64_t)(uint32_t)context * 0x9E3779B97F4A7C15ULL;
    for (const TextMemo &known : observation_texts)  // reset_values empties every slot (value -1)
        if (known.hash == hash && known.value >= 0 && known.previous == context && known.text == text) {
            reader.p = probe.p;
            return known.value;
        }
    const int32_t value = parse_observation(reader, previous);
    TextMemo &slot = observation_texts[observation_text_next];
    observation_text_next = (observation_text_next + 1) % TEXT_MEMO;
    slot.hash = hash; slot.text.assign(start, size); slot.previous = context; slot.value = value;
    return value;
}

void producer_failure(const char *text) { PyErr_SetString(PyExc_ValueError, text); throw Fail(); }

PyObject *native_failure = nullptr;  // protocol.NativeFailure

// A decision's per-hero threat levels, [[stack, hero, level], ...] or null (contract.Frame.hero_threats), checked as
// contract._validate_hero_threats checks them: -1 for null, else the value of the tuple of triples.
int32_t hero_threats_value(Json &reader) {
    if (reader.literal("null")) return -1;
    std::vector<int32_t> entries;
    std::set<std::pair<int32_t, int32_t>> seen;
    reader.expect('[');
    if (!reader.take(']')) {
        do {
            int32_t names[2];
            reader.expect('[');
            for (int32_t &name : names) {
                const std::string &text = reader.string();
                if (text.empty() || std::isspace((unsigned char)text.front()) || std::isspace((unsigned char)text.back())) producer_failure("Invalid handle");
                name = string_id(text.data(), text.size());
                reader.expect(',');
            }
            const int64_t level = reader.integer();
            reader.expect(']');
            if (level < 1 || level > 12) producer_failure("Invalid threat level");  // contract.THREAT_LEVELS
            if (!seen.insert({names[0], names[1]}).second) producer_failure("Duplicate stack and hero of a threat level");
            entries.push_back(v_items(V_TUPLE, -1, {v_scalar(V_STR, 0, names[0]), v_scalar(V_STR, 0, names[1]), v_scalar(V_INT, level)}));
        } while (reader.take(','));
        reader.expect(']');
    }
    return entries.empty() ? v_empty : v_items(V_TUPLE, -1, std::move(entries));
}

void ingest_record(Producer *self, Json &reader) {
    NFrame frame;
    int64_t native_id = -1;
    bool has_id = false, has_observation = false, has_threats = false;
    int kind = -1;
    reader.expect('{');
    // One pass: nothing read here depends on the kind (the decision id is mapped after the record).
    if (!reader.take('}')) {
        do {
            const std::string key = reader.string();
            reader.expect(':');
            if (key == "kind") {
                const std::string &name = reader.string();
                for (int k = 0; k < F_SUBMITTED; k++) if (name == KIND_NAMES[k]) kind = k;
                if (kind < 0) producer_failure("Unsupported contextual record kind");
            }
            else if (key == "day") frame.day = (int32_t)reader.integer();
            else if (key == "decision_id") { native_id = reader.integer(); has_id = true; }
            else if (key == "revision") { frame.revision = reader.integer(); frame.has_revision = true; }
            else if (key == "command_index") { frame.command_index = reader.integer(); frame.has_command = true; }
            else if (key == "accepted") { if (reader.literal("true")) frame.accepted = 1; else if (reader.literal("false")) frame.accepted = 0; else producer_failure("accepted"); }
            else if (key == "consumer") { const std::string &text = reader.string(); frame.consumer = string_id(text.data(), text.size()); }
            else if (key == "reason") { const std::string &text = reader.string(); frame.reason = string_id(text.data(), text.size()); }
            else if (key == "outcome") { const std::string &text = reader.string(); frame.outcome = string_id(text.data(), text.size()); }
            else if (key == "observation") { frame.observation = observation_from_text(reader, self->view); has_observation = true; }
            else if (key == "context") frame.context = reader.record(T.context);
            else if (key == "result") frame.result = reader.record(T.result);
            else if (key == "event") frame.event = reader.record(T.event);
            else if (key == "hero_threats") { frame.hero_threats = hero_threats_value(reader); has_threats = true; }
            else producer_failure("Unexpected or missing record fields");
        } while (reader.take(','));
        reader.expect('}');
    }
    if (kind < 0) producer_failure("Unsupported contextual record kind");
    if (has_threats && kind != F_DECISION) producer_failure("Unexpected or missing record fields");  // a decision's alone
    frame.kind = (FKind)kind;
    frame.seq = (int32_t)self->frames->size();
    if (has_id) {
        if (native_id < 0) producer_failure("decision_id must be a nonnegative native-local integer");
        if (frame.kind == F_DECISION) {
            if (self->decision_ids->count(native_id)) producer_failure("Repeated native decision_id");
        } else {
            auto found = self->decision_ids->find(native_id);
            if (found == self->decision_ids->end()) producer_failure("Unknown native decision reference");
            frame.decision_seq = found->second;
        }
    }
    if (frame.kind == F_DECISION) {
        if (!has_observation) {
            if (self->view < 0) producer_failure("A decision without an observation needs an earlier view");
            frame.observation = self->view;
        }
        frame.offers = offers_of(frame.observation, *self->action_schema);
    }
    self->frames->push_back(frame);
    if (frame.kind == F_VIEW) self->view = frame.observation;
    else if (frame.kind == F_DECISION) { (*self->decision_ids)[native_id] = frame.seq; self->current_id = native_id; self->has_current = true; }
    else if (frame.kind == F_RESULT || frame.kind == F_SUPERSEDED) self->has_current = false;
    else if (frame.kind == F_TERMINAL) self->terminal = frame.outcome;
    else if (frame.kind == F_EVENT && gold_mine_notice(frame.event)) self->gold_mine_captures++;
}

void ingest_message(Producer *self, const char *bytes, Py_ssize_t size) {
    prepare_types();
    IndexScope indexed(bytes, (size_t)size);
    Json reader{bytes, bytes + size, {}};
    Envelope envelope;
    const char *records_start = nullptr, *records_end = nullptr;
    reader.expect('{');
    if (!reader.take('}')) {
        do {
            const std::string key = reader.string();
            reader.expect(':');
            if (key == "protocol_version") envelope.protocol = reader.integer();
            else if (key == "type") envelope.type = reader.string();
            else if (key == "episode") envelope.episode = reader.string();
            else if (key == "player") envelope.player = reader.integer();
            else if (key == "interface") envelope.interface = reader.string();
            else if (key == "history_schema") envelope.history_schema = reader.string();
            else if (key == "action_schema") envelope.action_schema = reader.string();
            else if (key == "army_information") { envelope.army_information = reader.string(); envelope.has_army_information = true; }
            else if (key == "message") envelope.message = reader.string();
            else if (key == "records") { reader.ws(); records_start = reader.p; reader.skip(); records_end = reader.p; }
            else producer_failure("Unexpected envelope fields");
        } while (reader.take(','));
        reader.expect('}');
    }
    if (envelope.protocol != self->protocol) producer_failure("Contextual mode requires its explicit protocol_version");
    if (envelope.episode != *self->episode || envelope.player != self->player) producer_failure("Cross-player or cross-episode contextual envelope");
    if (envelope.type == "ready") {
        if (self->ready || envelope.interface != *self->interface || envelope.history_schema != *self->history_schema
                || envelope.action_schema != *self->action_schema || envelope.has_army_information != !self->army_information->empty()
                || envelope.army_information != *self->army_information)
            producer_failure("Duplicate ready or mismatched contextual schema");
        self->ready = true;
        return;
    }
    if (envelope.type == "error") {
        PyErr_SetString(native_failure ? native_failure : PyExc_ValueError, envelope.message.c_str());
        throw Fail();
    }
    if (envelope.type != "contextual" || !self->ready || !records_start) producer_failure("Expected a nonempty contextual record batch after ready");
    Json records{records_start, records_end, {}};
    records.expect('[');
    if (records.take(']')) producer_failure("Expected a nonempty contextual record batch after ready");
    do ingest_record(self, records); while (records.take(','));
    records.expect(']');
}

int Producer_init(Producer *self, PyObject *args, PyObject *) {
    const char *episode, *interface, *history_schema, *action_schema, *army_information;
    long long player, protocol;
    if (!PyArg_ParseTuple(args, "sLLssss", &episode, &player, &protocol, &interface, &history_schema, &action_schema,
                          &army_information))
        return -1;
    if (!self->frames) live_producers++;
    self->frames = new std::vector<NFrame>();
    self->decision_ids = new std::unordered_map<int64_t, int32_t>();
    self->episode = new std::string(episode);
    self->interface = new std::string(interface);
    self->history_schema = new std::string(history_schema);
    self->action_schema = new std::string(action_schema);
    self->army_information = new std::string(army_information);
    self->player = player;
    self->protocol = protocol;
    self->current_id = -1;  // tp_new zero-fills: the member initializers never ran
    self->view = -1;
    self->terminal = -1;
    self->gold_mine_captures = 0;
    self->ready = false;
    self->has_current = false;
    self->python_frames = PyList_New(0);
    return self->python_frames ? 0 : -1;
}

void Producer_dealloc(Producer *self) {
    if (self->frames) live_producers--;
    delete self->frames; delete self->decision_ids; delete self->episode; delete self->interface;
    delete self->history_schema; delete self->action_schema; delete self->army_information;
    Py_XDECREF(self->python_frames);
    Py_TYPE(self)->tp_free((PyObject *)self);
}

PyObject *Producer_ingest(Producer *self, PyObject *data) {
    Py_buffer buffer;
    if (PyObject_GetBuffer(data, &buffer, PyBUF_SIMPLE)) return nullptr;
    const size_t before = self->frames->size();
    try {
        ingest_message(self, (const char *)buffer.buf, buffer.len);
    } catch (JsonError &) {
        PyBuffer_Release(&buffer);
        return nullptr;
    } catch (Fail &) {
        PyBuffer_Release(&buffer);
        return nullptr;
    }
    PyBuffer_Release(&buffer);
    return PyLong_FromSize_t(self->frames->size() - before);
}

PyObject *python_frame(Producer *self, const NFrame &frame) {
    static int32_t frame_type = -1;
    if (frame_type < 0) frame_type = type_named("Frame");
    Ref keywords(PyDict_New());
    auto put = [&](const char *name, PyObject *value) {  // value borrowed
        if (PyDict_SetItemString(keywords.get(), name, value)) throw Fail();
    };
    auto put_new = [&](const char *name, PyObject *value) { Ref held(value); put(name, held.get()); };
    put_new("episode", PyUnicode_FromString(self->episode->c_str()));
    put_new("player", PyLong_FromLongLong(self->player));
    put_new("seq", PyLong_FromLong(frame.seq));
    put_new("day", PyLong_FromLong(frame.day));
    put_new("kind", PyUnicode_FromString(KIND_NAMES[frame.kind]));
    put_new("schema", PyUnicode_FromString(self->history_schema->c_str()));
    if (frame.observation >= 0) put("observation", python_value(frame.observation));
    if (frame.context >= 0) put("context", python_value(frame.context));
    if (frame.offers >= 0) put("offers", python_value(frame.offers));
    if (frame.action >= 0) put("action", python_value(frame.action));
    if (frame.result >= 0) put("result", python_value(frame.result));
    if (frame.event >= 0) put("event", python_value(frame.event));
    if (frame.decision_seq >= 0) put_new("decision_seq", PyLong_FromLong(frame.decision_seq));
    if (frame.has_revision) put_new("revision", PyLong_FromLongLong(frame.revision));
    if (frame.has_command) put_new("command_index", PyLong_FromLongLong(frame.command_index));
    if (frame.consumer >= 0) put("consumer", string_object(frame.consumer));
    if (frame.reason >= 0) put("reason", string_object(frame.reason));
    if (frame.outcome >= 0) put("outcome", string_object(frame.outcome));
    if (frame.accepted >= 0) put("accepted", frame.accepted ? Py_True : Py_False);
    if (frame.hero_threats >= 0) put("hero_threats", python_value(frame.hero_threats));
    Ref arguments(PyTuple_New(0));
    PyObject *made = PyObject_Call(vtypes[(size_t)frame_type].python, arguments.get(), keywords.get());
    if (!made) throw Fail();
    return made;
}

// python_frames(): the contract Frames of every frame so far (converted once, in order)
PyObject *Producer_python_frames(Producer *self, PyObject *) {
    try {
        for (size_t i = (size_t)PyList_GET_SIZE(self->python_frames); i < self->frames->size(); i++) {
            Ref made(python_frame(self, (*self->frames)[i]));
            if (PyList_Append(self->python_frames, made.get())) throw Fail();
        }
    } catch (Fail &) {
        return nullptr;
    }
    Py_INCREF(self->python_frames);
    return self->python_frames;
}

// submitted(action, day): the frame of the answer written to the engine, for the decision held now
PyObject *Producer_submitted(Producer *self, PyObject *args) {
    PyObject *action;
    long day;
    if (!PyArg_ParseTuple(args, "Ol", &action, &day)) return nullptr;
    try {
        prepare_types();
        int32_t decision = -1;
        for (size_t i = self->frames->size(); i-- > 0;) if ((*self->frames)[i].kind == F_DECISION) { decision = (int32_t)i; break; }
        if (decision < 0) producer_failure("Action does not match the current contextual request");
        NFrame frame;
        frame.kind = F_SUBMITTED;
        frame.seq = (int32_t)self->frames->size();
        frame.day = self->frames->empty() ? (int32_t)day : self->frames->back().day;  // PlayerHistory.emit: the history's day
        frame.decision_seq = decision;
        frame.action = value_of_python(action, [&] {
            for (size_t i = 0; i < specs.size(); i++) if (specs[i].kind == S_RECORD && specs[i].type == T.action) return (int32_t)i;
            producer_failure("no Action spec");
            return -1;
        }());
        self->frames->push_back(frame);
    } catch (Fail &) {
        return nullptr;
    }
    Py_RETURN_NONE;
}

PyObject *Producer_get(Producer *self, void *which) {
    switch ((intptr_t)which) {
        case 0: return PyLong_FromSize_t(self->frames->size());
        case 1: if (self->terminal < 0) Py_RETURN_NONE; try { PyObject *t = string_object(self->terminal); Py_INCREF(t); return t; } catch (Fail &) { return nullptr; }
        case 2: return PyBool_FromLong(self->ready);
        case 3: return PyLong_FromLong(self->gold_mine_captures);
        case 4: if (!self->has_current) Py_RETURN_NONE; return PyLong_FromLongLong(self->current_id);
        case 5: return PyLong_FromLong(self->frames->empty() ? 1 : self->frames->back().day);  // PlayerHistory.day
    }
    Py_RETURN_NONE;
}

PyObject *Producer_observation_ids(Producer *self, PyObject *) {  // tests: each frame's observation value, -1 without
    PyObject *out = PyList_New((Py_ssize_t)self->frames->size());
    if (!out) return nullptr;
    for (size_t i = 0; i < self->frames->size(); i++) PyList_SET_ITEM(out, (Py_ssize_t)i, PyLong_FromLong((*self->frames)[i].observation));
    return out;
}

PyGetSetDef Producer_getset[] = {
    {"frame_count", (getter)Producer_get, nullptr, nullptr, (void *)0},
    {"terminal", (getter)Producer_get, nullptr, nullptr, (void *)1},
    {"ready", (getter)Producer_get, nullptr, nullptr, (void *)2},
    {"gold_mine_captures", (getter)Producer_get, nullptr, nullptr, (void *)3},
    {"current_id", (getter)Producer_get, nullptr, nullptr, (void *)4},
    {"day", (getter)Producer_get, nullptr, nullptr, (void *)5},
    {nullptr, nullptr, nullptr, nullptr, nullptr}};

PyObject *Producer_answer_forward(PyObject *self, PyObject *arg);
PyObject *Producer_submit_forward(PyObject *self, PyObject *arg);
PyObject *Producer_open_forward(PyObject *self, PyObject *);

PyMethodDef Producer_methods[] = {
    {"ingest", (PyCFunction)Producer_ingest, METH_O, "ingest(bytes): fold one engine message; the number of new frames"},
    {"python_frames", (PyCFunction)Producer_python_frames, METH_NOARGS, "the contract Frames so far"},
    {"submitted", (PyCFunction)Producer_submitted, METH_VARARGS, "submitted(action, day): the frame of an answer sent"},
    {"observation_ids", (PyCFunction)Producer_observation_ids, METH_NOARGS, "each frame's observation value (tests)"},
    {"answer", (PyCFunction)Producer_answer_forward, METH_O, "answer(action value): the response line"},
    {"submit", (PyCFunction)Producer_submit_forward, METH_O, "submit(action value): the frame of an answer sent"},
    {"open", (PyCFunction)Producer_open_forward, METH_NOARGS, "(open decision frame or -1, answered)"},
    {nullptr, nullptr, 0, nullptr}};

PyTypeObject ProducerType = {PyVarObject_HEAD_INIT(nullptr, 0)};

PyObject *py_set_native_failure(PyObject *, PyObject *type) {
    Py_XDECREF(native_failure);
    native_failure = type;
    Py_INCREF(type);
    Py_RETURN_NONE;
}

// == semantic trees of values ======================================================================================
// policy._semantic of the contract object a value stands for, memoized by value: a value's tree is built once.

std::vector<int32_t> tree_of_value;  // value -> tree, -1 until built
std::vector<int8_t> plan_ready;
std::vector<Plan> value_plans;       // by type index
struct SpecialTypes { int32_t recruitment = -1, tavern = -1, stack = -1, dialog = -1, dialog_choice = -1, notice = -1; bool ready = false; } ST;
struct PanelFields {
    int32_t offers, selected_offer_ref, selected_upgrade_ref, stock, unit_cost, slider_max, destination, selected_detail,
        gold_cost, recruit_status, parent_context, source, total_cost, affordable, family, text, components, selection,
        cancel, choices, display_mode, ref_recruit, ref_tavern, ref_upgrade;
} PF;

int32_t vsemantic(int32_t value);

Plan &value_plan(int32_t type) {
    if ((size_t)type >= value_plans.size()) { value_plans.resize(vtypes.size()); plan_ready.resize(vtypes.size(), 0); }
    if (!plan_ready[(size_t)type]) {
        Plan &plan = plan_of((PyTypeObject *)vtypes[(size_t)type].python);  // policy._field_plan of the dataclass
        value_plans[(size_t)type] = plan;
        // each field's index in the value
        plan_ready[(size_t)type] = 1;
    }
    return value_plans[(size_t)type];
}

int32_t field_index(int32_t type, PyObject *name) {
    Py_ssize_t size;
    const char *chars = PyUnicode_AsUTF8AndSize(name, &size);
    return vtypes[(size_t)type].by_name.at(std::string(chars, (size_t)size));
}

void prepare_special() {
    if (ST.ready) return;
    ST.recruitment = type_named("RecruitmentPanel"); ST.tavern = type_named("TavernPanel"); ST.stack = type_named("StackPanel");
    ST.dialog = type_named("DialogPanel"); ST.dialog_choice = type_named("DialogChoice"); ST.notice = type_named("Notice");
    ST.ready = true;
}

int32_t vtext(int32_t value) {  // _text of a str value
    const std::string &text = strings[(size_t)V(value).string];
    return text_node(text.data(), (Py_ssize_t)text.size());
}

int32_t vnumber(int32_t value) {  // _number of an int value: float(int)
    return number_node((double)V(value).number);
}

int32_t vfield_named(int32_t value, int32_t type, const char *name) { return field(value, field_of(type, name)); }

// A field by a literal name: each place in the code remembers the type it last met there and the field's index,
// so a place that meets one type pays for one lookup. The seats run one at a time (under the interpreter's lock).
struct FieldSite { int32_t type = -1, index = -1; };
inline int32_t vfield_at(int32_t value, int32_t type, const char *name, FieldSite &site) {
    if (type != site.type) { site.index = field_of(type, name); site.type = type; }
    return field(value, site.index);
}
#define FIELD_SITE []() -> FieldSite & { static FieldSite site; return site; }()
#define vfield(value, type, lit) vfield_at((value), (type), "" lit, FIELD_SITE)

int32_t vcards(int32_t panel, int32_t type, const char *selected_name, const char *card_tag, const char *set_name) {
    const int32_t selected = vfield_named(panel, type, selected_name);
    const std::vector<int32_t> offers = V(vfield(panel, type, "offers")).items;
    std::vector<int32_t> out;
    const int32_t tag = text_node(card_tag);
    for (int32_t card : offers) {
        const int32_t card_type = V(card).type;
        const int32_t ref = vfield(card, card_type, "ref");
        out.push_back(node(tag, {vsemantic(card), truth(ref == selected)}));
    }
    return sorted_set(set_name, out);
}

int32_t vdialog_choice(int32_t panel, int32_t choice) {
    const int32_t choice_type = V(choice).type;
    const int32_t kind = vfield(choice, choice_type, "kind");
    int32_t component;
    if (str_is(kind, "select_component")) {
        const int64_t index = V(vfield(choice, choice_type, "component_index")).number;
        const std::vector<int32_t> &components = V(vfield(panel, ST.dialog, "components")).items;
        if (index < 0 || (size_t)index >= components.size()) { PyErr_SetString(PyExc_IndexError, "tuple index out of range"); throw Fail(); }
        component = vsemantic(components[(size_t)index]);
    } else {
        component = node("absent");
    }
    return node("dialog_choice", {vtext(kind), component});
}

int32_t vspecial(int32_t value) {
    prepare_special();
    const int32_t type = V(value).type;
    if (type == ST.recruitment) {
        const int32_t set = vcards(value, type, "selected_offer_ref", "card", "cards");
        return node("recruitment", {set, node("stock", {vnumber(vfield(value, type, "stock"))}),
                                    node("unit_cost", {vsemantic(vfield(value, type, "unit_cost"))}),
                                    node("slider_max", {vnumber(vfield(value, type, "slider_max"))}),
                                    vsemantic(vfield(value, type, "destination"))});
    }
    if (type == ST.tavern) {
        const int32_t set = vcards(value, type, "selected_offer_ref", "card", "cards");
        return node("tavern", {set, node("selected_detail", {vsemantic(vfield(value, type, "selected_detail"))}),
                               node("gold_cost", {vnumber(vfield(value, type, "gold_cost"))}),
                               node("recruit_status", {vtext(vfield(value, type, "recruit_status"))})});
    }
    if (type == ST.stack) {
        const int32_t first = vsemantic(vfield(value, type, "parent_context")), second = vsemantic(vfield(value, type, "source"));
        const int32_t set = vcards(value, type, "selected_upgrade_ref", "upgrade", "offers");
        return node("stack_panel", {first, second, set, node("total_cost", {vsemantic(vfield(value, type, "total_cost"))}),
                                    node("affordable", {vsemantic(vfield(value, type, "affordable"))})});
    }
    if (type == ST.dialog) {
        const int32_t family = vtext(vfield(value, type, "family")), text = vsemantic(vfield(value, type, "text"));
        std::vector<int32_t> components;
        for (int32_t item : V(vfield(value, type, "components")).items) components.push_back(vsemantic(item));
        const int32_t component_set = sorted_set("components", components);
        const int32_t selection = node("selection", {vsemantic(vfield(value, type, "selection"))});
        const int32_t cancel = node("cancel", {vsemantic(vfield(value, type, "cancel"))});
        std::vector<int32_t> choices;
        for (int32_t item : V(vfield(value, type, "choices")).items) choices.push_back(vdialog_choice(value, item));
        return node("dialog_panel", {family, text, component_set, selection, cancel, sorted_set("choices", choices)});
    }
    if (type == ST.dialog_choice) { PyErr_SetString(PyExc_ValueError, "Dialog choice requires its displayed component binding"); throw Fail(); }
    if (type == ST.notice) {
        const int32_t mode = vtext(vfield(value, type, "display_mode"));
        std::vector<int32_t> tokens, components;
        for (int32_t item : V(vfield(value, type, "text")).items) tokens.push_back(vsemantic(item));
        const int32_t ordered = interior_node(ORDERED, text_node("notice_text"), tokens);
        for (int32_t item : V(vfield(value, type, "components")).items) components.push_back(vsemantic(item));
        return node("notice", {mode, ordered, sorted_set("components", components)});
    }
    return -1;
}

int32_t category_of(int64_t number) {
    const std::string text = "category:" + std::to_string(number);
    return text_node(text.data(), (Py_ssize_t)text.size());
}

int32_t vsemantic(int32_t value) {
    if ((size_t)value < tree_of_value.size() && tree_of_value[(size_t)value] >= 0) return tree_of_value[(size_t)value];
    const Val &item = V(value);
    int32_t tree;
    switch (item.kind) {
        case V_NONE: tree = node("absent"); break;
        case V_BOOL: tree = truth(item.number != 0); break;
        case V_INT: tree = vnumber(value); break;
        case V_STR: tree = vtext(value); break;
        case V_TUPLE: {
            const std::vector<int32_t> items = item.items;
            std::vector<int32_t> children;
            for (int32_t entry : items) children.push_back(vsemantic(entry));
            tree = interior_node(ORDERED, text_node("tuple"), children);
            break;
        }
        default: {
            tree = vspecial(value);
            if (tree >= 0) break;
            const int32_t type = V(value).type;
            Plan &plan = value_plan(type);
            std::vector<int32_t> children;
            for (const Plan::Field &entry : plan.fields) {
                const int32_t raw = field(value, field_index(type, entry.name));
                const Val &raw_value = V(raw);
                if (entry.absent_skipped && raw_value.kind == V_NONE) continue;
                int32_t encoded;
                if (entry.category && raw_value.kind == V_INT) {
                    encoded = category_of(raw_value.number);
                } else if (entry.amount && raw_value.kind == V_INT) {
                    encoded = str_is(vfield(value, type, "kind"), "world_object") ? category_of(raw_value.number) : vsemantic(raw);
                } else if (entry.as_set && raw_value.kind == V_TUPLE) {
                    const std::vector<int32_t> items = raw_value.items;
                    std::vector<int32_t> members;
                    for (int32_t member : items) members.push_back(vsemantic(member));
                    encoded = sorted_set(entry.tag, members);
                } else {
                    encoded = vsemantic(raw);
                }
                children.push_back(node(entry.tag, {encoded}));
            }
            tree = node(plan.type_tag, children);
        }
    }
    if ((size_t)value >= tree_of_value.size()) tree_of_value.resize(vals.size() + 4096, -1);
    tree_of_value[(size_t)value] = tree;
    return tree;
}

// observation trees of values (policy._observation_semantics)
std::unordered_map<int32_t, std::unordered_map<int32_t, int32_t>> handle_tables;  // observation -> handle string -> entry

std::unordered_map<int32_t, std::unordered_map<int32_t, int32_t>> handles_by_tuple;  // tuple -> handle string -> its first entry

const std::unordered_map<int32_t, int32_t> &handles_of(int32_t tuple) {  // a view usually carries the tuples of the one before
    auto found = handles_by_tuple.find(tuple);
    if (found != handles_by_tuple.end()) return found->second;
    if (handles_by_tuple.size() >= 4096) handles_by_tuple.clear();  // references are used before the next call
    std::unordered_map<int32_t, int32_t> table;
    for (int32_t entry : V(tuple).items) table.emplace(V(vfield(entry, V(entry).type, "handle")).string, entry);
    return handles_by_tuple.emplace(tuple, std::move(table)).first->second;
}

int32_t vsubject(int32_t observation, int32_t ref) {  // policy._subject: the first hero, town or object with the handle
    if (observation < 0 || V(ref).kind == V_NONE) return node("unresolved_reference");
    if (V(ref).kind != V_STR) return node("unresolved_reference");
    const int32_t handle = V(ref).string;
    for (int32_t group : {field(observation, T.o_heroes), field(observation, T.o_towns), field(observation, T.o_objects)}) {
        const auto &table = handles_of(group);
        auto found = table.find(handle);
        if (found != table.end()) return vsemantic(found->second);
    }
    return node("unresolved_reference");
}

std::unordered_map<int32_t, int32_t> observation_trees;

void clear_value_trees() {
    tree_of_value.assign(tree_of_value.size(), -1);
    observation_trees.clear();
    value_plans.clear();
    plan_ready.clear();
}

int32_t vobservation_tree(int32_t observation) {
    auto known = observation_trees.find(observation);
    if (known != observation_trees.end()) return known->second;
    const int32_t window = field(observation, T.o_window);
    const bool windowed = V(window).kind == V_RECORD;
    std::vector<int32_t> heroes, towns;
    for (int32_t hero : V(field(observation, T.o_heroes)).items) heroes.push_back(vsemantic(hero));
    for (int32_t town : V(field(observation, T.o_towns)).items) towns.push_back(vsemantic(town));
    const int32_t size_node = node("size", {vsemantic(field(observation, T.o_size))});
    const int32_t resource_node = node("resources", {vsemantic(vfield(observation, T.observation, "resources"))});
    const int32_t hero_set = sorted_set("heroes", heroes), town_set = sorted_set("towns", towns);
    int32_t window_node = vsemantic(window);
    if (windowed) {
        const int32_t panel = field(window, T.w_capability_panel);
        if (V(panel).kind == V_RECORD) {
            const int32_t panel_type = V(panel).type;
            std::vector<int32_t> owned, bound;
            const int32_t owned_tag = text_node("owned_item");
            for (int32_t item : V(vfield(panel, panel_type, "items")).items)
                owned.push_back(node(owned_tag, {vsemantic(item), vsubject(observation, vfield(item, V(item).type, "subject"))}));
            for (int32_t choice : V(vfield(panel, panel_type, "choices")).items) {
                const int32_t choice_type = V(choice).type;
                const int32_t destination = vfield(choice, choice_type, "destination");
                bound.push_back(node("capability_choice", {vsemantic(choice), node("actor", {vsubject(observation, vfield(choice, choice_type, "subject"))}),
                                                           V(destination).kind != V_NONE ? node("recipient", {vsubject(observation, destination)}) : node("no_recipient")}));
            }
            window_node = node("capability_window", {window_node, sorted_set("bound_items", owned), sorted_set("bound_choices", bound),
                                                     node("inspected_object", {vsubject(observation, vfield(panel, panel_type, "inspected_subject"))})});
        }
    }
    const int32_t context = windowed ? field(window, T.w_context) : map_context(observation);
    const int32_t subject_node = node("current_window_subject", {vsubject(observation, vfield(context, T.context, "subject"))});
    int32_t own = node("observation", {size_node, resource_node, hero_set, town_set, window_node, subject_node});
    if (windowed && V(field(window, T.w_armies)).kind != V_NONE) {
        std::vector<int32_t> bindings;
        const int32_t tag = text_node("displayed_army");
        for (int32_t army : V(field(window, T.w_armies)).items)
            bindings.push_back(node(tag, {vsemantic(army), vsubject(observation, vfield(army, V(army).type, "subject"))}));
        const int32_t stack = field(window, T.w_stack_panel);
        if (V(stack).kind == V_RECORD) {
            const int32_t parent = vfield(stack, V(stack).type, "parent_context");
            const int32_t first = vsubject(observation, vfield(parent, T.context, "subject"));
            const int32_t second = str_is(field(parent, T.c_kind), "exchange") ? vsubject(observation, vfield(parent, T.context, "selection")) : node("absent");
            bindings.push_back(node("stack_parent", {first, second}));
        }
        if (str_is(field(context, T.c_kind), "exchange"))
            bindings.push_back(node("exchange_partner", {vsubject(observation, vfield(context, T.context, "selection"))}));
        own = node("management_observation", {own, sorted_set("army_bindings", bindings)});
    }
    const int32_t armies = field(observation, T.o_own_armies);
    if (V(armies).kind != V_NONE) {
        std::vector<int32_t> bindings;
        const int32_t tag = text_node("own_army");
        for (int32_t army : V(armies).items)
            bindings.push_back(node(tag, {vsemantic(army), vsubject(observation, vfield(army, V(army).type, "subject"))}));
        own = node("passive_army_observation", {own, sorted_set("own_army_bindings", bindings)});
    }
    if (observation_trees.size() > 65536) observation_trees.clear();
    observation_trees[observation] = own;
    return own;
}

PyObject *py_value_tree(PyObject *, PyObject *args) {  // value_tree(value id, observation?): tests
    long value, observation_flag = 0;
    if (!PyArg_ParseTuple(args, "l|l", &value, &observation_flag)) return nullptr;
    try {
        prepare_types();
        PyObject *tree = python_tree(observation_flag ? vobservation_tree((int32_t)value) : vsemantic((int32_t)value));
        Py_INCREF(tree);
        return tree;
    } catch (Fail &) {
        return nullptr;
    }
}

// == the seat's encoder: payload trees of frames (policy.ContextualEncoder.encode) ================================

// Every slot of an armies value in order, with its ref and army: what first_slot scans, listed once for each value
// (a value never changes while its id names it) instead of read through the values at every question. The guard
// asks it of the same armies for each action it weighs.
struct RefPlace { int32_t ref, army, slot; };
const std::vector<RefPlace> &ref_places(int32_t armies) {
    static std::unordered_map<int32_t, std::vector<RefPlace>> known;
    static int32_t last = -1;
    static const std::vector<RefPlace> *last_places = nullptr;
    static uint64_t generation = 0;
    if (generation != value_generation) { known.clear(); last = -1; last_places = nullptr; generation = value_generation; }
    if (armies == last && last_places) return *last_places;
    auto found = known.find(armies);
    if (found == known.end()) {
        if (known.size() >= 4096) known.clear();
        std::vector<RefPlace> places;
        for (int32_t army : V(armies).items) {
            const int32_t army_type = V(army).type;
            for (int32_t slot : V(vfield(army, army_type, "slots")).items)
                places.push_back(RefPlace{vfield(slot, V(slot).type, "ref"), army, slot});
        }
        found = known.emplace(armies, std::move(places)).first;
    }
    last = armies;
    last_places = &found->second;  // stable until the table is cleared, which forgets it above
    return found->second;
}

int32_t first_slot(int32_t armies, int32_t ref, int32_t *army_out) {  // contract.army_slot: the first army and slot
    for (const RefPlace &place : ref_places(armies))
        if (place.ref == ref) { *army_out = place.army; return place.slot; }
    *army_out = -1;
    return -1;
}

int32_t varmy_slot_made(int32_t observation, int32_t ref, bool receiving);
int32_t varmy_slot(int32_t observation, int32_t ref, bool receiving) {  // policy._describe_army_slot, remembered
    // Its answer depends on the values alone, which never change, and names nodes: emptied with either store.
    static std::unordered_map<uint64_t, int32_t> known;
    static uint64_t nodes_seen = ~0ULL;
    FRESH(known);
    if (nodes_seen != node_generation) { known.clear(); nodes_seen = node_generation; }
    const uint64_t key = ((uint64_t)(uint32_t)observation << 32) | ((uint64_t)(uint32_t)ref << 1) | (receiving ? 1u : 0u);
    auto found = known.find(key);
    if (found != known.end()) return found->second;
    const int32_t made = varmy_slot_made(observation, ref, receiving);
    if (known.size() > 65536) known.clear();
    known.emplace(key, made);
    return made;
}

int32_t varmy_slot_made(int32_t observation, int32_t ref, bool receiving) {
    const int32_t window = observation >= 0 ? field(observation, T.o_window) : v_none;
    int32_t army = -1, slot = -1;
    if (V(window).kind == V_RECORD && V(field(window, T.w_armies)).kind != V_NONE) {
        slot = first_slot(field(window, T.w_armies), ref, &army);
    } else {
        const int32_t panel = V(window).kind == V_RECORD ? field(window, T.w_town_panel) : v_none;
        const int32_t exchange = V(panel).kind == V_RECORD ? vfield(panel, V(panel).type, "armies") : v_none;
        if (V(exchange).kind == V_RECORD) {
            army = receiving ? vfield(exchange, V(exchange).type, "destination") : vfield(exchange, V(exchange).type, "source");
            if (V(army).kind == V_RECORD)
                for (int32_t item : V(vfield(army, V(army).type, "slots")).items)
                    if (vfield(item, V(item).type, "ref") == ref) { slot = item; break; }
        }
    }
    if (slot < 0) { PyErr_SetString(PyExc_ValueError, "Army slot has no current displayed semantic binding"); throw Fail(); }
    const int32_t army_type = V(army).type;
    return node("army_slot", {node("role", {vtext(vfield(army, army_type, "role"))}),
                              node("owner_subject", {vsubject(observation, vfield(army, army_type, "subject"))}),
                              node("requires_nonempty", {vsemantic(vfield(army, army_type, "requires_nonempty"))}), vsemantic(slot)});
}

int32_t vselection(int32_t observation, int32_t ref) {  // policy._selection
    const int32_t unresolved = node("unresolved_selection");
    if (observation < 0) return unresolved;
    const int32_t window = field(observation, T.o_window);
    if (V(window).kind != V_RECORD) return unresolved;
    const int32_t capability = field(window, T.w_capability_panel);
    if (V(capability).kind == V_RECORD) {
        for (int32_t choice : V(vfield(capability, V(capability).type, "choices")).items) {
            const int32_t choice_type = V(choice).type;
            if (vfield(choice, choice_type, "ref") != ref) continue;
            const int32_t destination = vfield(choice, choice_type, "destination");
            return node("capability_choice", {vsemantic(choice), node("actor", {vsubject(observation, vfield(choice, choice_type, "subject"))}),
                                              V(destination).kind != V_NONE ? node("recipient", {vsubject(observation, destination)}) : node("no_recipient")});
        }
        return unresolved;
    }
    const int32_t dialog = field(window, T.w_dialog_panel);
    if (V(dialog).kind == V_RECORD) {
        for (int32_t choice : V(vfield(dialog, V(dialog).type, "choices")).items)
            if (vfield(choice, V(choice).type, "ref") == ref) return vdialog_choice(dialog, choice);
        return unresolved;
    }
    const int32_t stack = field(window, T.w_stack_panel);
    if (V(stack).kind == V_RECORD) {
        for (int32_t offer : V(vfield(stack, V(stack).type, "offers")).items)
            if (vfield(offer, V(offer).type, "ref") == ref) return vsemantic(offer);
        return unresolved;
    }
    const int32_t panel = field(window, T.w_town_panel);
    if (V(panel).kind != V_RECORD) return unresolved;
    const int32_t panel_type = V(panel).type;
    std::vector<int32_t> entries;
    for (int32_t item : V(vfield(panel, panel_type, "controls")).items) entries.push_back(item);
    for (int32_t item : V(vfield(panel, panel_type, "buildings")).items) entries.push_back(item);
    const int32_t building = vfield(panel, panel_type, "building");
    if (V(building).kind == V_RECORD) entries.push_back(building);
    const int32_t recruitment = vfield(panel, panel_type, "recruitment");
    if (V(recruitment).kind == V_RECORD) for (int32_t item : V(vfield(recruitment, V(recruitment).type, "offers")).items) entries.push_back(item);
    const int32_t tavern = vfield(panel, panel_type, "tavern");
    if (V(tavern).kind == V_RECORD) for (int32_t item : V(vfield(tavern, V(tavern).type, "offers")).items) entries.push_back(item);
    for (int32_t entry : entries) if (vfield(entry, V(entry).type, "ref") == ref) return vsemantic(entry);
    return unresolved;
}

bool kind_in(int32_t kind, std::initializer_list<const char *> names) {
    for (const char *name : names) if (str_is_text(kind, name)) return true;
    return false;
}

int32_t vaction(int32_t action, int32_t observation) {  // policy._action
    const int32_t kind = field(action, field_of(T.action, "kind"));
    std::vector<int32_t> children = {vtext(kind), node("decision_subject", {vsubject(observation, vfield(action, T.action, "subject"))})};
    for (const char *key : {"x", "y", "count"}) children.push_back(node(key, {vsemantic(vfield_named(action, T.action, key))}));
    children.push_back(node("panel", {vsemantic(vfield(action, T.action, "panel"))}));
    const int32_t selection = vfield(action, T.action, "selection");
    const bool slots = kind_in(kind, {"transfer_stack", "split_stack", "merge_stacks", "swap_stacks", "open_stack"});
    children.push_back(node("decision_selection", {slots ? varmy_slot(observation, selection, false) : vselection(observation, selection)}));
    const int32_t destination = vfield(action, T.action, "destination");
    if (V(destination).kind != V_NONE) {
        if (kind_in(kind, {"transfer_stack", "split_stack", "merge_stacks", "swap_stacks"})) {
            children.push_back(node("destination", {varmy_slot(observation, destination, true)}));
        } else {
            const int32_t panel = field(field(observation, T.o_window), T.w_town_panel);
            const int32_t recruitment = vfield(panel, V(panel).type, "recruitment");
            const int32_t target = V(recruitment).kind == V_RECORD ? vfield(recruitment, V(recruitment).type, "destination") : -1;
            if (target < 0 || vfield(target, V(target).type, "ref") != destination) {
                PyErr_SetString(PyExc_ValueError, "Action destination has no displayed semantic binding");
                throw Fail();
            }
            children.push_back(node("destination", {vsemantic(target)}));
        }
    }
    return node("action", children);
}

// the payload of a frame, -1 for the bookkeeping kinds the model skips (policy._METADATA)
int32_t vpayload(const NFrame &frame, int32_t basis, int32_t observation) {
    if (frame.kind == F_ISSUED || frame.kind == F_SUPERSEDED) return -1;
    std::vector<int32_t> children = {node("day", {number_node((double)frame.day)}), text_node(KIND_NAMES[frame.kind])};
    if (frame.action >= 0) children.push_back(vaction(frame.action, basis));
    if (frame.event >= 0) {
        children.push_back(vsemantic(frame.event));
        const int32_t subject = vfield(frame.event, T.event, "subject"), partner = vfield(frame.event, T.event, "partner");
        if (V(subject).kind != V_NONE) children.push_back(node("prior_observation_subject", {vsubject(observation, subject)}));
        if (V(partner).kind != V_NONE) children.push_back(node("prior_observation_partner", {vsubject(observation, partner)}));
    }
    if (frame.result >= 0) children.push_back(vsemantic(frame.result));
    if (frame.context >= 0) {
        children.push_back(vsemantic(frame.context));
        children.push_back(node("prior_observation_subject", {vsubject(observation, vfield(frame.context, T.context, "subject"))}));
        if (str_is(field(frame.context, T.c_kind), "exchange"))
            children.push_back(node("prior_observation_partner", {vsubject(observation, vfield(frame.context, T.context, "selection"))}));
    }
    if (frame.accepted >= 0) children.push_back(node("accepted", {truth(frame.accepted == 1)}));
    if (frame.outcome >= 0) children.push_back(node("observed_outcome", {text_node(strings[(size_t)frame.outcome].data(), (Py_ssize_t)strings[(size_t)frame.outcome].size())}));
    return node("frame", children);
}

PyObject *py_payloads(PyObject *, PyObject *object) {  // payloads(producer): each frame's payload tree (tests)
    if (Py_TYPE(object) != &ProducerType) { PyErr_SetString(PyExc_TypeError, "a Producer"); return nullptr; }
    Producer *producer = (Producer *)object;
    try {
        prepare_types();
        Ref out(PyList_New(0));
        int32_t decision_observation = -1, observation = -1;
        bool held = false;
        for (const NFrame &frame : *producer->frames) {
            const int32_t basis = held ? decision_observation : observation;
            const int32_t payload = vpayload(frame, basis, observation);
            if (frame.kind == F_DECISION) { held = true; decision_observation = frame.observation; }
            else if (frame.kind == F_RESULT || frame.kind == F_SUPERSEDED) held = false;
            if (frame.observation >= 0) observation = frame.observation;
            if (PyList_Append(out.get(), payload >= 0 ? python_tree(payload) : Py_None)) throw Fail();
        }
        Py_INCREF(out.get());
        return out.get();
    } catch (Fail &) {
        return nullptr;
    }
}

inline int32_t field_at(int32_t value, const char *name, FieldSite &site) {  // value.name, for a literal name
    const Val &item = V(value);
    if (item.kind != V_RECORD) { PyErr_Format(PyExc_AttributeError, "no attribute '%s' on a %s", name, item.kind == V_NONE ? "None" : "non-record"); throw Fail(); }
    if (item.type != site.type) { site.index = field_of(item.type, name); site.type = item.type; }
    return item.items[(size_t)site.index];
}
#define F(value, lit) field_at((value), "" lit, FIELD_SITE)
inline const std::vector<int32_t> &items_of(int32_t value) { return V(value).items; }

// == the interaction guard (heroes.game.guard) =====================================================================
// Keys of strings are joined with \x1f, below every character the engine sends, so joined keys compare as the
// tuples do; a None element is \x01NONE\x01.

typedef std::string Key;
const char SEP = '\x1f';
const std::string NONE_ELEMENT = "\x01NONE\x01";

std::string text_or_none(int32_t value) {
    const Val &item = V(value);
    if (item.kind == V_NONE) return NONE_ELEMENT;
    if (item.kind == V_STR) return strings[(size_t)item.string];
    if (item.kind == V_INT) return std::to_string(item.number);
    if (item.kind == V_BOOL) return item.number ? "True" : "False";
    PyErr_SetString(PyExc_ValueError, "guard key of an unexpected value");
    throw Fail();
}

std::string str_of(int32_t value) {  // "" if None else str(value) (guard._command_key)
    const Val &item = V(value);
    if (item.kind == V_NONE) return "";
    return text_or_none(value);
}

Key join(const std::vector<std::string> &parts) {
    Key out;
    for (size_t i = 0; i < parts.size(); i++) { if (i) out.push_back(SEP); out += parts[i]; }
    return out;
}

std::vector<std::string> split(const Key &key) {
    std::vector<std::string> out;
    size_t start = 0;
    while (true) {
        const size_t found = key.find(SEP, start);
        out.push_back(key.substr(start, found == std::string::npos ? std::string::npos : found - start));
        if (found == std::string::npos) break;
        start = found + 1;
    }
    return out;
}

// split(key)[1]: the text between a key's first and second separators (to its end without a second).
std::string second_part(const Key &key) {
    const size_t start = key.find(SEP) + 1;
    const size_t end = key.find(SEP, start);
    return key.substr(start, end == Key::npos ? Key::npos : end - start);
}

struct Coordinate { std::string subject; int64_t x, y; bool operator<(const Coordinate &o) const { return std::tie(subject, x, y) < std::tie(o.subject, o.x, o.y); }
                    bool operator==(const Coordinate &o) const { return subject == o.subject && x == o.x && y == o.y; } };
// A swap's two places (guard._swap_key), their subjects as string ids: equal ids are equal texts and the order is
// that of the texts, so sorted keys and their lookups are those of the tuples, without a text copied or compared
// where the subjects are the same.
struct SwapKey { int32_t left; int64_t a; int32_t right; int64_t b;
                 bool operator<(const SwapKey &o) const {
                     if (left != o.left) return strings[(size_t)left] < strings[(size_t)o.left];
                     if (a != o.a) return a < o.a;
                     if (right != o.right) return strings[(size_t)right] < strings[(size_t)o.right];
                     return b < o.b;
                 }
                 bool operator==(const SwapKey &o) const { return left == o.left && a == o.a && right == o.right && b == o.b; } };

// A step of the guard's tour (guard._tour_key): kind, subject, panel and selection as string ids; the id of "" for
// an absent one. A step made of a context without a subject has -1 there, which no action's key has.
struct TourKey { int32_t kind = -1, subject = -1, panel = -1, selection = -1;
                 bool operator==(const TourKey &o) const { return kind == o.kind && subject == o.subject && panel == o.panel && selection == o.selection; }
                 bool operator<(const TourKey &o) const { return std::tie(kind, subject, panel, selection) < std::tie(o.kind, o.subject, o.panel, o.selection); } };

typedef std::vector<std::pair<int64_t, int64_t>> Cells;  // (x, y), sorted

// guard.TELEPORT_ENTRANCE_KINDS and TELEPORT_KINDS (VCMI object IDs).
bool teleport_entrance_kind(int64_t kind) { return kind == 43 || kind == 45 || kind == 103 || kind == 111; }
bool teleport_kind(int64_t kind) { return teleport_entrance_kind(kind) || kind == 44; }

struct Support {
    std::vector<Key> navigation;
    std::vector<std::string> management, movable;
    std::vector<Coordinate> blocked;
    bool has_previous = false;
    Key previous;
    std::vector<SwapKey> swaps;
    std::vector<std::string> windows;
    bool exhausted = false;
    std::vector<std::string> reorders;  // armies past their daily swaps within themselves
    bool useful_windows = false;        // a building is opened only while it can be built
    bool tour = false;                  // the tour rule
    bool has_tour_step = false;         // the walk's next step is the one permitted action
    TourKey tour_step;
    bool targets = false;               // the targets rule
    std::vector<std::string> restless;  // restless rule: heroes on the map that have not tried a move today
    bool has_hopeless = false;          // fights and towns rules: for each movable hero in order, the tiles it may not be moved to
    std::vector<Cells> hopeless;
};

struct GF {  // fields the guard reads
    int32_t action_kind, action_subject, action_panel, action_selection, action_destination, action_x, action_y, action_count;
    int32_t offers_context, offers_panel, offers_armies, offers_stack_panel, offers_capability_panel, offers_town_refs, offers_dialog_panel;
    int32_t context_panel, context_subject, context_selection, army_subject, army_slots, army_role, army_requires_nonempty;
    int32_t slot_ref, slot_slot, slot_creature, slot_count, hero_position, hero_movement, own_slot_slot, own_slot_creature, own_slot_count;
    int32_t result_accepted, result_status, result_position, result_movement;
    int32_t town_position, object_handle, object_position, object_kind, object_owner, tile_terrain, tile_blocked;
    bool ready = false;
} G;

void prepare_guard() {
    if (G.ready) return;
    prepare_types();
    G.action_kind = field_of(T.action, "kind"); G.action_subject = field_of(T.action, "subject"); G.action_panel = field_of(T.action, "panel");
    G.action_selection = field_of(T.action, "selection"); G.action_destination = field_of(T.action, "destination");
    G.action_x = field_of(T.action, "x"); G.action_y = field_of(T.action, "y"); G.action_count = field_of(T.action, "count");
    G.offers_context = field_of(T.offers, "context"); G.offers_panel = field_of(T.offers, "panel"); G.offers_armies = field_of(T.offers, "armies");
    G.offers_stack_panel = field_of(T.offers, "stack_panel"); G.offers_capability_panel = field_of(T.offers, "capability_panel");
    G.offers_town_refs = field_of(T.offers, "town_refs"); G.offers_dialog_panel = field_of(T.offers, "dialog_panel");
    G.context_panel = field_of(T.context, "panel"); G.context_subject = field_of(T.context, "subject"); G.context_selection = field_of(T.context, "selection");
    const int32_t army = type_named("ArmyView"), slot = type_named("ArmySlot"), own = type_named("OwnArmyStack");
    G.army_subject = field_of(army, "subject"); G.army_slots = field_of(army, "slots"); G.army_role = field_of(army, "role");
    G.army_requires_nonempty = field_of(army, "requires_nonempty");
    G.slot_ref = field_of(slot, "ref"); G.slot_slot = field_of(slot, "slot"); G.slot_creature = field_of(slot, "creature"); G.slot_count = field_of(slot, "count");
    G.hero_position = field_of(T.hero, "position"); G.hero_movement = field_of(T.hero, "movement");
    G.own_slot_slot = field_of(own, "slot"); G.own_slot_creature = field_of(own, "creature"); G.own_slot_count = field_of(own, "count");
    G.result_accepted = field_of(T.result, "accepted"); G.result_status = field_of(T.result, "status");
    G.result_position = field_of(T.result, "position"); G.result_movement = field_of(T.result, "movement");
    const int32_t object = type_named("ObjectView");
    G.town_position = field_of(T.town, "position"); G.object_handle = field_of(object, "handle"); G.object_position = field_of(object, "position");
    G.object_kind = field_of(object, "kind"); G.object_owner = field_of(object, "owner");
    G.tile_terrain = field_of(T.tile, "terrain"); G.tile_blocked = field_of(T.tile, "blocked");
    G.ready = true;
}

inline int64_t num(int32_t value) { return V(value).number; }
inline bool none(int32_t value) { return V(value).kind == V_NONE; }
inline const std::string &str(int32_t value) { return strings[(size_t)V(value).string]; }

bool mandatory(int32_t offers) {  // guard._mandatory
    if (str_is(field(field(offers, G.offers_context), T.c_kind), "dialog")) return true;
    const int32_t panel = field(offers, G.offers_capability_panel);
    return !none(panel) && V(vfield(panel, V(panel).type, "mandatory")).number != 0;
}

const char *NAVIGATION_KINDS[] = {"open_hero", "open_town", "open_panel", "open_building", "open_stack", "open_capability",
                                  "select_recruit", "select_hero", "select_upgrade", "inspect_object"};
const char *MANAGEMENT_KINDS_LIST[] = {"split_stack", "merge_stacks", "swap_stacks", "transfer_stack", "swap_garrison",
                                       "move_artifact", "assemble_artifact", "disassemble_artifact"};

bool in_list(int32_t kind, const char *const *list, size_t count) {  // kind is one of the strings of a constant list
    static std::unordered_map<const char *const *, std::vector<int32_t>> ids;
    auto found = ids.find(list);
    if (found == ids.end()) {
        std::vector<int32_t> made;
        for (size_t i = 0; i < count; i++) made.push_back(string_id(list[i], strlen(list[i])));
        found = ids.emplace(list, std::move(made)).first;
    }
    const Val &item = V(kind);
    if (item.kind != V_STR) return false;
    for (int32_t id : found->second) if (item.string == id) return true;
    return false;
}
bool navigation_kind(int32_t kind) { return in_list(kind, NAVIGATION_KINDS, 10); }
bool management_kind(int32_t kind) { return in_list(kind, MANAGEMENT_KINDS_LIST, 8); }

int32_t find_by_ref(int32_t items, int32_t ref) {  // next(item for item in items if item.ref == ref)
    for (int32_t item : V(items).items) if (vfield(item, V(item).type, "ref") == ref) return item;
    PyErr_SetString(PyExc_StopIteration, "no item with that ref");
    throw Fail();
}

// A key's parts written as their joined text (join) into ``out`` as they come, without a list of them: the first
// part replaces what ``out`` held.
struct KeyText {
    Key &out;
    bool first = true;
    void part(const std::string &text) {
        if (first) { out.clear(); first = false; } else out.push_back(SEP);
        out += text;
    }
};

// guard.nav_key's parts in their order, each given to ``put`` as it is made: nav_key joins them. False for None, before
// any part. Fields are read and failures raised in the order nav_key had them.
template <class Put> bool nav_parts(int32_t action, int32_t offers, Put &&put) {
    static const std::string empty;
    const int32_t kind = field(action, G.action_kind);
    if (!navigation_kind(kind) || mandatory(offers)) return false;
    const std::string &kind_text = str(kind);
    const int32_t subject = field(action, G.action_subject);
    const std::string &subject_text = none(subject) ? empty : str(subject);
    if (kind_text == "open_hero" || kind_text == "open_town") { put(kind_text); put(subject_text); return true; }
    if (kind_text == "open_capability") {
        put(kind_text); put(subject_text); put(text_or_none(field(action, G.action_panel)));
        return true;
    }
    const int32_t panel = field(offers, G.offers_panel);
    const int32_t selection = field(action, G.action_selection);
    if (kind_text == "open_panel") {
        const int32_t which = field(action, G.action_panel);
        const std::string which_text = text_or_none(which);
        if (!str_is(which, "recruitment")) { put(kind_text); put(subject_text); put(which_text); return true; }
        int index = 0;
        bool found = false;
        for (int32_t control : V(vfield(panel, V(panel).type, "controls")).items) {
            if (!str_is(vfield(control, V(control).type, "panel"), "recruitment")) continue;
            if (vfield(control, V(control).type, "ref") == selection) { found = true; break; }
            index++;
        }
        if (!found) { PyErr_SetString(PyExc_StopIteration, "recruitment control"); throw Fail(); }
        put(kind_text); put(subject_text); put(which_text); put(std::to_string(index));
        return true;
    }
    if (kind_text == "open_stack") {  // the army's subject in place of the action's
        int32_t army;
        const int32_t slot = first_slot(field(offers, G.offers_armies), selection, &army);
        if (slot < 0) { PyErr_SetString(PyExc_AttributeError, "open_stack slot"); throw Fail(); }
        put(kind_text); put(str(field(army, G.army_subject))); put(std::to_string(num(field(slot, G.slot_slot))));
        return true;
    }
    put(kind_text); put(subject_text);
    if (kind_text == "open_building") {
        const int32_t item = find_by_ref(vfield(panel, V(panel).type, "buildings"), selection);
        put(text_or_none(vfield(item, V(item).type, "name_text_id")));
    } else if (kind_text == "select_recruit") {
        const int32_t recruitment = vfield(panel, V(panel).type, "recruitment");
        const int32_t item = find_by_ref(vfield(recruitment, V(recruitment).type, "offers"), selection);
        put(text_or_none(vfield(item, V(item).type, "creature")));
    } else if (kind_text == "select_hero") {
        const int32_t tavern = vfield(panel, V(panel).type, "tavern");
        const int32_t item = find_by_ref(vfield(tavern, V(tavern).type, "offers"), selection);
        put(text_or_none(vfield(item, V(item).type, "name_text_id")));
        put(text_or_none(vfield(item, V(item).type, "portrait")));
    } else if (kind_text == "select_upgrade") {
        const int32_t stack = field(offers, G.offers_stack_panel);
        const int32_t item = find_by_ref(vfield(stack, V(stack).type, "offers"), selection);
        const int32_t source = vfield(stack, V(stack).type, "source");
        put(text_or_none(vfield(source, V(source).type, "slot")));
        put(text_or_none(vfield(item, V(item).type, "creature")));
    } else {
        const int32_t capability = field(offers, G.offers_capability_panel);
        const int32_t item = find_by_ref(vfield(capability, V(capability).type, "choices"), selection);
        put(text_or_none(vfield(item, V(item).type, "destination")));
    }
    return true;
}

bool nav_key(int32_t action, int32_t offers, Key &out) {  // guard.nav_key; false for None, with ``out`` unchanged
    KeyText text{out};
    return nav_parts(action, offers, [&](const std::string &part) { text.part(part); });
}

void command_key_into(int32_t action, int32_t offers, Key &out) {  // guard._command_key, written into ``out``
    static const std::string empty;
    const int32_t kind = field(action, G.action_kind);
    const std::string &kind_text = str(kind);
    const int32_t context = field(offers, G.offers_context);
    KeyText parts{out};
    parts.part(kind_text);
    parts.part(str_of(field(context, T.c_kind)));
    parts.part(str_of(field(context, G.context_panel)));
    parts.part(str_of(field(context, G.context_subject)));
    parts.part(str_of(field(action, G.action_subject)));
    const int32_t panel = field(offers, G.offers_panel);
    const int32_t selection = field(action, G.action_selection);
    size_t index = 0;  // the navigation key's parts after its first two, None as ""
    if (nav_parts(action, offers, [&](const std::string &part) { if (index++ >= 2) parts.part(part == NONE_ELEMENT ? empty : part); })) {
    } else if (kind_text == "move_to") {
        parts.part(str_of(field(action, G.action_x)));
        parts.part(str_of(field(action, G.action_y)));
        if (V(F(context, "other_level")).number) parts.part("other");  // the level switch's other level
    } else if (kind_text == "recruit") {
        const int32_t recruitment = vfield(panel, V(panel).type, "recruitment");
        const int32_t card = find_by_ref(vfield(recruitment, V(recruitment).type, "offers"), selection);
        const int32_t destination = vfield(recruitment, V(recruitment).type, "destination");
        parts.part(str_of(vfield(card, V(card).type, "creature")));
        parts.part(str_of(vfield(destination, V(destination).type, "role")));
    } else if (kind_text == "construct") {
        const int32_t building = vfield(panel, V(panel).type, "building");
        parts.part(str_of(vfield(building, V(building).type, "name_text_id")));
    } else if (kind_text == "hire_hero") {
        const int32_t tavern = vfield(panel, V(panel).type, "tavern");
        const int32_t card = find_by_ref(vfield(tavern, V(tavern).type, "offers"), selection);
        parts.part(str_of(vfield(card, V(card).type, "name_text_id")));
        parts.part(str_of(vfield(card, V(card).type, "portrait")));
    } else if (kind_text == "trade_resource" || kind_text == "buy_artifact" || kind_text == "move_artifact" || kind_text == "assemble_artifact"
               || kind_text == "disassemble_artifact" || kind_text == "cast_adventure_spell" || kind_text == "choose_level_up"
               || kind_text == "choose_spell_target" || kind_text == "cancel_spell_target" || kind_text == "inspect_object"
               || kind_text == "build_boat") {  // CAPABILITY_ACTIONS
        const int32_t capability = field(offers, G.offers_capability_panel);
        const int32_t choice = find_by_ref(vfield(capability, V(capability).type, "choices"), selection);
        const int32_t choice_type = V(choice).type;
        for (const char *name : {"artifact", "slot", "destination", "destination_slot", "spell", "skill", "skill_level",
                                 "resource_from", "resource_to", "x", "y"})
            parts.part(str_of(vfield_named(choice, choice_type, name)));
    } else {
        parts.part(str_of(selection));
        parts.part(str_of(field(action, G.action_destination)));
    }
    parts.part(str_of(field(action, G.action_count)));
}

Key command_key(int32_t action, int32_t offers) {  // guard._command_key
    Key out;
    command_key_into(action, offers, out);
    return out;
}

bool role_in_ids(int32_t army, int32_t a, int32_t b) {
    const int32_t role = field(army, G.army_role);
    return str_is_id(role, a) || str_is_id(role, b);
}
#define role_in(army, a, b) role_in_ids((army), LIT_ID(a), LIT_ID(b))
bool allied_role(int32_t army) { return role_in(army, "allied_garrison", "allied_locked_garrison"); }
bool locked_role(int32_t army) { return role_in(army, "locked_garrison", "allied_locked_garrison"); }
int nonempty_slots(int32_t army) {
    int count = 0;
    for (int32_t slot : V(field(army, G.army_slots)).items) count += num(field(slot, G.slot_count)) != 0;
    return count;
}

int64_t swap_maximum(int32_t source_army, int32_t source, int32_t destination_army, int32_t destination) {  // _operation_maximum("swap_stacks")
    const bool crossing = field(source_army, G.army_subject) != field(destination_army, G.army_subject);
    const int64_t source_count = num(field(source, G.slot_count)), destination_count = num(field(destination, G.slot_count));
    if (source_count && (allied_role(source_army) || (crossing && locked_role(source_army)))) return 0;
    if (destination_count && (allied_role(destination_army) || (crossing && locked_role(destination_army)))) return 0;
    if (!source_count && !destination_count) return 0;
    const bool nonempty_source = V(field(source_army, G.army_requires_nonempty)).number != 0;
    const bool nonempty_destination = V(field(destination_army, G.army_requires_nonempty)).number != 0;
    if (crossing && nonempty_source && source_count && !destination_count && nonempty_slots(source_army) == 1) return 0;
    if (crossing && nonempty_destination && destination_count && !source_count && nonempty_slots(destination_army) == 1) return 0;
    return 1;
}

struct SlotPlace { int32_t army, slot; };

// army_slot's index, the first slot of each ref: the armies of one window have a few slots, and a scan of their
// list (ref_places, made once for each armies value) answers sooner than a table that would be built for every
// question.
inline bool slot_place(int32_t armies, int32_t ref, SlotPlace &out) {
    for (const RefPlace &place : ref_places(armies))
        if (place.ref == ref) { out.army = place.army; out.slot = place.slot; return true; }
    return false;
}

inline SlotPlace slot_place_at(int32_t armies, int32_t ref) {  // the place of a ref that is among the armies' slots
    SlotPlace place;
    if (!slot_place(armies, ref, place)) throw std::out_of_range("army slot");
    return place;
}

// Every slot of the armies in order, with its ref and the first place of that ref: what a loop over the pairs
// of slots reads, made once for the loop.
struct ListedSlot { int32_t ref; SlotPlace first; };
inline void listed_slots(int32_t armies, std::vector<ListedSlot> &out) {
    out.clear();
    for (int32_t army : V(armies).items)
        for (int32_t slot : V(field(army, G.army_slots)).items) {
            const int32_t ref = field(slot, G.slot_ref);
            SlotPlace first{army, slot};
            for (const ListedSlot &earlier : out) if (earlier.ref == ref) { first = earlier.first; break; }
            out.push_back(ListedSlot{ref, first});
        }
}

SwapKey swap_key_of(const SlotPlace &left, const SlotPlace &right) {  // guard._swap_key
    SwapKey key{V(field(left.army, G.army_subject)).string, num(field(left.slot, G.slot_slot)),
                V(field(right.army, G.army_subject)).string, num(field(right.slot, G.slot_slot))};
    // The two places in the order of (subject's text, slot), as the tuples are sorted.
    if (key.right != key.left ? strings[(size_t)key.right] < strings[(size_t)key.left] : key.b < key.a) {
        std::swap(key.left, key.right);
        std::swap(key.a, key.b);
    }
    return key;
}

const std::vector<SwapKey> &swap_keys(int32_t armies) {  // guard._swap_keys: a function of the armies value
    static std::unordered_map<int32_t, std::vector<SwapKey>> known;
    FRESH(known);
    auto found = known.find(armies);
    if (found != known.end()) return found->second;
    if (known.size() >= 4096) known.clear();
    std::vector<SwapKey> keys;
    std::set<SwapKey> seen;
    static std::vector<ListedSlot> slots;  // reused
    listed_slots(armies, slots);
    for (const ListedSlot &source : slots) {
        const SlotPlace &origin = source.first;
        const bool empty = num(field(origin.slot, G.slot_count)) == 0;
        for (const ListedSlot &destination : slots) {
            if (source.ref == destination.ref) continue;
            const SlotPlace &target = destination.first;
            if (empty && num(field(target.slot, G.slot_count)) == 0) continue;
            if (swap_maximum(origin.army, origin.slot, target.army, target.slot) <= 0) continue;
            SwapKey key = swap_key_of(origin, target);
            if (seen.insert(key).second) keys.push_back(key);
        }
    }
    return known.emplace(armies, std::move(keys)).first->second;
}

// guard._army_layout as a flat vector: for each row in the order of its subject, the subject's string id, the
// number of slots, then each slot's creature (value id) and count. Equal layouts, equal vectors.
struct LayoutHash { size_t operator()(const std::vector<int64_t> &v) const {
    uint64_t h = 0xcbf29ce484222325ULL ^ v.size();
    for (int64_t x : v) h = (h ^ (uint64_t)x) * 0x100000001b3ULL;
    return (size_t)mix64(h);
} };
// A layout's hash as a sum of a term for each position and its value: swapping two positions' values changes it by
// their four terms. Only a filter: a hash met is followed by the set's own lookup of the layout.
inline uint64_t layout_term(size_t position, int64_t value) {
    return mix64((uint64_t)value * 0x9E3779B97F4A7C15ULL + (uint64_t)position * 0xC2B2AE3D27D4EB4FULL + 0x165667B19E3779F9ULL);
}
inline uint64_t layout_sum(const std::vector<int64_t> &flat) {
    uint64_t sum = 0;
    for (size_t i = 0; i < flat.size(); i++) sum += layout_term(i, flat[i]);
    return sum;
}
struct Layouts {  // the layouts seen, and the sums of their terms
    std::unordered_set<std::vector<int64_t>, LayoutHash> all;
    std::unordered_set<uint64_t> sums;
    void insert(const std::vector<int64_t> &flat) { if (all.insert(flat).second) sums.insert(layout_sum(flat)); }
    void clear() { all.clear(); sums.clear(); }
    size_t count(const std::vector<int64_t> &flat) const { return all.count(flat); }
};

struct LayoutRows {  // a layout and where each row's slots start in it
    std::vector<int64_t> flat;
    std::vector<std::pair<int32_t, std::pair<size_t, size_t>>> rows;  // subject string id -> (first slot's index, slots)
};

void army_layout(int32_t observation, int32_t armies, LayoutRows &out) {
    static std::vector<std::pair<int32_t, std::vector<std::pair<int32_t, int64_t>>>> rows;  // reused
    size_t used = 0;
    auto row_of = [&](int32_t subject) -> std::vector<std::pair<int32_t, int64_t>> & {
        for (size_t i = 0; i < used; i++) if (rows[i].first == subject) return rows[i].second;
        if (used == rows.size()) rows.emplace_back();
        rows[used].first = subject;
        return rows[used++].second;
    };
    const int32_t own = field(observation, T.o_own_armies);
    if (!none(own))
        for (int32_t army : V(own).items) {
            auto &slots = row_of(V(F(army, "subject")).string);
            slots.assign(7, std::make_pair(v_none, (int64_t)0));
            for (int32_t slot : V(F(army, "slots")).items) {
                const int64_t index = num(field(slot, G.own_slot_slot));
                if (index < -7 || index >= 7) { PyErr_SetString(PyExc_IndexError, "own army slot"); throw Fail(); }
                slots[(size_t)(index < 0 ? index + 7 : index)] = {field(slot, G.own_slot_creature), num(field(slot, G.own_slot_count))};
            }
        }
    if (!none(armies))
        for (int32_t army : V(armies).items) {
            auto &slots = row_of(V(field(army, G.army_subject)).string);
            slots.clear();
            for (int32_t slot : V(field(army, G.army_slots)).items) slots.push_back({field(slot, G.slot_creature), num(field(slot, G.slot_count))});
        }
    std::vector<size_t> order(used);
    for (size_t i = 0; i < used; i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return strings[(size_t)rows[a].first] < strings[(size_t)rows[b].first]; });
    out.flat.clear(); out.rows.clear();
    for (size_t i : order) {
        out.flat.push_back(rows[i].first);
        out.flat.push_back((int64_t)rows[i].second.size());
        out.rows.push_back({rows[i].first, {out.flat.size(), rows[i].second.size()}});
        for (auto &slot : rows[i].second) { out.flat.push_back(slot.first); out.flat.push_back(slot.second); }
    }
}

void blocked_swaps(int32_t offers, const LayoutRows &layout, const Layouts &seen, std::vector<SwapKey> &out) {  // guard._blocked_swaps
    out.clear();
    const int32_t armies = field(offers, G.offers_armies);
    if (none(armies) || V(armies).items.empty()) return;
    static std::vector<int64_t> swapped;
    auto place = [&](int32_t subject, int64_t index) -> size_t {  // a row's subject and a key's are string ids
        for (auto &row : layout.rows)
            if (row.first == subject) {
                const int64_t size = (int64_t)row.second.second;
                if (index < -size || index >= size) { PyErr_SetString(PyExc_IndexError, "layout slot"); throw Fail(); }
                return row.second.first + 2 * (size_t)(index < 0 ? index + size : index);
            }
        PyErr_SetString(PyExc_KeyError, "layout subject"); throw Fail();
    };
    const std::vector<int64_t> &flat = layout.flat;
    const uint64_t sum = layout_sum(flat);
    for (const SwapKey &key : swap_keys(armies)) {
        const size_t x = place(key.left, key.a), y = place(key.right, key.b);
        if (x != y) {  // the sum of the swapped layout's terms, from the four that change
            const uint64_t moved = sum - layout_term(x, flat[x]) - layout_term(y, flat[y]) - layout_term(x + 1, flat[x + 1])
                                   - layout_term(y + 1, flat[y + 1]) + layout_term(x, flat[y]) + layout_term(y, flat[x])
                                   + layout_term(x + 1, flat[y + 1]) + layout_term(y + 1, flat[x + 1]);
            if (!seen.sums.count(moved)) continue;  // no seen layout has this sum: not one of them
        }
        swapped = flat;
        std::swap(swapped[x], swapped[y]);
        std::swap(swapped[x + 1], swapped[y + 1]);
        if (seen.count(swapped)) out.push_back(key);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
}

std::vector<std::string> management_subjects(int32_t action, int32_t offers) {  // guard.management_subjects
    const int32_t kind = field(action, G.action_kind);
    std::vector<std::string> out;
    if (!management_kind(kind)) return out;
    std::set<std::string> subjects;
    auto subject_text = [](int32_t value) { return none(value) ? NONE_ELEMENT : str(value); };
    if (str_is(kind, "move_artifact") || str_is(kind, "assemble_artifact") || str_is(kind, "disassemble_artifact")) {
        const int32_t capability = field(offers, G.offers_capability_panel);
        const int32_t choice = find_by_ref(vfield(capability, V(capability).type, "choices"), field(action, G.action_selection));
        subjects.insert(subject_text(vfield(choice, V(choice).type, "subject")));
        const int32_t destination = vfield(choice, V(choice).type, "destination");
        if (!none(destination)) subjects.insert(str(destination));
    } else if (str_is(kind, "swap_garrison")) {
        subjects.insert(subject_text(field(action, G.action_subject)));
        const int32_t armies = field(offers, G.offers_armies);
        if (!none(armies)) for (int32_t army : V(armies).items) subjects.insert(str(field(army, G.army_subject)));
    } else {
        int32_t armies = field(offers, G.offers_armies);
        std::vector<int32_t> list;
        if (!none(armies)) list = V(armies).items;
        const int32_t panel = field(offers, G.offers_panel);
        if (str_is(kind, "transfer_stack") && !none(panel)) {
            const int32_t exchange = vfield(panel, V(panel).type, "armies");
            if (!none(exchange)) {
                list = {vfield(exchange, V(exchange).type, "source")};
                const int32_t destination = vfield(exchange, V(exchange).type, "destination");
                if (!none(destination)) list.push_back(destination);
            }
        }
        for (int32_t ref : {field(action, G.action_selection), field(action, G.action_destination)})
            for (int32_t army : list) {
                bool found = false;
                for (int32_t slot : V(field(army, G.army_slots)).items) if (field(slot, G.slot_ref) == ref) { found = true; break; }
                if (found) { subjects.insert(str(field(army, G.army_subject))); break; }
            }
    }
    if (subjects.empty()) subjects.insert(subject_text(field(action, G.action_subject)));
    return std::vector<std::string>(subjects.begin(), subjects.end());
}

// A component of the world, sorted as guard._build_world sorts it, interned: equal components, equal ids.
template <class KeyOf> int32_t sorted_component(int32_t tuple, std::unordered_map<int32_t, int32_t> &known, KeyOf key_of) {
    auto found = known.find(tuple);
    if (found != known.end()) return found->second;
    if (known.size() >= 65536) known.clear();
    const std::vector<int32_t> &items = items_of(tuple);
    std::vector<std::pair<decltype(key_of(0)), size_t>> keyed;
    keyed.reserve(items.size());
    for (size_t i = 0; i < items.size(); i++) keyed.push_back({key_of(items[i]), i});
    std::stable_sort(keyed.begin(), keyed.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
    std::vector<int32_t> sorted;
    sorted.reserve(items.size());
    for (auto &entry : keyed) sorted.push_back(items[entry.second]);
    return known[tuple] = v_items(V_TUPLE, -1, std::move(sorted));
}

struct World { int32_t parts[6]; bool operator==(const World &o) const { return std::equal(parts, parts + 6, o.parts); } bool operator!=(const World &o) const { return !(*this == o); } };

World world_of(int32_t observation) {  // guard._world, as interned components
    static std::unordered_map<int32_t, int32_t> tiles, objects, heroes, towns;
    static std::unordered_map<int32_t, World> known;
    FRESH(known); FRESH(tiles); FRESH(objects); FRESH(heroes); FRESH(towns);
    auto found = known.find(observation);
    if (found != known.end()) return found->second;
    if (known.size() >= 65536) known.clear();
    World world;
    world.parts[0] = field(observation, T.o_size);
    world.parts[1] = sorted_component(field(observation, T.o_tiles), tiles, [](int32_t tile) {
        const auto &position = items_of(field(tile, T.tile_position));
        return std::make_tuple(num(position[0]), num(position[1]), num(position[2])); });
    world.parts[2] = sorted_component(field(observation, T.o_objects), objects, [](int32_t item) { return str(F(item, "handle")); });
    world.parts[3] = F(observation, "resources");
    const int32_t hero_tuple = field(observation, T.o_heroes);
    auto known_heroes = heroes.find(hero_tuple);
    if (known_heroes != heroes.end()) world.parts[4] = known_heroes->second;
    else {
        std::vector<std::pair<std::string, size_t>> keyed;
        const auto &items = items_of(hero_tuple);
        for (size_t i = 0; i < items.size(); i++) keyed.push_back({str(field(items[i], T.h_handle)), i});
        std::stable_sort(keyed.begin(), keyed.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
        std::vector<int32_t> flat;
        for (auto &entry : keyed) {
            const int32_t hero = items[entry.second];
            flat.push_back(field(hero, T.h_handle)); flat.push_back(field(hero, G.hero_position)); flat.push_back(field(hero, G.hero_movement));
        }
        if (heroes.size() >= 65536) heroes.clear();
        world.parts[4] = heroes[hero_tuple] = v_items(V_TUPLE, -1, std::move(flat));
    }
    world.parts[5] = sorted_component(field(observation, T.o_towns), towns, [](int32_t town) { return str(field(town, T.t_handle)); });
    return known[observation] = world;
}

inline bool truthy_tuple(int32_t value);  // defined with the walk below

bool opened_nothing(int32_t action, int32_t offers) {  // guard._opened_nothing
    const int32_t kind = field(action, G.action_kind), context = field(offers, G.offers_context);
    const int32_t context_kind = field(context, T.c_kind), context_panel = field(context, G.context_panel);
    if (str_is(kind, "open_stack"))
        return str_is(context_kind, "stack") && str_is(context_panel, "overview")
               && !truthy_tuple(F(field(offers, G.offers_stack_panel), "offers"));
    const int32_t panel = field(offers, G.offers_panel);
    if (str_is(kind, "open_panel") && str_is(context_kind, "town") && !none(panel)) {
        const int32_t opened = field(action, G.action_panel);
        if (str_is(opened, "hall") && str_is(context_panel, "hall")) {
            for (int32_t item : items_of(F(panel, "buildings"))) if (str_is(F(item, "status"), "allowed")) return false;
            return true;
        }
        if (str_is(opened, "tavern") && str_is(context_panel, "tavern") && !none(F(panel, "tavern")))
            return !str_is(F(F(panel, "tavern"), "recruit_status"), "allowed");
    }
    return false;
}

// -- the rules of a guard's name beyond its budgets: tour, targets, restless, fights and towns ------------------------
// Handles are compared by their string ids (-1 for None): equal texts, equal ids.

const int64_t TOUR_LIMIT = 4;  // guard.TOUR_LIMIT: walks of one town a day
const int64_t HERO_OBJECT = 34, MONSTER_OBJECT = 54, TOWN_OBJECT = 98, WATER_TERRAIN = 8, ROCK_TERRAIN = 9;  // guard's and VCMI's

bool offers_permit(int32_t offers, int32_t action);        // Offers.permits, with the walk below
int32_t step_action(const TourKey &step, int32_t schema);  // guard._tour_action, with the actions below

inline int32_t handle_id(int32_t value) { return V(value).kind == V_STR ? V(value).string : -1; }

TourKey tour_key(int32_t action) {  // guard._tour_key
    auto text = [](int32_t value) { return V(value).kind == V_STR ? V(value).string : LIT_ID(""); };
    return TourKey{V(field(action, G.action_kind)).string, text(field(action, G.action_subject)), text(field(action, G.action_panel)),
                   text(field(action, G.action_selection))};
}

std::vector<int32_t> visitors(int32_t observation, int32_t town) {  // guard._visitors, as sorted handles
    int32_t place = -1;  // the first town of that handle
    for (int32_t item : items_of(field(observation, T.o_towns)))
        if (handle_id(field(item, T.t_handle)) == town) { place = field(item, G.town_position); break; }
    std::vector<int32_t> out;
    if (place < 0) return out;
    for (int32_t hero : items_of(field(observation, T.o_heroes)))
        if (field(hero, G.hero_position) == place && !V(field(hero, T.h_in_garrison)).number) out.push_back(handle_id(field(hero, T.h_handle)));
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

// The town panels a walk opens, in its order (guard._tour_panels): the hall (panel -1), each recruitment panel (its
// place among them), the tavern (-2), each with its step.
struct TourPanel { int32_t panel; TourKey step; };

void tour_panels(int32_t offers, std::vector<TourPanel> &out) {
    out.clear();
    const int32_t panel = field(offers, G.offers_panel);
    if (none(panel)) return;
    const int32_t town = handle_id(field(field(offers, G.offers_context), G.context_subject));
    const std::vector<int32_t> &controls = items_of(F(panel, "controls"));
    const int32_t open = LIT_ID("open_panel"), empty = LIT_ID("");
    for (int32_t control : controls)
        if (str_is(F(control, "panel"), "hall")) { out.push_back(TourPanel{-1, TourKey{open, town, LIT_ID("hall"), empty}}); break; }
    int32_t index = 0;
    for (int32_t control : controls)
        if (str_is(F(control, "panel"), "recruitment"))
            out.push_back(TourPanel{index++, TourKey{open, town, LIT_ID("recruitment"), handle_id(F(control, "ref"))}});
    for (int32_t control : controls)
        if (str_is(F(control, "panel"), "tavern")) { out.push_back(TourPanel{-2, TourKey{open, town, LIT_ID("tavern"), empty}}); break; }
}

Key panel_window(int32_t town, int32_t panel) {  // ("open_panel", town, *panel key): the navigation key of opening it
    const std::string subject = town < 0 ? NONE_ELEMENT : strings[(size_t)town];
    if (panel == -1) return join({"open_panel", subject, "hall"});
    if (panel == -2) return join({"open_panel", subject, "tavern"});
    return join({"open_panel", subject, "recruitment", std::to_string(panel)});
}

bool enemy_hero_in_view(int32_t objects) {  // any visible object that is an opponent's hero
    static std::unordered_map<int32_t, bool> known;
    FRESH(known);
    auto found = known.find(objects);
    if (found != known.end()) return found->second;
    if (known.size() >= 4096) known.clear();
    bool seen = false;
    for (int32_t item : items_of(objects))
        if (num(field(item, G.object_kind)) == HERO_OBJECT && str_is(field(item, G.object_owner), "opponent")) { seen = true; break; }
    return known[objects] = seen;
}

void defenders(int32_t observation, std::vector<int32_t> &out) {  // guard._defenders, as sorted handles
    out.clear();
    if (!enemy_hero_in_view(field(observation, T.o_objects))) return;
    const std::vector<int32_t> &towns = items_of(field(observation, T.o_towns));
    for (int32_t hero : items_of(field(observation, T.o_heroes))) {
        const int32_t position = field(hero, G.hero_position);
        for (int32_t town : towns)
            if (field(town, G.town_position) == position) { out.push_back(handle_id(field(hero, T.h_handle))); break; }
    }
    std::sort(out.begin(), out.end());
}

// The dicts of guard._hopeless: the position of each visible neutral stack (under the fights rule) and of each visible
// neutral town (under the towns rule) by its handle, the last object of a handle.
struct Hazards { std::unordered_map<int32_t, int32_t> stacks, gates; };

const Hazards &hazards_of(int32_t objects, bool fights, bool towns) {
    static std::map<std::tuple<int32_t, bool, bool>, Hazards> known;
    FRESH(known);
    const auto key = std::make_tuple(objects, fights, towns);
    auto found = known.find(key);
    if (found != known.end()) return found->second;
    if (known.size() >= 64) known.clear();
    Hazards made;
    for (int32_t item : items_of(objects)) {
        const int64_t kind = num(field(item, G.object_kind));
        if (fights && kind == MONSTER_OBJECT) made.stacks[handle_id(field(item, G.object_handle))] = field(item, G.object_position);
        else if (towns && kind == TOWN_OBJECT && str_is(field(item, G.object_owner), "neutral"))
            made.gates[handle_id(field(item, G.object_handle))] = field(item, G.object_position);
    }
    return known.emplace(key, std::move(made)).first->second;
}

// guard._hopeless: the tiles of the level ``hero`` (an observed Hero) stands on that it may not be moved to at a
// decision of these objects and levels (``threats``: Frame.hero_threats, -1 for None), sorted.
const Cells &hopeless_tiles(int32_t objects, int32_t threats, int32_t hero, int64_t fights, int64_t towns) {
    static const Cells nothing;
    if (threats < 0 || items_of(threats).empty()) return nothing;
    static std::map<std::tuple<int32_t, int32_t, int32_t, int64_t, int64_t, int64_t>, Cells> known;
    FRESH(known);
    const int32_t handle = field(hero, T.h_handle);
    const int64_t level = num(items_of(field(hero, G.hero_position))[2]);
    const auto key = std::make_tuple(objects, threats, handle, level, fights, towns);
    auto found = known.find(key);
    if (found != known.end()) return found->second;
    if (known.size() >= 256) known.clear();
    const Hazards &hazards = hazards_of(objects, fights != 0, towns != 0);
    Cells made;
    for (int32_t entry : items_of(threats)) {
        const std::vector<int32_t> &parts = items_of(entry);  // (stack or town, hero, level)
        if (parts[1] != handle) continue;
        const int64_t threat = num(parts[2]);
        auto stack = hazards.stacks.find(handle_id(parts[0]));
        if (stack != hazards.stacks.end() && threat >= fights) {
            const std::vector<int32_t> &position = items_of(stack->second);
            if (num(position[2]) == level)
                for (int64_t dx = -1; dx <= 1; dx++) for (int64_t dy = -1; dy <= 1; dy++) made.push_back({num(position[0]) + dx, num(position[1]) + dy});
        }
        auto gate = hazards.gates.find(handle_id(parts[0]));
        if (gate != hazards.gates.end() && threat >= towns) {
            const std::vector<int32_t> &position = items_of(gate->second);
            if (num(position[2]) == level) made.push_back({num(position[0]), num(position[1])});
        }
    }
    std::sort(made.begin(), made.end());
    made.erase(std::unique(made.begin(), made.end()), made.end());
    return known.emplace(key, std::move(made)).first->second;
}

struct Tracker {
    int64_t management_limit = 32, window_limit = -1, decision_limit = -1;
    int64_t reorder_limit = -1;   // guard.rules: swaps inside one army a day, -1 for no limit
    bool useful_windows = false;  // guard.rules
    std::map<std::string, int64_t> reorders;
    std::set<Key> empty_windows;  // navigation that showed a window with nothing to do, since the last progress
    bool has_navigated = false;
    Key navigated;
    std::map<std::string, int64_t> windows, management;
    std::map<Key, int64_t> navigation;
    int64_t decisions = 0;
    bool has_day = false;
    int32_t day = 0, last_seq = -1;
    bool has_world = false;
    World world;
    std::set<Coordinate> failed;
    Layouts layouts;
    LayoutRows layout;  // reused
    bool town_reopen_blocked = false, has_previous = false, has_move = false, consumed = false;
    Key previous;
    Coordinate previous_move;
    int32_t decision_observation = -1, decision_offers = -1, action = -1;
    int64_t epoch = 0, action_epoch = -1;
    // guard.tour, targets, restless (its form, 0 without), fights and towns (their threat level, 0 without)
    bool tour = false, targets = false;
    int64_t restless = 0, fights = 0, towns = 0;
    std::set<int32_t> tried;                          // heroes whose move the engine consumed today
    std::map<int32_t, std::vector<int32_t>> toured;   // town -> the heroes visiting it when its walk ended, for the towns walked today
    std::map<int32_t, int64_t> tours;                 // walks started today, by town
    std::map<int32_t, std::vector<int32_t>> present;  // town -> the heroes visiting it at the last decision on the map or the walk's end
    int32_t tour_town = -1;                           // the town whose window is open, and the panels its walk opened
    std::set<int32_t> tour_opened;
    bool has_forced = false;                          // the step forced at the decision being answered
    TourKey tour_forced;
    std::set<TourKey> tour_refused;                   // steps the engine did not accept today: they are not forced again
    int64_t tour_steps = 0;                           // decisions whose one permitted action was a step of the walk, over the game
    std::vector<TourPanel> panels;                    // reused
    std::vector<TourKey> steps;
    std::vector<int32_t> staying, entrances;

    void progress() { navigation.clear(); empty_windows.clear(); failed.clear(); layouts.clear(); epoch++; }

    bool tour_step(int32_t observation, int32_t offers, TourKey &out) {  // Tracker._tour_step; false where the policy chooses
        if (mandatory(offers)) return false;
        const int32_t context = field(offers, G.offers_context), context_kind = field(context, T.c_kind);
        const int32_t empty = LIT_ID("");
        steps.clear();
        if (str_is(context_kind, "map")) {
            tour_town = -1; tour_opened.clear();
            for (int32_t ref : items_of(field(offers, G.offers_town_refs))) {
                const int32_t town = handle_id(ref);
                std::vector<int32_t> now = visitors(observation, town);
                auto before = present.find(town);
                bool arrived = false;  // a hero arrived: the town is walked again
                for (int32_t hero : now)
                    if (before == present.end() || !std::binary_search(before->second.begin(), before->second.end(), hero)) { arrived = true; break; }
                if (arrived) toured.erase(town);
                present[town] = std::move(now);
                auto walked = tours.find(town);
                if (!toured.count(town) && (walked == tours.end() ? 0 : walked->second) < TOUR_LIMIT)
                    steps.push_back(TourKey{LIT_ID("open_town"), town, empty, empty});
            }
        } else if (!str_is(context_kind, "town")) {
            return false;
        } else {
            const int32_t town = handle_id(field(context, G.context_subject)), panel = field(context, G.context_panel);
            if (tour_town != town) { tour_town = town; tour_opened.clear(); }
            if (str_is(panel, "overview")) {
                // A panel the useful-windows rule saw empty since the last progress is not opened again.
                tour_panels(offers, panels);
                for (const TourPanel &entry : panels)
                    if (!tour_opened.count(entry.panel) && (empty_windows.empty() || !empty_windows.count(panel_window(town, entry.panel))))
                        steps.push_back(entry.step);
            } else if (str_is(panel, "building")) {
                const int32_t building = F(field(offers, G.offers_panel), "building");
                if (str_is(F(building, "status"), "allowed")) steps.push_back(TourKey{LIT_ID("construct"), town, empty, handle_id(F(building, "ref"))});
                else steps.push_back(TourKey{LIT_ID("back"), town, empty, empty});
            }
        }
        // A step is only ever an action the engine offers now and has not refused today; otherwise the policy chooses.
        const int32_t schema = F(offers, "schema");
        for (const TourKey &step : steps)
            if (!tour_refused.count(step) && offers_permit(offers, step_action(step, schema))) { out = step; return true; }
        return false;
    }

    bool observe(const NFrame &frame, Support &out) {  // Tracker.observe; true at a decision, with its support
        if (frame.seq <= last_seq) { PyErr_SetString(PyExc_ValueError, "Interaction guard requires one ordered player episode"); throw Fail(); }
        last_seq = frame.seq;
        if (!has_day || day != frame.day) {
            if (has_day && frame.day < day) { PyErr_SetString(PyExc_ValueError, "Interaction guard day cannot move backwards"); throw Fail(); }
            has_day = true; day = frame.day;
            management.clear(); windows.clear(); reorders.clear(); decisions = 0;
            toured.clear(); tours.clear(); tour_refused.clear(); tried.clear();
            progress();
        }
        if (frame.observation >= 0) {
            const World now = world_of(frame.observation);
            const bool managing = consumed && action >= 0 && management_kind(field(action, G.action_kind));
            if (has_world && world != now && !managing) progress();
            world = now; has_world = true;
        }
        if (frame.kind == F_DECISION) {
            if (useful_windows && consumed && action >= 0 && has_navigated && opened_nothing(action, frame.offers))
                empty_windows.insert(navigated);  // the window just opened holds nothing to do: shut until something changes
            decision_observation = frame.observation; decision_offers = frame.offers; action = -1; consumed = false;
            const int32_t observation = frame.observation, offers = frame.offers;
            // the support's vectors are refilled in place: no allocation once they have grown
            out.movable.clear(); out.blocked.clear(); out.navigation.clear(); out.management.clear(); out.windows.clear();
            out.reorders.clear(); out.useful_windows = useful_windows;
            out.blocked.insert(out.blocked.end(), failed.begin(), failed.end());
            entrances.clear();  // guard: a hero with no movement on a teleport entrance is movable, never restless
            for (int32_t item : items_of(field(observation, T.o_objects)))
                if (teleport_entrance_kind(num(field(item, G.object_kind)))) entrances.push_back(field(item, G.object_position));
            std::sort(entrances.begin(), entrances.end());
            for (int32_t hero : V(field(observation, T.o_heroes)).items) {
                const std::string &handle = str(field(hero, T.h_handle));
                if (!V(field(hero, T.h_in_garrison)).number
                    && (num(field(hero, G.hero_movement)) > 0 || std::binary_search(entrances.begin(), entrances.end(), field(hero, G.hero_position))))
                    out.movable.push_back(handle);
                const auto &position = V(field(hero, G.hero_position)).items;
                out.blocked.push_back(Coordinate{handle, num(position[0]), num(position[1])});
            }
            std::sort(out.movable.begin(), out.movable.end());
            if (has_move) out.blocked.push_back(previous_move);
            std::sort(out.blocked.begin(), out.blocked.end());
            out.blocked.erase(std::unique(out.blocked.begin(), out.blocked.end()), out.blocked.end());
            for (auto &entry : navigation) if (entry.second >= 2) out.navigation.push_back(entry.first);
            out.navigation.insert(out.navigation.end(), empty_windows.begin(), empty_windows.end());
            if (town_reopen_blocked)
                for (int32_t subject : V(field(offers, G.offers_town_refs)).items) out.navigation.push_back(join({"open_town", str(subject)}));
            if (town_reopen_blocked || !empty_windows.empty()) {
                std::sort(out.navigation.begin(), out.navigation.end());
                out.navigation.erase(std::unique(out.navigation.begin(), out.navigation.end()), out.navigation.end());
            }
            for (auto &entry : management) if (entry.second >= management_limit) out.management.push_back(entry.first);
            out.has_previous = has_previous; out.previous = previous;
            const int32_t armies = field(offers, G.offers_armies);
            army_layout(observation, armies, layout);
            layouts.insert(layout.flat);
            blocked_swaps(offers, layout, layouts, out.swaps);
            if (window_limit >= 0) for (auto &entry : windows) if (entry.second >= window_limit) out.windows.push_back(entry.first);
            out.exhausted = decision_limit >= 0 && decisions >= decision_limit;
            if (reorder_limit >= 0) for (auto &entry : reorders) if (entry.second >= reorder_limit) out.reorders.push_back(entry.first);
            has_forced = tour && tour_step(observation, offers, tour_forced);
            tour_steps += has_forced;
            out.tour = tour; out.has_tour_step = has_forced; out.tour_step = tour_forced; out.targets = targets;
            out.restless.clear();
            out.has_hopeless = fights || towns;
            if (restless || out.has_hopeless) {
                if (restless == 2) defenders(observation, staying); else staying.clear();
                if (out.hopeless.size() < out.movable.size()) out.hopeless.resize(out.movable.size());
                const std::vector<int32_t> &heroes = items_of(field(observation, T.o_heroes));
                for (size_t i = 0; i < out.movable.size(); i++) {
                    const std::string &subject = out.movable[i];
                    const int32_t handle = string_id(subject.data(), subject.size());
                    int32_t hero = -1;  // the observation's heroes by handle: the last of a handle
                    for (int32_t item : heroes) if (handle_id(field(item, T.h_handle)) == handle) hero = item;
                    const bool moving = hero >= 0 && num(field(hero, G.hero_movement)) > 0 && !V(field(hero, T.h_in_garrison)).number;
                    if (restless && moving && !tried.count(handle) && !std::binary_search(staying.begin(), staying.end(), handle))
                        out.restless.push_back(subject);
                    if (!out.has_hopeless) continue;
                    out.hopeless[i] = hopeless_tiles(field(observation, T.o_objects), frame.hero_threats, hero, fights, towns);
                }
            }
            return true;
        }
        if (frame.kind == F_SUBMITTED) {
            action = frame.action;
        } else if (frame.kind == F_CONSUMED) {
            if (decision_observation < 0 || action < 0 || consumed) {
                PyErr_SetString(PyExc_ValueError, "Interaction guard requires one submitted action per consumption"); throw Fail();
            }
            consumed = true;
            action_epoch = epoch;
            has_previous = true;
            previous = command_key(action, decision_offers);
            has_move = str_is(field(action, G.action_kind), "move_to");
            if (has_move) previous_move = Coordinate{str(field(action, G.action_subject)), num(field(action, G.action_x)), num(field(action, G.action_y))};
            if (has_move) tried.insert(handle_id(field(action, G.action_subject)));
            if (tour && str_is(field(action, G.action_kind), "open_panel") && str_is(field(field(decision_offers, G.offers_context), T.c_kind), "town")) {
                const TourKey taken = tour_key(action);
                tour_panels(decision_offers, panels);
                bool found = false;
                int32_t opened = 0;  // the panel of that step: the last of a step
                for (const TourPanel &entry : panels) if (entry.step == taken) { opened = entry.panel; found = true; }
                if (found) tour_opened.insert(opened);
            }
            if (tour && str_is(field(action, G.action_kind), "open_town"))
                tours[handle_id(field(action, G.action_subject))]++;  // bounds the walks of a town whose window does not stay open
            Key key;
            has_navigated = nav_key(action, decision_offers, key);
            if (has_navigated) {
                navigated = key;
                navigation[key]++;
                windows[second_part(key)]++;
            }
            const bool forced = mandatory(decision_offers);
            decisions += !forced;
            if (!forced) for (const std::string &subject : management_subjects(action, decision_offers)) management[subject]++;
            if (!forced && (str_is(field(action, G.action_kind), "swap_stacks") || str_is(field(action, G.action_kind), "split_stack"))) {
                const int32_t armies = field(decision_offers, G.offers_armies);
                if (truthy_tuple(armies)) {
                    int32_t left, right;
                    if (first_slot(armies, field(action, G.action_selection), &left) >= 0
                        && first_slot(armies, field(action, G.action_destination), &right) >= 0
                        && field(left, G.army_subject) == field(right, G.army_subject))
                        reorders[str(field(left, G.army_subject))]++;
                }
            }
        } else if (frame.kind == F_EVENT) {
            const int32_t kind = field(frame.event, T.event_kind);
            if (str_is(kind, "battle_start") || str_is(kind, "battle_complete") || str_is(kind, "hero_lost") || str_is(kind, "level_gained")) progress();
        } else if (frame.kind == F_RESULT && action >= 0 && consumed) {
            const int32_t result = frame.result;
            const bool accepted = V(field(result, G.result_accepted)).number != 0;
            const int32_t status = field(result, G.result_status);
            const int32_t kind = field(action, G.action_kind);
            if (tour && !accepted && has_forced && tour_forced == tour_key(action)) tour_refused.insert(tour_forced);
            if (accepted) {
                town_reopen_blocked = str_is(kind, "close") && str_is(status, "closed")
                                      && str_is(field(field(decision_offers, G.offers_context), T.c_kind), "town");
                if (tour && town_reopen_blocked) {  // the walk of this town is over
                    const int32_t town = handle_id(field(field(decision_offers, G.offers_context), G.context_subject));
                    toured[town] = present[town] = visitors(decision_observation, town);
                    tour_town = -1; tour_opened.clear();
                }
            }
            if (accepted && (str_is(status, "built") || str_is(status, "recruited") || str_is(status, "hired") || str_is(status, "upgraded")
                             || (str_is(status, "capability_applied") && (str_is(kind, "trade_resource") || str_is(kind, "buy_artifact")
                                                                           || str_is(kind, "choose_level_up") || str_is(kind, "build_boat")))))
                progress();
            if (str_is(kind, "move_to") && (str_is(status, "no_route_known") || str_is(status, "movement_limit") || str_is(status, "hero_unavailable")
                                            || str_is(status, "reached") || str_is(status, "rejected"))) {
                const int32_t subject = field(action, G.action_subject);
                int32_t hero = -1;
                for (int32_t item : V(field(decision_observation, T.o_heroes)).items) if (field(item, T.h_handle) == subject) { hero = item; break; }
                const int32_t position = field(result, G.result_position), movement = field(result, G.result_movement);
                const bool unchanged = hero >= 0 && (none(position) || position == field(hero, G.hero_position))
                                       && (none(movement) || movement == field(hero, G.hero_movement));
                if (unchanged && action_epoch == epoch)
                    failed.insert(Coordinate{str(subject), num(field(action, G.action_x)), num(field(action, G.action_y))});
            }
        }
        return false;
    }
};

PyObject *key_tuple(const Key &key) {
    std::vector<std::string> parts = split(key);
    Ref out(PyTuple_New((Py_ssize_t)parts.size()));
    for (size_t i = 0; i < parts.size(); i++) {
        PyObject *item = parts[i] == NONE_ELEMENT ? (Py_INCREF(Py_None), Py_None) : PyUnicode_FromStringAndSize(parts[i].data(), (Py_ssize_t)parts[i].size());
        if (!item) throw Fail();
        PyTuple_SET_ITEM(out.get(), (Py_ssize_t)i, item);
    }
    Py_INCREF(out.get());
    return out.get();
}

PyObject *text_tuple(const std::vector<std::string> &items) {
    Ref out(PyTuple_New((Py_ssize_t)items.size()));
    for (size_t i = 0; i < items.size(); i++) {
        PyObject *item = items[i] == NONE_ELEMENT ? (Py_INCREF(Py_None), Py_None) : PyUnicode_FromStringAndSize(items[i].data(), (Py_ssize_t)items[i].size());
        if (!item) throw Fail();
        PyTuple_SET_ITEM(out.get(), (Py_ssize_t)i, item);
    }
    Py_INCREF(out.get());
    return out.get();
}

PyObject *support_tuple(const Support &support) {  // the GuardSupport fields, in order
    Ref navigation(PyTuple_New((Py_ssize_t)support.navigation.size()));
    for (size_t i = 0; i < support.navigation.size(); i++) PyTuple_SET_ITEM(navigation.get(), (Py_ssize_t)i, key_tuple(support.navigation[i]));
    Ref blocked(PyTuple_New((Py_ssize_t)support.blocked.size()));
    for (size_t i = 0; i < support.blocked.size(); i++) {
        const Coordinate &item = support.blocked[i];
        PyTuple_SET_ITEM(blocked.get(), (Py_ssize_t)i, Py_BuildValue("(s#LL)", item.subject.data(), (Py_ssize_t)item.subject.size(), (long long)item.x, (long long)item.y));
    }
    Ref swaps(PyTuple_New((Py_ssize_t)support.swaps.size()));
    for (size_t i = 0; i < support.swaps.size(); i++) {
        const SwapKey &item = support.swaps[i];
        const std::string &left = strings[(size_t)item.left], &right = strings[(size_t)item.right];
        PyTuple_SET_ITEM(swaps.get(), (Py_ssize_t)i, Py_BuildValue("(s#Ls#L)", left.data(), (Py_ssize_t)left.size(), (long long)item.a,
                                                                   right.data(), (Py_ssize_t)right.size(), (long long)item.b));
    }
    Ref management(text_tuple(support.management)), movable(text_tuple(support.movable)), windows(text_tuple(support.windows));
    Ref previous(support.has_previous ? key_tuple(support.previous) : (Py_INCREF(Py_None), Py_None));
    Ref reorders(text_tuple(support.reorders));
    Ref step(support.has_tour_step ? PyTuple_New(4) : (Py_INCREF(Py_None), Py_None));  // the step's four texts
    if (support.has_tour_step) {
        const int32_t parts[4] = {support.tour_step.kind, support.tour_step.subject, support.tour_step.panel, support.tour_step.selection};
        for (int i = 0; i < 4; i++) {
            PyObject *part = parts[i] < 0 ? Py_None : string_object(parts[i]);
            Py_INCREF(part);
            PyTuple_SET_ITEM(step.get(), i, part);
        }
    }
    Ref restless(text_tuple(support.restless));
    Ref hopeless(PyTuple_New(support.has_hopeless ? (Py_ssize_t)support.movable.size() : 0));  // (hero, its refused tiles in order)
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(hopeless.get()); i++) {
        const Cells &cells = support.hopeless[(size_t)i];
        Ref tiles(PyTuple_New((Py_ssize_t)cells.size()));
        for (size_t j = 0; j < cells.size(); j++)
            PyTuple_SET_ITEM(tiles.get(), (Py_ssize_t)j, Py_BuildValue("(LL)", (long long)cells[j].first, (long long)cells[j].second));
        const std::string &hero = support.movable[(size_t)i];
        PyTuple_SET_ITEM(hopeless.get(), i, Py_BuildValue("(s#O)", hero.data(), (Py_ssize_t)hero.size(), tiles.get()));
    }
    return Py_BuildValue("(OOOOOOOOOOOOOOO)", navigation.get(), management.get(), movable.get(), blocked.get(), previous.get(), swaps.get(),
                         windows.get(), support.exhausted ? Py_True : Py_False, reorders.get(),
                         support.useful_windows ? Py_True : Py_False, support.tour ? Py_True : Py_False, step.get(),
                         support.targets ? Py_True : Py_False, restless.get(), hopeless.get());
}

// A guard name's settings as native.seat hands them over: (stack moves, windows or -1, decisions or -1[, reorders or -1,
// useful windows, tour, targets, the restless rule's form or 0, the fights rule's level or 0, the towns rule's or 0]).
bool tracker_rules(PyObject *limits, Tracker &tracker) {
    long long management, windows, decisions, reorders = -1, restless = 0, fights = 0, towns = 0;
    int useful = 0, tour = 0, targets = 0;
    if (!PyArg_ParseTuple(limits, "LLL|LpppLLL", &management, &windows, &decisions, &reorders, &useful, &tour, &targets, &restless, &fights, &towns))
        return false;
    tracker.management_limit = management; tracker.window_limit = windows; tracker.decision_limit = decisions;
    tracker.reorder_limit = reorders; tracker.useful_windows = useful != 0;
    tracker.tour = tour != 0; tracker.targets = targets != 0; tracker.restless = restless; tracker.fights = fights; tracker.towns = towns;
    return true;
}

// guard_supports(producer, management, windows, decisions[, reorders, useful, tour, targets, restless, fights, towns]):
// the GuardSupport fields at each decision (tests)
PyObject *py_guard_supports(PyObject *, PyObject *args) {
    if (PyTuple_GET_SIZE(args) < 1) { PyErr_SetString(PyExc_TypeError, "a Producer and the guard's settings"); return nullptr; }
    PyObject *object = PyTuple_GET_ITEM(args, 0);
    if (Py_TYPE(object) != &ProducerType) { PyErr_SetString(PyExc_TypeError, "a Producer"); return nullptr; }
    Producer *producer = (Producer *)object;
    try {
        prepare_guard();
        Tracker tracker;
        Ref limits(PyTuple_GetSlice(args, 1, PyTuple_GET_SIZE(args)));
        if (!tracker_rules(limits.get(), tracker)) return nullptr;
        Ref out(PyList_New(0));
        Support support;
        for (const NFrame &frame : *producer->frames) {
            if (!tracker.observe(frame, support)) continue;
            Ref item(support_tuple(support));
            if (!item.get() || PyList_Append(out.get(), item.get())) throw Fail();
        }
        Py_INCREF(out.get());
        return out.get();
    } catch (Fail &) {
        return nullptr;
    }
}

// == window memory (heroes.game.window_repeats) ===================================================================

bool binding_field(const std::string &name) { return name == "ref" || (name.size() >= 4 && name.compare(name.size() - 4, 4, "_ref") == 0); }

std::unordered_map<int32_t, std::vector<int32_t>> bound_ref_sets;  // value -> the strings _same_window binds in it

const std::vector<int32_t> &bound_refs(int32_t value) {  // never empties the memo inside a comparison (same_window)
    auto &known = bound_ref_sets;
    auto found = known.find(value);
    if (found != known.end()) return found->second;
    std::vector<int32_t> out;
    const Val &x = V(value);
    if (x.kind == V_TUPLE) {
        for (int32_t item : x.items) { const auto &inner = bound_refs(item); out.insert(out.end(), inner.begin(), inner.end()); }
    } else if (x.kind == V_RECORD) {
        const VType &type = vtypes[(size_t)x.type];
        const bool context = x.type == T.context;
        const bool exchange = context && str_is(x.items[(size_t)T.c_kind], "exchange");
        for (size_t i = 0; i < type.fields.size(); i++) {
            const std::string &name = type.fields[i].name;
            const int32_t item = x.items[i];
            if ((binding_field(name) || (name == "selection" && context && !exchange)) && V(item).kind == V_STR) out.push_back(item);
            else { const auto &inner = bound_refs(item); out.insert(out.end(), inner.begin(), inner.end()); }
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return known.emplace(value, std::move(out)).first->second;
}

struct SameWindow {  // window_repeats._same_window's equal: equal but for a consistent renaming of control refs
    std::unordered_map<int32_t, int32_t> forward, reverse;
    bool bind(int32_t left, int32_t right) {
        auto f = forward.emplace(left, right).first;
        auto r = reverse.emplace(right, left).first;
        return f->second == right && r->second == left;
    }
    bool equal(int32_t a, int32_t b) {
        if (a == b) {  // Python walks it anyway and binds each of its refs to itself
            for (int32_t ref : bound_refs(a)) if (!bind(ref, ref)) return false;
            return true;
        }
        const Val &x = V(a), &y = V(b);
        if (x.kind != y.kind) return false;
        if (x.kind == V_TUPLE) {
            if (x.items.size() != y.items.size()) return false;
            for (size_t i = 0; i < x.items.size(); i++) if (!equal(x.items[i], y.items[i])) return false;
            return true;
        }
        if (x.kind != V_RECORD || x.type != y.type) return false;  // unequal scalars, or two types
        const VType &type = vtypes[(size_t)x.type];
        const bool context = x.type == T.context;
        const bool exchange = context && str_is(x.items[(size_t)T.c_kind], "exchange");
        for (size_t i = 0; i < type.fields.size(); i++) {
            const std::string &name = type.fields[i].name;
            const int32_t left = x.items[i], right = y.items[i];
            if ((binding_field(name) || (name == "selection" && context && !exchange)) && V(left).kind == V_STR && V(right).kind == V_STR) {
                if (!bind(left, right)) return false;
            } else if (!equal(left, right)) {
                return false;
            }
        }
        return true;
    }
};

bool same_window(int32_t left, int32_t right) {
    if (left == right) return true;
    FRESH(bound_ref_sets);
    if (bound_ref_sets.size() >= (1u << 20)) bound_ref_sets.clear();  // before the comparison, never inside it
    return SameWindow().equal(left, right);
}

std::unordered_map<int32_t, std::vector<int32_t>> member_sets;  // tuple -> set(tuple), as sorted distinct value ids

const std::vector<int32_t> &members(int32_t tuple) {  // never empties the memo: references stay valid (same_members)
    auto found = member_sets.find(tuple);
    if (found != member_sets.end()) return found->second;
    std::vector<int32_t> out = V(tuple).items;
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return member_sets.emplace(tuple, std::move(out)).first->second;
}

bool same_members(int32_t left, int32_t right) {
    if (left == right) return true;
    if (none(left) || none(right)) return false;
    FRESH(member_sets);
    if (member_sets.size() >= 65536) member_sets.clear();  // before either lookup, never between them
    const std::vector<int32_t> &first = members(left);
    return first == members(right);
}

struct WF { int32_t o_resources, o_army_information, context_panel, result_accepted, result_status; bool ready = false; } WFI;

bool same_world(int32_t a, int32_t b) {  // window_repeats._same_world
    if (a == b) return true;
    if (!WFI.ready) {
        WFI.o_resources = field_of(T.observation, "resources"); WFI.o_army_information = field_of(T.observation, "army_information");
        WFI.ready = true;
    }
    return field(a, T.o_size) == field(b, T.o_size) && field(a, WFI.o_resources) == field(b, WFI.o_resources)
           && field(a, T.o_heroes) == field(b, T.o_heroes) && field(a, T.o_towns) == field(b, T.o_towns)
           && field(a, WFI.o_army_information) == field(b, WFI.o_army_information)
           && same_members(field(a, T.o_own_armies), field(b, T.o_own_armies)) && same_members(field(a, T.o_tiles), field(b, T.o_tiles))
           && same_members(field(a, T.o_objects), field(b, T.o_objects));
}

int32_t observation_context(int32_t observation) {  // Observation.context
    const int32_t window = field(observation, T.o_window);
    return none(window) ? map_context(observation) : field(window, T.w_context);
}

struct Step { int32_t before = -1, after = -1; bool has_target = false; Key target; };

const char *OPEN_KINDS[] = {"open_hero", "open_town", "open_panel", "open_building", "open_stack", "open_capability"};
const char *CLOSE_KINDS[] = {"close", "back", "close_capability"};

bool same_view(const NFrame &left, const NFrame &right) {  // window_repeats._same_view
    return left.day == right.day && same_world(left.observation, right.observation)
           && same_window(field(left.observation, T.o_window), field(right.observation, T.o_window));
}

// window_repeats._navigation_step over the frames at positions [start, stop) of a sequence; ``at(i)`` is the frame
// index at position i and ``size`` the sequence's length
template <class At>
bool navigation_step_of(const std::vector<NFrame> &all, At at, size_t size, size_t start, size_t stop, Step &out) {
    const NFrame &before = all[(size_t)at(start)];
    int32_t action = -1, after = -1;
    int32_t context = observation_context(before.observation);
    for (size_t i = start + 1; i < stop; i++) {
        const NFrame &frame = all[(size_t)at(i)];
        if (frame.kind == F_SUBMITTED) {
            if (frame.decision_seq != before.seq) return false;
            action = frame.action;
            const int32_t kind = field(action, G.action_kind);
            if (!in_list(kind, OPEN_KINDS, 6) && !in_list(kind, CLOSE_KINDS, 3)) return false;
        } else if (frame.kind == F_CONTEXT) {
            context = frame.context;
        } else if (frame.kind == F_VIEW) {
            after = at(i);
        } else if (frame.kind == F_RESULT) {
            if (action < 0 || frame.decision_seq != before.seq || !V(field(frame.result, G.result_accepted)).number) return false;
            const int32_t kind = field(action, G.action_kind), status = field(frame.result, G.result_status);
            Key target;
            bool has_target = false;
            if (in_list(kind, OPEN_KINDS, 6) && str_is(status, "opened")) {
                if (!nav_key(action, before.offers, target)) return false;
                has_target = true;
            } else if (!(in_list(kind, CLOSE_KINDS, 3) && str_is(status, "closed"))) {
                return false;
            }
            if (after < 0 || observation_context(all[(size_t)after].observation) != context) {
                after = -1;
                const size_t limit = std::min(stop + 1, size);
                for (size_t j = i + 1; j < limit; j++) {
                    const FKind k = all[(size_t)at(j)].kind;
                    if (k == F_VIEW || k == F_DECISION) { after = at(j); break; }
                }
            }
            if (after >= 0 && observation_context(all[(size_t)after].observation) == context) {
                out.before = at(start); out.after = after; out.has_target = has_target; out.target = target;
                return true;
            }
            return false;
        }
    }
    return false;
}

bool navigation_step(const std::vector<NFrame> &all, const std::vector<int32_t> &order, size_t start, size_t stop, Step &out) {
    return navigation_step_of(all, [&](size_t i) { return order[i]; }, order.size(), start, stop, out);
}

struct WindowMemory {
    bool has_day = false;
    int32_t day = 0, observation = -1;
    std::map<std::vector<int32_t>, std::pair<int32_t, std::set<Key>>> parents;  // (kind, subject, panel) or {} -> (window, keys)
    std::vector<int32_t> frames;  // frame indices: one decision through its successor
    bool has_opened = false;
    Step opened;

    std::vector<int32_t> parent_of(int32_t window) {
        if (none(window)) return {};
        const int32_t context = field(window, T.w_context);
        return {field(context, T.c_kind), field(context, G.context_subject), field(context, G.context_panel)};
    }

    std::set<Key> at(int32_t observation_value, std::vector<int32_t> *parent_out) {  // WindowMemory._at
        const int32_t window = field(observation_value, T.o_window);
        std::vector<int32_t> parent = parent_of(window);
        if (parent_out) *parent_out = parent;
        auto found = parents.find(parent);
        if (found != parents.end()) {
            if (same_window(found->second.first, window)) return found->second.second;
            parents.erase(found);
        }
        return {};
    }

    // WindowMemory.observe: true at a decision, with its keys
    bool observe(const std::vector<NFrame> &all, int32_t index, std::set<Key> &out) {
        const NFrame &frame = all[(size_t)index];
        const bool changed_world = frame.observation >= 0 && observation >= 0 && !same_world(observation, frame.observation);
        bool changed_by_action = false;
        if (frame.result >= 0 && V(field(frame.result, G.result_accepted)).number) {
            const int32_t status = field(frame.result, G.result_status);
            for (const char *name : {"built", "recruited", "hired", "upgraded", "transferred", "split", "merged", "swapped",
                                     "garrison_swapped", "capability_applied", "dialog_answered", "interaction"})
                if (str_is_text(status, name)) { changed_by_action = true; break; }
        }
        if (!has_day || frame.day != day || changed_world || changed_by_action || frame.kind == F_EVENT) {
            parents.clear(); frames.clear(); has_opened = false;
        }
        has_day = true; day = frame.day;
        if (frame.observation >= 0) observation = frame.observation;
        if (!frames.empty()) frames.push_back(index);
        if (frame.kind != F_DECISION) return false;
        Step step;
        const bool stepped = !frames.empty() && navigation_step(all, frames, 0, frames.size() - 1, step);
        frames.assign(1, index);
        const bool had_previous = has_opened;
        const Step previous = opened;
        has_opened = stepped && step.has_target;
        if (has_opened) opened = step;
        if (has_opened) {
            const int32_t source = all[(size_t)step.before].observation;
            std::vector<int32_t> parent;
            std::set<Key> keys = at(source, &parent);
            if (keys.count(step.target)) {
                keys.erase(step.target);
                parents[parent] = {field(source, T.o_window), keys};
            }
        } else if (stepped && had_previous && same_view(all[(size_t)previous.after], all[(size_t)step.before])) {
            if (same_view(all[(size_t)previous.before], all[(size_t)step.after]) && same_view(all[(size_t)step.after], frame)) {
                std::vector<int32_t> parent;
                std::set<Key> keys = at(frame.observation, &parent);
                keys.insert(previous.target);
                parents[parent] = {field(frame.observation, T.o_window), keys};
            }
        }
        out = at(frame.observation, nullptr);
        return true;
    }
};

PyObject *py_window_memories(PyObject *, PyObject *object) {  // window_memories(producer): each decision's keys (tests)
    if (Py_TYPE(object) != &ProducerType) { PyErr_SetString(PyExc_TypeError, "a Producer"); return nullptr; }
    Producer *producer = (Producer *)object;
    try {
        prepare_guard();
        WindowMemory memory;
        Ref out(PyList_New(0));
        std::set<Key> keys;
        for (size_t i = 0; i < producer->frames->size(); i++) {
            if (!memory.observe(*producer->frames, (int32_t)i, keys)) continue;
            Ref set(PyFrozenSet_New(nullptr));
            for (const Key &key : keys) { Ref item(key_tuple(key)); if (PySet_Add(set.get(), item.get())) throw Fail(); }
            if (PyList_Append(out.get(), set.get())) throw Fail();
        }
        Py_INCREF(out.get());
        return out.get();
    } catch (Fail &) {
        return nullptr;
    }
}

// == the action walk (policy.ContextualDistribution._walk) ========================================================

inline bool truthy_tuple(int32_t value) { return V(value).kind == V_TUPLE && !V(value).items.empty(); }
inline int32_t int_value(int64_t number) { return v_scalar(V_INT, number); }
int32_t text_value(const char *text) { return str_value(std::string(text)); }

struct ActionSpec { int32_t kind, subject, x, y, panel, selection, count, destination; };

struct AF { int32_t kind, subject, x, y, schema, panel, selection, count, destination; size_t size; bool ready = false; } AFI;

void prepare_actions() {
    if (!AFI.ready) {
        AFI.kind = field_of(T.action, "kind"); AFI.subject = field_of(T.action, "subject"); AFI.x = field_of(T.action, "x");
        AFI.y = field_of(T.action, "y"); AFI.schema = field_of(T.action, "schema"); AFI.panel = field_of(T.action, "panel");
        AFI.selection = field_of(T.action, "selection"); AFI.count = field_of(T.action, "count"); AFI.destination = field_of(T.action, "destination");
        AFI.size = vtypes[(size_t)T.action].fields.size();
        if (AFI.size != 9) { PyErr_SetString(PyExc_ValueError, "Action has fields native.cpp does not know"); throw Fail(); }
        AFI.ready = true;
    }
}

int32_t make_action(const ActionSpec &spec, int32_t schema) {
    prepare_actions();
    int32_t items[9];  // AFI.size, checked to be 9
    items[(size_t)AFI.kind] = spec.kind; items[(size_t)AFI.subject] = spec.subject; items[(size_t)AFI.x] = spec.x; items[(size_t)AFI.y] = spec.y;
    items[(size_t)AFI.schema] = schema; items[(size_t)AFI.panel] = spec.panel; items[(size_t)AFI.selection] = spec.selection;
    items[(size_t)AFI.count] = spec.count; items[(size_t)AFI.destination] = spec.destination;
    return v_items_span(V_RECORD, T.action, items, 9);
}

int32_t step_action(const TourKey &step, int32_t schema) {  // guard._tour_action
    auto text = [](int32_t id) { return id < 0 ? v_none : v_scalar(V_STR, 0, id); };
    auto optional = [&](int32_t id) { return id == LIT_ID("") ? v_none : text(id); };
    return make_action(ActionSpec{text(step.kind), text(step.subject), v_none, v_none, optional(step.panel), optional(step.selection), v_none, v_none},
                       schema);
}

enum Arrangement { A_SWAP = 0, A_SPLIT = 1, A_MERGE = 2, A_NONE = 3 };  // the kinds of contract._operation_maximum; any other is A_NONE

inline Arrangement arrangement_of(const std::string &kind) {
    if (kind == "swap_stacks") return A_SWAP;
    if (kind == "split_stack") return A_SPLIT;
    if (kind == "merge_stacks") return A_MERGE;
    return A_NONE;
}

int64_t operation_maximum(Arrangement kind, const SlotPlace &origin, const SlotPlace &target) {  // contract._operation_maximum
    if (kind == A_SWAP) return swap_maximum(origin.army, origin.slot, target.army, target.slot);
    const int32_t source_army = origin.army, source = origin.slot, destination_army = target.army, destination = target.slot;
    if (kind == A_SPLIT && str_is(field(source_army, G.army_role), "joining_neutral")) return 0;
    const bool crossing = field(source_army, G.army_subject) != field(destination_army, G.army_subject);
    if (allied_role(source_army) || (crossing && locked_role(source_army))) return 0;
    const int64_t source_count = num(field(source, G.slot_count)), destination_count = num(field(destination, G.slot_count));
    if (kind == A_NONE || !source_count) return 0;
    const int32_t creature = field(destination, G.slot_creature);
    if (!none(creature) && creature != field(source, G.slot_creature)) return 0;
    if (source_count + destination_count > 2147483647LL) return 0;
    const int64_t reserve = crossing && V(field(source_army, G.army_requires_nonempty)).number && nonempty_slots(source_army) == 1;
    const int64_t maximum = source_count - reserve;
    if (kind == A_MERGE) return destination_count != 0 && maximum == source_count;
    return maximum;
}

struct Pair { int32_t source, destination; int64_t maximum; };

// What operation_maximum and swap_maximum read of an army and of a slot, read once for a list of armies.
struct ArmyFacts { int32_t army, subject; bool joining, allied, locked, nonempty_required; int nonempty; };
struct SlotFacts { int32_t ref; size_t army; int64_t count; int32_t creature; bool no_creature; };

int64_t swap_maximum_of(const ArmyFacts &from, const SlotFacts &source, const ArmyFacts &to, const SlotFacts &destination) {
    const bool crossing = from.subject != to.subject;  // swap_maximum, on the facts
    const int64_t source_count = source.count, destination_count = destination.count;
    if (source_count && (from.allied || (crossing && from.locked))) return 0;
    if (destination_count && (to.allied || (crossing && to.locked))) return 0;
    if (!source_count && !destination_count) return 0;
    if (crossing && from.nonempty_required && source_count && !destination_count && from.nonempty == 1) return 0;
    if (crossing && to.nonempty_required && destination_count && !source_count && to.nonempty == 1) return 0;
    return 1;
}

int64_t operation_maximum_of(Arrangement kind, const ArmyFacts &from, const SlotFacts &source, const ArmyFacts &to,
                             const SlotFacts &destination) {  // operation_maximum, on the facts
    if (kind == A_SWAP) return swap_maximum_of(from, source, to, destination);
    if (kind == A_SPLIT && from.joining) return 0;
    const bool crossing = from.subject != to.subject;
    if (from.allied || (crossing && from.locked)) return 0;
    const int64_t source_count = source.count, destination_count = destination.count;
    if (kind == A_NONE || !source_count) return 0;
    if (!destination.no_creature && destination.creature != source.creature) return 0;
    if (source_count + destination_count > 2147483647LL) return 0;
    const int64_t reserve = crossing && from.nonempty_required && from.nonempty == 1;
    const int64_t maximum = source_count - reserve;
    if (kind == A_MERGE) return destination_count != 0 && maximum == source_count;
    return maximum;
}

// contract.army_operation_choices. The list lives until the table is emptied, which only a later question about
// other armies can do: a caller that asks nothing of other armies meanwhile may read it in place.
const std::vector<Pair> &operation_choices(int32_t armies, const std::string &kind_text) {
    static std::unordered_map<int64_t, std::vector<Pair>> known;
    static const std::vector<Pair> nothing;
    FRESH(known);
    const Arrangement kind = arrangement_of(kind_text);
    if (kind == A_NONE) return nothing;  // every pair's maximum is 0
    const int64_t key = ((int64_t)armies << 2) | (int64_t)kind;
    auto found = known.find(key);
    if (found != known.end()) return found->second;
    if (known.size() >= 4096) known.clear();
    std::vector<Pair> out;
    static std::vector<ListedSlot> slots;  // reused
    listed_slots(armies, slots);
    // Each listed slot's first place and its army read once; every pair is rated on them (operation_maximum_of).
    static std::vector<ArmyFacts> army_facts;
    static std::vector<SlotFacts> facts;
    army_facts.clear();
    facts.clear();
    for (const ListedSlot &listed : slots) {
        const int32_t army = listed.first.army, slot = listed.first.slot;
        size_t index = 0;
        while (index < army_facts.size() && army_facts[index].army != army) index++;
        if (index == army_facts.size())
            army_facts.push_back(ArmyFacts{army, field(army, G.army_subject), str_is(field(army, G.army_role), "joining_neutral"),
                                           allied_role(army), locked_role(army),
                                           V(field(army, G.army_requires_nonempty)).number != 0, nonempty_slots(army)});
        const int32_t creature = field(slot, G.slot_creature);
        facts.push_back(SlotFacts{listed.ref, index, num(field(slot, G.slot_count)), creature, none(creature)});
    }
    for (const SlotFacts &source : facts)
        for (const SlotFacts &destination : facts) {
            if (source.ref == destination.ref) continue;
            const int64_t maximum = operation_maximum_of(kind, army_facts[source.army], source, army_facts[destination.army], destination);
            if (maximum > 0) out.push_back(Pair{source.ref, destination.ref, maximum});
        }
    return known.emplace(key, std::move(out)).first->second;
}

int64_t army_operation_maximum(int32_t armies, const std::string &kind, int32_t source_ref, int32_t destination_ref) {
    SlotPlace source, destination;
    if (!slot_place(armies, source_ref, source) || !slot_place(armies, destination_ref, destination) || source_ref == destination_ref) return 0;
    return operation_maximum(arrangement_of(kind), source, destination);
}

int32_t slot_with_ref(int32_t army, int32_t ref) {
    for (int32_t slot : items_of(field(army, G.army_slots))) if (field(slot, G.slot_ref) == ref) return slot;
    return -1;
}

int64_t exchange_maximum(int32_t exchange, int32_t source_ref, int32_t destination_ref) {  // ArmyExchange.maximum
    const int32_t destination_army = F(exchange, "destination");
    if (none(destination_army)) return 0;
    const int32_t source_army = F(exchange, "source");
    const int32_t source = slot_with_ref(source_army, source_ref), destination = slot_with_ref(destination_army, destination_ref);
    if (source < 0 || destination < 0) return 0;
    const int64_t source_count = num(field(source, G.slot_count)), destination_count = num(field(destination, G.slot_count));
    if (source_count == 0) return 0;
    const int32_t creature = field(destination, G.slot_creature);
    if (!none(creature) && creature != field(source, G.slot_creature)) return 0;
    if (source_count + destination_count > 2147483647LL) return 0;
    const int64_t reserve = V(field(source_army, G.army_requires_nonempty)).number && nonempty_slots(source_army) == 1;
    return source_count - reserve;
}

std::vector<Pair> exchange_choices(int32_t exchange) {  // ArmyExchange.choices
    std::vector<Pair> out;
    const int32_t destination_army = F(exchange, "destination");
    if (none(destination_army)) return out;
    for (int32_t source : items_of(field(F(exchange, "source"), G.army_slots)))
        for (int32_t destination : items_of(field(destination_army, G.army_slots))) {
            const int64_t maximum = exchange_maximum(exchange, field(source, G.slot_ref), field(destination, G.slot_ref));
            if (maximum > 0) out.push_back(Pair{field(source, G.slot_ref), field(destination, G.slot_ref), maximum});
        }
    return out;
}

bool contains(int32_t tuple, int32_t value) {
    if (none(tuple)) return false;
    for (int32_t item : items_of(tuple)) if (item == value) return true;
    return false;
}
bool ref_in(int32_t items, int32_t ref) {  // ref in {item.ref for item in items}
    for (int32_t item : items_of(items)) if (F(item, "ref") == ref) return true;
    return false;
}
int64_t count_of(int32_t action) {
    const int32_t count = field(action, G.action_count);
    if (none(count)) { PyErr_SetString(PyExc_TypeError, "'<=' not supported between instances of 'NoneType' and 'int'"); throw Fail(); }
    return num(count);
}

bool offers_permit(int32_t offers, int32_t action) {  // Offers.permits
    if (field(action, AFI.schema) != F(offers, "schema")) return false;
    const int32_t context = field(offers, G.offers_context);
    const int32_t subject = field(action, G.action_subject), kind = field(action, G.action_kind);
    const int32_t context_subject = field(context, G.context_subject), context_kind = field(context, T.c_kind);
    const int32_t selection = field(action, G.action_selection);
    if (str_is(kind, "open_capability")) {
        const int32_t controls = F(offers, "capability_controls");
        return subject == context_subject && !none(controls) && contains(controls, field(action, G.action_panel));
    }
    if (str_is(context_kind, "capability")) {
        const int32_t panel = field(offers, G.offers_capability_panel);
        if (subject != context_subject) return false;
        if (str_is(kind, "close_capability")) return !V(F(panel, "mandatory")).number;
        for (int32_t choice : items_of(F(panel, "choices")))
            if (F(choice, "ref") == selection && F(choice, "kind") == kind)
                return !str_is(F(choice, "kind"), "trade_resource") || count_of(action) <= num(F(choice, "max_count"));
        return false;
    }
    if (str_is(context_kind, "dialog"))
        return str_is(kind, "choose_dialog") && subject == context_subject && ref_in(F(field(offers, G.offers_dialog_panel), "choices"), selection);
    const int32_t armies = field(offers, G.offers_armies);
    const int32_t context_panel = field(context, G.context_panel);
    if (!none(armies)) {
        if (str_is(kind, "split_stack") || str_is(kind, "merge_stacks") || str_is(kind, "swap_stacks")) {
            const int64_t maximum = army_operation_maximum(armies, str(kind), selection, field(action, G.action_destination));
            return subject == context_subject && maximum > 0 && (!str_is(kind, "split_stack") || count_of(action) <= maximum);
        }
        if (str_is(kind, "open_stack")) {
            int32_t army;
            const int32_t slot = first_slot(armies, selection, &army);
            return subject == context_subject && slot >= 0 && num(field(slot, G.slot_count)) > 0;
        }
        if (str_is(kind, "swap_garrison")) {
            if (!(str_is(context_kind, "town") && str_is(context_panel, "overview") && subject == context_subject)) return false;
            for (int32_t army : items_of(armies)) if (role_in(army, "garrison_hero", "visiting_hero")) return true;
            return false;
        }
        if (str_is(context_kind, "stack")) {
            if (subject != context_subject) return false;
            if (str_is(kind, "back")) return true;
            const int32_t stack = field(offers, G.offers_stack_panel);
            if (str_is(context_panel, "overview")) {
                if (str_is(kind, "dismiss_stack")) return V(F(stack, "dismissable")).number != 0;  // native-commands-v1
                return str_is(kind, "select_upgrade") && ref_in(F(stack, "offers"), selection);
            }
            return str_is(kind, "upgrade_stack") && V(F(stack, "affordable")).number && selection == F(stack, "selected_upgrade_ref");
        }
    }
    const int32_t panel = field(offers, G.offers_panel);
    if (!none(panel)) {
        if (str_is(context_panel, "overview")) {
            if (str_is(kind, "transfer_stack")) {
                const int32_t exchange = F(panel, "armies");
                return subject == context_subject && !none(exchange)
                       && count_of(action) <= exchange_maximum(exchange, selection, field(action, G.action_destination));
            }
            if (str_is(kind, "close")) return true;
            if (!(str_is(kind, "open_panel") && subject == context_subject)) return false;
            const int32_t which = field(action, G.action_panel);
            for (int32_t control : items_of(F(panel, "controls")))
                if (F(control, "panel") == which && (str_is(which, "hall") || str_is(which, "tavern") || F(control, "ref") == selection)) return true;
            return false;
        }
        if (subject != context_subject) return false;
        if (str_is(kind, "back")) return true;
        if (str_is(context_panel, "hall")) return str_is(kind, "open_building") && ref_in(F(panel, "buildings"), selection);
        if (str_is(context_panel, "tavern")) {
            const int32_t tavern = F(panel, "tavern");
            if (str_is(kind, "select_hero")) return ref_in(F(tavern, "offers"), selection);
            return str_is(kind, "hire_hero") && selection == F(tavern, "selected_offer_ref") && str_is(F(tavern, "recruit_status"), "allowed");
        }
        if (str_is(context_panel, "recruitment")) {
            const int32_t recruitment = F(panel, "recruitment");
            if (str_is(kind, "select_recruit")) return ref_in(F(recruitment, "offers"), selection);
            return str_is(kind, "recruit") && selection == F(recruitment, "selected_offer_ref") && count_of(action) <= num(F(recruitment, "slider_max"))
                   && field(action, G.action_destination) == F(F(recruitment, "destination"), "ref");
        }
        const int32_t building = F(panel, "building");
        return str_is(kind, "construct") && selection == F(building, "ref") && str_is(F(building, "status"), "allowed");
    }
    if (!str_is(context_kind, "map")) return str_is(kind, "close");
    if (str_is(kind, "end_turn")) return true;
    if (str_is(kind, "switch_level")) return V(F(offers, "level_switch")).number != 0;
    if ((str_is(kind, "open_hero") || str_is(kind, "move_to")) && contains(F(offers, "hero_refs"), subject)) {
        if (str_is(kind, "open_hero")) return true;
        const int32_t movable = F(offers, "movable_hero_refs");
        const auto &size = items_of(F(offers, "size"));
        return (none(movable) || contains(movable, subject)) && num(field(action, G.action_x)) < num(size[0]) && num(field(action, G.action_y)) < num(size[1]);
    }
    return str_is(kind, "open_town") && contains(field(offers, G.offers_town_refs), subject);
}

struct Revealed { std::vector<int64_t> row_major; std::vector<std::pair<int64_t, int64_t>> cells; };

const Revealed &revealed_cells(int32_t tiles, bool has_level, int64_t level, int64_t width) {  // guard._revealed and _row_major
    static std::map<std::tuple<int32_t, bool, int64_t, int64_t>, Revealed> known;
    FRESH(known);
    auto key = std::make_tuple(tiles, has_level, level, width);
    auto found = known.find(key);
    if (found != known.end()) return found->second;
    if (known.size() >= 256) known.clear();
    Revealed made;
    if (has_level)
        for (int32_t tile : items_of(tiles)) {
            const auto &position = items_of(field(tile, T.tile_position));
            if (num(position[2]) == level) made.cells.push_back({num(position[0]), num(position[1])});
        }
    std::sort(made.cells.begin(), made.cells.end());
    made.cells.erase(std::unique(made.cells.begin(), made.cells.end()), made.cells.end());
    for (auto &cell : made.cells) made.row_major.push_back(cell.second * width + cell.first);
    std::sort(made.row_major.begin(), made.row_major.end());
    return known.emplace(key, std::move(made)).first->second;
}

// guard._frontier: each open, revealed tile of ``level``, of water if ``water`` and of land otherwise, that has a tile
// of the map among its eight neighbours that ``tiles`` does not show; sorted.
const Cells &frontier_cells(int32_t tiles, int64_t level, bool water, int64_t width, int64_t height) {
    static std::map<std::tuple<int32_t, int64_t, bool, int64_t, int64_t>, Cells> known;
    FRESH(known);
    const auto key = std::make_tuple(tiles, level, water, width, height);
    auto found = known.find(key);
    if (found != known.end()) return found->second;
    if (known.size() >= 64) known.clear();
    if (width > 4096 || height > 4096) { PyErr_SetString(PyExc_ValueError, "Map too large for the guard's frontier"); throw Fail(); }
    // The neighbours asked about lie on the map: a mark for each of its cells that is revealed.
    static std::vector<uint8_t> shown;
    shown.assign(width > 0 && height > 0 ? (size_t)(width * height) : 0, 0);
    const std::vector<int32_t> &all = items_of(tiles);
    for (int32_t tile : all) {
        const auto &position = items_of(field(tile, T.tile_position));
        const int64_t x = num(position[0]), y = num(position[1]);
        if (num(position[2]) == level && x >= 0 && x < width && y >= 0 && y < height) shown[(size_t)(y * width + x)] = 1;
    }
    Cells made;
    for (int32_t tile : all) {
        const auto &position = items_of(field(tile, T.tile_position));
        if (num(position[2]) != level || V(field(tile, G.tile_blocked)).number) continue;
        const int64_t terrain = num(field(tile, G.tile_terrain));
        if (terrain == ROCK_TERRAIN || (terrain == WATER_TERRAIN) != water) continue;
        const int64_t x = num(position[0]), y = num(position[1]);
        bool open = false;
        for (int64_t dx = -1; dx <= 1 && !open; dx++)
            for (int64_t dy = -1; dy <= 1 && !open; dy++) {
                const int64_t nx = x + dx, ny = y + dy;
                open = (dx || dy) && nx >= 0 && nx < width && ny >= 0 && ny < height && !shown[(size_t)(ny * width + nx)];
            }
        if (open) made.push_back({x, y});
    }
    std::sort(made.begin(), made.end());
    made.erase(std::unique(made.begin(), made.end()), made.end());
    return known.emplace(key, std::move(made)).first->second;
}

int32_t own_places(int32_t heroes) {  // the tiles of the seat's heroes on the map, as one value: equal sets, equal values
    static std::unordered_map<int32_t, int32_t> known;
    FRESH(known);
    auto found = known.find(heroes);
    if (found != known.end()) return found->second;
    if (known.size() >= 4096) known.clear();
    std::vector<int32_t> places;
    for (int32_t hero : items_of(heroes)) if (!V(field(hero, T.h_in_garrison)).number) places.push_back(field(hero, G.hero_position));
    std::sort(places.begin(), places.end());
    places.erase(std::unique(places.begin(), places.end()), places.end());
    return known[heroes] = places.empty() ? v_empty : v_items(V_TUPLE, -1, std::move(places));
}

// guard._targets and _row_major: where the targets rule lets ``hero`` (an observed Hero, -1 for none) be moved: the
// tile of every visible object of its level but those of the seat's own heroes on the map, and the frontier of its
// kind of terrain there. Memoised as guard._targets is, by the tiles, the objects, the hero's tile and the own
// heroes' tiles (and the sizes read).
const Revealed &target_cells(int32_t observation, int32_t hero, int64_t row_width, bool other_level = false) {
    static const Revealed nothing;
    if (hero < 0) return nothing;
    static std::map<std::tuple<int32_t, int32_t, int32_t, int32_t, int32_t, int64_t, bool>, Revealed> known;
    FRESH(known);
    const int32_t tiles = field(observation, T.o_tiles), objects = field(observation, T.o_objects), place = field(hero, G.hero_position);
    const int32_t own = own_places(field(observation, T.o_heroes)), size = field(observation, T.o_size);
    const auto key = std::make_tuple(tiles, objects, place, own, size, row_width, other_level);
    auto found = known.find(key);
    if (found != known.end()) return found->second;
    if (known.size() >= 256) known.clear();
    const int64_t level = other_level ? 1 - num(items_of(place)[2]) : num(items_of(place)[2]);
    bool water = false;  // the hero is in a boat
    for (int32_t tile : items_of(tiles))
        if (field(tile, T.tile_position) == place && num(field(tile, G.tile_terrain)) == WATER_TERRAIN) { water = true; break; }
    Revealed made;
    const std::vector<int32_t> &mine = items_of(own);
    for (int32_t item : items_of(objects)) {
        const int32_t position = field(item, G.object_position);
        const auto &parts = items_of(position);
        if (num(parts[2]) == level && !std::binary_search(mine.begin(), mine.end(), position)) made.cells.push_back({num(parts[0]), num(parts[1])});
    }
    const auto &sizes = items_of(size);
    const Cells &frontier = frontier_cells(tiles, level, water, num(sizes[0]), num(sizes[1]));
    made.cells.insert(made.cells.end(), frontier.begin(), frontier.end());
    std::sort(made.cells.begin(), made.cells.end());
    made.cells.erase(std::unique(made.cells.begin(), made.cells.end()), made.cells.end());
    for (auto &cell : made.cells) made.row_major.push_back(cell.second * row_width + cell.first);
    std::sort(made.row_major.begin(), made.row_major.end());
    return known.emplace(key, std::move(made)).first->second;
}

// guard._revealed_coordinates for a hero with no movement left: the visible teleport objects of the level but its own
// tile (guard._teleport_cells). Memoised by the objects, the hero's tile, the level and the row width.
const Revealed &teleport_cells(int32_t observation, int32_t hero, int64_t row_width, bool other_level) {
    static std::map<std::tuple<int32_t, int32_t, int64_t, bool>, Revealed> known;
    FRESH(known);
    const int32_t objects = field(observation, T.o_objects), place = field(hero, G.hero_position);
    const auto key = std::make_tuple(objects, place, row_width, other_level);
    auto found = known.find(key);
    if (found != known.end()) return found->second;
    if (known.size() >= 256) known.clear();
    const int64_t level = other_level ? 1 - num(items_of(place)[2]) : num(items_of(place)[2]);
    Revealed made;
    for (int32_t item : items_of(objects)) {
        const int32_t position = field(item, G.object_position);
        const auto &parts = items_of(position);
        if (teleport_kind(num(field(item, G.object_kind))) && num(parts[2]) == level && position != place)
            made.cells.push_back({num(parts[0]), num(parts[1])});
    }
    std::sort(made.cells.begin(), made.cells.end());
    made.cells.erase(std::unique(made.cells.begin(), made.cells.end()), made.cells.end());
    for (auto &cell : made.cells) made.row_major.push_back(cell.second * row_width + cell.first);
    std::sort(made.row_major.begin(), made.row_major.end());
    return known.emplace(key, std::move(made)).first->second;
}

struct WalkStep {
    std::string name;
    int kind = 0;  // 0 categorical, 1 quantity, 2 coordinate
    std::vector<int32_t> roots;
    std::vector<uint8_t> flags;  // window memory bits, empty when none is set
    int32_t root = -1;
    float numeric[4] = {0, 0, 0, 0}, offsets[2] = {0, 0};
    int64_t hx = 0, hy = 0, width = 0, height = 0;
    int64_t level = 0;  // a coordinate's: the level of the moving hero, whose cells the head scores
    bool has_indices = false;
    std::vector<int64_t> indices;
    int selected = -1;
    size_t size() const { return kind == 0 ? roots.size() : kind == 1 ? 2 : has_indices ? indices.size() : (size_t)(width * height); }
};

struct Chooser {
    virtual ~Chooser() {}
    virtual int choose(WalkStep &step, int hint) = 0;  // the selected index; ``hint`` is the evaluated action's, or -1
};

const char *ARRANGEMENT_KINDS[] = {"split_stack", "merge_stacks", "swap_stacks"};
const char *ACTION_ORDER[] = {"move_to", "open_hero", "open_town", "end_turn", "close", "open_panel", "open_building", "construct", "back",
                              "select_recruit", "recruit", "transfer_stack", "select_hero", "hire_hero", "split_stack", "merge_stacks",
                              "swap_stacks", "open_stack", "select_upgrade", "upgrade_stack", "swap_garrison", "choose_dialog", "dismiss_stack",
                              "switch_level"};
const char *CAPABILITY_ACTION_LIST[] = {"trade_resource", "buy_artifact", "move_artifact", "assemble_artifact", "disassemble_artifact",
                                        "cast_adventure_spell", "choose_level_up", "choose_spell_target", "cancel_spell_target", "inspect_object",
                                        "build_boat"};

template <class Seq> bool sorted_has(const Seq &items, const typename Seq::value_type &item) { return std::binary_search(items.begin(), items.end(), item); }

struct Walk {
    int32_t observation, offers;
    const Support *guard;  // nullptr: no guard
    const std::set<Key> *memory;
    Chooser &chooser;
    std::vector<int32_t> trees;  // the trees the walk asked features of, in order
    std::unordered_map<int32_t, bool> permits_memo;
    Key key_scratch;  // a candidate's command key, written again for each (repeats_command, repeated_quantity)
    int32_t context, context_subject, schema, v_count1, v_count2;

    Walk(int32_t observation, int32_t offers, const Support *guard, const std::set<Key> *memory, Chooser &chooser)
        : observation(observation), offers(offers), guard(guard), memory(memory), chooser(chooser) {
        prepare_actions();
        context = field(offers, G.offers_context);
        context_subject = field(context, G.context_subject);
        schema = F(offers, "schema");
        v_count1 = int_value(1); v_count2 = int_value(2);
    }

    int32_t kind_value(const std::string &kind) {  // one table for every walk over the values of these games
        static std::unordered_map<std::string, int32_t> known;
        FRESH(known);
        auto found = known.find(kind);
        if (found != known.end()) return found->second;
        return known[kind] = str_value(kind);
    }

    int32_t action(const std::string &kind, int32_t subject = -2, int32_t x = -1, int32_t y = -1, int32_t panel = -1, int32_t selection = -1,
                   int32_t count = -1, int32_t destination = -1) {  // _action: subject defaults to the context's
        if (subject == -2) subject = (kind == "close" || kind == "end_turn" || kind == "switch_level") ? v_none : context_subject;
        auto value = [](int32_t item) { return item < 0 ? v_none : item; };
        return make_action(ActionSpec{kind_value(kind), subject, value(x), value(y), value(panel), value(selection), value(count), value(destination)}, schema);
    }

    int32_t features(int32_t tree) { trees.push_back(tree); return tree; }

    // -- the guard (GuardSupport) ---------------------------------------------------------------------
    bool other_level() { return V(F(context, "other_level")).number != 0; }

    std::vector<int64_t> coordinates(int32_t subject, size_t limit) {  // GuardSupport.movement_coordinates
        return coordinates_on(subject, limit, other_level());
    }

    std::vector<int64_t> coordinates_on(int32_t subject, size_t limit, bool other) {  // GuardSupport._coordinates_on
        const auto &size = items_of(F(offers, "size"));
        const int64_t width = num(size[0]);
        if (other && guard->has_hopeless) return {};  // the fights and towns rules judge the hero's own level only
        const Revealed &revealed = revealed_of(subject, width, other);
        const Cells *refused = refused_of(subject);
        std::vector<int64_t> out;
        for (int64_t index : revealed.row_major) {
            const int64_t x = index % width, y = index / width;
            const int32_t move = action("move_to", subject, int_value(x), int_value(y));
            if (offers_permit(offers, move) && permits_movement(subject, x, y, revealed, refused)) {
                out.push_back(index);
                if (out.size() >= limit) break;
            }
        }
        return out;
    }

    const Revealed &revealed_of(int32_t subject, int64_t width) { return revealed_of(subject, width, other_level()); }

    const Revealed &revealed_of(int32_t subject, int64_t width, bool other) {  // GuardSupport._revealed_coordinates, by rows too
        int32_t found = -1;
        for (int32_t hero : items_of(field(observation, T.o_heroes)))
            if (field(hero, T.h_handle) == subject) { found = hero; break; }
        if (found >= 0 && num(field(found, G.hero_movement)) == 0) return teleport_cells(observation, found, width, other);
        if (guard->targets) return target_cells(observation, found, width, other);
        int64_t level = found >= 0 ? num(items_of(field(found, G.hero_position))[2]) : 0;
        if (found >= 0 && other) level = 1 - level;
        return revealed_cells(field(observation, T.o_tiles), found >= 0, level, width);
    }

    const Cells *refused_of(int32_t subject) {  // GuardSupport._refused; nullptr for none
        if (!guard->has_hopeless) return nullptr;
        const std::string &handle = str(subject);
        auto found = std::lower_bound(guard->movable.begin(), guard->movable.end(), handle);
        if (found == guard->movable.end() || *found != handle) return nullptr;
        return &guard->hopeless[(size_t)(found - guard->movable.begin())];
    }

    bool permits_movement(int32_t subject, int64_t x, int64_t y, const Revealed &revealed, const Cells *refused) {
        const std::string &handle = str(subject);
        return sorted_has(guard->movable, handle) && !sorted_has(guard->blocked, Coordinate{handle, x, y})
               && std::binary_search(revealed.cells.begin(), revealed.cells.end(), std::make_pair(x, y))
               && !(refused && std::binary_search(refused->begin(), refused->end(), std::make_pair(x, y)));
    }

    bool restless() {  // GuardSupport._restless: a hero that has not tried a move today still has a permitted target
        for (const std::string &subject : guard->restless)
            if (sorted_has(guard->movable, subject) && !coordinates(str_value(subject), 1).empty()) return true;
        return false;
    }

    int tour_permits(int32_t candidate) {  // GuardSupport._tour_permits: 1 or 0 when the tour rule decides, -1 when the other rules do
        const int32_t kind = field(candidate, G.action_kind);
        // A step of the walk is the only choice, whatever the other rules would say of the navigation.
        if (guard->has_tour_step) return tour_key(candidate) == guard->tour_step;
        const int32_t context_kind = field(context, T.c_kind);
        if (str_is(context_kind, "map")) return str_is(kind, "move_to") || str_is(kind, "end_turn") ? -1 : 0;
        if (!str_is(context_kind, "town")) return in_list(kind, CLOSE_KINDS, 3);  // windows the walk never opens: only the way out
        const int32_t panel = field(context, G.context_panel);
        if (str_is(panel, "overview")) {
            if (str_is(kind, "close") || str_is(kind, "swap_garrison") || str_is(kind, "transfer_stack")) return -1;
            if (in_list(kind, ARRANGEMENT_KINDS, 3)) {
                // Stacks move between the garrison and a visiting hero; one army is not reordered.
                const int32_t armies = field(offers, G.offers_armies);
                int32_t left, right;
                return first_slot(armies, field(candidate, G.action_selection), &left) >= 0
                       && first_slot(armies, field(candidate, G.action_destination), &right) >= 0
                       && field(left, G.army_subject) != field(right, G.army_subject) ? -1 : 0;
            }
            return 0;  // the panels were opened by the walk; stack windows are not opened
        }
        const bool allowed = str_is(kind, "back") || (str_is(panel, "hall") && str_is(kind, "open_building"))
                             || (str_is(panel, "recruitment") && (str_is(kind, "select_recruit") || str_is(kind, "recruit")))
                             || (str_is(panel, "tavern") && (str_is(kind, "select_hero") || str_is(kind, "hire_hero")))
                             || (str_is(panel, "building") && str_is(kind, "construct"));
        return allowed ? -1 : 0;
    }

    bool repeats_command(int32_t candidate) {
        if (!guard->has_previous) return false;
        const std::string &kind = str(field(candidate, G.action_kind));
        const size_t cut = guard->previous.find(SEP);
        if (guard->previous.compare(0, cut, kind) != 0 || cut != kind.size()) return false;
        command_key_into(candidate, offers, key_scratch);
        return guard->previous == key_scratch;
    }

    bool map_has_alternative() {
        for (const char *kind : {"open_hero", "open_town"}) {
            const int32_t refs = std::string(kind) == "open_hero" ? F(offers, "hero_refs") : field(offers, G.offers_town_refs);
            for (int32_t subject : items_of(refs))
                if (guard_permits(make_action(ActionSpec{kind_value(kind), subject, v_none, v_none, v_none, v_none, v_none, v_none}, schema))) return true;
        }
        for (const std::string &subject : guard->movable)
            if (!coordinates(str_value(subject), 1).empty()) return true;
        return false;
    }

    bool guard_permits(int32_t candidate) {  // GuardSupport.permits
        const int32_t kind = field(candidate, G.action_kind);
        const int32_t armies = field(offers, G.offers_armies);
        const bool forced = mandatory(offers);
        const int32_t selection = field(candidate, G.action_selection), destination = field(candidate, G.action_destination);
        if (in_list(kind, ARRANGEMENT_KINDS, 3) && !guard->management.empty() && truthy_tuple(armies) && !forced) {
            std::set<std::string> subjects;
            int32_t army;
            if (first_slot(armies, selection, &army) >= 0) subjects.insert(str(field(army, G.army_subject)));
            if (first_slot(armies, destination, &army) >= 0) subjects.insert(str(field(army, G.army_subject)));
            if (subjects.empty()) subjects.insert(none(field(candidate, G.action_subject)) ? NONE_ELEMENT : str(field(candidate, G.action_subject)));
            for (const std::string &subject : subjects) if (sorted_has(guard->management, subject)) return false;
        }
        if ((str_is(kind, "swap_stacks") || str_is(kind, "split_stack")) && !guard->reorders.empty() && truthy_tuple(armies) && !forced) {
            // A swap or a split inside one army changes only its order: past the army's daily number it is excluded.
            int32_t left, right;
            if (first_slot(armies, selection, &left) >= 0 && first_slot(armies, destination, &right) >= 0
                && field(left, G.army_subject) == field(right, G.army_subject)
                && sorted_has(guard->reorders, str(field(left, G.army_subject))))
                return false;
        }
        bool has_swap_key = false;
        SwapKey swap_key;
        if (str_is(kind, "swap_stacks") && !guard->swaps.empty() && truthy_tuple(armies) && !forced) {
            SlotPlace left, right;
            if (slot_place(armies, selection, left) && slot_place(armies, destination, right)) {
                swap_key = swap_key_of(left, right);
                has_swap_key = true;
                if (sorted_has(guard->swaps, swap_key)) return false;
            }
        }
        if (!offers_permit(offers, candidate)) return false;
        if (guard->tour && !forced) {
            const int verdict = tour_permits(candidate);
            if (verdict >= 0) return verdict != 0;
        }
        if (forced || in_list(kind, CLOSE_KINDS, 3)) return true;
        if (guard->exhausted) return str_is(kind, "end_turn");
        if (repeats_command(candidate)) return str_is(kind, "end_turn") && !map_has_alternative();
        if (str_is(kind, "end_turn")) return !restless();
        if (str_is(kind, "switch_level")) {  // only where it leads: a movable hero's permitted target on the level shown next
            if (guard->has_previous && guard->previous.compare(0, guard->previous.find(SEP), "switch_level") == 0
                && guard->previous.find(SEP) == std::string("switch_level").size())
                return false;
            const bool other = !other_level();
            for (const std::string &subject : guard->movable)
                if (!coordinates_on(str_value(subject), 1, other).empty()) return true;
            return false;
        }
        if (str_is(kind, "move_to")) {
            const int32_t subject = field(candidate, G.action_subject);
            const int64_t width = num(items_of(F(offers, "size"))[0]);
            return permits_movement(subject, num(field(candidate, G.action_x)), num(field(candidate, G.action_y)), revealed_of(subject, width),
                                    refused_of(subject));
        }
        if (str_is(kind, "swap_stacks") && !guard->swaps.empty()) {
            if (!has_swap_key) swap_key = swap_key_of(slot_place_at(armies, selection), slot_place_at(armies, destination));
            if (sorted_has(guard->swaps, swap_key)) return false;
        }
        if (management_kind(kind)) {
            if (guard->management.empty()) return true;
            for (const std::string &subject : management_subjects(candidate, offers)) if (sorted_has(guard->management, subject)) return false;
            return true;
        }
        if (guard->useful_windows && str_is(kind, "open_building")) {
            // The panel of a building that cannot be built offers nothing but the way back.
            for (int32_t item : items_of(F(field(offers, G.offers_panel), "buildings")))
                if (F(item, "ref") == selection) {
                    if (!str_is(F(item, "status"), "allowed")) return false;
                    break;
                }
        }
        if (guard->useful_windows && str_is(kind, "select_hero")) {
            // No hero can be hired here now, whichever is looked at.
            const int32_t panel = field(offers, G.offers_panel);
            if (!none(panel) && !none(F(panel, "tavern")) && !str_is(F(F(panel, "tavern"), "recruit_status"), "allowed")) return false;
        }
        Key key;
        if (!nav_key(candidate, offers, key)) return true;  // None is never blocked
        if (sorted_has(guard->navigation, key)) return false;
        return !sorted_has(guard->windows, second_part(key));
    }

    bool permitted(int32_t candidate) {
        if (guard == nullptr) return true;
        auto found = permits_memo.find(candidate);
        if (found != permits_memo.end()) return found->second;
        const bool result = guard_permits(candidate);
        permits_memo.emplace(candidate, result);
        return result;
    }

    bool repeated_quantity(int32_t candidate, int64_t &out) {  // GuardSupport.repeated_quantity; false for None
        if (guard == nullptr || !guard->has_previous || mandatory(offers)) return false;
        // The previous command and this one in all their parts but the last, compared as the joined text up to the
        // last separator: then the last part of the previous one is the quantity.
        const Key &previous = guard->previous;
        const std::string &kind = str(field(candidate, G.action_kind));
        const size_t cut = previous.find(SEP);
        if (previous.compare(0, cut, kind) != 0) return false;  // its first part (the whole key without a separator)
        command_key_into(candidate, offers, key_scratch);
        const size_t end_previous = previous.rfind(SEP), end_now = key_scratch.rfind(SEP);
        if ((end_previous == Key::npos) != (end_now == Key::npos)) return false;  // a different number of parts
        if (end_previous != Key::npos && (end_previous != end_now || previous.compare(0, end_previous, key_scratch, 0, end_now) != 0))
            return false;
        const std::string text = end_previous == Key::npos ? previous : previous.substr(end_previous + 1);
        char *end = nullptr;
        if (text.empty()) { PyErr_SetString(PyExc_ValueError, "invalid literal for int() with base 10: ''"); throw Fail(); }
        out = std::strtoll(text.c_str(), &end, 10);
        return true;
    }

    int32_t quantity_representative(const std::string &kind, int64_t maximum, int32_t selection, int32_t destination = -1) {
        const int32_t first = action(kind, -2, -1, -1, -1, selection, v_count1, destination);
        int64_t repeated;
        if (maximum > 1 && repeated_quantity(first, repeated) && repeated == 1) return action(kind, -2, -1, -1, -1, selection, v_count2, destination);
        return first;
    }

    int32_t pair_action(const std::string &kind, const Pair &pair) {
        if (kind == "transfer_stack" || kind == "split_stack") return quantity_representative(kind, pair.maximum, pair.source, pair.destination);
        return action(kind, -2, -1, -1, -1, pair.source, -1, pair.destination);
    }

    int32_t panel_action(int32_t control) {
        const int32_t panel = F(control, "panel");
        return action("open_panel", -2, -1, -1, panel, str_is(panel, "recruitment") ? F(control, "ref") : -1);
    }

    // -- kinds and representatives ----------------------------------------------------------------------
    std::vector<std::string> window_kinds() {
        const int32_t context_kind = field(context, T.c_kind), context_panel = field(context, G.context_panel);
        const int32_t armies = field(offers, G.offers_armies), panel = field(offers, G.offers_panel);
        if (str_is(context_kind, "dialog")) return {"choose_dialog"};
        if (str_is(context_kind, "map")) {
            const int32_t heroes = F(offers, "hero_refs"), towns = field(offers, G.offers_town_refs), listed = F(offers, "movable_hero_refs");
            const int32_t movable = none(listed) ? heroes : listed;
            std::vector<std::string> out;
            if (truthy_tuple(movable)) out.push_back("move_to");
            if (truthy_tuple(heroes)) out.push_back("open_hero");
            if (truthy_tuple(towns)) out.push_back("open_town");
            out.push_back("end_turn");
            if (V(F(offers, "level_switch")).number) out.push_back("switch_level");
            return out;
        }
        if (str_is(context_kind, "stack")) {
            const int32_t stack = field(offers, G.offers_stack_panel);
            if (str_is(context_panel, "overview")) {
                std::vector<std::string> kinds = {"back"};
                if (truthy_tuple(F(stack, "offers"))) kinds.push_back("select_upgrade");
                if (V(F(stack, "dismissable")).number) kinds.push_back("dismiss_stack");
                return kinds;
            }
            return V(F(stack, "affordable")).number ? std::vector<std::string>{"back", "upgrade_stack"} : std::vector<std::string>{"back"};
        }
        if (truthy_tuple(armies)) {
            std::vector<std::string> kinds = {"close"};
            if (!none(panel) && truthy_tuple(F(panel, "controls"))) kinds.push_back("open_panel");
            for (const char *kind : ARRANGEMENT_KINDS) if (!operation_choices(armies, kind).empty()) kinds.push_back(kind);
            bool stacked = false;
            for (int32_t army : items_of(armies)) for (int32_t slot : items_of(field(army, G.army_slots))) stacked = stacked || num(field(slot, G.slot_count));
            if (stacked) kinds.push_back("open_stack");
            if (str_is(context_kind, "town")) {
                bool garrison = false;
                for (int32_t army : items_of(armies)) garrison = garrison || role_in(army, "garrison_hero", "visiting_hero");
                if (garrison) kinds.push_back("swap_garrison");
            }
            return kinds;
        }
        if (none(panel)) return {"close"};
        if (str_is(context_panel, "overview")) {
            std::vector<std::string> kinds = truthy_tuple(F(panel, "controls")) ? std::vector<std::string>{"close", "open_panel"} : std::vector<std::string>{"close"};
            const int32_t exchange = F(panel, "armies");
            if (!none(exchange) && !exchange_choices(exchange).empty()) kinds.push_back("transfer_stack");
            return kinds;
        }
        if (str_is(context_panel, "hall")) return truthy_tuple(F(panel, "buildings")) ? std::vector<std::string>{"open_building", "back"} : std::vector<std::string>{"back"};
        if (str_is(context_panel, "building"))
            return str_is(F(F(panel, "building"), "status"), "allowed") ? std::vector<std::string>{"construct", "back"} : std::vector<std::string>{"back"};
        if (str_is(context_panel, "tavern")) {
            const int32_t tavern = F(panel, "tavern");
            std::vector<std::string> kinds = {"back"};
            if (truthy_tuple(F(tavern, "offers"))) kinds.push_back("select_hero");
            if (str_is(F(tavern, "recruit_status"), "allowed")) kinds.push_back("hire_hero");
            return kinds;
        }
        const int32_t recruitment = F(panel, "recruitment");
        return num(F(recruitment, "slider_max")) ? std::vector<std::string>{"back", "select_recruit", "recruit"} : std::vector<std::string>{"back", "select_recruit"};
    }

    std::vector<std::string> native_kinds() {
        const int32_t capability = field(offers, G.offers_capability_panel);
        if (!none(capability)) {
            std::vector<std::string> kinds;
            if (!V(F(capability, "mandatory")).number) kinds.push_back("close_capability");
            for (const char *kind : CAPABILITY_ACTION_LIST) {
                bool found = false;
                for (int32_t choice : items_of(F(capability, "choices"))) found = found || str_is_text(F(choice, "kind"), kind);
                if (found) kinds.push_back(kind);
            }
            return kinds;
        }
        std::vector<std::string> kinds = window_kinds();
        if (truthy_tuple(F(offers, "capability_controls"))) kinds.push_back("open_capability");
        return kinds;
    }

    std::vector<int32_t> subjects(const std::string &kind) {  // _subjects
        const int32_t listed = F(offers, "movable_hero_refs");
        const int32_t refs = kind == "open_town" ? field(offers, G.offers_town_refs) : (kind == "move_to" && !none(listed)) ? listed : F(offers, "hero_refs");
        std::vector<int32_t> out;
        for (int32_t ref : items_of(refs)) {
            if (guard == nullptr) out.push_back(ref);
            else if (kind == "move_to") { if (sorted_has(guard->movable, str(ref)) && !coordinates(ref, 1).empty()) out.push_back(ref); }
            else if (permitted(action(kind, ref))) out.push_back(ref);
        }
        return out;
    }

    // Each representative of ``kind`` in order until ``visit`` returns true (_representatives)
    template <class Visit> void representatives(const std::string &kind, Visit visit) {
        if (kind == "move_to" || kind == "open_hero" || kind == "open_town") {
            const int64_t width = num(items_of(F(offers, "size"))[0]);
            for (int32_t ref : subjects(kind)) {
                if (kind == "move_to") {
                    std::vector<int64_t> first = coordinates(ref, 1);
                    if (!first.empty() && visit(action(kind, ref, int_value(first[0] % width), int_value(first[0] / width)))) return;
                } else if (visit(action(kind, ref))) return;
            }
        } else if (kind == "open_capability") {
            for (int32_t panel : items_of(F(offers, "capability_controls"))) if (visit(action(kind, -2, -1, -1, panel))) return;
        } else if (in_list_text(kind, CAPABILITY_ACTION_LIST, 11)) {
            for (int32_t choice : items_of(F(field(offers, G.offers_capability_panel), "choices")))
                if (str_is_text(F(choice, "kind"), kind.c_str())) {
                    const int32_t made = kind == "trade_resource" ? quantity_representative(kind, num(F(choice, "max_count")), F(choice, "ref"))
                                                                  : action(kind, -2, -1, -1, -1, F(choice, "ref"));
                    if (visit(made)) return;
                }
        } else if (kind == "choose_dialog") {
            for (int32_t choice : items_of(F(field(offers, G.offers_dialog_panel), "choices"))) if (visit(action(kind, -2, -1, -1, -1, F(choice, "ref")))) return;
        } else if (kind == "open_panel") {
            for (int32_t control : items_of(F(field(offers, G.offers_panel), "controls"))) if (visit(panel_action(control))) return;
        } else if (kind == "open_stack") {
            for (int32_t army : items_of(field(offers, G.offers_armies)))
                for (int32_t slot : items_of(field(army, G.army_slots)))
                    if (num(field(slot, G.slot_count)) && visit(action(kind, -2, -1, -1, -1, field(slot, G.slot_ref)))) return;
        } else if (kind == "select_upgrade" || kind == "open_building" || kind == "select_recruit" || kind == "select_hero") {
            for (int32_t choice : items_of(selection_choices(kind))) if (visit(action(kind, -2, -1, -1, -1, F(choice, "ref")))) return;
        } else if (kind == "transfer_stack") {
            const std::vector<Pair> choices = exchange_choices(F(field(offers, G.offers_panel), "armies"));
            for (const Pair &pair : choices) if (visit(pair_action(kind, pair))) return;
        } else if (in_list_text(kind, ARRANGEMENT_KINDS, 3)) {
            // Read in place: a visit asks nothing of other armies (see operation_choices).
            const std::vector<Pair> &choices = operation_choices(field(offers, G.offers_armies), kind);
            for (const Pair &pair : choices) if (visit(pair_action(kind, pair))) return;
        } else if (kind == "recruit") {
            const int32_t recruit = F(field(offers, G.offers_panel), "recruitment");
            visit(quantity_representative(kind, num(F(recruit, "slider_max")), F(recruit, "selected_offer_ref"), F(F(recruit, "destination"), "ref")));
        } else if (kind == "construct") {
            visit(action(kind, -2, -1, -1, -1, F(F(field(offers, G.offers_panel), "building"), "ref")));
        } else if (kind == "hire_hero") {
            visit(action(kind, -2, -1, -1, -1, F(F(field(offers, G.offers_panel), "tavern"), "selected_offer_ref")));
        } else if (kind == "upgrade_stack") {
            visit(action(kind, -2, -1, -1, -1, F(field(offers, G.offers_stack_panel), "selected_upgrade_ref")));
        } else {
            visit(action(kind));
        }
    }

    static bool in_list_text(const std::string &kind, const char *const *list, size_t count) {
        for (size_t i = 0; i < count; i++) if (kind == list[i]) return true;
        return false;
    }

    int32_t selection_choices(const std::string &kind) {
        if (kind == "select_upgrade") return F(field(offers, G.offers_stack_panel), "offers");
        const int32_t panel = field(offers, G.offers_panel);
        if (kind == "open_building") return F(panel, "buildings");
        if (kind == "select_hero") return F(F(panel, "tavern"), "offers");
        return F(F(panel, "recruitment"), "offers");
    }

    std::vector<std::string> kinds() {  // _kinds
        std::vector<std::string> all = native_kinds();
        if (guard == nullptr) return all;
        const int32_t armies = field(offers, G.offers_armies);
        bool barred = !guard->management.empty() && truthy_tuple(armies) && !mandatory(offers);
        if (barred)
            for (int32_t army : items_of(armies)) if (!sorted_has(guard->management, str(field(army, G.army_subject)))) { barred = false; break; }
        std::vector<std::string> out;
        for (const std::string &kind : all) {
            if (barred && in_list_text(kind, ARRANGEMENT_KINDS, 3)) continue;
            bool any = false;
            representatives(kind, [&](int32_t candidate) { return any = permitted(candidate); });
            if (any) out.push_back(kind);
        }
        return out;
    }

    std::map<std::string, std::vector<uint8_t>> window_flags(const std::vector<std::string> &kinds) {  // _window_flags
        std::map<std::string, std::vector<uint8_t>> flags;
        std::set<std::string> remembered;
        for (const Key &key : *memory) remembered.insert(split(key)[0]);
        for (const std::string &kind : kinds) {
            if (!remembered.count(kind)) continue;
            std::vector<uint8_t> bits;
            representatives(kind, [&](int32_t candidate) {
                if (permitted(candidate)) {
                    Key key;
                    const bool has = nav_key(candidate, offers, key);
                    bits.push_back(has && memory->count(key) ? 1 : 0);
                }
                return false;
            });
            flags[kind] = bits;
        }
        return flags;
    }

    // -- choices ---------------------------------------------------------------------------------------
    int categorical(const char *name, std::vector<int32_t> semantics, const std::vector<uint8_t> &flags, int hint) {
        WalkStep step;
        step.name = name;
        for (int32_t tree : semantics) step.roots.push_back(features(tree));
        bool any = false;
        for (uint8_t bit : flags) any = any || bit;
        if (any) step.flags = flags;
        return chooser.choose(step, hint);
    }

    int64_t choose_count(int32_t feature, int64_t maximum, int64_t selected, bool has_excluded, int64_t excluded) {  // _choose_count
        int64_t low = 1, high = maximum, depth = 0;
        while (low < high) {
            const int64_t middle = floor_div(low + high, 2);
            int branch;
            if (has_excluded && excluded == low && low == middle) branch = 1;
            else if (has_excluded && excluded == high && high == middle + 1) branch = 0;
            else {
                WalkStep step;
                step.name = "count:" + std::to_string(low) + ":" + std::to_string(high);
                step.kind = 1;
                step.root = feature;
                step.numeric[0] = (float)((double)low / (double)maximum); step.numeric[1] = (float)((double)high / (double)maximum);
                step.numeric[2] = (float)std::log1p((double)maximum); step.numeric[3] = (float)((double)depth / 31.0);
                const int64_t centre = floor_div(low + high, 2);
                step.offsets[0] = (float)std::log1p((double)(centre - low)); step.offsets[1] = (float)std::log1p((double)(high - centre - 1));
                branch = chooser.choose(step, selected > 0 ? (int)(selected > middle) : -1);
            }
            if (branch) low = middle + 1; else high = middle;
            depth++;
        }
        return low;
    }

    static int64_t floor_div(int64_t a, int64_t b) { int64_t q = a / b; if ((a % b != 0) && ((a < 0) != (b < 0))) q--; return q; }

    int index_of(const std::vector<int32_t> &items, int32_t item) {
        for (size_t i = 0; i < items.size(); i++) if (items[i] == item) return (int)i;
        PyErr_SetString(PyExc_ValueError, "the evaluated action is not among the choices"); throw Fail();
    }

    int32_t run(int32_t given) {  // _walk: the action (sampled, or ``given`` evaluated)
        if (given >= 0 && (!offers_permit(offers, given) || !permitted(given))) {
            PyErr_SetString(PyExc_ValueError, "Action is outside this exact behavior support"); throw Fail();
        }
        auto hint = [&](int index) { return given >= 0 ? index : -1; };
        const std::vector<std::string> all = kinds();
        const auto flags = (memory != nullptr && !memory->empty()) ? window_flags(all) : std::map<std::string, std::vector<uint8_t>>();
        std::set<std::string> fully;
        for (auto &entry : flags) {
            bool every = !entry.second.empty();
            for (uint8_t bit : entry.second) every = every && bit;
            if (every) fully.insert(entry.first);
        }
        std::vector<uint8_t> stale;
        if (!fully.empty()) for (const std::string &kind : all) stale.push_back(fully.count(kind) ? 1 : 0);
        std::vector<int32_t> kind_trees;
        const int32_t kind_tag = text_node("action_kind");
        for (const std::string &kind : all) kind_trees.push_back(node(kind_tag, {text_node(kind.c_str())}));
        int given_kind = -1;
        if (given >= 0) {
            const std::string &wanted = str(field(given, G.action_kind));
            for (size_t i = 0; i < all.size(); i++) if (all[i] == wanted) given_kind = (int)i;
            if (given_kind < 0) { PyErr_SetString(PyExc_ValueError, "kind is not in list"); throw Fail(); }
        }
        const std::string kind = all.at((size_t)categorical("kind", kind_trees, stale, given_kind));
        auto found_flags = flags.find(kind);
        const std::vector<uint8_t> no_flags, &target_flags = found_flags == flags.end() ? no_flags : found_flags->second;
        int32_t subject = v_none, panel = v_none, selection = v_none, destination = v_none, x = v_none, y = v_none, count = v_none;
        auto given_field = [&](int32_t index) { return given >= 0 ? field(given, index) : -1; };
        if (kind == "open_capability") {
            std::vector<int32_t> controls, semantics;
            for (int32_t item : items_of(F(offers, "capability_controls"))) if (permitted(action(kind, -2, -1, -1, item))) controls.push_back(item);
            for (int32_t item : controls) semantics.push_back(node("capability_panel", {vtext(item)}));
            const int index = categorical("capability_panel", semantics, target_flags, given >= 0 ? index_of(controls, given_field(G.action_panel)) : -1);
            subject = context_subject; panel = controls.at((size_t)index);
        } else if (kind == "close_capability") {
            subject = context_subject;
        } else if (in_list_text(kind, CAPABILITY_ACTION_LIST, 11)) {
            std::vector<int32_t> choices, semantics, refs;
            for (int32_t item : items_of(F(field(offers, G.offers_capability_panel), "choices"))) {
                if (!str_is_text(F(item, "kind"), kind.c_str())) continue;
                const int32_t made = kind == "trade_resource" ? quantity_representative(kind, num(F(item, "max_count")), F(item, "ref"))
                                                              : action(kind, -2, -1, -1, -1, F(item, "ref"));
                if (permitted(made)) { choices.push_back(item); refs.push_back(F(item, "ref")); }
            }
            for (int32_t item : choices) semantics.push_back(vcapability_choice(item));
            const int index = categorical("capability_choice", semantics, {}, given >= 0 ? index_of(refs, given_field(G.action_selection)) : -1);
            const int32_t choice = choices.at((size_t)index);
            subject = context_subject; selection = F(choice, "ref");
            if (kind == "trade_resource") {
                const int32_t feature = features(vcapability_choice(choice));
                int64_t excluded = 0;
                const bool has = repeated_quantity(action(kind, -2, -1, -1, -1, selection, v_count1), excluded);
                count = int_value(choose_count(feature, num(F(choice, "max_count")), given >= 0 ? count_of(given) : 0, has, excluded));
            }
        } else if (kind == "choose_dialog") {
            const int32_t delivered = field(offers, G.offers_dialog_panel);
            std::vector<int32_t> semantics, refs;
            for (int32_t item : items_of(F(delivered, "choices"))) { semantics.push_back(vdialog_choice(delivered, item)); refs.push_back(F(item, "ref")); }
            const int index = categorical("dialog_choice", semantics, {}, given >= 0 ? index_of(refs, given_field(G.action_selection)) : -1);
            subject = context_subject; selection = refs.at((size_t)index);
        } else if (kind == "move_to" || kind == "open_hero" || kind == "open_town") {
            const std::vector<int32_t> refs = subjects(kind);
            std::vector<int32_t> semantics;
            const int32_t tag = text_node(kind.c_str());
            for (int32_t ref : refs) semantics.push_back(node(tag, {vsubject(observation, ref)}));
            int index = categorical("subject", semantics, target_flags, given >= 0 ? index_of(refs, given_field(G.action_subject)) : -1);
            subject = refs.at((size_t)index);
            if (kind == "move_to") {
                const auto &size = items_of(F(offers, "size"));
                const int64_t width = num(size[0]), height = num(size[1]);
                WalkStep step;
                step.name = "coordinate"; step.kind = 2; step.width = width; step.height = height;
                step.root = features(semantics[(size_t)index]);
                {
                    bool found = false;
                    for (int32_t hero : items_of(field(observation, T.o_heroes)))
                        if (field(hero, T.h_handle) == subject) {
                            const auto &position = items_of(field(hero, G.hero_position));
                            if (guard != nullptr) { step.hx = num(position[0]); step.hy = num(position[1]); }
                            step.level = other_level() ? 1 - num(position[2]) : num(position[2]); found = true; break;
                        }
                    if (!found && guard != nullptr) { PyErr_SetString(PyExc_StopIteration, "the moving hero"); throw Fail(); }
                }
                const int64_t wanted = given >= 0 ? num(field(given, G.action_y)) * width + num(field(given, G.action_x)) : -1;
                int64_t cell;
                if (guard == nullptr) {
                    cell = chooser.choose(step, (int)wanted);
                } else {
                    step.has_indices = true;
                    step.indices = coordinates(subject, (size_t)-1);
                    int position = -1;
                    if (given >= 0) {
                        for (size_t i = 0; i < step.indices.size(); i++) if (step.indices[i] == wanted) position = (int)i;
                        if (position < 0) { PyErr_SetString(PyExc_ValueError, "coordinate is not in tuple"); throw Fail(); }
                    }
                    const std::vector<int64_t> indices = step.indices;
                    cell = indices.at((size_t)chooser.choose(step, position));
                }
                x = int_value(cell % width); y = int_value(cell / width);
            }
        } else if (kind == "open_panel") {
            const int32_t delivered = field(offers, G.offers_panel);
            std::vector<int32_t> all_controls = items_of(F(delivered, "controls"));
            for (const char *which : {"hall", "tavern"}) {
                int copies = 0;
                for (int32_t control : all_controls) copies += str_is_text(F(control, "panel"), which);
                if (copies > 1) { PyErr_SetString(PyExc_ValueError, "Duplicate semantic town panel controls"); throw Fail(); }
            }
            std::vector<int32_t> controls, semantics;
            for (int32_t control : all_controls) if (permitted(panel_action(control))) controls.push_back(control);
            int selected = -1;
            if (given >= 0)
                for (size_t i = 0; i < controls.size(); i++) {
                    const int32_t which = F(controls[i], "panel");
                    if (which == field(given, G.action_panel) && (str_is(which, "hall") || str_is(which, "tavern") || F(controls[i], "ref") == field(given, G.action_selection))) {
                        selected = (int)i; break;
                    }
                }
            for (int32_t control : controls) semantics.push_back(vsemantic(control));
            const int index = categorical("control", semantics, target_flags, selected);
            const int32_t control = controls.at((size_t)index);
            subject = context_subject; panel = F(control, "panel");
            selection = str_is(panel, "recruitment") ? F(control, "ref") : v_none;
        } else if (kind == "open_stack") {
            std::vector<int32_t> choices, semantics;
            for (int32_t army : items_of(field(offers, G.offers_armies)))
                for (int32_t slot : items_of(field(army, G.army_slots)))
                    if (num(field(slot, G.slot_count)) && permitted(action(kind, -2, -1, -1, -1, field(slot, G.slot_ref)))) choices.push_back(field(slot, G.slot_ref));
            for (int32_t ref : choices) semantics.push_back(varmy_slot(observation, ref, false));
            const int index = categorical("selection", semantics, target_flags, given >= 0 ? index_of(choices, given_field(G.action_selection)) : -1);
            subject = context_subject; selection = choices.at((size_t)index);
        } else if (kind == "select_upgrade" || kind == "open_building" || kind == "select_recruit" || kind == "select_hero") {
            std::vector<int32_t> choices, semantics, refs;
            for (int32_t item : items_of(selection_choices(kind)))
                if (permitted(action(kind, -2, -1, -1, -1, F(item, "ref")))) { choices.push_back(item); refs.push_back(F(item, "ref")); }
            for (int32_t item : choices) semantics.push_back(vsemantic(item));
            const int index = categorical("selection", semantics, kind == "select_upgrade" ? no_flags : target_flags,
                                          given >= 0 ? index_of(refs, given_field(G.action_selection)) : -1);
            subject = context_subject; selection = refs.at((size_t)index);
        } else if (kind == "transfer_stack" || in_list_text(kind, ARRANGEMENT_KINDS, 3)) {
            const int32_t exchange = kind == "transfer_stack" ? F(field(offers, G.offers_panel), "armies") : -1;
            const std::vector<Pair> listed = exchange >= 0 ? exchange_choices(exchange) : operation_choices(field(offers, G.offers_armies), kind);
            std::vector<Pair> choices;
            for (const Pair &pair : listed) if (permitted(pair_action(kind, pair))) choices.push_back(pair);
            std::vector<int32_t> sources;
            for (const Pair &pair : choices) if (std::find(sources.begin(), sources.end(), pair.source) == sources.end()) sources.push_back(pair.source);
            std::vector<int32_t> source_semantics;
            const int32_t kind_tag_node = text_node(kind.c_str());
            for (int32_t ref : sources) {
                const int32_t slot = varmy_slot(observation, ref, false);
                source_semantics.push_back(kind != "transfer_stack" ? node(kind_tag_node, {slot}) : slot);
            }
            const int source_index = categorical("source_slot", source_semantics, {}, given >= 0 ? index_of(sources, given_field(G.action_selection)) : -1);
            selection = sources.at((size_t)source_index);
            std::vector<int32_t> destinations, destination_semantics;
            for (const Pair &pair : choices) if (pair.source == selection) destinations.push_back(pair.destination);
            const int32_t pair_tag = text_node(kind == "transfer_stack" ? "transfer_pair" : (kind + "_pair").c_str());
            for (int32_t ref : destinations)
                destination_semantics.push_back(node(pair_tag, {varmy_slot(observation, selection, false), varmy_slot(observation, ref, true)}));
            const int destination_index = categorical("destination_slot", destination_semantics, {},
                                                      given >= 0 ? index_of(destinations, given_field(G.action_destination)) : -1);
            destination = destinations.at((size_t)destination_index);
            subject = context_subject;
            const int64_t maximum = exchange >= 0 ? exchange_maximum(exchange, selection, destination)
                                                  : army_operation_maximum(field(offers, G.offers_armies), kind, selection, destination);
            const int32_t feature = features(node(kind == "transfer_stack" ? "transfer_quantity" : (kind + "_quantity").c_str(),
                                                  {varmy_slot(observation, selection, false), varmy_slot(observation, destination, true)}));
            if (kind == "transfer_stack" || kind == "split_stack") {
                int64_t excluded = 0;
                const bool has = repeated_quantity(action(kind, -2, -1, -1, -1, selection, v_count1, destination), excluded);
                count = int_value(choose_count(feature, maximum, given >= 0 ? count_of(given) : 0, has, excluded));
            }
        } else if (kind == "construct" || kind == "back" || kind == "recruit" || kind == "hire_hero" || kind == "swap_garrison" || kind == "upgrade_stack"
                   || kind == "dismiss_stack") {
            subject = context_subject;
            if (kind == "upgrade_stack") selection = F(field(offers, G.offers_stack_panel), "selected_upgrade_ref");
            else if (kind == "construct") selection = F(F(field(offers, G.offers_panel), "building"), "ref");
            else if (kind == "hire_hero") selection = F(F(field(offers, G.offers_panel), "tavern"), "selected_offer_ref");
            else if (kind == "recruit") {
                const int32_t recruit = F(field(offers, G.offers_panel), "recruitment");
                selection = F(recruit, "selected_offer_ref"); destination = F(F(recruit, "destination"), "ref");
                const int32_t chosen = find_by_ref(F(recruit, "offers"), selection);
                const int32_t feature = features(node("quantity", {vsemantic(chosen), vsemantic(F(recruit, "destination"))}));
                int64_t excluded = 0;
                const bool has = repeated_quantity(action(kind, -2, -1, -1, -1, selection, v_count1, destination), excluded);
                count = int_value(choose_count(feature, num(F(recruit, "slider_max")), given >= 0 ? count_of(given) : 0, has, excluded));
            }
        }
        const int32_t chosen = make_action(ActionSpec{kind_value(kind), subject, x, y, panel, selection, count, destination}, schema);
        if (!offers_permit(offers, chosen) || !permitted(chosen) || (given >= 0 && chosen != given)) {
            PyErr_SetString(PyExc_ValueError, "Conditional action construction disagrees with support"); throw Fail();
        }
        return chosen;
    }

    int32_t vcapability_choice(int32_t choice) {  // policy._capability_choice
        const int32_t destination = F(choice, "destination");
        return node("capability_choice", {vsemantic(choice), node("actor", {vsubject(observation, F(choice, "subject"))}),
                                          !none(destination) ? node("recipient", {vsubject(observation, destination)}) : node("no_recipient")});
    }
};

struct Replay : Chooser {  // evaluates a given action: each step takes the action's own index
    std::vector<WalkStep> steps;
    int choose(WalkStep &step, int hint) override {
        if (hint < 0 || (size_t)hint >= step.size()) { PyErr_SetString(PyExc_ValueError, "Recorded action is outside the compiled conditional support"); throw Fail(); }
        step.selected = hint;
        steps.push_back(step);
        return hint;
    }
};

PyObject *py_step(const WalkStep &step) {
    Ref roots(PyList_New(0));
    for (int32_t root : step.roots) if (PyList_Append(roots.get(), python_tree(root))) throw Fail();
    Ref flags(PyTuple_New((Py_ssize_t)step.flags.size()));
    for (size_t i = 0; i < step.flags.size(); i++) PyTuple_SET_ITEM(flags.get(), (Py_ssize_t)i, PyBool_FromLong(step.flags[i]));
    Ref indices(PyTuple_New((Py_ssize_t)step.indices.size()));
    for (size_t i = 0; i < step.indices.size(); i++) PyTuple_SET_ITEM(indices.get(), (Py_ssize_t)i, PyLong_FromLongLong(step.indices[i]));
    PyObject *root = step.root >= 0 ? python_tree(step.root) : Py_None;
    return Py_BuildValue("{s:s#,s:i,s:O,s:O,s:O,s:(ffff),s:(ff),s:(LLLL),s:O,s:i}", "name", step.name.data(), (Py_ssize_t)step.name.size(),
                         "kind", step.kind, "roots", roots.get(), "flags", flags.get(), "root", root,
                         "numeric", step.numeric[0], step.numeric[1], step.numeric[2], step.numeric[3], "offsets", step.offsets[0], step.offsets[1],
                         "coordinate", (long long)step.hx, (long long)step.hy, (long long)step.width, (long long)step.height,
                         "indices", step.has_indices ? indices.get() : Py_None, "selected", step.selected);
}

PyObject *py_walks(PyObject *, PyObject *args) {  // walks(producer, guarded): (action, trees, steps) at each answered decision (tests)
    PyObject *object;
    int guarded;
    if (!PyArg_ParseTuple(args, "Op", &object, &guarded)) return nullptr;
    if (Py_TYPE(object) != &ProducerType) { PyErr_SetString(PyExc_TypeError, "a Producer"); return nullptr; }
    Producer *producer = (Producer *)object;
    try {
        prepare_guard();
        const std::vector<NFrame> &frames = *producer->frames;
        Tracker tracker;
        WindowMemory memory;
        Ref out(PyList_New(0));
        Support support;
        std::set<Key> keys;
        for (size_t i = 0; i < frames.size(); i++) {
            const bool decided = guarded ? tracker.observe(frames[i], support) : frames[i].kind == F_DECISION;
            memory.observe(frames, (int32_t)i, keys);
            if (!decided) continue;
            int32_t given = -1;
            for (size_t j = i + 1; j < frames.size() && frames[j].kind != F_DECISION; j++)
                if (frames[j].kind == F_SUBMITTED && frames[j].decision_seq == frames[i].seq) { given = frames[j].action; break; }
            if (given < 0) continue;
            Replay replay;
            Walk walk(frames[i].observation, frames[i].offers, guarded ? &support : nullptr, &keys, replay);
            int32_t chosen;
            try {
                chosen = walk.run(given);
            } catch (Fail &) {  // the decision's error in place of its walk
                PyObject *type, *value, *trace;
                PyErr_Fetch(&type, &value, &trace);
                Ref entry(Py_BuildValue("(iOOO)", frames[i].seq, value ? value : Py_None, python_value(given), Py_None));
                Py_XDECREF(type); Py_XDECREF(value); Py_XDECREF(trace);
                if (PyList_Append(out.get(), entry.get())) throw Fail();
                continue;
            }
            Ref trees(PyList_New(0));
            for (int32_t tree : walk.trees) if (PyList_Append(trees.get(), python_tree(tree))) throw Fail();
            Ref steps(PyList_New(0));
            for (const WalkStep &step : replay.steps) { Ref item(py_step(step)); if (PyList_Append(steps.get(), item.get())) throw Fail(); }
            Ref entry(Py_BuildValue("(iOOO)", frames[i].seq, python_value(chosen), trees.get(), steps.get()));
            if (PyList_Append(out.get(), entry.get())) throw Fail();
        }
        Py_INCREF(out.get());
        return out.get();
    } catch (Fail &) {
        return nullptr;
    }
}

// guard_checks(producer, settings, candidates): ([(seq, the GuardSupport fields, whether the guard permits each action
// of candidates[seq] (None where the check raised), each own hero's movement coordinates) for each decision],
// the tracker's count of tour steps) (tests). ``settings`` are native.seat's; ``candidates`` maps a decision's
// frame number to contract Actions.
PyObject *py_guard_checks(PyObject *, PyObject *args) {
    PyObject *object, *limits, *candidates;
    if (!PyArg_ParseTuple(args, "OOO!", &object, &limits, &PyDict_Type, &candidates)) return nullptr;
    if (Py_TYPE(object) != &ProducerType) { PyErr_SetString(PyExc_TypeError, "a Producer"); return nullptr; }
    Producer *producer = (Producer *)object;
    try {
        prepare_guard(); prepare_actions();
        Tracker tracker;
        if (!tracker_rules(limits, tracker)) return nullptr;
        int32_t action_spec = -1;
        for (size_t i = 0; i < specs.size(); i++) if (specs[i].kind == S_RECORD && specs[i].type == T.action) action_spec = (int32_t)i;
        if (action_spec < 0) producer_failure("no Action spec");
        Ref out(PyList_New(0));
        Support support;
        for (const NFrame &frame : *producer->frames) {
            if (!tracker.observe(frame, support)) continue;
            Replay replay;
            Walk walk(frame.observation, frame.offers, &support, nullptr, replay);
            Ref verdicts(PyList_New(0)), moves(PyList_New(0)), key(PyLong_FromLong(frame.seq));
            PyObject *given = PyDict_GetItemWithError(candidates, key.get());  // borrowed
            if (!given && PyErr_Occurred()) throw Fail();
            if (given) {
                Ref listed(PySequence_Fast(given, "the candidate actions of a decision"));
                if (!listed.get()) throw Fail();
                for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(listed.get()); i++) {
                    PyObject *verdict;
                    try {
                        verdict = walk.guard_permits(value_of_python(PySequence_Fast_GET_ITEM(listed.get(), i), action_spec)) ? Py_True : Py_False;
                    } catch (Fail &) {  // the check's error in place of its answer
                        PyErr_Clear();
                        verdict = Py_None;
                    }
                    if (PyList_Append(verdicts.get(), verdict)) throw Fail();
                }
            }
            for (int32_t hero : items_of(field(frame.observation, T.o_heroes))) {
                const int32_t handle = field(hero, T.h_handle);
                const std::vector<int64_t> cells = walk.coordinates(handle, (size_t)-1);
                Ref indices(PyTuple_New((Py_ssize_t)cells.size()));
                for (size_t i = 0; i < cells.size(); i++) PyTuple_SET_ITEM(indices.get(), (Py_ssize_t)i, PyLong_FromLongLong(cells[i]));
                Ref entry(Py_BuildValue("(OO)", python_value(handle), indices.get()));
                if (!entry.get() || PyList_Append(moves.get(), entry.get())) throw Fail();
            }
            Ref fields(support_tuple(support));
            Ref entry(Py_BuildValue("(iOOO)", frame.seq, fields.get(), verdicts.get(), moves.get()));
            if (!entry.get() || PyList_Append(out.get(), entry.get())) throw Fail();
        }
        return Py_BuildValue("(OL)", out.get(), (long long)tracker.tour_steps);
    } catch (Fail &) {
        return nullptr;
    }
}

PyObject *py_walk_times(PyObject *, PyObject *object) {  // walk_times(producer): seconds in (tracker and memory, walks) (tests)
    if (Py_TYPE(object) != &ProducerType) { PyErr_SetString(PyExc_TypeError, "a Producer"); return nullptr; }
    Producer *producer = (Producer *)object;
    try {
        prepare_guard();
        const std::vector<NFrame> &frames = *producer->frames;
        Tracker tracker;
        WindowMemory memory;
        Support support;
        std::set<Key> keys;
        double follow = 0, walking = 0;
        long walks = 0;
        for (size_t i = 0; i < frames.size(); i++) {
            auto start = std::chrono::steady_clock::now();
            const bool decided = tracker.observe(frames[i], support);
            memory.observe(frames, (int32_t)i, keys);
            auto middle = std::chrono::steady_clock::now();
            follow += std::chrono::duration<double>(middle - start).count();
            if (!decided) continue;
            int32_t given = -1;
            for (size_t j = i + 1; j < frames.size() && frames[j].kind != F_DECISION; j++)
                if (frames[j].kind == F_SUBMITTED && frames[j].decision_seq == frames[i].seq) { given = frames[j].action; break; }
            if (given < 0) continue;
            middle = std::chrono::steady_clock::now();
            Replay replay;
            Walk walk(frames[i].observation, frames[i].offers, &support, &keys, replay);
            walk.run(given);
            walking += std::chrono::duration<double>(std::chrono::steady_clock::now() - middle).count();
            walks++;
        }
        return Py_BuildValue("(ddl)", follow, walking, walks);
    } catch (Fail &) {
        return nullptr;
    }
}

// == torch's CPU arithmetic of the sampling step, bit for bit (torch 2.9, aarch64 without MKL) ===================
// log_softmax: ATen's _vec_log_softmax_lastdim over 4-lane NEON vectors (reduce_all, map_reduce_all, the aarch64
// VecReduceAllSIMD), with Sleef_expf4_u10 and Sleef_logf4_u10 taken from libtorch_cpu itself. exp: vml's vec::map.
// sum: SumKernel's cascade_sum for one contiguous row. exponential_: CPUGeneratorImpl's mt19937, random64 and
// exponential_distribution<double>.

typedef float32x4_t (*Sleef4)(float32x4_t);
Sleef4 sleef_exp = nullptr, sleef_log = nullptr;

inline float32x4_t loadu_n(const float *p, int64_t count) {
    float tmp[4] = {0.f, 0.f, 0.f, 0.f};
    std::memcpy(tmp, p, (size_t)count * sizeof(float));
    return vld1q_f32(tmp);
}
inline float32x4_t set_n(float32x4_t a, float32x4_t b, int64_t count) {  // Vectorized<float>::set
    float x[4], y[4];
    vst1q_f32(x, a); vst1q_f32(y, b);
    for (int64_t i = 0; i < count; i++) x[i] = y[i];
    return vld1q_f32(x);
}
template <class Op> float reduce_small(Op op, float32x4_t acc, int64_t size) {  // vec_reduce_all(fun, acc, size)
    float lanes[4];
    vst1q_f32(lanes, acc);
    for (int64_t i = 1; i < size; i++) {
        float next[4] = {lanes[i], 0.f, 0.f, 0.f};
        acc = op(acc, vld1q_f32(next));
    }
    return vgetq_lane_f32(acc, 0);
}
template <class Op> float reduce_simd(Op op, float32x4_t v) {  // VecReduceAllSIMD<float, Op> on aarch64
    float32x4_t other = vextq_f32(v, v, 2);
    v = op(v, other);
    other = vrev64q_f32(v);
    v = op(v, other);
    return vgetq_lane_f32(v, 0);
}
template <class Map, class Op> float map_reduce_all(Map map, Op op, const float *data, int64_t size) {
    if (size < 4) return reduce_small(op, map(loadu_n(data, size)), size);
    int64_t d = 4;
    float32x4_t acc = map(vld1q_f32(data));
    for (; d < size - (size % 4); d += 4) acc = op(acc, map(vld1q_f32(data + d)));
    if (size - d > 0) acc = set_n(acc, op(acc, map(loadu_n(data + d, size - d))), size - d);
    return reduce_simd(op, acc);
}

void exact_log_softmax(const float *x, int64_t n, float *out) {
    auto same = [](float32x4_t v) { return v; };
    auto maximum = [](float32x4_t a, float32x4_t b) { return vmaxq_f32(a, b); };
    const float max_input = map_reduce_all(same, maximum, x, n);
    const float32x4_t max_vector = vdupq_n_f32(max_input);
    const float sum = map_reduce_all([&](float32x4_t v) { return sleef_exp(vsubq_f32(v, max_vector)); },
                                     [](float32x4_t a, float32x4_t b) { return vaddq_f32(a, b); }, x, n);
    const float log_sum = vgetq_lane_f32(sleef_log(loadu_n(&sum, 1)), 0);
    const float32x4_t sum_vector = vdupq_n_f32(log_sum);
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(out + i, vsubq_f32(vsubq_f32(vld1q_f32(x + i), max_vector), sum_vector));
    if (i < n) {
        float tmp[4];
        vst1q_f32(tmp, vsubq_f32(vsubq_f32(loadu_n(x + i, n - i), max_vector), sum_vector));
        std::memcpy(out + i, tmp, (size_t)(n - i) * sizeof(float));
    }
}

void exact_exp(const float *x, int64_t n, float *out) {  // at::vml::vexp: vec::map with Sleef
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(out + i, sleef_exp(vld1q_f32(x + i)));
    if (i < n) {
        float tmp[4];
        vst1q_f32(tmp, sleef_exp(loadu_n(x + i, n - i)));
        std::memcpy(out + i, tmp, (size_t)(n - i) * sizeof(float));
    }
}

int64_t ceil_log2(int64_t x) { int64_t r = 0; while (((int64_t)1 << r) < x) r++; return r; }

// SumKernel's multi_row_sum over ``nrows`` interleaved rows of T (float or a 4-lane vector)
template <class T, int nrows, class Load, class Add> void multi_row_sum(T (&out)[nrows], Load load, Add add, T zero, int64_t size) {
    const int64_t num_levels = 4;
    const int64_t level_power = std::max<int64_t>(4, ceil_log2(size) / num_levels);
    const int64_t level_step = (int64_t)1 << level_power;
    const int64_t level_mask = level_step - 1;
    T acc[4][nrows];
    for (auto &row : acc) for (auto &item : row) item = zero;
    int64_t i = 0;
    for (; i + level_step <= size;) {
        for (int64_t j = 0; j < level_step; ++j, ++i)
            for (int k = 0; k < nrows; ++k) acc[0][k] = add(acc[0][k], load(i, k));
        for (int64_t j = 1; j < num_levels; ++j) {
            for (int k = 0; k < nrows; ++k) { acc[j][k] = add(acc[j][k], acc[j - 1][k]); acc[j - 1][k] = zero; }
            const int64_t mask = level_mask << (j * level_power);
            if ((i & mask) != 0) break;
        }
    }
    for (; i < size; ++i) for (int k = 0; k < nrows; ++k) acc[0][k] = add(acc[0][k], load(i, k));
    for (int64_t j = 1; j < num_levels; ++j) for (int k = 0; k < nrows; ++k) acc[0][k] = add(acc[0][k], acc[j][k]);
    for (int k = 0; k < nrows; ++k) out[k] = acc[0][k];
}

template <class T, class Load, class Add> T row_sum(Load load, Add add, T zero, int64_t size) {  // SumKernel's row_sum
    T partial[4];
    const int64_t size_ilp = size / 4;
    multi_row_sum<T, 4>(partial, [&](int64_t i, int k) { return load(i * 4 + k); }, add, zero, size_ilp);
    for (int64_t i = size_ilp * 4; i < size; ++i) partial[0] = add(partial[0], load(i));
    for (int k = 1; k < 4; ++k) partial[0] = add(partial[0], partial[k]);
    return partial[0];
}

float exact_sum(const float *x, int64_t n) {  // torch.sum of a contiguous float32 vector (cascade_sum)
    auto add = [](float a, float b) { return a + b; };
    float total;
    if (n >= 4) {
        const int64_t vec_size = n / 4;
        const float32x4_t lanes = row_sum<float32x4_t>([&](int64_t i) { return vld1q_f32(x + 4 * i); },
                                                       [](float32x4_t a, float32x4_t b) { return vaddq_f32(a, b); }, vdupq_n_f32(0.f), vec_size);
        float final_acc = 0.f;
        for (int64_t k = vec_size * 4; k < n; ++k) final_acc += x[k];
        float partials[4];
        vst1q_f32(partials, lanes);
        for (int k = 0; k < 4; ++k) final_acc += partials[k];
        total = final_acc;
    } else {
        total = row_sum<float>([&](int64_t i) { return x[i]; }, add, 0.f, n);
    }
    return 0.f + total;  // accumulated into the zero-filled output
}

struct MT19937 {  // at::mt19937 as CPUGeneratorImpl seeds and draws it
    uint32_t state[624];
    int left = 1;
    uint32_t next = 0;
    void seed(uint64_t value) {
        state[0] = (uint32_t)(value & 0xffffffffu);
        for (int j = 1; j < 624; j++) state[j] = 1812433253u * (state[j - 1] ^ (state[j - 1] >> 30)) + (uint32_t)j;
        left = 1; next = 0;
    }
    static uint32_t twist(uint32_t u, uint32_t v) { return (((u & 0x80000000u) | (v & 0x7fffffffu)) >> 1) ^ ((v & 1) ? 0x9908b0dfu : 0u); }
    void next_state() {
        uint32_t *p = state;
        left = 624; next = 0;
        for (int j = 624 - 397 + 1; --j; p++) *p = p[397] ^ twist(p[0], p[1]);
        for (int j = 397; --j; p++) *p = p[397 - 624] ^ twist(p[0], p[1]);
        *p = p[397 - 624] ^ twist(p[0], state[0]);
    }
    uint32_t operator()() {
        if (--left == 0) next_state();
        uint32_t y = state[next++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        y ^= (y >> 18);
        return y;
    }
    uint64_t random64() { const uint32_t high = (*this)(); const uint32_t low = (*this)(); return ((uint64_t)high << 32) | low; }
    float exponential() {  // exponential_distribution<double>(1) cast to float
        const double uniform = (double)(random64() & ((1ULL << 53) - 1)) * (1.0 / (double)(1ULL << 53));
        return (float)(-1.0 / 1.0 * std::log1p(-uniform));
    }
};

PyObject *py_configure_math(PyObject *, PyObject *args) {
    unsigned long long exp_address, log_address;
    if (!PyArg_ParseTuple(args, "KK", &exp_address, &log_address)) return nullptr;
    sleef_exp = (Sleef4)(uintptr_t)exp_address; sleef_log = (Sleef4)(uintptr_t)log_address;
    Py_RETURN_NONE;
}

PyObject *py_exact(PyObject *, PyObject *args) {  // exact(what, float32 bytes[, seed, draws]): tests of the emulations
    const char *what;
    Py_buffer buffer;
    unsigned long long seed = 0;
    long draws = 0;
    if (!PyArg_ParseTuple(args, "sy*|Kl", &what, &buffer, &seed, &draws)) return nullptr;
    const int64_t n = buffer.len / 4;
    std::vector<float> in(n), out(std::max<int64_t>(n, draws));
    std::memcpy(in.data(), buffer.buf, (size_t)n * 4);
    PyBuffer_Release(&buffer);
    const std::string kind = what;
    if (kind == "sum") return PyFloat_FromDouble(exact_sum(in.data(), n));
    if (kind == "log_softmax") exact_log_softmax(in.data(), n, out.data());
    else if (kind == "exp") exact_exp(in.data(), n, out.data());
    else if (kind == "exponential") {  // draws numbers from a generator seeded with ``seed``, in batches of n
        MT19937 generator;
        generator.seed(seed);
        for (long i = 0; i < draws; i++) out[(size_t)i] = generator.exponential();
        return PyBytes_FromStringAndSize((const char *)out.data(), draws * 4);
    } else { PyErr_SetString(PyExc_ValueError, "unknown"); return nullptr; }
    return PyBytes_FromStringAndSize((const char *)out.data(), n * 4);
}


// == the seat: frames to fastnet, decisions to sampled actions (actor.Seat with FastPolicy) =======================

typedef long (*UsedFn)(void *);
typedef void (*StepFn)(void *, const float *, float *, long, long, long);
typedef float (*ValueFn)(void *, const float *);
typedef void (*QueryFn)(void *, const float *, float *);
typedef int (*LogitsFn)(void *, const float *, const int *, long, float *);
typedef void (*QuantityFn)(void *, const float *, long, const float *, float *);
typedef int (*CoordinateFn)(void *, const float *, long, const float *, const float *, long, float *);
typedef long (*MapFn)(void *, const int *, const int *, const float *, const float *, const int *, long, long, long, long, float *);
typedef void (*MapUseFn)(void *, int);
typedef int (*CoordinateChosenFn)(void *, const float *, long, const float *, const float *, long, const unsigned char *, float *);

struct FastNet {
    void *net = nullptr;
    UsedFn used; StepFn step; ValueFn value; QueryFn query; LogitsFn logits; QuantityFn quantity; CoordinateFn coordinate; MapFn map;
    MapUseFn map_use;  // the map cache of this seat (fastnet keeps one per seat; it never changes a result)
    CoordinateChosenFn coordinate_chosen;  // the coordinate head with tanh on the walk's cells only
};

const long ARENA_SLOTS = 1L << 21;

struct Ground {  // policy.ground of one tile tuple: terrain and road raised by one, five flags per cell, its content
    std::vector<int> terrain, road;
    std::vector<float> rows;
    std::string content;
};

// A map's cells list a level after the other and each level row by row (policy.cell_index).
inline int64_t cell_of(const std::vector<int32_t> &position, int64_t width, int64_t height) {
    return (num(position[2]) * height + num(position[1])) * width + num(position[0]);
}

const Ground &ground_of(int32_t tiles, int64_t width, int64_t height, int64_t levels = 1) {
    static std::unordered_map<int32_t, Ground> known;
    static int64_t known_width = -1, known_height = -1, known_levels = -1;
    FRESH(known);
    if (width != known_width || height != known_height || levels != known_levels) {
        known.clear(); known_width = width; known_height = height; known_levels = levels;
    }
    auto found = known.find(tiles);
    if (found != known.end()) return found->second;
    if (known.size() >= 4096) known.clear();
    Ground made;
    const int64_t count = width * height * levels;
    made.terrain.assign((size_t)count, 0); made.road.assign((size_t)count, 0); made.rows.assign((size_t)count * 5, 0.f);
    for (int32_t tile : items_of(tiles)) {
        const auto &position = items_of(field(tile, T.tile_position));
        const int64_t index = cell_of(position, width, height);
        if (index < 0 || index >= count) { PyErr_SetString(PyExc_IndexError, "tile outside the map"); throw Fail(); }
        made.terrain[(size_t)index] = (int)num(F(tile, "terrain")) + 1;
        made.road[(size_t)index] = (int)num(F(tile, "road")) + 1;
        made.rows[(size_t)index * 5] = 1.f;
        made.rows[(size_t)index * 5 + 1] = V(F(tile, "blocked")).number ? 1.f : 0.f;
        made.rows[(size_t)index * 5 + 2] = V(F(tile, "visitable")).number ? 1.f : 0.f;
    }
    made.content.reserve((size_t)count * 5);
    for (int value : made.terrain) { uint16_t v = (uint16_t)value; made.content.append((const char *)&v, 2); }
    for (int value : made.road) { uint16_t v = (uint16_t)value; made.content.append((const char *)&v, 2); }
    for (int64_t i = 0; i < count; i++) {
        const float marks = made.rows[(size_t)i * 5] + 2 * made.rows[(size_t)i * 5 + 1] + 4 * made.rows[(size_t)i * 5 + 2];
        made.content.push_back((char)(uint8_t)marks);
    }
    return known.emplace(tiles, std::move(made)).first->second;
}

struct Things { std::vector<float> attributes; std::vector<int> indices; std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int32_t>> described; };

const std::vector<float> &object_row(int64_t kind, int64_t subtype, int32_t owner, int64_t band, int64_t threat) {  // policy.object_row
    static std::map<std::tuple<int64_t, int64_t, int32_t, int64_t, int64_t>, std::vector<float>> known;
    FRESH(known);
    auto key = std::make_tuple(kind, subtype, owner, band, threat);
    auto found = known.find(key);
    if (found != known.end()) return found->second;
    int64_t code = subtype;
    if (band) {  // policy.BAND_BIT: the band as a thermometer code in the subtype's bits 16 to 24
        if ((subtype >> 16) != 0 || band < 1 || band > 9) {
            PyErr_SetString(PyExc_ValueError, "A stack size band needs a subtype below 2**16 and a band from 1 to 9");
            throw Fail();
        }
        code = subtype | (((int64_t)1 << band) - 1) << 16;
    }
    int64_t shown = kind;
    if (threat) {  // policy.THREAT_BIT: the threat level as a thermometer code in the kind's bits 16 to 27
        if ((kind >> 16) != 0 || threat < 1 || threat > 12) {
            PyErr_SetString(PyExc_ValueError, "A threat level needs a kind below 2**16 and a level from 1 to 12");
            throw Fail();
        }
        shown = kind | (((int64_t)1 << threat) - 1) << 16;
    }
    std::vector<float> row;
    for (int64_t value : {shown, code}) for (int bit = 0; bit < 32; bit++) row.push_back((float)((value >> bit) & 1));
    for (const char *side : {"self", "opponent", "neutral"}) row.push_back(str_is_text(owner, side) ? 1.f : 0.f);
    return known.emplace(key, std::move(row)).first->second;
}

int64_t object_band(int32_t item) {  // policy.object_entries: ObjectView.quantity, 0 where none is shown
    const int32_t quantity = F(item, "quantity");
    return none(quantity) ? 0 : num(quantity);
}

int64_t object_threat(int32_t item) {  // policy.object_entries: ObjectView.threat, 0 where none is shown
    const int32_t threat = F(item, "threat");
    return none(threat) ? 0 : num(threat);
}

// The objects a map shows, sorted by position, kind, subtype, owner, band and threat, as fn_map reads them (FastPolicy._encode_map)
const Things &things_of(int32_t objects, int64_t width, int64_t height) {
    static std::map<std::tuple<int32_t, int64_t, int64_t>, Things> known;
    FRESH(known);
    auto key = std::make_tuple(objects, width, height);
    auto found = known.find(key);
    if (found != known.end()) return found->second;
    if (known.size() >= 4096) known.clear();
    struct Entry { std::tuple<int64_t, int64_t, int64_t> position; int64_t kind, subtype; std::string owner; int32_t owner_value; int64_t band, threat; };
    std::vector<Entry> entries;
    for (int32_t item : items_of(objects)) {
        const auto &position = items_of(F(item, "position"));
        const int32_t owner = F(item, "owner");
        entries.push_back(Entry{std::make_tuple(num(position[0]), num(position[1]), num(position[2])), num(F(item, "kind")), num(F(item, "subtype")),
                                none(owner) ? std::string() : str(owner), owner, object_band(item), object_threat(item)});
    }
    std::stable_sort(entries.begin(), entries.end(), [](const Entry &a, const Entry &b) {
        return std::tie(a.position, a.kind, a.subtype, a.owner, a.band, a.threat) < std::tie(b.position, b.kind, b.subtype, b.owner, b.band, b.threat); });
    Things made;
    for (const Entry &entry : entries) {
        const auto &row = object_row(entry.kind, entry.subtype, entry.owner_value, entry.band, entry.threat);
        made.attributes.insert(made.attributes.end(), row.begin(), row.end());
        made.indices.push_back((int)((std::get<2>(entry.position) * height + std::get<1>(entry.position)) * width
                                     + std::get<0>(entry.position)));
    }
    return known.emplace(key, std::move(made)).first->second;
}

// == the recorder: the recipe the learner reads, recorded while playing (recipes.Recorder, small maps) =============
// The recipe's nodes are made in the order recipes._Arena makes them (a tree's parts, then its tag, then itself;
// each distinct node once), and every tree here is exact: numbers are floats of integers, texts are strings.

struct RStep {
    int8_t head;  // 0 categorical, 1 quantity, 2 coordinate
    int32_t selected, root = -1;
    std::vector<int32_t> roots;
    std::vector<uint8_t> flags;
    float numeric[4], offsets[2];
    std::vector<float> positions;
    bool has_indices = false;
    std::vector<int64_t> indices;
};

struct RFrame { int32_t root = -1, map = -1, own = -1; bool trained = false; std::vector<RStep> steps; };

struct MapPart {  // one distinct map of the game, as the learner reads it
    std::vector<int64_t> terrain, road;
    std::vector<float> flags, attributes;
    std::vector<int32_t> cells;
};

struct Pending { int32_t seq; FKind kind; int32_t payload, observation, decision_seq; };

struct Recording { std::vector<int32_t> trees; std::vector<WalkStep> steps; };

struct Recorder {
    // nodes
    std::vector<int8_t> kind;
    std::vector<int32_t> tag;
    std::vector<std::vector<int32_t>> parts;
    std::vector<std::array<double, 2>> numbers;
    std::vector<std::string> texts;
    // Recipe nodes by their content, as the keys "T"+text, "N"+the number's 8 bytes and "O" or "P"+label+children
    // named them: a node is found exactly when one of the same code and content was made, without a key built.
    IdTable shared;
    std::vector<uint64_t> number_bits;  // per number (by its tag): the bits of the double it was made of
    std::unordered_map<int32_t, int32_t> known;  // DAG node -> recipe node
    // maps
    int64_t width = 0, height = 0;
    std::unordered_map<std::string, int32_t> tokens;  // ground content -> its number
    // The token of the ground of a size and tiles value (values never change in a game, and decide the ground): the
    // content of that ground is hashed and looked up in tokens only the first time.
    std::unordered_map<uint64_t, int32_t> token_of_tiles;
    std::map<std::vector<int64_t>, int32_t> map_index;
    std::unordered_map<int32_t, int32_t> map_of_observation;  // map_of by observation value: values never change in a game
    std::vector<MapPart> maps;
    std::unordered_map<int32_t, std::vector<int64_t>> described;  // objects value -> (position, kind, subtype, owner) per object
    // frames
    std::vector<RFrame> frames;
    std::vector<Pending> waiting;
    int32_t open = -1;
    std::set<int32_t> results;
    std::map<int32_t, Recording> recordings;
    std::vector<int32_t> trained;
    size_t fed = 0;
    bool failed = false;

    Recorder() {
        live_recorders++;
        shared.rehash = [this](int32_t index) { return content_hash(index); };
    }
    ~Recorder() { live_recorders--; }

    static uint64_t text_hash(const std::string &text) { return mix64(string_hash(text.data(), text.size()) ^ 0x54); }
    static uint64_t number_hash(uint64_t bits) { return mix64(bits ^ 0x4e00000000000000ULL); }
    static uint64_t node_hash(int8_t code, int32_t label, const std::vector<int32_t> &children) {
        return hash_ints(0xcbf29ce484222325ULL ^ ((uint64_t)(uint8_t)code << 40) ^ (uint32_t)label, children.data(), children.size());
    }
    uint64_t content_hash(int32_t index) const {
        const int8_t code = kind[(size_t)index];
        const int32_t label = tag[(size_t)index];
        if (code == 1) return text_hash(texts[(size_t)label]);
        if (code == 0) return number_hash(number_bits[(size_t)label]);
        return node_hash(code, label, parts[(size_t)index]);
    }

    int32_t make(int8_t code, int32_t label, std::vector<int32_t> children, uint64_t hash) {  // a node not made yet
        const int32_t index = (int32_t)kind.size();
        kind.push_back(code); tag.push_back(label); parts.push_back(std::move(children));
        shared.insert(hash, index);
        return index;
    }

    int32_t add(int32_t id) {  // _Arena.add of an exact tree
        auto cached = known.find(id);
        if (cached != known.end()) return cached->second;
        const Node &item = nodes[(size_t)id];
        int32_t index;
        if (item.kind == TEXT) {
            const uint64_t hash = text_hash(item.text);
            index = shared.find(hash, [&](int32_t made) { return kind[(size_t)made] == 1 && texts[(size_t)tag[(size_t)made]] == item.text; });
            if (index < 0) { texts.push_back(item.text); index = make(1, (int32_t)texts.size() - 1, {}, hash); }
        } else if (item.kind == NUMBER) {
            uint64_t bits;
            std::memcpy(&bits, &item.number, sizeof(double));
            const uint64_t hash = number_hash(bits);
            index = shared.find(hash, [&](int32_t made) { return kind[(size_t)made] == 0 && number_bits[(size_t)tag[(size_t)made]] == bits; });
            if (index < 0) {
                numbers.push_back({std::copysign(std::log1p(std::fabs(item.number)), item.number), item.number == 0.0 ? 1.0 : 0.0});
                number_bits.push_back(bits);
                index = make(0, (int32_t)numbers.size() - 1, {}, hash);
            }
        } else {
            const std::vector<int32_t> &children_ids = item.children;  // a deque's element: it never moves
            const int32_t tag_id = item.tag;
            const Kind node_kind = item.kind;
            std::vector<int32_t> children;
            children.reserve(children_ids.size());
            for (int32_t child : children_ids) children.push_back(add(child));
            const int32_t label = add(tag_id);
            const int8_t code = node_kind == ORDERED ? 3 : 2;
            const uint64_t hash = node_hash(code, label, children);
            index = shared.find(hash, [&](int32_t made) {
                return kind[(size_t)made] == code && tag[(size_t)made] == label && parts[(size_t)made] == children;
            });
            if (index < 0) index = make(code, label, std::move(children), hash);
        }
        known.emplace(id, index);
        return index;
    }

    const std::vector<int64_t> &described_of(int32_t objects) {
        auto found = described.find(objects);
        if (found != described.end()) return found->second;
        std::vector<int64_t> out;
        for (int32_t item : items_of(objects)) {
            out.push_back(F(item, "position")); out.push_back(num(F(item, "kind"))); out.push_back(num(F(item, "subtype")));
            out.push_back(F(item, "owner")); out.push_back(object_band(item)); out.push_back(object_threat(item));
        }
        return described.emplace(objects, std::move(out)).first->second;
    }

    int32_t map_of(int32_t observation) {  // recipes._map_recipe: the distinct map this observation shows
        auto seen_before = map_of_observation.find(observation);
        if (seen_before != map_of_observation.end()) return seen_before->second;
        const int32_t index = map_index_of(observation);
        map_of_observation.emplace(observation, index);
        return index;
    }

    int32_t map_index_of(int32_t observation) {
        const auto &size = items_of(field(observation, T.o_size));
        const int64_t w = num(size[0]), h = num(size[1]);
        if (num(size[2]) != 1) { PyErr_SetString(PyExc_ValueError, "The recorder's maps read one map level"); throw Fail(); }
        const int32_t tiles = field(observation, T.o_tiles);
        const uint64_t ground_key = ((uint64_t)(uint32_t)field(observation, T.o_size) << 32) | (uint64_t)(uint32_t)tiles;
        int32_t token_number;
        if (auto known = token_of_tiles.find(ground_key); known != token_of_tiles.end()) token_number = known->second;
        else {
            const Ground &ground = ground_of(tiles, w, h);
            auto token = tokens.find(ground.content);
            if (token == tokens.end()) token = tokens.emplace(ground.content, (int32_t)tokens.size()).first;
            token_number = token->second;
            token_of_tiles.emplace(ground_key, token_number);
        }
        std::vector<int64_t> key = {field(observation, T.o_size), token_number, -1};
        for (int32_t hero : items_of(field(observation, T.o_heroes))) key.push_back(field(hero, G.hero_position));
        key.push_back(-2);
        for (int32_t town : items_of(field(observation, T.o_towns))) key.push_back(F(town, "position"));
        key.push_back(-3);
        const auto &objects = described_of(field(observation, T.o_objects));
        key.insert(key.end(), objects.begin(), objects.end());
        auto found = map_index.find(key);
        if (found != map_index.end()) return found->second;
        if (maps.empty()) { width = w; height = h; }
        else if (w != width || h != height) { PyErr_SetString(PyExc_ValueError, "The maps of one game must have one size"); throw Fail(); }
        const Ground &seen = ground_of(tiles, w, h);
        MapPart part;
        part.terrain.assign(seen.terrain.begin(), seen.terrain.end());
        part.road.assign(seen.road.begin(), seen.road.end());
        part.flags = seen.rows;
        for (int32_t hero : items_of(field(observation, T.o_heroes))) {
            const auto &position = items_of(field(hero, G.hero_position));
            part.flags[(size_t)(num(position[1]) * w + num(position[0])) * 5 + 3] += 1.f;
        }
        for (int32_t town : items_of(field(observation, T.o_towns))) {
            const auto &position = items_of(F(town, "position"));
            part.flags[(size_t)(num(position[1]) * w + num(position[0])) * 5 + 4] += 1.f;
        }
        const Things &things = things_of(field(observation, T.o_objects), w, h);
        part.attributes = things.attributes;
        part.cells.assign(things.indices.begin(), things.indices.end());
        maps.push_back(std::move(part));
        const int32_t index = (int32_t)maps.size() - 1;
        map_index.emplace(key, index);
        return index;
    }

    void frame(const Pending &item) {  // Recorder._frame
        RFrame made;
        if (item.payload >= 0) {
            if (item.observation >= 0) { made.map = map_of(item.observation); made.own = add(vobservation_tree(item.observation)); }
            made.root = add(item.payload);
        }
        frames.push_back(std::move(made));
        if (item.payload >= 0 && item.kind == F_DECISION) open = (int32_t)frames.size() - 1;
    }

    void close(bool is_trained) {  // Recorder._close
        const int32_t seq = open;
        auto found = recordings.find(seq);
        if (is_trained) {
            if (found == recordings.end()) { PyErr_SetString(PyExc_ValueError, "A trained decision was not sampled by this policy"); throw Fail(); }
            Recording &recording = found->second;
            for (int32_t tree : recording.trees) add(tree);
            RFrame &target = frames[(size_t)seq];
            for (const WalkStep &step : recording.steps) {
                RStep made;
                made.head = (int8_t)step.kind;
                made.selected = step.selected;
                if (step.kind == 0) { for (int32_t root : step.roots) made.roots.push_back(add(root)); made.flags = step.flags; }
                else if (step.kind == 1) { made.root = add(step.root); std::copy(step.numeric, step.numeric + 4, made.numeric); std::copy(step.offsets, step.offsets + 2, made.offsets); }
                else {
                    made.root = add(step.root);
                    const int64_t count = step.width * step.height;
                    made.positions.resize((size_t)count * 2);
                    const double across = (double)std::max<int64_t>(step.width - 1, 1), down = (double)std::max<int64_t>(step.height - 1, 1);
                    for (int64_t y = 0, k = 0; y < step.height; y++)
                        for (int64_t x = 0; x < step.width; x++, k++) {
                            made.positions[(size_t)k * 2] = (float)((double)(x - step.hx) / across);
                            made.positions[(size_t)k * 2 + 1] = (float)((double)(y - step.hy) / down);
                        }
                    made.has_indices = step.has_indices;
                    made.indices = step.indices;
                }
                target.steps.push_back(std::move(made));
            }
            target.trained = true;
            trained.push_back(seq);
        }
        if (found != recordings.end()) recordings.erase(found);
        open = -1;
        std::vector<Pending> pending;
        pending.swap(waiting);
        results.clear();
        for (size_t i = 0; i < pending.size(); i++) {
            frame(pending[i]);
            if (open >= 0) { waiting.assign(pending.begin() + (long)i + 1, pending.end()); break; }
        }
    }

    void feed(const Pending &item) {  // Recorder.feed
        fed++;
        if (failed) return;
        try {
            if (open < 0) frame(item);
            else if (item.kind == F_DECISION) { close(results.count(open) > 0); frame(item); }
            else { if (item.kind == F_RESULT) results.insert(item.decision_seq); waiting.push_back(item); }
        } catch (Fail &) {
            PyErr_Clear();
            failed = true;
        }
    }

    bool finish(const std::vector<Pending> &rest, const std::vector<int32_t> &decisions) {  // Recorder.finish
        if (failed) return false;
        std::set<int32_t> wanted(decisions.begin(), decisions.end());
        waiting.insert(waiting.end(), rest.begin(), rest.end());
        fed += rest.size();
        try {
            while (open >= 0 || !waiting.empty()) {
                if (open >= 0) close(wanted.count(open) > 0);
                else {
                    std::vector<Pending> pending;
                    pending.swap(waiting);
                    for (size_t i = 0; i < pending.size(); i++) {
                        frame(pending[i]);
                        if (open >= 0) { waiting.assign(pending.begin() + (long)i + 1, pending.end()); break; }
                    }
                }
            }
        } catch (Fail &) {
            PyErr_Clear();
            return false;
        }
        return trained == decisions && frames.size() == fed;
    }
};

// -- the recipe as Compact's arrays --------------------------------------------------------------------------------

struct Arrays {  // name -> (numpy dtype, shape, bytes); built here, made numpy arrays by native.py
    PyObject *dict;
    Arrays() : dict(PyDict_New()) { if (!dict) throw Fail(); }
    template <class T> void put(const char *name, const char *dtype, std::vector<Py_ssize_t> shape, const std::vector<T> &values) {
        Ref bytes(PyByteArray_FromStringAndSize((const char *)values.data(), (Py_ssize_t)(values.size() * sizeof(T))));
        Ref dims(PyTuple_New((Py_ssize_t)shape.size()));
        for (size_t i = 0; i < shape.size(); i++) PyTuple_SET_ITEM(dims.get(), (Py_ssize_t)i, PyLong_FromSsize_t(shape[i]));
        Ref entry(Py_BuildValue("(sOO)", dtype, dims.get(), bytes.get()));
        if (PyDict_SetItemString(dict, name, entry.get())) throw Fail();
    }
    void scalar(const char *name, PyObject *value) { Ref held(value); if (PyDict_SetItemString(dict, name, held.get())) throw Fail(); }
};

template <class T> bool fits_bytes(const std::vector<T> &values) {  // compact._small: whole numbers from 0 to 255
    for (const T &value : values) if (!(value >= 0 && value <= 255 && (T)(uint8_t)value == value)) return false;
    return true;
}

template <class T> void put_small(Arrays &out, const char *name, const char *wide, std::vector<Py_ssize_t> shape, const std::vector<T> &values) {
    if (values.empty() || fits_bytes(values)) {
        std::vector<uint8_t> narrow(values.size());
        for (size_t i = 0; i < values.size(); i++) narrow[i] = (uint8_t)values[i];
        out.put(name, "uint8", shape, narrow);
    } else {
        out.put(name, wide, shape, values);
    }
}

PyObject *compact_arrays(const Recorder &r, const std::vector<int32_t> &decisions) {  // Compact.from_history
    Arrays out;
    const size_t count = r.kind.size();
    std::vector<int32_t> depth(count), first(count + 1, 0);
    std::vector<int64_t> offsets(count + 1, 0);
    std::vector<int32_t> children;
    for (size_t i = 0; i < count; i++) {
        if (r.kind[i] < 2) depth[i] = 0;
        else {
            int32_t deepest = depth[(size_t)r.tag[i]];
            for (int32_t part : r.parts[i]) deepest = std::max(deepest, depth[(size_t)part]);
            depth[i] = 1 + deepest;
            children.insert(children.end(), r.parts[i].begin(), r.parts[i].end());
        }
        offsets[i + 1] = offsets[i] + (int64_t)(r.kind[i] < 2 ? 0 : r.parts[i].size());
    }
    out.put("kind", "int8", {(Py_ssize_t)count}, r.kind);
    out.put("tag", "int32", {(Py_ssize_t)count}, r.tag);
    out.put("depth", "int32", {(Py_ssize_t)count}, depth);
    out.put("first", "int64", {(Py_ssize_t)count + 1}, offsets);
    out.put("children", "int32", {(Py_ssize_t)children.size()}, children);
    std::vector<float> numbers;
    for (auto &pair : r.numbers) { numbers.push_back((float)pair[0]); numbers.push_back((float)pair[1]); }
    out.put("numbers", "float32", {(Py_ssize_t)r.numbers.size(), 2}, numbers);
    size_t longest = 0;
    for (auto &text : r.texts) longest = std::max(longest, text.size());
    std::vector<int32_t> text_bytes(r.texts.size() * longest, 0), text_length;
    for (size_t row = 0; row < r.texts.size(); row++) {
        for (size_t k = 0; k < r.texts[row].size(); k++) text_bytes[row * longest + k] = (int32_t)(uint8_t)r.texts[row][k] + 1;
        text_length.push_back((int32_t)r.texts[row].size());
    }
    out.put("text_bytes", "int32", {(Py_ssize_t)r.texts.size(), (Py_ssize_t)longest}, text_bytes);
    out.put("text_length", "int32", {(Py_ssize_t)r.texts.size()}, text_length);
    std::vector<int32_t> roots, frame_maps, owns;
    for (const RFrame &frame : r.frames) { roots.push_back(frame.root); frame_maps.push_back(frame.map); owns.push_back(frame.own); }
    const Py_ssize_t frames = (Py_ssize_t)r.frames.size();
    out.put("root", "int32", {frames}, roots);
    out.put("map", "int32", {frames}, frame_maps);
    out.put("own", "int32", {frames}, owns);
    out.scalar("width", PyLong_FromLongLong(r.maps.empty() ? 0 : r.width));
    out.scalar("height", PyLong_FromLongLong(r.maps.empty() ? 0 : r.height));
    const Py_ssize_t size = r.maps.empty() ? 0 : (Py_ssize_t)(r.width * r.height), distinct = (Py_ssize_t)r.maps.size();
    std::vector<int64_t> terrain, road;
    std::vector<float> flags, attributes;
    std::vector<int64_t> object_first(1, 0);
    std::vector<int32_t> object_cells;
    for (const MapPart &part : r.maps) {
        terrain.insert(terrain.end(), part.terrain.begin(), part.terrain.end());
        road.insert(road.end(), part.road.begin(), part.road.end());
        flags.insert(flags.end(), part.flags.begin(), part.flags.end());
        attributes.insert(attributes.end(), part.attributes.begin(), part.attributes.end());
        object_cells.insert(object_cells.end(), part.cells.begin(), part.cells.end());
        object_first.push_back(object_first.back() + (int64_t)part.cells.size());
    }
    put_small(out, "terrain", "int64", {distinct, size}, terrain);
    put_small(out, "road", "int64", {distinct, size}, road);
    put_small(out, "flags", "float32", {distinct, size, 5}, flags);
    out.put("object_first", "int64", {distinct + 1}, object_first);
    out.put("object_cells", "int32", {(Py_ssize_t)object_cells.size()}, object_cells);
    // _distinct_rows: the distinct 67-number rows in the order of their bytes, and each row's place among them
    const size_t rows = attributes.size() / 67;
    std::vector<size_t> order(rows);
    for (size_t i = 0; i < rows; i++) order[i] = i;
    auto row_bytes = [&](size_t i) { return (const unsigned char *)(attributes.data() + i * 67); };
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return std::memcmp(row_bytes(a), row_bytes(b), 67 * sizeof(float)) < 0; });
    std::vector<float> descriptors;
    std::vector<int32_t> object_rows(rows);
    int32_t distinct_rows = -1;
    for (size_t k = 0; k < rows; k++) {
        if (k == 0 || std::memcmp(row_bytes(order[k]), row_bytes(order[k - 1]), 67 * sizeof(float)) != 0) {
            distinct_rows++;
            descriptors.insert(descriptors.end(), attributes.begin() + (long)(order[k] * 67), attributes.begin() + (long)(order[k] * 67 + 67));
        }
        object_rows[order[k]] = distinct_rows;
    }
    out.put("descriptors", "float32", {(Py_ssize_t)(descriptors.size() / 67), 67}, descriptors);
    out.put("object_rows", "int32", {(Py_ssize_t)rows}, object_rows);
    out.put("decisions", "int32", {(Py_ssize_t)decisions.size()}, decisions);
    std::vector<int64_t> step_first(1, 0), step_extra, choice_first(1, 0), cell_first(1, 0);
    std::vector<int8_t> step_head;
    std::vector<int32_t> step_selected, step_root, choices, cells;
    std::vector<uint8_t> window;
    bool repeated = false;
    std::vector<float> numeric, offsets_out, positions;
    int64_t categorical = 0, quantities = 0, grids = 0;
    for (int32_t decision : decisions) {
        const RFrame &frame = r.frames.at((size_t)decision);
        if (!frame.trained) { PyErr_SetString(PyExc_ValueError, "A trained decision has no compiled conditionals"); throw Fail(); }
        for (const RStep &step : frame.steps) {
            step_head.push_back(step.head);
            step_selected.push_back(step.selected);
            if (step.head == 0) {
                step_root.push_back(-1);
                step_extra.push_back(categorical++);
                bool any = false;
                for (uint8_t flag : step.flags) any = any || flag;
                for (size_t i = 0; i < step.roots.size(); i++) {
                    window.push_back(any && i < step.flags.size() ? step.flags[i] : 0);
                    repeated = repeated || (any && i < step.flags.size() && step.flags[i]);
                }
                choices.insert(choices.end(), step.roots.begin(), step.roots.end());
                choice_first.push_back((int64_t)choices.size());
            } else if (step.head == 1) {
                step_root.push_back(step.root);
                step_extra.push_back(quantities++);
                numeric.insert(numeric.end(), step.numeric, step.numeric + 4);
                offsets_out.insert(offsets_out.end(), step.offsets, step.offsets + 2);
            } else {
                step_root.push_back(step.root);
                step_extra.push_back(grids++);
                positions.insert(positions.end(), step.positions.begin(), step.positions.end());
                const size_t grid = step.positions.size() / 2;
                if (step.has_indices) for (int64_t index : step.indices) cells.push_back((int32_t)index);
                else for (size_t index = 0; index < grid; index++) cells.push_back((int32_t)index);
                cell_first.push_back((int64_t)cells.size());
            }
        }
        step_first.push_back((int64_t)step_head.size());
    }
    out.put("step_first", "int64", {(Py_ssize_t)step_first.size()}, step_first);
    out.put("step_head", "int8", {(Py_ssize_t)step_head.size()}, step_head);
    out.put("step_selected", "int32", {(Py_ssize_t)step_selected.size()}, step_selected);
    out.put("step_root", "int32", {(Py_ssize_t)step_root.size()}, step_root);
    out.put("step_extra", "int64", {(Py_ssize_t)step_extra.size()}, step_extra);
    out.put("choice_first", "int64", {(Py_ssize_t)choice_first.size()}, choice_first);
    out.put("choices", "int32", {(Py_ssize_t)choices.size()}, choices);
    if (repeated) out.put("window_memory", "bool", {(Py_ssize_t)window.size()}, window);
    else { Py_INCREF(Py_None); out.scalar("window_memory", Py_None); }
    out.put("numeric", "float32", {(Py_ssize_t)(numeric.size() / 4), 4}, numeric);
    out.put("offsets", "float32", {(Py_ssize_t)(offsets_out.size() / 2), 2}, offsets_out);
    out.put("positions", "float32", {(Py_ssize_t)grids, size, 2}, positions);
    out.put("cell_first", "int64", {(Py_ssize_t)cell_first.size()}, cell_first);
    out.put("cells", "int32", {(Py_ssize_t)cells.size()}, cells);
    return out.dict;
}

// -- window_repeats.repeated_empty_opens over the native frames ------------------------------------------------------

std::vector<int32_t> repeated_empty_opens(const std::vector<NFrame> &all) {
    std::vector<int32_t> decisions, repeats;
    for (size_t i = 0; i < all.size(); i++) if (all[i].kind == F_DECISION) decisions.push_back((int32_t)i);
    if (decisions.empty()) return repeats;
    std::deque<Step> recent;
    auto at = [](size_t i) { return (int32_t)i; };
    size_t start = (size_t)decisions[0];
    std::vector<size_t> stops;
    for (size_t k = 1; k < decisions.size(); k++) stops.push_back((size_t)decisions[k]);
    stops.push_back(all.size());
    for (size_t stop : stops) {
        Step step;
        const bool found = navigation_step_of(all, at, all.size(), start, stop, step);
        start = stop;
        if (!found) { recent.clear(); continue; }
        recent.push_back(step);
        if (recent.size() > 4) recent.pop_front();
        if (recent.size() == 4) {
            const Step &a = recent[0], &b = recent[1], &c = recent[2], &d = recent[3];
            if (a.has_target && c.has_target && a.target == c.target && !b.has_target && !d.has_target
                && all[(size_t)a.before].day == all[(size_t)d.after].day
                && same_view(all[(size_t)a.before], all[(size_t)b.after]) && same_view(all[(size_t)a.before], all[(size_t)c.before])
                && same_view(all[(size_t)a.before], all[(size_t)d.after])
                && same_view(all[(size_t)a.after], all[(size_t)b.before]) && same_view(all[(size_t)a.after], all[(size_t)c.after])
                && same_view(all[(size_t)a.after], all[(size_t)d.before]))
                repeats.push_back(all[(size_t)c.before].seq);
        }
    }
    return repeats;
}

PyObject *py_repeated_empty_opens(PyObject *, PyObject *object) {  // repeated_empty_opens(producer)
    if (Py_TYPE(object) != &ProducerType) { PyErr_SetString(PyExc_TypeError, "a Producer"); return nullptr; }
    try {
        prepare_guard();
        const std::vector<int32_t> found = repeated_empty_opens(*((Producer *)object)->frames);
        Ref out(PyTuple_New((Py_ssize_t)found.size()));
        for (size_t i = 0; i < found.size(); i++) PyTuple_SET_ITEM(out.get(), (Py_ssize_t)i, PyLong_FromLong(found[i]));
        Py_INCREF(out.get());
        return out.get();
    } catch (Fail &) {
        return nullptr;
    }
}

PyObject *py_sample_frames(PyObject *, PyObject *object) {  // sample_frames(producer): (kind, seq, decision_seq, reason) of the
    // frames actor.learner_samples reads
    if (Py_TYPE(object) != &ProducerType) { PyErr_SetString(PyExc_TypeError, "a Producer"); return nullptr; }
    try {
        Ref out(PyList_New(0));
        for (const NFrame &frame : *((Producer *)object)->frames) {
            if (frame.kind != F_DECISION && frame.kind != F_SUBMITTED && frame.kind != F_CONSUMED && frame.kind != F_SUPERSEDED
                && frame.kind != F_RESULT && frame.kind != F_TERMINAL) continue;
            PyObject *reason = frame.reason >= 0 ? string_object(frame.reason) : Py_None;
            Ref item(Py_BuildValue("(siiO)", KIND_NAMES[frame.kind], frame.seq, frame.decision_seq, reason));
            if (PyList_Append(out.get(), item.get())) throw Fail();
        }
        Py_INCREF(out.get());
        return out.get();
    } catch (Fail &) {
        return nullptr;
    }
}


PyObject *py_decision_days(PyObject *, PyObject *object) {  // decision_days(producer): {decision frame: its game day}
    if (Py_TYPE(object) != &ProducerType) { PyErr_SetString(PyExc_TypeError, "a Producer"); return nullptr; }
    try {
        Ref out(PyDict_New());
        for (const NFrame &frame : *((Producer *)object)->frames) {
            if (frame.kind != F_DECISION) continue;
            Ref key(PyLong_FromLong(frame.seq)), value(PyLong_FromLong(frame.day));
            if (PyDict_SetItem(out.get(), key.get(), value.get())) throw Fail();
        }
        Py_INCREF(out.get());
        return out.get();
    } catch (Fail &) {
        return nullptr;
    }
}


// event_log(producer): what a seat met and did on the map, for evaluation reports (heroes/mechanics.py):
// ([(day, item, panel)], the first day an opponent's town was in its view or -1, [days a town it had seen as an
// opponent's was first shown as its own]). The items are the contract objects of its visible events and of its
// construct, recruit and hire actions, in the order of its frames; an action's panel is the town panel of the
// decision it answered (what its selection refers to), an event's is None.
PyObject *py_event_log(PyObject *, PyObject *object) {
    if (Py_TYPE(object) != &ProducerType) { PyErr_SetString(PyExc_TypeError, "a Producer"); return nullptr; }
    try {
        prepare_types();
        static int32_t action_kind = -1, object_kind = -1, object_owner = -1, object_handle = -1;
        if (action_kind < 0) {
            const int32_t object_type = type_named("ObjectView");
            action_kind = field_of(T.action, "kind");
            object_kind = field_of(object_type, "kind"); object_owner = field_of(object_type, "owner");
            object_handle = field_of(object_type, "handle");
        }
        const std::vector<NFrame> &frames = *((Producer *)object)->frames;
        Ref items(PyList_New(0)), captured(PyList_New(0));
        long seen = -1;
        int32_t scanned = -1;  // the objects scanned last: the views of an unchanged map share them
        std::unordered_map<int32_t, bool> towns;  // a town's handle -> whether it was last shown as an opponent's
        for (const NFrame &frame : frames) {
            int32_t item = -1, panel = -1;
            if (frame.kind == F_EVENT) item = frame.event;
            else if (frame.kind == F_SUBMITTED && frame.action >= 0) {
                const int32_t kind = field(frame.action, action_kind);
                if (str_is(kind, "construct") || str_is(kind, "recruit") || str_is(kind, "hire_hero")) {
                    item = frame.action;
                    if (frame.decision_seq >= 0 && frames[(size_t)frame.decision_seq].observation >= 0) {
                        const int32_t window = field(frames[(size_t)frame.decision_seq].observation, T.o_window);
                        if (V(window).kind == V_RECORD) panel = field(window, T.w_town_panel);
                    }
                }
            }
            if (item >= 0) {
                Ref entry(Py_BuildValue("(lOO)", (long)frame.day, python_value(item), panel >= 0 ? python_value(panel) : Py_None));
                if (PyList_Append(items.get(), entry.get())) throw Fail();
            }
            if (frame.observation >= 0) {
                const int32_t objects = field(frame.observation, T.o_objects);
                if (objects == scanned || V(objects).kind != V_TUPLE) continue;
                scanned = objects;
                for (const int32_t entry : V(objects).items) {
                    if (V(field(entry, object_kind)).number != 98) continue;
                    const int32_t owner = field(entry, object_owner), handle = V(field(entry, object_handle)).string;
                    const bool opponent = str_is(owner, "opponent");
                    if (opponent && seen < 0) seen = frame.day;
                    const auto found = towns.find(handle);
                    if (found != towns.end() && found->second && str_is(owner, "self")) {
                        Ref day(PyLong_FromLong(frame.day));
                        if (PyList_Append(captured.get(), day.get())) throw Fail();
                    }
                    towns[handle] = opponent;
                }
            }
        }
        return Py_BuildValue("(OlO)", items.get(), seen, captured.get());
    } catch (Fail &) {
        return nullptr;
    }
}


// army_log(producer): the seat's army actions with what the engine made of them, for evaluation reports
// (heroes/mechanics.py: army_entry reads each, army_tally counts them), as protocol.Producer.army_log keeps them:
// [[day, Action, the window of the decision it answered, accepted, status]] for each recruit, split, merge and swap
// it submitted at a decision that showed a window, in the order of its frames. ``accepted`` and ``status`` are its
// result's, None while the engine sent none.
PyObject *py_army_log(PyObject *, PyObject *object) {
    if (Py_TYPE(object) != &ProducerType) { PyErr_SetString(PyExc_TypeError, "a Producer"); return nullptr; }
    try {
        prepare_guard();
        const std::vector<NFrame> &frames = *((Producer *)object)->frames;
        Ref out(PyList_New(0));
        std::unordered_map<int32_t, Py_ssize_t> placed;  // a decision's frame -> the place of its action's entry
        for (const NFrame &frame : frames) {
            if (frame.decision_seq < 0) continue;
            if (frame.kind == F_SUBMITTED && frame.action >= 0) {
                const int32_t kind = field(frame.action, G.action_kind);
                if (!str_is(kind, "recruit") && !str_is(kind, "split_stack") && !str_is(kind, "merge_stacks") && !str_is(kind, "swap_stacks"))
                    continue;  // mechanics.ARMY_ACTIONS
                const int32_t observation = frames[(size_t)frame.decision_seq].observation;
                const int32_t window = observation < 0 ? -1 : field(observation, T.o_window);
                if (window < 0 || V(window).kind != V_RECORD) continue;
                Ref entry(Py_BuildValue("[lOOOO]", (long)frame.day, python_value(frame.action), python_value(window), Py_None, Py_None));
                if (!entry.get() || PyList_Append(out.get(), entry.get())) throw Fail();
                placed[frame.decision_seq] = PyList_GET_SIZE(out.get()) - 1;
            } else if (frame.kind == F_RESULT && frame.result >= 0) {
                const auto found = placed.find(frame.decision_seq);
                if (found == placed.end()) continue;
                PyObject *entry = PyList_GET_ITEM(out.get(), found->second);  // borrowed
                PyObject *accepted = V(field(frame.result, G.result_accepted)).number ? Py_True : Py_False;
                PyObject *status = python_value(field(frame.result, G.result_status));
                Py_INCREF(accepted);
                Py_INCREF(status);
                if (PyList_SetItem(entry, 3, accepted) | PyList_SetItem(entry, 4, status)) throw Fail();  // each takes its reference
            }
        }
        Py_INCREF(out.get());
        return out.get();
    } catch (Fail &) {
        return nullptr;
    }
}


struct MapFeatures { long summary; std::vector<float> cells; };

struct Choice { int32_t action; double log_prob; };

struct Scorer : Chooser {  // scores each step with fastnet and samples it as ContextualDistribution._choose does
    FastNet &fast;
    const float *state;
    const std::vector<float> *cells;
    float window_weight;
    MT19937 &generator;
    std::vector<float> trace;  // the selected log-probabilities
    std::vector<WalkStep> steps;  // what each choice read, for the recorder
    float query[32];
    bool has_query = false;
    std::vector<int> children;
    std::vector<float> logits, log_probs, probabilities, positions, all, whole;
    std::vector<unsigned char> mask;
    // HEROES_COORDINATE_SUBSET=0: tanh on every cell's row, as before the walk's cells were marked
    static bool coordinate_subset() {
        static const bool on = []() { const char *text = getenv("HEROES_COORDINATE_SUBSET"); return !(text && std::string(text) == "0"); }();
        return on;
    }
    // HEROES_CAPTURE_CHECK=1 (the check mode): the whole head as well, compared at every marked step
    static bool coordinate_check() {
        static const bool on = []() { const char *text = getenv("HEROES_CAPTURE_CHECK"); return text && std::string(text) == "1"; }();
        return on;
    }
    Scorer(FastNet &fast, const float *state, const std::vector<float> *cells, float window_weight, MT19937 &generator)
        : fast(fast), state(state), cells(cells), window_weight(window_weight), generator(generator) {}

    long slot(int32_t tree) {
        const long found = encode(fast.net, tree);
        if (found < 0) { PyErr_SetString(PyExc_MemoryError, "The arena of tree encodings is full"); throw Fail(); }
        return found;
    }

    int choose(WalkStep &step, int hint) override {
        if (step.kind == 0) {
            const size_t count = step.roots.size();
            children.resize(count);
            for (size_t i = 0; i < count; i++) children[i] = (int)slot(step.roots[i]);
            if (!has_query) { fast.query(fast.net, state, query); has_query = true; }
            logits.resize(count);
            if (fast.logits(fast.net, query, children.data(), (long)count, logits.data())) { PyErr_SetString(PyExc_MemoryError, "No memory for the candidates of a choice"); throw Fail(); }
            if (!step.flags.empty())
                for (size_t i = 0; i < count; i++) { const float added = window_weight * (step.flags[i] ? 1.f : 0.f); logits[i] = logits[i] + added; }
        } else if (step.kind == 1) {
            logits.resize(2);
            fast.quantity(fast.net, state, slot(step.root), step.numeric, logits.data());
            logits[0] = logits[0] + step.offsets[0]; logits[1] = logits[1] + step.offsets[1];
        } else {
            const int64_t count = step.width * step.height;
            positions.resize((size_t)count * 2);
            const double across = (double)std::max<int64_t>(step.width - 1, 1), down = (double)std::max<int64_t>(step.height - 1, 1);
            for (int64_t y = 0, k = 0; y < step.height; y++)
                for (int64_t x = 0; x < step.width; x++, k++) {
                    positions[(size_t)k * 2] = (float)((double)(x - step.hx) / across);
                    positions[(size_t)k * 2 + 1] = (float)((double)(y - step.hy) / down);
                }
            all.resize((size_t)count);
            // With the walk's cells, tanh runs on their rows only: their logits are the whole head's, and the others
            // are never read. A cell outside the map leaves the whole head to fail as before.
            bool marked = step.has_indices && coordinate_subset();
            if (marked) {
                mask.assign((size_t)count, 0);
                for (int64_t index : step.indices) {
                    if (index < 0 || index >= count) { marked = false; break; }
                    mask[(size_t)index] = 1;
                }
            }
            const long root = slot(step.root);
            if ((size_t)((step.level + 1) * count * 16) > cells->size() || step.level < 0) {
                PyErr_SetString(PyExc_IndexError, "The moving hero's level is outside the map"); throw Fail();
            }
            const float *level_cells = cells->data() + (size_t)(step.level * count * 16);
            if (marked ? fast.coordinate_chosen(fast.net, state, root, level_cells, positions.data(), (long)count, mask.data(), all.data())
                       : fast.coordinate(fast.net, state, root, level_cells, positions.data(), (long)count, all.data())) {
                PyErr_SetString(PyExc_MemoryError, "No memory for the coordinate head"); throw Fail();
            }
            if (marked && coordinate_check()) {
                whole.resize((size_t)count);
                if (fast.coordinate(fast.net, state, root, level_cells, positions.data(), (long)count, whole.data())) {
                    PyErr_SetString(PyExc_MemoryError, "No memory for the coordinate head"); throw Fail();
                }
                for (int64_t index : step.indices)
                    if (std::memcmp(&all[(size_t)index], &whole[(size_t)index], sizeof(float))) {
                        PyErr_SetString(PyExc_RuntimeError, "Coordinate check: a chosen cell's logit differs from the whole head's");
                        throw Fail();
                    }
            }
            if (step.has_indices) {
                logits.resize(step.indices.size());
                for (size_t i = 0; i < step.indices.size(); i++) logits[i] = all.at((size_t)step.indices[i]);
            } else {
                logits = all;
            }
        }
        const int64_t n = (int64_t)logits.size();
        log_probs.resize((size_t)n); probabilities.resize((size_t)n);
        exact_log_softmax(logits.data(), n, log_probs.data());
        int selected = hint;
        if (selected < 0) {
            exact_exp(log_probs.data(), n, probabilities.data());
            if (n == 0 || std::isnan(probabilities[0])) {
                PyErr_SetString(PyExc_RuntimeError, "probability tensor contains either `inf`, `nan` or element < 0"); throw Fail();
            }
            int best = -1;
            float best_value = 0.f;
            for (int64_t i = 0; i < n; i++) {
                const float noise = generator.exponential();
                const float value = probabilities[(size_t)i] / noise;
                if (best < 0 || (std::isnan(value) && !std::isnan(best_value)) || (!std::isnan(best_value) && value > best_value)) { best = (int)i; best_value = value; }
            }
            selected = best;
        }
        trace.push_back(log_probs.at((size_t)selected));
        step.selected = selected;
        steps.push_back(step);
        return selected;
    }
};

struct SeatObject {
    PyObject_HEAD
    PyObject *producer;  // a Producer
    PyObject *policy;    // the FastPolicy whose net this seat computes in
    FastNet *fast;
    MT19937 *generator;
    Tracker *tracker;
    WindowMemory *memory;
    bool guarded;
    float window_weight;
    int64_t max_side;
    std::vector<float> *state;
    size_t observed;
    int32_t observation, decision_observation;
    bool held;
    long epoch;
    // the open decision
    int32_t pending_seq, pending_observation, pending_offers;
    std::vector<float> *pending_state;
    Support *pending_support;
    std::set<Key> *pending_keys;
    const std::vector<float> *pending_cells;
    std::unordered_map<int32_t, double> *values;
    std::map<int32_t, Choice> *choices;
    // the map and observation features of this epoch
    std::map<std::vector<int32_t>, MapFeatures> *maps;
    std::unordered_map<int32_t, std::tuple<long, long, const std::vector<float> *>> *features;
    Recorder *recorder;  // nullptr when the seat records nothing
};

void seat_epoch(SeatObject *self) {  // FastPolicy's arena: begin anew when nearly full; slots are valid for one epoch
    if (self->fast->used(self->fast->net) > ARENA_SLOTS - 65536) {
        Ref result(PyObject_CallMethod(self->policy, "_begin", nullptr));
    }
    Ref epoch(PyObject_GetAttrString(self->policy, "epoch"));
    const long now = PyLong_AsLong(epoch.get());
    if (self->fast->net != slot_net || now != slot_epoch) {
        slots.assign(slots.size(), -1);
        slot_net = self->fast->net;
        slot_epoch = now;
    }
    if (now != self->epoch) { self->maps->clear(); self->features->clear(); self->epoch = now; }
}

std::tuple<long, long, const std::vector<float> *> observation_features(SeatObject *self, int32_t observation) {  // FastPolicy._observation_features
    auto found = self->features->find(observation);
    if (found != self->features->end()) return found->second;
    const auto &size = items_of(field(observation, T.o_size));
    const int64_t width = num(size[0]), height = num(size[1]), levels = num(size[2]);
    if (width > self->max_side || height > self->max_side) { PyErr_SetString(PyExc_ValueError, "Map exceeds declared model configuration"); throw Fail(); }
    std::vector<int32_t> key = {field(observation, T.o_size), field(observation, T.o_tiles), field(observation, T.o_objects), -1};
    for (int32_t hero : items_of(field(observation, T.o_heroes))) key.push_back(field(hero, G.hero_position));
    key.push_back(-2);
    for (int32_t town : items_of(field(observation, T.o_towns))) key.push_back(F(town, "position"));
    auto map = self->maps->find(key);
    if (map == self->maps->end()) {
        // The features memo holds pointers to these maps' cells: both are emptied together.
        if (self->maps->size() >= 64) { self->maps->clear(); self->features->clear(); }
        const Ground &seen = ground_of(field(observation, T.o_tiles), width, height, levels);
        std::vector<float> flags = seen.rows;
        for (int32_t hero : items_of(field(observation, T.o_heroes)))
            flags[(size_t)cell_of(items_of(field(hero, G.hero_position)), width, height) * 5 + 3] += 1.f;
        for (int32_t town : items_of(field(observation, T.o_towns)))
            flags[(size_t)cell_of(items_of(F(town, "position")), width, height) * 5 + 4] += 1.f;
        const Things &things = things_of(field(observation, T.o_objects), width, height);
        MapFeatures made;
        made.cells.assign((size_t)(width * height * levels * 16), 0.f);
        self->fast->map_use(self->fast->net, (int)((Producer *)self->producer)->player);
        made.summary = self->fast->map(self->fast->net, seen.terrain.data(), seen.road.data(), flags.data(), things.attributes.data(),
                                       things.indices.data(), (long)things.indices.size(), (long)width, (long)height,
                                       (long)levels, made.cells.data());
        if (made.summary < 0) { PyErr_SetString(PyExc_MemoryError, "The arena of tree encodings is full"); throw Fail(); }
        map = self->maps->emplace(key, std::move(made)).first;
    }
    const long own = encode(self->fast->net, vobservation_tree(observation));
    if (own < 0) { PyErr_SetString(PyExc_MemoryError, "The arena of tree encodings is full"); throw Fail(); }
    if (self->features->size() >= 4096) self->features->clear();
    auto made = std::make_tuple(map->second.summary, own, &map->second.cells);
    (*self->features)[observation] = made;
    return made;
}

void seat_track(SeatObject *self, const NFrame &frame) {  // the encoder's basis after a frame
    if (frame.kind == F_DECISION) { self->held = true; self->decision_observation = frame.observation; }
    else if (frame.kind == F_RESULT || frame.kind == F_SUPERSEDED) self->held = false;
    if (frame.observation >= 0) self->observation = frame.observation;
}

void seat_frame(SeatObject *self, const std::vector<NFrame> &frames, size_t index) {  // one frame: ContextualEncoder.encode + forward_step
    const NFrame &frame = frames[index];
    const int32_t basis = self->held ? self->decision_observation : self->observation;
    const int32_t payload = vpayload(frame, basis, self->observation);
    // the guard's support and the window keys are filled in place at a decision; the seat's walk reads them there
    bool decided = false;
    if (self->guarded) decided = self->tracker->observe(frame, *self->pending_support);
    self->memory->observe(frames, (int32_t)index, *self->pending_keys);
    seat_track(self, frame);
    if (payload < 0) {  // bookkeeping: the model skips it
        if (self->recorder) self->recorder->feed(Pending{frame.seq, frame.kind, -1, frame.observation, frame.decision_seq});
        return;
    }
    seat_epoch(self);
    long summary = 0, own = 0;
    const std::vector<float> *cells = nullptr;
    if (frame.observation >= 0) std::tie(summary, own, cells) = observation_features(self, frame.observation);
    const long root = encode(self->fast->net, payload);
    if (root < 0) { PyErr_SetString(PyExc_MemoryError, "The arena of tree encodings is full"); throw Fail(); }
    float after[64];
    self->fast->step(self->fast->net, self->state->data(), after, root, summary, own);
    std::copy(after, after + 64, self->state->begin());
    if (frame.kind == F_DECISION) {
        (*self->values)[frame.seq] = (double)self->fast->value(self->fast->net, self->state->data());
        self->pending_seq = frame.seq;
        self->pending_observation = frame.observation;
        self->pending_offers = frame.offers;
        std::copy(after, after + 64, self->pending_state->begin());
        self->pending_cells = cells;
        (void)decided;
    }
    if (self->recorder) self->recorder->feed(Pending{frame.seq, frame.kind, payload, frame.observation, frame.decision_seq});
}

PyObject *Seat_new(PyTypeObject *type, PyObject *, PyObject *) {
    SeatObject *self = (SeatObject *)type->tp_alloc(type, 0);
    if (!self) return nullptr;
    live_seats++;
    self->fast = new FastNet(); self->generator = new MT19937(); self->tracker = new Tracker(); self->memory = new WindowMemory();
    self->state = new std::vector<float>(64, 0.f); self->pending_state = new std::vector<float>(64, 0.f);
    self->pending_support = new Support(); self->pending_keys = new std::set<Key>();
    self->values = new std::unordered_map<int32_t, double>(); self->choices = new std::map<int32_t, Choice>();
    self->maps = new std::map<std::vector<int32_t>, MapFeatures>();
    self->features = new std::unordered_map<int32_t, std::tuple<long, long, const std::vector<float> *>>();
    self->observation = self->decision_observation = -1; self->held = false; self->observed = 0; self->epoch = -1;
    self->pending_seq = -1; self->pending_observation = self->pending_offers = -1; self->pending_cells = nullptr;
    self->recorder = nullptr;
    return (PyObject *)self;
}

void Seat_dealloc(SeatObject *self) {
    live_seats--;
    Py_XDECREF(self->producer); Py_XDECREF(self->policy);
    delete self->fast; delete self->generator; delete self->tracker; delete self->memory; delete self->state; delete self->pending_state;
    delete self->pending_support; delete self->pending_keys; delete self->values; delete self->choices; delete self->maps; delete self->features;
    delete self->recorder;
    Py_TYPE(self)->tp_free((PyObject *)self);
}

// Seat(producer, policy, net, (used, step, value, query, logits, quantity, coordinate, map, map_use), seed,
//      the guard's settings (tracker_rules) or None, window weight, max map side)
int Seat_init(SeatObject *self, PyObject *args, PyObject *) {
    PyObject *producer, *policy, *addresses, *limits;
    unsigned long long net, seed;
    double weight;
    long long side;
    int record = 0;
    if (!PyArg_ParseTuple(args, "OOKOKOdL|p", &producer, &policy, &net, &addresses, &seed, &limits, &weight, &side, &record)) return -1;
    if (record && !self->recorder) self->recorder = new Recorder();
    if (Py_TYPE(producer) != &ProducerType) { PyErr_SetString(PyExc_TypeError, "a Producer"); return -1; }
    unsigned long long a[10];
    if (!PyArg_ParseTuple(addresses, "KKKKKKKKKK", &a[0], &a[1], &a[2], &a[3], &a[4], &a[5], &a[6], &a[7], &a[8], &a[9])) return -1;
    Py_INCREF(producer); Py_INCREF(policy);
    self->producer = producer; self->policy = policy;
    self->fast->net = (void *)(uintptr_t)net;
    self->fast->used = (UsedFn)(uintptr_t)a[0]; self->fast->step = (StepFn)(uintptr_t)a[1]; self->fast->value = (ValueFn)(uintptr_t)a[2];
    self->fast->query = (QueryFn)(uintptr_t)a[3]; self->fast->logits = (LogitsFn)(uintptr_t)a[4]; self->fast->quantity = (QuantityFn)(uintptr_t)a[5];
    self->fast->coordinate = (CoordinateFn)(uintptr_t)a[6]; self->fast->map = (MapFn)(uintptr_t)a[7];
    self->fast->map_use = (MapUseFn)(uintptr_t)a[8];
    self->fast->coordinate_chosen = (CoordinateChosenFn)(uintptr_t)a[9];
    self->generator->seed(seed);
    self->guarded = limits != Py_None;
    if (self->guarded && !tracker_rules(limits, *self->tracker)) return -1;
    self->window_weight = (float)weight;
    self->max_side = side;
    try { prepare_guard(); prepare_actions(); } catch (Fail &) { return -1; }
    return 0;
}

PyObject *Seat_observe(SeatObject *self, PyObject *args) {  // observe(stop=-1): read the frames up to ``stop``
    long long stop = -1;
    if (!PyArg_ParseTuple(args, "|L", &stop)) return nullptr;
    const std::vector<NFrame> &frames = *((Producer *)self->producer)->frames;
    const size_t end = stop < 0 ? frames.size() : std::min((size_t)stop, frames.size());
    try {
        reset_if_large();
        for (; self->observed < end; self->observed++) seat_frame(self, frames, self->observed);
    } catch (Fail &) {
        return nullptr;
    }
    Py_RETURN_NONE;
}

PyObject *Seat_observe_ahead(SeatObject *self, PyObject *) {  // read what is there, up to the seat's next decision
    const std::vector<NFrame> &frames = *((Producer *)self->producer)->frames;
    try {
        reset_if_large();
        while (self->observed < frames.size() && frames[self->observed].kind != F_DECISION) {
            seat_frame(self, frames, self->observed);
            self->observed++;
        }
    } catch (Fail &) {
        return nullptr;
    }
    Py_RETURN_NONE;
}

PyObject *Seat_act(SeatObject *self, PyObject *) {  // the action sampled for the decision observed last, its value id
    if (self->pending_seq < 0) { PyErr_SetString(PyExc_ValueError, "no decision to answer"); return nullptr; }
    auto known = self->choices->find(self->pending_seq);
    if (known != self->choices->end()) return PyLong_FromLong(known->second.action);
    try {
        Scorer scorer(*self->fast, self->pending_state->data(), self->pending_cells, self->window_weight, *self->generator);
        Walk walk(self->pending_observation, self->pending_offers, self->guarded ? self->pending_support : nullptr, self->pending_keys, scorer);
        const int32_t action = walk.run(-1);
        const float total = exact_sum(scorer.trace.data(), (int64_t)scorer.trace.size());
        (*self->choices)[self->pending_seq] = Choice{action, (double)total};
        if (self->recorder) self->recorder->recordings[self->pending_seq] = Recording{walk.trees, scorer.steps};
        return PyLong_FromLong(action);
    } catch (Fail &) {
        return nullptr;
    }
}

PyObject *Seat_results(SeatObject *self, PyObject *) {  // ({seq: (Action, log_prob)}, {seq: value})
    try {
        Ref choices(PyDict_New()), values(PyDict_New());
        for (auto &entry : *self->choices) {
            Ref key(PyLong_FromLong(entry.first));
            Ref item(Py_BuildValue("(Od)", python_value(entry.second.action), entry.second.log_prob));
            if (PyDict_SetItem(choices.get(), key.get(), item.get())) throw Fail();
        }
        for (auto &entry : *self->values) {
            Ref key(PyLong_FromLong(entry.first)), item(PyFloat_FromDouble(entry.second));
            if (PyDict_SetItem(values.get(), key.get(), item.get())) throw Fail();
        }
        return Py_BuildValue("(OO)", choices.get(), values.get());
    } catch (Fail &) {
        return nullptr;
    }
}

PyObject *Seat_get(SeatObject *self, void *which) {
    switch ((intptr_t)which) {
        case 0: return PyLong_FromSize_t(self->observed);
        case 1: return PyLong_FromSize_t(self->choices->size());
        case 2: return PyLong_FromLong(self->pending_seq);
        case 3: if (!self->guarded || !self->tracker->tour) Py_RETURN_NONE; return PyLong_FromLongLong(self->tracker->tour_steps);
    }
    Py_RETURN_NONE;
}


PyObject *Seat_finish(SeatObject *self, PyObject *arg) {  // finish(decisions): the recorded recipe as Compact's arrays, or None
    // (Seat.recorded: the frames the policy never read are encoded and recorded first)
    if (!self->recorder) Py_RETURN_NONE;
    std::vector<int32_t> decisions;
    Ref sequence(PySequence_Fast(arg, "decisions"));
    for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(sequence.get()); i++) decisions.push_back((int32_t)PyLong_AsLong(PySequence_Fast_ITEMS(sequence.get())[i]));
    if (PyErr_Occurred()) return nullptr;
    const std::vector<NFrame> &frames = *((Producer *)self->producer)->frames;
    Recorder *recorder = self->recorder;
    self->recorder = nullptr;
    std::unique_ptr<Recorder> owned(recorder);
    try {
        std::vector<Pending> rest;
        Support unread;
        for (size_t i = self->observed; i < frames.size(); i++) {
            const NFrame &frame = frames[i];
            const int32_t basis = self->held ? self->decision_observation : self->observation;
            const int32_t payload = vpayload(frame, basis, self->observation);
            // The guard follows them as the Python seat's encoder does: its count of tour steps covers them too.
            if (self->guarded) self->tracker->observe(frame, unread);
            seat_track(self, frame);
            rest.push_back(Pending{frame.seq, frame.kind, payload, frame.observation, frame.decision_seq});
        }
        if (!recorder->finish(rest, decisions)) Py_RETURN_NONE;
        return compact_arrays(*recorder, decisions);
    } catch (Fail &) {
        return nullptr;
    }
}

PyMethodDef seat_methods[] = {
    {"observe", (PyCFunction)Seat_observe, METH_VARARGS, "observe(stop=-1): read the seat's frames up to stop"},
    {"observe_ahead", (PyCFunction)Seat_observe_ahead, METH_NOARGS, "read the frames there are, up to the next decision"},
    {"act", (PyCFunction)Seat_act, METH_NOARGS, "the value id of the action sampled for the decision read last"},
    {"results", (PyCFunction)Seat_results, METH_NOARGS, "({seq: (action, log_prob)}, {seq: value})"},
    {"finish", (PyCFunction)Seat_finish, METH_O, "finish(decisions): the recorded recipe as Compact's arrays, or None"},
    {nullptr, nullptr, 0, nullptr}};

PyGetSetDef seat_getset[] = {
    {"observed", (getter)Seat_get, nullptr, "frames read", (void *)0},
    {"answered", (getter)Seat_get, nullptr, "decisions answered", (void *)1},
    {"pending", (getter)Seat_get, nullptr, "the decision read last, -1 before any", (void *)2},
    {"tour_steps", (getter)Seat_get, nullptr, "decisions read whose one permitted action was a step of the guard's tour; None without the rule", (void *)3},
    {nullptr, nullptr, nullptr, nullptr, nullptr}};

PyTypeObject SeatType = {PyVarObject_HEAD_INIT(nullptr, 0)};

// -- the producer's answers ------------------------------------------------------------------------------------

int32_t open_decision(const std::vector<NFrame> &frames, bool *answered) {  // PlayerHistory.decision and whether .action is set
    *answered = false;
    for (size_t i = frames.size(); i-- > 0;) {
        const FKind kind = frames[i].kind;
        if (kind == F_SUBMITTED) *answered = true;
        if (kind == F_RESULT || kind == F_SUPERSEDED) { *answered = false; return -1; }
        if (kind == F_DECISION) return (int32_t)i;
    }
    return -1;
}

void json_string(std::string &out, const std::string &text) {  // json.dumps of a str (ensure_ascii)
    out.push_back('"');
    for (size_t i = 0; i < text.size();) {
        const unsigned char c = (unsigned char)text[i];
        uint32_t code;
        size_t length;
        if (c < 0x80) { code = c; length = 1; }
        else if ((c >> 5) == 6) { code = ((c & 0x1f) << 6) | (text[i + 1] & 0x3f); length = 2; }
        else if ((c >> 4) == 14) { code = ((c & 0x0f) << 12) | ((text[i + 1] & 0x3f) << 6) | (text[i + 2] & 0x3f); length = 3; }
        else { code = ((c & 0x07) << 18) | ((text[i + 1] & 0x3f) << 12) | ((text[i + 2] & 0x3f) << 6) | (text[i + 3] & 0x3f); length = 4; }
        i += length;
        char buffer[16];
        switch (code) {
            case '"': out += "\\\""; continue;
            case '\\': out += "\\\\"; continue;
            case '\n': out += "\\n"; continue;
            case '\r': out += "\\r"; continue;
            case '\t': out += "\\t"; continue;
            case '\b': out += "\\b"; continue;
            case '\f': out += "\\f"; continue;
        }
        if (code < 0x20 || (code >= 0x7f && code < 0x10000)) { snprintf(buffer, sizeof buffer, "\\u%04x", code); out += buffer; }
        else if (code >= 0x10000) {
            const uint32_t v = code - 0x10000;
            snprintf(buffer, sizeof buffer, "\\u%04x\\u%04x", 0xd800 + (v >> 10), 0xdc00 + (v & 0x3ff)); out += buffer;
        } else out.push_back((char)code);
    }
    out.push_back('"');
}

void json_value(std::string &out, int32_t value) {
    const Val &item = V(value);
    if (item.kind == V_NONE) out += "null";
    else if (item.kind == V_BOOL) out += item.number ? "true" : "false";
    else if (item.kind == V_INT) out += std::to_string(item.number);
    else if (item.kind == V_STR) json_string(out, strings[(size_t)item.string]);
    else { PyErr_SetString(PyExc_ValueError, "an action field that is not a scalar"); throw Fail(); }
}

std::string answer_line(Producer *self, int32_t action) {  // the response line of an action, with its newline
    bool answered;
    const int32_t decision = open_decision(*self->frames, &answered);
    if (decision < 0 || answered || !self->has_current || !offers_permit((*self->frames)[(size_t)decision].offers, action))
        producer_failure("Action does not match the current contextual request");
    const NFrame &frame = (*self->frames)[(size_t)decision];
    std::string out = "{\"protocol_version\":" + std::to_string(self->protocol) + ",\"type\":\"context_action\",\"episode\":";
    json_string(out, *self->episode);
    out += ",\"player\":" + std::to_string(self->player) + ",\"decision_id\":" + std::to_string(self->current_id) + ",\"revision\":";
    out += frame.has_revision ? std::to_string(frame.revision) : std::string("null");
    out += ",\"action\":{";
    const bool old_schema = str(field(action, AFI.schema)) == "heroes-context-actions-v2";
    const VType &type = vtypes[(size_t)T.action];
    bool first = true;
    for (size_t i = 0; i < type.fields.size(); i++) {
        const std::string &name = type.fields[i].name;
        if (old_schema && (name == "panel" || name == "selection" || name == "count" || name == "destination")) continue;
        if (!first) out.push_back(',');
        first = false;
        json_string(out, name);
        out.push_back(':');
        json_value(out, V(action).items[i]);
    }
    out += "}}\n";
    return out;
}

PyObject *Producer_answer(Producer *self, PyObject *arg) {  // answer(action value): the response line, as bytes
    const int32_t action = (int32_t)PyLong_AsLong(arg);
    if (PyErr_Occurred()) return nullptr;
    try {
        const std::string out = answer_line(self, action);
        return PyBytes_FromStringAndSize(out.data(), (Py_ssize_t)out.size());
    } catch (Fail &) {
        return nullptr;
    }
}

void submit_action(Producer *self, int32_t action) {  // the frame of an answer sent
    bool answered;
    const int32_t decision = open_decision(*self->frames, &answered);
    if (decision < 0 || answered || !offers_permit((*self->frames)[(size_t)decision].offers, action))
        producer_failure("Action does not match the current contextual request");
    NFrame frame;
    frame.kind = F_SUBMITTED;
    frame.seq = (int32_t)self->frames->size();
    frame.day = self->frames->back().day;
    frame.decision_seq = decision;
    frame.action = action;
    self->frames->push_back(frame);
}

PyObject *Producer_submit(Producer *self, PyObject *arg) {  // submit(action value): the frame of an answer sent
    const int32_t action = (int32_t)PyLong_AsLong(arg);
    if (PyErr_Occurred()) return nullptr;
    try {
        submit_action(self, action);
    } catch (Fail &) {
        return nullptr;
    }
    Py_RETURN_NONE;
}

PyObject *Producer_open(Producer *self, PyObject *) {  // (open decision frame or -1, whether it was answered, its day)
    bool answered;
    const int32_t decision = open_decision(*self->frames, &answered);
    return Py_BuildValue("(iOi)", decision, answered ? Py_True : Py_False, decision >= 0 ? (*self->frames)[(size_t)decision].day : 0);
}

PyObject *Producer_answer_forward(PyObject *self, PyObject *arg) { return Producer_answer((Producer *)self, arg); }
PyObject *Producer_submit_forward(PyObject *self, PyObject *arg) { return Producer_submit((Producer *)self, arg); }
PyObject *Producer_open_forward(PyObject *self, PyObject *) { return Producer_open((Producer *)self, nullptr); }


PyObject *py_reset_values(PyObject *, PyObject *) {  // reset_values(): drop the values and nodes of the games so far
    // Only while no producer, seat or recorder is alive, which may name them; True when it was done.
    if (live_producers || live_seats || live_recorders) Py_RETURN_FALSE;
    clear_nodes();
    for (size_t i = base_values; i < vals.size(); i++) Py_XDECREF(vals[i].python);
    vals.resize(base_values);
    val_index.clear();
    for (size_t i = 0; i < vals.size(); i++) val_index.insert(val_hash(vals[i]), (int32_t)i);
    tree_of_value.clear();
    tile_places.clear();
    for (TextMemo &slot : observation_texts) slot = TextMemo{};
    observation_text_next = 0;
    handle_tables.clear();
    handles_by_tuple.clear();
    value_generation++;
    Py_RETURN_TRUE;
}


// == the game loop of NativeEnv with native seats: decisions answered without the interpreter ======================
// One call follows NativeEnv (env.py) through its common path: the request in hand is observed, sampled and
// answered (the answer built, every event already there folded, the answer sent only while its decision is still
// open and the game not ending), then engine lines are read and folded one at a time, a request looked for after
// each, until the next request. It returns to Python for everything else: a request past a limit, the game
// ending, an event from the environment's threads (the wake pipe), the end of a stream, an error, the engine's
// silence, and every second for progress. The lines it has not folded go back with it.

struct LoopSide { Producer *producer; SeatObject *seat; int fd; std::string buffer; size_t offset = 0; int32_t issued; int64_t actions; };  // buffer[offset:] unread

enum LoopCode { L_REQUEST = 0, L_PENDING = 1, L_ENDING = 2, L_EVENTS = 3, L_EOF = 4, L_ERROR = 5, L_SILENT = 6, L_INGEST = 7 };

bool loop_ending(LoopSide *sides) { return sides[0].producer->terminal >= 0 || sides[1].producer->terminal >= 0; }

bool seat_observe_to(SeatObject *self, size_t stop) {  // Seat.observe(stop)
    const std::vector<NFrame> &frames = *((Producer *)self->producer)->frames;
    const size_t end = std::min(stop, frames.size());
    reset_if_large();
    for (; self->observed < end; self->observed++) seat_frame(self, frames, self->observed);
    return true;
}

void seat_observe_ahead(SeatObject *self) {
    const std::vector<NFrame> &frames = *((Producer *)self->producer)->frames;
    reset_if_large();
    while (self->observed < frames.size() && frames[self->observed].kind != F_DECISION) {
        seat_frame(self, frames, self->observed);
        self->observed++;
    }
}

int32_t seat_act(SeatObject *self) {  // Seat.act
    auto known = self->choices->find(self->pending_seq);
    if (known != self->choices->end()) return known->second.action;
    Scorer scorer(*self->fast, self->pending_state->data(), self->pending_cells, self->window_weight, *self->generator);
    Walk walk(self->pending_observation, self->pending_offers, self->guarded ? self->pending_support : nullptr, self->pending_keys, scorer);
    const int32_t action = walk.run(-1);
    const float total = exact_sum(scorer.trace.data(), (int64_t)scorer.trace.size());
    (*self->choices)[self->pending_seq] = Choice{action, (double)total};
    if (self->recorder) self->recorder->recordings[self->pending_seq] = Recording{walk.trees, scorer.steps};
    return action;
}

const size_t MAX_LINE = 16u * 1024 * 1024;

// Read what a side's connection has without waiting: 0 data or nothing, 1 end of stream, 2 a read error (errno)
int loop_read(LoopSide &side) {
    char chunk[1 << 16];
    while (true) {
        const ssize_t got = ::recv(side.fd, chunk, sizeof chunk, 0);
        if (got > 0) {
            side.buffer.append(chunk, (size_t)got);
            if ((size_t)got < sizeof chunk) return 0;
            continue;
        }
        if (got == 0) return 1;
        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) return 0;
        if (errno == ECONNRESET || errno == EPIPE) return 1;  // an engine that exits with unread input resets it
        return 2;
    }
}

bool loop_send(int fd, const std::string &line) {
    size_t sent = 0;
    while (sent < line.size()) {
        const ssize_t done = ::send(fd, line.data() + sent, line.size() - sent, 0);
        if (done > 0) { sent += (size_t)done; continue; }
        if (done < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
            pollfd wait{fd, POLLOUT, 0};
            ::poll(&wait, 1, 1000);
            continue;
        }
        return false;
    }
    return true;
}

// Fold one complete line of a side; -1 none there, 0 folded, 1 a line too long, 2 the producer raised (error set)
int loop_fold_one(LoopSide &side) {
    const size_t newline = side.buffer.find('\n', side.offset);
    if (newline == std::string::npos) {
        if (side.offset) { side.buffer.erase(0, side.offset); side.offset = 0; }  // what is read stays; the rest goes
        return side.buffer.size() > MAX_LINE ? 1 : -1;
    }
    const size_t start = side.offset;
    side.offset = newline + 1;  // consumed whether or not it folds, as a queued line is
    try {
        ingest_message(side.producer, side.buffer.data() + start, (Py_ssize_t)(newline - start));
    } catch (JsonError &) {
        return 2;
    } catch (Fail &) {
        return 2;
    }
    return 0;
}

bool wake_ready(int wake) {
    pollfd probe{wake, POLLIN, 0};
    return ::poll(&probe, 1, 0) > 0 && (probe.revents & POLLIN);
}

// loop(producers, seats, fds, wake, buffers, issued, actions, max_days, max_actions, idle_seconds, player, decision)
// -> (code, player, decision, value, buffers, issued, actions, error text, ingest error or None, pending or None)
// code L_REQUEST: a request (player, decision), value 1 past the day limit, 2 past the action limit, 0 neither.
// pending: (held decision, answer line, action) when an answer was built but not sent: Python folds what stopped
// the loop and sends it or drops it as NativeEnv.step does. value names the side of an end, error or ingest error.
PyObject *py_loop(PyObject *, PyObject *args) {
    PyObject *producers, *seats, *fds, *buffers, *issued_in, *actions_in;
    int wake, player, decision;
    long long max_days, max_actions;
    double idle_seconds;
    if (!PyArg_ParseTuple(args, "OOOiOOOLLdii", &producers, &seats, &fds, &wake, &buffers, &issued_in, &actions_in, &max_days,
                          &max_actions, &idle_seconds, &player, &decision)) return nullptr;
    LoopSide sides[2];
    for (int i = 0; i < 2; i++) {
        PyObject *producer = PyTuple_GET_ITEM(producers, i), *seat = PyTuple_GET_ITEM(seats, i);
        if (Py_TYPE(producer) != &ProducerType || Py_TYPE(seat) != &SeatType) { PyErr_SetString(PyExc_TypeError, "producers and seats"); return nullptr; }
        sides[i].producer = (Producer *)producer;
        sides[i].seat = (SeatObject *)seat;
        sides[i].fd = (int)PyLong_AsLong(PyTuple_GET_ITEM(fds, i));
        PyObject *held = PyTuple_GET_ITEM(buffers, i);
        sides[i].buffer.assign(PyBytes_AS_STRING(held), (size_t)PyBytes_GET_SIZE(held));
        PyObject *issued = PyTuple_GET_ITEM(issued_in, i);
        sides[i].issued = issued == Py_None ? -1 : (int32_t)PyLong_AsLong(issued);
        sides[i].actions = PyLong_AsLongLong(PyTuple_GET_ITEM(actions_in, i));
    }
    if (PyErr_Occurred()) return nullptr;
    int code = L_REQUEST, value = 0, action = -1;
    int32_t held = -1;
    bool pending = false;
    std::string answer, error_text;
    PyObject *ingest_type = nullptr, *ingest_value = nullptr, *ingest_trace = nullptr;
    const auto started = std::chrono::steady_clock::now();
    auto since = [](std::chrono::steady_clock::time_point t) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); };
    // Fold what a side has; false when something stops the loop (code and value set)
    auto fold_all = [&](int i) {
        while (true) {
            const int folded = loop_fold_one(sides[i]);
            if (folded < 0) return true;
            if (folded == 1) { code = L_ERROR; value = i; error_text = "ValueError: Message exceeds 16 MiB"; return false; }
            if (folded == 2) { code = L_INGEST; value = i; PyErr_Fetch(&ingest_type, &ingest_value, &ingest_trace); return false; }
        }
    };
    try {
        while (true) {
            // -- the request in hand: observe, sample, answer (NativeEnv.step)
            LoopSide &side = sides[player];
            seat_observe_to(side.seat, (size_t)decision + 1);
            action = seat_act(side.seat);
            {
                Ref number(PyLong_FromLong(action));
                Ref line(Producer_answer(side.producer, number.get()));
                answer.assign(PyBytes_AS_STRING(line.get()), (size_t)PyBytes_GET_SIZE(line.get()));
            }
            held = decision;
            pending = true;
            bool stopped = false;  // every event already there is folded first; the threads' events are Python's
            // One look at both sockets and the wake: a socket with nothing to read is not read (its read would
            // return nothing), so most answers cost one call here instead of three.
            pollfd ready[3] = {{sides[0].fd, POLLIN, 0}, {sides[1].fd, POLLIN, 0}, {wake, POLLIN, 0}};
            const bool looked = ::poll(ready, 3, 0) >= 0;
            for (int i = 0; i < 2 && !stopped; i++) {
                if (!fold_all(i)) { stopped = true; break; }
                if (looked && !(ready[i].revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL))) continue;
                const int read = loop_read(sides[i]);
                if (read != 0) { code = read == 1 ? L_EOF : L_ERROR; value = i; if (read == 2) error_text = strerror(errno); stopped = true; break; }
                if (!fold_all(i)) { stopped = true; break; }
            }
            if (!stopped && (looked ? (ready[2].revents & POLLIN) != 0 : wake_ready(wake))) { code = L_EVENTS; stopped = true; }
            if (stopped) break;  // with the answer pending
            bool answered;
            const int32_t open = open_decision(*side.producer->frames, &answered);
            if (!loop_ending(sides) && open == held && !answered) {
                if (!loop_send(side.fd, answer)) { code = L_ERROR; value = player; error_text = std::string("send: ") + strerror(errno); break; }
                Ref number(PyLong_FromLong(action));
                Ref done(Producer_submit(side.producer, number.get()));
                side.actions++;
            }
            pending = false;
            // -- NativeEnv._advance: one line at a time until a request
            bool found = false, stop = false;
            auto silent_since = std::chrono::steady_clock::now();
            while (!found && !stop) {
                if (loop_ending(sides)) { code = L_ENDING; stop = true; break; }
                for (int i = 0; i < 2; i++) {
                    bool done_answer;
                    const int32_t open_now = open_decision(*sides[i].producer->frames, &done_answer);
                    if (open_now < 0 || done_answer || sides[i].issued == open_now) continue;
                    sides[i].issued = open_now;
                    const int32_t day = (*sides[i].producer->frames)[(size_t)open_now].day;
                    player = i; decision = open_now;
                    value = day > max_days ? 1 : sides[i].actions >= max_actions ? 2 : 0;
                    found = true;
                    break;
                }
                if (found) break;
                seat_observe_ahead(sides[0].seat);  // env.idle: both seats read what they have
                seat_observe_ahead(sides[1].seat);
                int folded = -1, which = -1;
                for (int i = 0; i < 2 && folded < 0; i++) { folded = loop_fold_one(sides[i]); which = i; }
                if (folded == 1) { code = L_ERROR; value = which; error_text = "ValueError: Message exceeds 16 MiB"; stop = true; break; }
                if (folded == 2) { code = L_INGEST; value = which; PyErr_Fetch(&ingest_type, &ingest_value, &ingest_trace); stop = true; break; }
                if (folded == 0) { silent_since = std::chrono::steady_clock::now(); continue; }
                // the wake is polled with the sockets below, and looked at before them: a ready wake stops the loop
                double limit = 1.0;
                if (idle_seconds > 0) limit = std::min(limit, idle_seconds - since(silent_since));
                if (idle_seconds > 0 && limit <= 0) { code = wake_ready(wake) ? L_EVENTS : L_SILENT; stop = true; break; }
                pollfd waits[3] = {{sides[0].fd, POLLIN, 0}, {sides[1].fd, POLLIN, 0}, {wake, POLLIN, 0}};
                Py_BEGIN_ALLOW_THREADS
                ::poll(waits, 3, (int)(limit * 1000) + 1);
                Py_END_ALLOW_THREADS
                if (waits[2].revents & POLLIN) { code = L_EVENTS; stop = true; break; }
                for (int i = 0; i < 2 && !stop; i++) {
                    if (!(waits[i].revents & (POLLIN | POLLHUP | POLLERR))) continue;
                    const int read = loop_read(sides[i]);
                    if (read != 0) { code = read == 1 ? L_EOF : L_ERROR; value = i; if (read == 2) error_text = strerror(errno); stop = true; }
                }
            }
            if (stop) break;
            code = L_REQUEST;
            if (value != 0 || since(started) >= 1.0) break;  // past a limit, or time for progress
        }
    } catch (Fail &) {
        Py_XDECREF(ingest_type); Py_XDECREF(ingest_value); Py_XDECREF(ingest_trace);
        return nullptr;
    }
    Py_XDECREF(ingest_type); Py_XDECREF(ingest_trace);
    PyObject *error = ingest_value ? ingest_value : (Py_INCREF(Py_None), Py_None);
    PyObject *waiting = pending ? Py_BuildValue("(iy#i)", held, answer.data(), (Py_ssize_t)answer.size(), action) : (Py_INCREF(Py_None), Py_None);
    PyObject *issued0 = sides[0].issued < 0 ? (Py_INCREF(Py_None), Py_None) : PyLong_FromLong(sides[0].issued);
    PyObject *issued1 = sides[1].issued < 0 ? (Py_INCREF(Py_None), Py_None) : PyLong_FromLong(sides[1].issued);
    return Py_BuildValue("(iiii(y#y#)(NN)(LL)sNN)", code, player, code == L_REQUEST ? decision : -1, value,
                         sides[0].buffer.data() + sides[0].offset, (Py_ssize_t)(sides[0].buffer.size() - sides[0].offset),
                         sides[1].buffer.data() + sides[1].offset, (Py_ssize_t)(sides[1].buffer.size() - sides[1].offset),
                         issued0, issued1, (long long)sides[0].actions, (long long)sides[1].actions, error_text.c_str(), error, waiting);
}

// == a game whose engine runs in this process (HostedEnv in env.py) ==============================================
// The engine's plugin is told, in place of a socket, a table of two functions for each seat (CallbackPolicy,
// engine/ExplorerRL/SocketPolicyTransport.cpp). ``deliver`` is given each message as the line the socket would
// carry; ``decide`` is asked for the answer to the open decision. They run on the engine's own threads under the
// interpreter's lock, which is also what keeps the two seats' shared tables apart. Between them they do what
// py_loop and NativeEnv do, in the same order: a message is folded as it comes; a decision past a limit is
// observed, the engine's report on every action it was sent is waited for (NativeEnv._settle), and the game is
// over at that limit unless it failed or began to end meanwhile; any other decision is observed, sampled, answered
// and submitted. No decision is answered once either seat has its terminal. The thread that started the game
// waits in Hosted.wait with the lock released, as it would wait on the sockets.

struct HeroesPolicyCallbacks {  // the table SocketPolicyTransport.h declares
    uint64_t magic;
    void *context;
    int (*deliver)(void *context, const char *data, size_t size);
    int (*decide)(void *context, char *answer, size_t capacity, size_t *size, int (*hold)(void *holder, int wait), void *holder);
    int (*deliver_typed)(void *context, const char *data, size_t size, const HeroesTypedSource *source);  // HEROES03
};
const uint64_t HEROES_POLICY_CALLBACKS_MAGIC = 0x4845524f45533034ULL;  // "HEROES04": deliver_typed, and typed window rows

inline int64_t steady_ns() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct HostedShared {  // read without the interpreter's lock; the engine's thread keeps it alive
    std::mutex mutex;
    std::condition_variable over_changed, settle_changed;
    std::atomic<uint64_t> overs{0};     // ends so far: a limit, a failure, the engine's exit
    std::atomic<uint64_t> messages{0};  // messages folded
    std::atomic<int64_t> activity{0};   // steady_ns at the end of the engine's latest call
    std::atomic<int> calls{0};          // calls of the engine in progress
    std::atomic<int> arriving{0};       // messages the engine has handed over that are not folded yet
    std::condition_variable arrived;    // with mutex: arriving fell
    std::atomic<bool> exited{false};
    std::atomic<int> exit_code{0};
};

enum HostedEnd { H_RUNNING = 0, H_LIMIT = 1, H_EXITED = 2, H_INGEST = 3, H_SEAT = 4 };

struct HostedObject;
struct HostedSide {
    HostedObject *game; int index; Producer *producer; SeatObject *seat; int64_t actions; HeroesPolicyCallbacks table;
    int32_t found, handled;  // the decision that is this side's request, and the last one decide took up; -1 none
};

struct HostedObject {
    PyObject_HEAD
    PyObject *producers, *seats;  // kept alive
    HostedSide sides[2];
    long long max_days, max_actions;
    double settle_seconds;
    bool over;      // nothing more is folded or answered
    bool settling;  // a decision past a limit waits for the engine's reports
    bool started;   // an engine's threads hold the sides: the object is never freed
    int limit, limit_side;    // 1 the day limit, 2 the action limit; 0 none
    int failed, failed_side;  // H_INGEST or H_SEAT; 0 none
    PyObject *error;          // the failure's exception
    std::shared_ptr<HostedShared> *shared;
};

PyTypeObject HostedType = {PyVarObject_HEAD_INIT(nullptr, 0)};

bool hosted_ending(const HostedObject &game) { return game.sides[0].producer->terminal >= 0 || game.sides[1].producer->terminal >= 0; }

bool hosted_outstanding(const HostedObject &game) {  // an action sent whose result has not come (NativeEnv._settle)
    for (const HostedSide &side : game.sides) {
        bool answered;
        open_decision(*side.producer->frames, &answered);
        if (answered) return true;
    }
    return false;
}

void hosted_over(HostedObject &game) {
    HostedShared &shared = **game.shared;
    game.over = true;
    shared.overs.fetch_add(1);
    { std::lock_guard<std::mutex> lock(shared.mutex); }
    shared.over_changed.notify_all();
    shared.settle_changed.notify_all();
}

void hosted_fail(HostedObject &game, int kind, int side) {  // the Python error that is set becomes the game's failure, if its first
    PyObject *type = nullptr, *value = nullptr, *trace = nullptr;
    PyErr_Fetch(&type, &value, &trace);
    PyErr_NormalizeException(&type, &value, &trace);
    if (!game.failed && value) {
        if (trace) PyException_SetTraceback(value, trace);
        game.failed = kind;
        game.failed_side = side;
        game.error = value;
        value = nullptr;
    }
    Py_XDECREF(type); Py_XDECREF(value); Py_XDECREF(trace);
    hosted_over(game);
}

// With the interpreter's lock. 0: folded; 1: nothing more is taken.
int hosted_deliver(HostedSide &side, const char *data, size_t size) {
    HostedObject &game = *side.game;
    if (game.over) return 1;
    if (size > MAX_LINE) {  // what the socket's reader refuses
        PyErr_SetString(PyExc_ValueError, "Message exceeds 16 MiB");
        hosted_fail(game, H_INGEST, side.index);
        return 1;
    }
    try {
        ingest_message(side.producer, data, (Py_ssize_t)size);
    } catch (JsonError &) {
        hosted_fail(game, H_INGEST, side.index);
        return 1;
    } catch (Fail &) {
        hosted_fail(game, H_INGEST, side.index);
        return 1;
    }
    // A decision is a request once its message is folded while the game is not ending: the socket loop looks for
    // requests only then (py_loop's advance), and a decision that comes later is asked of no seat.
    if (!hosted_ending(game)) {
        bool answered;
        const int32_t open = open_decision(*side.producer->frames, &answered);
        if (open >= 0 && !answered && open != side.handled) side.found = open;
    }
    HostedShared &shared = **game.shared;
    shared.messages.fetch_add(1);
    if (game.settling) {
        { std::lock_guard<std::mutex> lock(shared.mutex); }
        shared.settle_changed.notify_all();
    }
    return 0;
}

// With the interpreter's lock. 0: answered, the line without its newline in ``answer``; 1: no answer comes.
int hosted_decide(HostedSide &side, std::string &answer, int (*hold)(void *holder, int wait), void *holder) {
    HostedObject &game = *side.game;
    HostedShared &shared = **game.shared;
    // Over; or the other seat's decision met a limit and waits for the engine's reports, during which the
    // environment answers nothing: whichever way that wait ends, this decision gets no answer.
    if (game.over || game.settling) return 1;
    try {
        // The request is the decision whose message was folded before the game began to end (hosted_deliver). The
        // socket loop observes and samples such a request even when a terminal has come behind it, and sends its
        // answer only if none has; a decision that came once the game was ending is no request.
        const int32_t open = side.found;
        if (open < 0 || open == side.handled) {
            if (hosted_ending(game)) return 1;  // the engine is ending the game: nothing more is answered
            PyErr_SetString(PyExc_ValueError, "An answer is awaited without an open decision");
            hosted_fail(game, H_INGEST, side.index);
            return 1;
        }
        side.handled = open;
        const int32_t day = (*side.producer->frames)[(size_t)open].day;
        const int past = day > game.max_days ? 1 : side.actions >= game.max_actions ? 2 : 0;
        seat_observe_to(side.seat, (size_t)open + 1);
        if (past) {
            const auto deadline = std::chrono::steady_clock::now()
                + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(game.settle_seconds));
            game.settling = true;
            while (!game.over && !hosted_ending(game) && !shared.exited.load() && hosted_outstanding(game)) {
                const uint64_t seen = shared.messages.load();
                bool changed;
                PyThreadState *saved = PyEval_SaveThread();
                {
                    std::unique_lock<std::mutex> lock(shared.mutex);
                    changed = shared.settle_changed.wait_until(lock, deadline, [&] {
                        return shared.messages.load() != seen || shared.overs.load() != 0 || shared.exited.load(); });
                }
                PyEval_RestoreThread(saved);
                if (!changed) break;  // the engine stayed silent: stopped as it is
            }
            game.settling = false;
            if (!game.over && !hosted_ending(game) && !shared.exited.load()) {
                game.limit = past;
                game.limit_side = side.index;
                hosted_over(game);
            }
            return 1;  // a game that ended on its own meanwhile keeps its real result
        }
        const int32_t action = seat_act(side.seat);
        // The engine says when the answer may be given: when nothing a seat asked of the server is still being done,
        // or the game has ended. An answer over a socket took that long to come; the one made here would come
        // before the end of the game that the question follows, and the game's last record would be another.
        // Asked first without waiting: nearly every answer may go at once, with the interpreter's lock kept.
        if (hold && hold(holder, 0)) {
            PyThreadState *saved = PyEval_SaveThread();
            hold(holder, 1);
            PyEval_RestoreThread(saved);
        }
        // What the engine handed over while this answer was made is folded before the answer goes, as the socket
        // loop folds what has arrived before it sends (py_loop): a terminal among it holds the answer back.
        if (shared.arriving.load() > 0) {
            PyThreadState *saved = PyEval_SaveThread();
            {
                std::unique_lock<std::mutex> lock(shared.mutex);
                shared.arrived.wait(lock, [&shared] { return shared.arriving.load() == 0; });
            }
            PyEval_RestoreThread(saved);
        }
        // NativeEnv.step sends an answer only while its decision is still open and the game is not ending.
        bool answered;
        if (game.over || game.settling || hosted_ending(game)) return 1;
        if (open_decision(*side.producer->frames, &answered) != open || answered) return 1;
        answer = answer_line(side.producer, action);
        answer.pop_back();  // the newline
        submit_action(side.producer, action);
        side.actions++;
        return 0;
    } catch (Fail &) {
        hosted_fail(game, H_SEAT, side.index);
        return 1;
    }
}

thread_local PyThreadState *engine_thread = nullptr;  // this engine thread's interpreter state, kept for its life

struct EngineCall {  // the interpreter's lock for one call of an engine thread
    HostedShared &shared;
    explicit EngineCall(HostedShared &shared) : shared(shared) {
        shared.calls.fetch_add(1);
        if (engine_thread) PyEval_RestoreThread(engine_thread);
        else { PyGILState_Ensure(); engine_thread = PyThreadState_Get(); }
    }
    ~EngineCall() {
        shared.activity.store(steady_ns());
        shared.calls.fetch_sub(1);
        PyEval_SaveThread();
    }
};

int hosted_deliver_callback(void *context, const char *data, size_t size) {
    HostedSide &side = *(HostedSide *)context;
    HostedShared &shared = **side.game->shared;
    shared.arriving.fetch_add(1);  // before the interpreter's lock: an answer in the making waits for this message
    int code;
    {
        EngineCall call(shared);
        code = hosted_deliver(side, data, size);
        { std::lock_guard<std::mutex> lock(shared.mutex); shared.arriving.fetch_sub(1); }
    }
    shared.arrived.notify_all();
    return code;
}

// A message that may name typed parts: the source answers for them while the message is folded, on this thread.
int hosted_deliver_typed_callback(void *context, const char *data, size_t size, const HeroesTypedSource *source) {
    struct Scope {
        explicit Scope(const HeroesTypedSource *source) { typed_source = source; }
        ~Scope() { typed_source = nullptr; }
    } scope(source);
    return hosted_deliver_callback(context, data, size);
}

int hosted_decide_callback(void *context, char *answer, size_t capacity, size_t *size, int (*hold)(void *holder, int wait), void *holder) {
    HostedSide &side = *(HostedSide *)context;
    EngineCall call(**side.game->shared);
    std::string line;
    if (hosted_decide(side, line, hold, holder)) return 1;
    if (line.size() > capacity) {
        PyErr_SetString(PyExc_ValueError, "An answer longer than the engine reads");
        hosted_fail(*side.game, H_SEAT, side.index);
        return 1;
    }
    memcpy(answer, line.data(), line.size());
    *size = line.size();
    return 0;
}

int Hosted_init(HostedObject *self, PyObject *args, PyObject *) {  // Hosted(producers, seats, max_days, max_actions, settle_seconds)
    PyObject *producers, *seats;
    long long max_days, max_actions;
    double settle_seconds;
    if (!PyArg_ParseTuple(args, "O!O!LLd", &PyTuple_Type, &producers, &PyTuple_Type, &seats, &max_days, &max_actions, &settle_seconds)) return -1;
    if (self->shared) { PyErr_SetString(PyExc_ValueError, "a hosted game is made once"); return -1; }
    if (PyTuple_GET_SIZE(producers) != 2 || PyTuple_GET_SIZE(seats) != 2) { PyErr_SetString(PyExc_ValueError, "two producers and two seats"); return -1; }
    for (int i = 0; i < 2; i++) {
        PyObject *producer = PyTuple_GET_ITEM(producers, i), *seat = PyTuple_GET_ITEM(seats, i);
        if (Py_TYPE(producer) != &ProducerType || Py_TYPE(seat) != &SeatType || ((SeatObject *)seat)->producer != producer) {
            PyErr_SetString(PyExc_TypeError, "producers and their seats");
            return -1;
        }
        self->sides[i] = HostedSide{self, i, (Producer *)producer, (SeatObject *)seat, 0,
                                    HeroesPolicyCallbacks{HEROES_POLICY_CALLBACKS_MAGIC, &self->sides[i], hosted_deliver_callback, hosted_decide_callback,
                                                          hosted_deliver_typed_callback},
                                    -1, -1};
    }
    Py_INCREF(producers); Py_INCREF(seats);
    self->producers = producers; self->seats = seats;
    self->max_days = max_days; self->max_actions = max_actions; self->settle_seconds = settle_seconds;
    self->shared = new std::shared_ptr<HostedShared>(std::make_shared<HostedShared>());
    (*self->shared)->activity.store(steady_ns());
    return 0;
}

void Hosted_dealloc(HostedObject *self) {
    Py_XDECREF(self->producers); Py_XDECREF(self->seats); Py_XDECREF(self->error);
    delete self->shared;
    Py_TYPE(self)->tp_free((PyObject *)self);
}

PyObject *Hosted_table(HostedObject *self, PyObject *arg) {  // table(player): the address of the seat's functions, for the engine
    const long player = PyLong_AsLong(arg);
    if (PyErr_Occurred()) return nullptr;
    if (player < 0 || player > 1) { PyErr_SetString(PyExc_ValueError, "player 0 or 1"); return nullptr; }
    return PyLong_FromVoidPtr(&self->sides[player].table);
}

struct EngineStart { int (*entry)(int, char **); std::vector<std::string> arguments; std::shared_ptr<HostedShared> shared; };

void *engine_main(void *given) {
    std::unique_ptr<EngineStart> start((EngineStart *)given);
    std::vector<char *> argv;
    for (std::string &argument : start->arguments) argv.push_back(argument.data());
    argv.push_back(nullptr);
    int code;
    try { code = start->entry((int)start->arguments.size(), argv.data()); } catch (...) { code = 70; }
    std::cout.flush(); std::cerr.flush(); std::clog.flush();  // what the program's exit would have written
    fflush(nullptr);
    HostedShared &shared = *start->shared;
    shared.exit_code.store(code);
    shared.exited.store(true);
    shared.overs.fetch_add(1);
    { std::lock_guard<std::mutex> lock(shared.mutex); }
    shared.over_changed.notify_all();
    shared.settle_changed.notify_all();
    return nullptr;
}

// host_preload(library): load the engine's library now. An actor that copies itself for each game (heroes.train)
// loads it once, before the first copy: every copy then has the library and what it brings with it as loaded
// images, and the engine's main finds them without loading anything in a process that was copied.
PyObject *py_host_preload(PyObject *, PyObject *arg) {
    const char *path = PyUnicode_AsUTF8(arg);
    if (!path) return nullptr;
    if (!dlopen(path, RTLD_NOW | RTLD_LOCAL)) { PyErr_Format(PyExc_OSError, "%s", dlerror()); return nullptr; }
    Py_RETURN_NONE;
}

// host_prepare(library, arguments) -> status: the engine's start-up up to the end of its library's loading, once in
// this process, on this thread (heroes_vcmi_prepare); every copy made afterwards starts its game's main with the
// library loaded. 0 when it is loaded. The caller gives the environment and output a game's engine is given.
PyObject *py_host_prepare(PyObject *, PyObject *args) {
    const char *path;
    PyObject *list;
    if (!PyArg_ParseTuple(args, "sO", &path, &list)) return nullptr;
    std::vector<std::string> arguments;
    PyObject *sequence = PySequence_Fast(list, "arguments");
    if (!sequence) return nullptr;
    for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(sequence); i++) {
        const char *text = PyUnicode_AsUTF8(PySequence_Fast_GET_ITEM(sequence, i));
        if (!text) { Py_DECREF(sequence); return nullptr; }
        arguments.push_back(text);
    }
    Py_DECREF(sequence);
    void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!handle) { PyErr_Format(PyExc_OSError, "%s", dlerror()); return nullptr; }
    auto entry = (int (*)(int, char **))dlsym(handle, "heroes_vcmi_prepare");
    if (!entry) { PyErr_Format(PyExc_OSError, "%s has no heroes_vcmi_prepare", path); return nullptr; }
    std::vector<char *> argv;
    for (std::string &argument : arguments) argv.push_back(argument.data());
    argv.push_back(nullptr);
    int code;
    Py_BEGIN_ALLOW_THREADS
    try { code = entry((int)arguments.size(), argv.data()); } catch (...) { code = 70; }
    std::cout.flush(); std::cerr.flush(); std::clog.flush();
    fflush(nullptr);
    Py_END_ALLOW_THREADS
    return PyLong_FromLong(code);
}

PyObject *Hosted_start(HostedObject *self, PyObject *args) {  // start(library, arguments): the engine's main, on a thread of its own
    const char *path;
    PyObject *list;
    if (!PyArg_ParseTuple(args, "sO", &path, &list)) return nullptr;
    if (self->started) { PyErr_SetString(PyExc_ValueError, "the engine was started"); return nullptr; }
    auto start = std::make_unique<EngineStart>();
    PyObject *sequence = PySequence_Fast(list, "arguments");
    if (!sequence) return nullptr;
    for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(sequence); i++) {
        const char *text = PyUnicode_AsUTF8(PySequence_Fast_GET_ITEM(sequence, i));
        if (!text) { Py_DECREF(sequence); return nullptr; }
        start->arguments.push_back(text);
    }
    Py_DECREF(sequence);
    void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!handle) { PyErr_Format(PyExc_OSError, "%s", dlerror()); return nullptr; }
    start->entry = (int (*)(int, char **))dlsym(handle, "heroes_vcmi_main");
    if (!start->entry) { PyErr_Format(PyExc_OSError, "%s has no heroes_vcmi_main", path); return nullptr; }
    start->shared = *self->shared;
    // The program's main thread has 8 MB of stack; a thread's default here is 512 KB.
    pthread_attr_t attributes;
    pthread_attr_init(&attributes);
    pthread_attr_setstacksize(&attributes, 8u << 20);
    pthread_attr_setdetachstate(&attributes, PTHREAD_CREATE_DETACHED);
    pthread_t thread;
    const int failed = pthread_create(&thread, &attributes, engine_main, start.get());
    pthread_attr_destroy(&attributes);
    if (failed) { PyErr_Format(PyExc_OSError, "pthread_create: %s", strerror(failed)); return nullptr; }
    start.release();
    self->started = true;
    Py_INCREF(self);  // the engine's threads hold its sides for as long as the process lives
    Py_RETURN_NONE;
}

// wait(seconds) -> (code, side, value, error or None, seconds the engine has been silent)
// code 0: still running after ``seconds``; 1: over at a limit (value 1 the day limit, 2 the action limit); 2: the
// engine's main returned (value its status); 3: a message could not be folded (error; side); 4: a seat failed (error).
PyObject *Hosted_wait(HostedObject *self, PyObject *args) {
    double seconds;
    if (!PyArg_ParseTuple(args, "d", &seconds)) return nullptr;
    HostedShared &shared = **self->shared;
    const auto deadline = std::chrono::steady_clock::now()
        + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(seconds));
    int code = H_RUNNING, side = -1, value = 0;
    while (true) {
        if (self->failed) { code = self->failed; side = self->failed_side; break; }
        if (self->limit) { code = H_LIMIT; side = self->limit_side; value = self->limit; break; }
        if (shared.exited.load()) { code = H_EXITED; value = shared.exit_code.load(); self->over = true; break; }
        if (std::chrono::steady_clock::now() >= deadline) break;
        const uint64_t seen = shared.overs.load();
        Py_BEGIN_ALLOW_THREADS
        {
            std::unique_lock<std::mutex> lock(shared.mutex);
            shared.over_changed.wait_until(lock, deadline, [&] { return shared.overs.load() != seen; });
        }
        Py_END_ALLOW_THREADS
    }
    const double silent = shared.calls.load() > 0 ? 0.0 : (double)(steady_ns() - shared.activity.load()) / 1e9;
    PyObject *error = code == H_INGEST || code == H_SEAT ? self->error : Py_None;
    return Py_BuildValue("(iiiOd)", code, side, value, error ? error : Py_None, silent);
}

PyObject *Hosted_deliver(HostedObject *self, PyObject *args) {  // deliver(player, line): as the engine's thread does (tests)
    int player;
    Py_buffer line;
    if (!PyArg_ParseTuple(args, "iy*", &player, &line)) return nullptr;
    if (player < 0 || player > 1) { PyBuffer_Release(&line); PyErr_SetString(PyExc_ValueError, "player 0 or 1"); return nullptr; }
    const int code = hosted_deliver(self->sides[player], (const char *)line.buf, (size_t)line.len);
    PyBuffer_Release(&line);
    (*self->shared)->activity.store(steady_ns());
    return PyLong_FromLong(code);
}

PyObject *Hosted_decide(HostedObject *self, PyObject *arg) {  // decide(player): the answer line, or None when none comes (tests)
    const long player = PyLong_AsLong(arg);
    if (PyErr_Occurred()) return nullptr;
    if (player < 0 || player > 1) { PyErr_SetString(PyExc_ValueError, "player 0 or 1"); return nullptr; }
    std::string line;
    const int code = hosted_decide(self->sides[player], line, nullptr, nullptr);  // no engine: nothing to hold for
    (*self->shared)->activity.store(steady_ns());
    if (code) Py_RETURN_NONE;
    return PyBytes_FromStringAndSize(line.data(), (Py_ssize_t)line.size());
}

PyObject *Hosted_exited(HostedObject *self, PyObject *arg) {  // exited(status): the engine ended with it (tests)
    const long status = PyLong_AsLong(arg);
    if (PyErr_Occurred()) return nullptr;
    HostedShared &shared = **self->shared;
    shared.exit_code.store((int)status);
    shared.exited.store(true);
    shared.overs.fetch_add(1);
    { std::lock_guard<std::mutex> lock(shared.mutex); }
    shared.over_changed.notify_all();
    shared.settle_changed.notify_all();
    Py_RETURN_NONE;
}

PyObject *Hosted_get(HostedObject *self, void *which) {
    switch ((intptr_t)which) {
        case 0: return Py_BuildValue("(LL)", (long long)self->sides[0].actions, (long long)self->sides[1].actions);
        case 1: return PyBool_FromLong(self->over);
    }
    Py_RETURN_NONE;
}

PyMethodDef hosted_methods[] = {
    {"table", (PyCFunction)Hosted_table, METH_O, "table(player): the address of the seat's functions, for the engine"},
    {"start", (PyCFunction)Hosted_start, METH_VARARGS, "start(library, arguments): run the engine's main on a thread of its own"},
    {"wait", (PyCFunction)Hosted_wait, METH_VARARGS, "wait(seconds): (code, side, value, error, silent seconds)"},
    {"deliver", (PyCFunction)Hosted_deliver, METH_VARARGS, "deliver(player, line): fold a message as the engine's thread does (tests)"},
    {"decide", (PyCFunction)Hosted_decide, METH_O, "decide(player): the answer line or None, as the engine's thread asks (tests)"},
    {"exited", (PyCFunction)Hosted_exited, METH_O, "exited(status): the engine ended (tests)"},
    {nullptr, nullptr, 0, nullptr}};

PyGetSetDef hosted_getset[] = {
    {"actions", (getter)Hosted_get, nullptr, "answers given, by seat", (void *)0},
    {"over", (getter)Hosted_get, nullptr, "whether nothing more is folded or answered", (void *)1},
    {nullptr, nullptr, nullptr, nullptr, nullptr}};

PyMethodDef methods[] = {
    {"configure", py_configure, METH_VARARGS, "configure(policy, contract, fn_text, fn_number, fn_node)"},
    {"observation_tree", py_observation_tree, METH_O, "policy.observation_semantics, from the native DAG"},
    {"semantic_tree", py_semantic_tree, METH_O, "policy._semantic, from the native DAG"},
    {"observation_slot", (PyCFunction)(void (*)(void))py_observation_slot, METH_FASTCALL,
     "observation_slot(net, epoch, observation): the arena slot of the observation's tree"},
    {"stats", py_stats, METH_NOARGS, "sizes of the native tables"},
    {"configure_values", py_configure_values, METH_VARARGS, "configure_values(types, specs, missing): the contract schema"},
    {"decode", py_decode, METH_VARARGS, "decode(bytes, type name): the value id of one JSON document"},
    {"python_value", py_python_value, METH_O, "python_value(id): the contract object a value stands for"},
    {"set_native_failure", py_set_native_failure, METH_O, "the exception an engine error message raises"},
    {"value_tree", py_value_tree, METH_VARARGS, "value_tree(value, observation=0): the semantic tree of a value"},
    {"payloads", py_payloads, METH_O, "payloads(producer): each frame's payload tree (tests)"},
    {"window_memories", py_window_memories, METH_O, "window_memories(producer): WindowMemory keys at each decision (tests)"},
    {"configure_math", py_configure_math, METH_VARARGS, "configure_math(Sleef_expf4_u10, Sleef_logf4_u10)"},
    {"exact", py_exact, METH_VARARGS, "exact(what, float32 bytes[, seed, draws]): torch's arithmetic, emulated (tests)"},
    {"repeated_empty_opens", py_repeated_empty_opens, METH_O, "window_repeats.repeated_empty_opens of a producer's frames"},
    {"sample_frames", py_sample_frames, METH_O, "the frames actor.learner_samples reads, as (kind, seq, decision_seq, reason)"},
    {"decision_days", py_decision_days, METH_O, "decision_days(producer): {decision frame: its game day}"},
    {"event_log", py_event_log, METH_O, "event_log(producer): ([(day, event or action, town panel)], first day an opponent's town was seen or -1, [days a seen enemy town was first shown as own])"},
    {"army_log", py_army_log, METH_O, "army_log(producer): [[day, army action, the window it was chosen in, accepted or None, status or None]]"},
    {"reset_values", py_reset_values, METH_NOARGS, "drop the values and nodes of the games so far, when nothing holds them"},
    {"loop", py_loop, METH_VARARGS, "the game loop of NativeEnv with native seats (see env.py)"},
    {"walk_times", py_walk_times, METH_O, "walk_times(producer): seconds following frames and walking (tests)"},
    {"walks", py_walks, METH_VARARGS, "walks(producer, guarded): the walk of each answered decision (tests)"},
    {"guard_supports", py_guard_supports, METH_VARARGS, "guard_supports(producer, the guard's settings...): GuardSupport fields (tests)"},
    {"guard_checks", py_guard_checks, METH_VARARGS, "guard_checks(producer, settings, candidates): supports, permits and movement coordinates (tests)"},
    {"host_preload", py_host_preload, METH_O, "host_preload(library): load the engine's library for hosted games"},
    {"host_prepare", py_host_prepare, METH_VARARGS, "host_prepare(library, arguments): start the engine's library once for hosted games"},
    {nullptr, nullptr, 0, nullptr}};

PyModuleDef module = {PyModuleDef_HEAD_INIT, "heroes_native", nullptr, -1, methods};

}  // namespace

PyMODINIT_FUNC PyInit_heroes_native(void) {
    ProducerType.tp_name = "heroes_native.Producer";
    ProducerType.tp_basicsize = sizeof(Producer);
    ProducerType.tp_flags = Py_TPFLAGS_DEFAULT;
    ProducerType.tp_new = PyType_GenericNew;
    ProducerType.tp_init = (initproc)Producer_init;
    ProducerType.tp_dealloc = (destructor)Producer_dealloc;
    ProducerType.tp_methods = Producer_methods;
    ProducerType.tp_getset = Producer_getset;
    if (PyType_Ready(&ProducerType) < 0) return nullptr;
    PyObject *made = PyModule_Create(&module);
    if (!made) return nullptr;
    Py_INCREF(&ProducerType);
    if (PyModule_AddObject(made, "Producer", (PyObject *)&ProducerType) < 0) return nullptr;
    SeatType.tp_name = "heroes_native.Seat";
    SeatType.tp_basicsize = sizeof(SeatObject);
    SeatType.tp_flags = Py_TPFLAGS_DEFAULT;
    SeatType.tp_new = Seat_new;
    SeatType.tp_init = (initproc)Seat_init;
    SeatType.tp_dealloc = (destructor)Seat_dealloc;
    SeatType.tp_methods = seat_methods;
    SeatType.tp_getset = seat_getset;
    if (PyType_Ready(&SeatType) < 0) return nullptr;
    Py_INCREF(&SeatType);
    if (PyModule_AddObject(made, "Seat", (PyObject *)&SeatType) < 0) return nullptr;
    HostedType.tp_name = "heroes_native.Hosted";
    HostedType.tp_basicsize = sizeof(HostedObject);
    HostedType.tp_flags = Py_TPFLAGS_DEFAULT;
    HostedType.tp_new = PyType_GenericNew;
    HostedType.tp_init = (initproc)Hosted_init;
    HostedType.tp_dealloc = (destructor)Hosted_dealloc;
    HostedType.tp_methods = hosted_methods;
    HostedType.tp_getset = hosted_getset;
    if (PyType_Ready(&HostedType) < 0) return nullptr;
    Py_INCREF(&HostedType);
    if (PyModule_AddObject(made, "Hosted", (PyObject *)&HostedType) < 0) return nullptr;
    return made;
}
