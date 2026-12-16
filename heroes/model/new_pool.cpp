// C++ allocation of an actor and its games from per-thread lists of blocks of 24 sizes (16 to 1,024 bytes), when
// HEROES_ALLOCATOR=pool asks for it (heroes.model.allocator, macOS only); larger and over-aligned requests, and
// pointers this pool never gave, go to TBB's scalable allocator as with HEROES_ALLOCATOR=tbb. A game copy allocates
// and frees small blocks millions of times and exits when it ends, so the blocks come from one reserved stretch of
// addresses that is never returned: a page of 64 KiB holds blocks of one size, the page's size is found from the
// address, and a block is taken from and given back to the calling thread's list. A thread's list that grows past
// its limit gives half to a shared list of that size, which a thread with an empty list takes from first. Inserted
// after TBB's proxy: dyld's interposing replaces every other image's calls of the operator new/delete family.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <new>
#include <pthread.h>
#include <sys/mman.h>

extern "C" void *scalable_malloc(size_t);
extern "C" void scalable_free(void *);
extern "C" void *scalable_aligned_malloc(size_t, size_t);
extern "C" void scalable_aligned_free(void *);

namespace {
constexpr size_t PAGE = size_t(64) << 10;
constexpr size_t REGION = size_t(32) << 30;  // reserved; a page is touched only when it is first carved
constexpr size_t LARGEST = 1024;
constexpr int CLASSES = 24;
constexpr uint32_t SIZES[CLASSES] = {16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192,
                                     208, 224, 240, 256, 320, 384, 448, 512, 640, 768, 896, 1024};

struct Block { Block *next; };

struct Cache {  // one thread's blocks
    Block *free[CLASSES];
    uint32_t count[CLASSES];
    char *bump[CLASSES], *end[CLASSES];  // the rest of the page this thread carves for each size
};

struct Shared {  // the blocks threads gave up, by size
    std::atomic_flag lock = ATOMIC_FLAG_INIT;
    Block *head = nullptr;
    uint32_t count = 0;
};

char *base = nullptr;
std::atomic<size_t> pages{0};
std::atomic<int> state{0};  // 0 not started, 1 starting, 2 ready (base may stay null: then everything goes to TBB)
uint8_t page_class[REGION / PAGE];
uint8_t class_of_16[LARGEST / 16 + 1];  // by (size + 15) / 16
uint32_t limit[CLASSES];
Shared shared[CLASSES];
pthread_key_t key;
__thread Cache *cache;

void lock(Shared &s) { while (s.lock.test_and_set(std::memory_order_acquire)) { } }
void unlock(Shared &s) { s.lock.clear(std::memory_order_release); }

void before_fork() { for (Shared &s : shared) lock(s); }
void after_fork() { for (Shared &s : shared) unlock(s); }

void give_back(Cache *c, int k, uint32_t keep) {  // all but ``keep`` of a thread's blocks of class k to the shared list
    if (c->count[k] <= keep) return;
    Block *first = c->free[k], *last = first;
    uint32_t moved = c->count[k] - keep;
    for (uint32_t i = 1; i < moved; i++) last = last->next;
    c->free[k] = last->next;
    c->count[k] = keep;
    Shared &s = shared[k];
    lock(s);
    last->next = s.head;
    s.head = first;
    s.count += moved;
    unlock(s);
}

// A thread that ends gives its blocks to the shared lists. Its list stays (a block freed by a later destructor of the
// thread goes there and is lost with it), and its thread-local slot is not touched: dyld may have freed it already.
void thread_ends(void *value) {
    Cache *c = static_cast<Cache *>(value);
    for (int k = 0; k < CLASSES; k++) give_back(c, k, 0);
}

void start() {
    int expected = 0;
    if (!state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
        while (state.load(std::memory_order_acquire) != 2) { }
        return;
    }
    for (size_t i = 1; i <= LARGEST / 16; i++) {
        const size_t size = i * 16;
        int k = 0;
        while (SIZES[k] < size) k++;
        class_of_16[i] = (uint8_t)k;
    }
    class_of_16[0] = 0;
    for (int k = 0; k < CLASSES; k++) limit[k] = (uint32_t)(PAGE / SIZES[k]) < 64 ? 64 : (uint32_t)(PAGE / SIZES[k]);
    if (pthread_key_create(&key, thread_ends) == 0 && pthread_atfork(before_fork, after_fork, after_fork) == 0) {
        void *region = mmap(nullptr, REGION, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (region != MAP_FAILED) base = static_cast<char *>(region);
    }
    state.store(2, std::memory_order_release);
}

Cache *my_cache() {
    Cache *c = cache;
    if (c) return c;
    void *made = mmap(nullptr, sizeof(Cache), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (made == MAP_FAILED) return nullptr;
    c = static_cast<Cache *>(made);  // zeroed
    cache = c;
    pthread_setspecific(key, c);
    return c;
}

void *refill(Cache *c, int k) {  // a block of class k when the thread's list is empty; null when the region is full
    Shared &s = shared[k];
    if (s.count) {
        lock(s);
        uint32_t taken = s.count < limit[k] / 2 ? s.count : limit[k] / 2;
        if (taken) {
            Block *first = s.head, *last = first;
            for (uint32_t i = 1; i < taken; i++) last = last->next;
            s.head = last->next;
            s.count -= taken;
            unlock(s);
            last->next = nullptr;  // cut from the shared list before the thread's list is read from it
            c->free[k] = first->next;
            c->count[k] = taken - 1;
            return first;
        }
        unlock(s);
    }
    const size_t size = SIZES[k];
    if (!c->bump[k] || c->bump[k] + size > c->end[k]) {
        const size_t page = pages.fetch_add(1, std::memory_order_relaxed);
        if ((page + 1) * PAGE > REGION) return nullptr;
        page_class[page] = (uint8_t)k;
        c->bump[k] = base + page * PAGE;
        c->end[k] = c->bump[k] + (PAGE / size) * size;
    }
    void *block = c->bump[k];
    c->bump[k] += size;
    return block;
}

inline void *take(size_t n) {  // null: TBB is asked instead
    if (state.load(std::memory_order_acquire) != 2) start();
    if (!base || n > LARGEST) return nullptr;
    Cache *c = my_cache();
    if (!c) return nullptr;
    const int k = class_of_16[(n + 15) >> 4];
    Block *b = c->free[k];
    if (b) {
        c->free[k] = b->next;
        c->count[k]--;
        return b;
    }
    return refill(c, k);
}

inline bool ours(const void *p) { return base && (size_t)((const char *)p - base) < REGION; }

inline void give(void *p) {
    const int k = page_class[(size_t)((char *)p - base) / PAGE];
    Cache *c = my_cache();
    if (!c) {  // no list for this thread: straight to the shared one
        Shared &s = shared[k];
        lock(s);
        static_cast<Block *>(p)->next = s.head;
        s.head = static_cast<Block *>(p);
        s.count++;
        unlock(s);
        return;
    }
    Block *b = static_cast<Block *>(p);
    b->next = c->free[k];
    c->free[k] = b;
    if (++c->count[k] > limit[k]) give_back(c, k, limit[k] / 2);
}

void *get(size_t n) {
    if (!n) n = 1;
    void *p = take(n);
    if (!p) p = scalable_malloc(n);
    if (!p) throw std::bad_alloc();
    return p;
}
void *get_nothrow(size_t n) noexcept {
    if (!n) n = 1;
    void *p = take(n);
    return p ? p : scalable_malloc(n);
}
void *get_aligned(size_t n, std::align_val_t a) {
    void *p = scalable_aligned_malloc(n ? n : 1, (size_t)a);
    if (!p) throw std::bad_alloc();
    return p;
}
void put(void *p) noexcept {
    if (!p) return;
    if (ours(p)) give(p); else scalable_free(p);
}
void put_aligned(void *p) noexcept {
    if (!p) return;
    if (ours(p)) give(p); else scalable_aligned_free(p);
}

void *n1(size_t n) { return get(n); }
void *n2(size_t n) { return get(n); }
void *n3(size_t n, const std::nothrow_t &) noexcept { return get_nothrow(n); }
void *n4(size_t n, const std::nothrow_t &) noexcept { return get_nothrow(n); }
void *n5(size_t n, std::align_val_t a) { return get_aligned(n, a); }
void *n6(size_t n, std::align_val_t a) { return get_aligned(n, a); }
void d1(void *p) noexcept { put(p); }
void d2(void *p) noexcept { put(p); }
void d3(void *p, size_t) noexcept { put(p); }
void d4(void *p, size_t) noexcept { put(p); }
void d5(void *p, const std::nothrow_t &) noexcept { put(p); }
void d6(void *p, const std::nothrow_t &) noexcept { put(p); }
void d7(void *p, std::align_val_t) noexcept { put_aligned(p); }
void d8(void *p, std::align_val_t) noexcept { put_aligned(p); }
void d9(void *p, size_t, std::align_val_t) noexcept { put_aligned(p); }
void d10(void *p, size_t, std::align_val_t) noexcept { put_aligned(p); }
struct Pair { const void *replacement, *original; };
}  // namespace

#define PAIR(r, type, name) {(const void *)&r, (const void *)static_cast<type>(&name)}
__attribute__((used, section("__DATA,__interpose"))) static const Pair pairs[] = {
    PAIR(n1, void *(*)(size_t), ::operator new),
    PAIR(n2, void *(*)(size_t), ::operator new[]),
    PAIR(n3, void *(*)(size_t, const std::nothrow_t &) noexcept, ::operator new),
    PAIR(n4, void *(*)(size_t, const std::nothrow_t &) noexcept, ::operator new[]),
    PAIR(n5, void *(*)(size_t, std::align_val_t), ::operator new),
    PAIR(n6, void *(*)(size_t, std::align_val_t), ::operator new[]),
    PAIR(d1, void (*)(void *) noexcept, ::operator delete),
    PAIR(d2, void (*)(void *) noexcept, ::operator delete[]),
    PAIR(d3, void (*)(void *, size_t) noexcept, ::operator delete),
    PAIR(d4, void (*)(void *, size_t) noexcept, ::operator delete[]),
    PAIR(d5, void (*)(void *, const std::nothrow_t &) noexcept, ::operator delete),
    PAIR(d6, void (*)(void *, const std::nothrow_t &) noexcept, ::operator delete[]),
    PAIR(d7, void (*)(void *, std::align_val_t) noexcept, ::operator delete),
    PAIR(d8, void (*)(void *, std::align_val_t) noexcept, ::operator delete[]),
    PAIR(d9, void (*)(void *, size_t, std::align_val_t) noexcept, ::operator delete),
    PAIR(d10, void (*)(void *, size_t, std::align_val_t) noexcept, ::operator delete[]),
};
