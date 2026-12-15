// C++ allocation of an actor sent straight to TBB's scalable allocator, past the system's malloc entry (a zone dispatch
// at every malloc, a zone lookup at every free). Inserted after TBB's proxy when HEROES_ALLOCATOR=tbb (heroes.model.
// allocator, macOS only): dyld's interposing replaces every other image's calls of the operator new/delete family.
#include <cstddef>
#include <new>
extern "C" void *scalable_malloc(size_t);
extern "C" void scalable_free(void *);
extern "C" void *scalable_aligned_malloc(size_t, size_t);
extern "C" void scalable_aligned_free(void *);
namespace {
void *get(size_t n) { void *p = scalable_malloc(n ? n : 1); if (!p) throw std::bad_alloc(); return p; }
void *get_aligned(size_t n, std::align_val_t a) { void *p = scalable_aligned_malloc(n ? n : 1, (size_t)a); if (!p) throw std::bad_alloc(); return p; }
void *n1(size_t n) { return get(n); }
void *n2(size_t n) { return get(n); }
void *n3(size_t n, const std::nothrow_t &) noexcept { return scalable_malloc(n ? n : 1); }
void *n4(size_t n, const std::nothrow_t &) noexcept { return scalable_malloc(n ? n : 1); }
void *n5(size_t n, std::align_val_t a) { return get_aligned(n, a); }
void *n6(size_t n, std::align_val_t a) { return get_aligned(n, a); }
void d1(void *p) noexcept { scalable_free(p); }
void d2(void *p) noexcept { scalable_free(p); }
void d3(void *p, size_t) noexcept { scalable_free(p); }
void d4(void *p, size_t) noexcept { scalable_free(p); }
void d5(void *p, const std::nothrow_t &) noexcept { scalable_free(p); }
void d6(void *p, const std::nothrow_t &) noexcept { scalable_free(p); }
void d7(void *p, std::align_val_t) noexcept { scalable_aligned_free(p); }
void d8(void *p, std::align_val_t) noexcept { scalable_aligned_free(p); }
void d9(void *p, size_t, std::align_val_t) noexcept { scalable_aligned_free(p); }
void d10(void *p, size_t, std::align_val_t) noexcept { scalable_aligned_free(p); }
struct Pair { const void *replacement, *original; };
}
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
