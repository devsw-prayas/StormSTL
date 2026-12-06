# StormSTL

A standard library replacement for C++20, built around explicit allocators and SIMD-optimized memory operations.

StormSTL is the standard library for [SpectraRenderer](https://github.com/devsw-prayas/SpectraRenderer), and is designed to be used independently as well.

> **Status:** the memory layer and the iterator layer are in place. Containers are being written now, one branch per structure (`feat-vector`, `feat-linked-structures`, `feat-trees`, `feat-deques`).



## Features

- **SIMD memory operations**: `memCopy`, `memMove`, `memSet`, `memEqual`, `memCompare` and `memFindByte`, with SSE, AVX2 and AVX-512 backends. Large copies and fills switch to non-temporal stores or `rep movsb`/`rep stosb` at thresholds detected from the CPU's cache sizes at startup
- **Native memory**: reserve, commit, decommit and protect virtual memory through `NativeMemory`, described by `NativeMemDesc` and tracked by `NativeMemHandle`
- **Allocator interfaces**: `IArena` and `IAllocator`, CRTP bases with no virtual calls. Allocators are move-only, and typed allocators get `emplace` and `destroy`
- **Iterators**: `Iterate::on<Iter>(container)` returns an iterator that is also its own range, so it works in a range-based `for`. Containers list the iterators they allow, and anything else is rejected at compile time
- **Iterator invalidation checks**: in Debug, an iterator asserts if its container changed shape (grew, shrank, reallocated) since the iterator was made
- **Compile-time tools**: `staticFor` unrolling, SIMD register introspection (`VIntrospect`), and assert macros that compile away in Release



## Requirements

- C++20
- MSVC (Visual Studio 2022) or clang-cl on Windows; GCC or Clang on Linux
- CMake 3.20+
- x86-64 with SSE2 at minimum; AVX2 is the default backend

> **Note:** Windows is the primary, tested target. The native memory layer has Linux code paths, but they are not regularly tested.



## Build

### Standalone

```bash
git clone https://github.com/devsw-prayas/StormSTL.git
cd StormSTL
mkdir build && cd build
cmake .. -G "Visual Studio 17 2022"
cmake --build . --config Release
```

StormSTL builds as a shared library (`StormSTL.dll` / `libStormSTL.so`).

Consuming it via `add_subdirectory`:

```cmake
add_subdirectory(StormSTL)
target_link_libraries(MyApp PRIVATE StormSTL)
```

The public headers are in `src/Public` and come with the target.

### CMake options

| Option | Default | Effect |
|---|---|---|
| `STL_PREFER_SSE` | `ON` | Enables the SSE backend |
| `STL_PREFER_AVX` | `ON` | Enables the AVX2 backend, preferred over SSE |
| `STL_PREFER_AVX512` | `OFF` | Enables the AVX-512 backend, preferred over AVX2 |
| `STL_ENABLE_DEBUG_CHECKS` | `AUTO` | Controls `STL_ASSERT` / `STL_DEBUG_ASSERT` and the iterator checks. `AUTO` follows `_DEBUG`; `ON`/`OFF` force them on or off |
| `STL_UNROLL_WINDOW` | `0` | Vector instructions per unrolled loop window. `0` uses the backend default (SSE 16, AVX 8, AVX-512 4) |
| `STL_NT_JUMP_SIZE` | `262144` | Smallest size in bytes at which non-temporal stores are considered |

### As part of SpectraRenderer

StormSTL is a git submodule in `common/StormSTL`. Follow the [SpectraRenderer build instructions](https://github.com/devsw-prayas/SpectraRenderer).



## Usage

### Memory operations

```cpp
#include <StlMemOps.h>

Stl::Memory::memCopy(dst, src, bytes);          // no overlap
Stl::Memory::memMove(dst, src, bytes);          // overlap-safe, either direction
Stl::Memory::memSet(dst, 0, bytes);

bool same  = Stl::Memory::memEqual(a, b, bytes);
int  order = Stl::Memory::memCompare(a, b, bytes);   // <0, 0, >0
void* hit  = Stl::Memory::memFindByte(buf, bytes, '\n');
```

Each call picks a path by size: overlapping head/tail windows for small sizes, an unrolled vector loop for medium sizes, and string instructions or non-temporal stores for large ones.

### Iterating a container

A container makes itself iterable by befriending `IterAccess`, using the member names for its storage layout, and listing the iterators it allows:

```cpp
#include <StlIterable.h>

template<typename T>
class MyVec {
    friend struct Stl::Iterable::IterAccess;

    T*       m_Data    = nullptr;
    size_t   m_Size    = 0;
    uint32_t m_Version = 0;   // optional: bump it whenever elements move or are dropped
    // ...
};

template<typename T>
struct Stl::Iterable::IterIntrospect<MyVec<T>> {
    using Tags = TagTup<ContiguousIter<MyVec<T>>, ReverseContiguousIter<MyVec<T>>>;
};
```

Then:

```cpp
using namespace Stl::Iterable;

for (int& x : Iterate::on<ContiguousIter>(vec)) {
    x *= 2;
}

for (const int& x : Iterate::on<ReverseContiguousIter>(constVec)) {
    // a const container gives const elements
}
```

- An iterator not listed in the container's `Tags` is a compile error.
- So is calling `Iterate::on` on a temporary.
- If the container has an `m_Version`, a Debug build asserts when the iterator is used after a structural change.



## License

MIT License. Copyright (c) 2026 StormWeaver.
