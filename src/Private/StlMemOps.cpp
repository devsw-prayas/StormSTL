#include "StormSTL.h"
#include "StlMemOps.h"
#include "StlCpu.h"

#define ALLOW_SYSCALL

#include "StlSyscalls.h"

namespace Stl::Memory {
	using Stl::Internal::nonTemporalThreshold;
	using Stl::Internal::stosThreshold;
	using Stl::Internal::streamMinDistance;

	void memSet(void* STL_RESTRICT p_Dst, uint8_t v_Val, size_t v_Size) {
		using introspect = V::VIntrospect<V::preferredBackend()>;
		using r = introspect::RType<uint8_t>;
		constexpr size_t W = introspect::kWidth;
		constexpr uintptr_t mask = introspect::kAlign - 1;

		if (v_Size == 0) return;

		if (v_Size < W || v_Size <= nonTemporalThreshold()) {
#if STL_COMPILER_MSVC
			__stosb(static_cast<uint8_t*>(p_Dst), v_Val, v_Size);
#else
			__builtin_memset(p_Dst, v_Val, v_Size);
#endif
			return;
		}

		auto* const d = static_cast<uint8_t*>(p_Dst);
		const uintptr_t p = reinterpret_cast<uintptr_t>(d);
		const r l = Internal::Set1<V::preferredBackend(), uint8_t>::invoke(v_Val);

		Internal::Storeu<V::preferredBackend(), uint8_t>::invoke(d, l);

		auto* const s = std::bit_cast<uint8_t*>((p + mask) & ~mask);
		auto* const e = std::bit_cast<uint8_t*>((p + v_Size) & ~mask);

		Internal::streamWindowLoop<V::preferredBackend()>(s, static_cast<size_t>(e - s), l);
		Internal::Fence<V::preferredBackend()>::invoke();

		Internal::Storeu<V::preferredBackend(), uint8_t>::invoke(d + v_Size - W, l);
	}

	void memCopy(void* STL_RESTRICT p_Dst, const void* STL_RESTRICT p_Src, size_t v_Size) {
		constexpr auto backend = V::preferredBackend();
		using introspect = V::VIntrospect<backend>;
		constexpr size_t advance = introspect::kWidth * introspect::UType::value;
		constexpr uintptr_t align = introspect::kAlign - 1;

		if (v_Size == 0) return;

		auto* const dst = static_cast<uint8_t*>(p_Dst);
		const auto* const src = static_cast<const uint8_t*>(p_Src);

		// A copy touches src + dst, so its cache footprint is twice the payload.
		if (v_Size < advance || 2 * v_Size <= nonTemporalThreshold()) {
#if STL_COMPILER_MSVC
			__movsb(dst, src, v_Size);
#else
			__builtin_memcpy(dst, src, v_Size);
#endif
			return;
		}

		const uintptr_t d = reinterpret_cast<uintptr_t>(dst);
		const uintptr_t s = reinterpret_cast<uintptr_t>(src);

		size_t done;
		if (((d | s) & align) == 0) {
			done = v_Size - (v_Size % advance);
			Internal::copyMemoryStream<backend, true>(src, dst, done);
		}
		else {
			// NT stores need an aligned dst; src offset may differ, so it rides along under Loadu.
			Internal::memCopyUnalignedDispatch<backend>(src, dst, advance);

			const size_t skip = (align + 1 - (d & align)) & align;
			const size_t rem = v_Size - skip;
			done = skip + rem - (rem % advance);
			Internal::copyMemoryStream<backend, false>(src + skip, dst + skip, done - skip);
		}
		Internal::Fence<backend>::invoke();

		if (done != v_Size) {
			const size_t off = v_Size - advance;
			Internal::memCopyUnalignedDispatch<backend>(src + off, dst + off, advance);
		}
	}

	namespace {
		// Inputs shorter than two backend vectors: two overlapping loads (head + tail) of the
		// largest width that fits, so every size costs a fixed handful of instructions.

		template<typename T>
		STL_FORCEINLINE T loadScalar(const uint8_t* p_Src) {
			T v;
			std::memcpy(&v, p_Src, sizeof(T));
			return v;
		}

		template<typename T>
		STL_FORCEINLINE T byteSwap(T v_X) {
#if STL_COMPILER_MSVC
			if constexpr (sizeof(T) == 8) return _byteswap_uint64(v_X);
			else return _byteswap_ulong(v_X);
#else
			if constexpr (sizeof(T) == 8) return __builtin_bswap64(v_X);
			else return __builtin_bswap32(v_X);
#endif
		}

		// Loads are little-endian, so byte-swapping makes integer order match memory order.
		template<typename T>
		STL_FORCEINLINE int compareScalarPair(const uint8_t* p_A, const uint8_t* p_B, size_t v_Size) {
			T x = loadScalar<T>(p_A), y = loadScalar<T>(p_B);
			if (x == y) {
				x = loadScalar<T>(p_A + v_Size - sizeof(T));
				y = loadScalar<T>(p_B + v_Size - sizeof(T));
				if (x == y) return 0;
			}
			return byteSwap(x) < byteSwap(y) ? -1 : 1;
		}

		// SWAR zero-byte scan: the lowest flagged byte is exact (borrows only propagate upward).
		template<typename T>
		STL_FORCEINLINE size_t findScalar(T v_X, uint8_t v_Byte) {
			constexpr T ones = static_cast<T>(~T(0) / 0xFF);
			const T z = v_X ^ (ones * v_Byte);
			const T t = (z - ones) & ~z & (ones << 7);
			return t ? static_cast<size_t>(std::countr_zero(t)) / 8 : SIZE_MAX;
		}

		template<V::VType Type>
		STL_FORCEINLINE uint64_t vecMissBits(const uint8_t* p_A, const uint8_t* p_B) {
			using namespace Internal;
			constexpr size_t w = V::VIntrospect<Type>::kWidth;
			constexpr uint64_t full = w == 64 ? ~uint64_t(0) : ((uint64_t(1) << w) - 1);
			return ~byteEqualMask<Type>(Loadu<Type, uint8_t>::invoke(p_A), Loadu<Type, uint8_t>::invoke(p_B)) & full;
		}

		template<V::VType Type>
		STL_FORCEINLINE bool vecPairEqual(const uint8_t* p_A, const uint8_t* p_B, size_t v_Size) {
			using namespace Internal;
			constexpr size_t w = V::VIntrospect<Type>::kWidth;
			const auto lo = BitXor<Type>::invoke(Loadu<Type, uint8_t>::invoke(p_A), Loadu<Type, uint8_t>::invoke(p_B));
			const auto hi = BitXor<Type>::invoke(Loadu<Type, uint8_t>::invoke(p_A + v_Size - w), Loadu<Type, uint8_t>::invoke(p_B + v_Size - w));
			return TestZero<Type>::invoke(BitOr<Type>::invoke(lo, hi));
		}

		template<V::VType Type>
		STL_FORCEINLINE int vecPairCompare(const uint8_t* p_A, const uint8_t* p_B, size_t v_Size) {
			constexpr size_t w = V::VIntrospect<Type>::kWidth;
			size_t at;
			if (const uint64_t m = vecMissBits<Type>(p_A, p_B)) at = std::countr_zero(m);
			else if (const uint64_t m2 = vecMissBits<Type>(p_A + v_Size - w, p_B + v_Size - w)) at = v_Size - w + std::countr_zero(m2);
			else return 0;
			return p_A[at] < p_B[at] ? -1 : 1;
		}

		template<V::VType Type>
		STL_FORCEINLINE const uint8_t* vecPairFind(const uint8_t* p_Ptr, size_t v_Size, uint8_t v_Byte) {
			using namespace Internal;
			constexpr size_t w = V::VIntrospect<Type>::kWidth;
			const auto needle = Set1<Type, uint8_t>::invoke(v_Byte);
			if (const uint64_t m = byteEqualMask<Type>(Loadu<Type, uint8_t>::invoke(p_Ptr), needle)) return p_Ptr + std::countr_zero(m);
			if (const uint64_t m = byteEqualMask<Type>(Loadu<Type, uint8_t>::invoke(p_Ptr + v_Size - w), needle)) return p_Ptr + v_Size - w + std::countr_zero(m);
			return nullptr;
		}

		bool smallEqual(const uint8_t* p_A, const uint8_t* p_B, size_t v_Size) {
#if STL_AVX512BW_SUPPORT
			if (v_Size >= 64) return vecPairEqual<V::VType::V_AVX512>(p_A, p_B, v_Size);
#endif
#if STL_AVX2_SUPPORT
			if (v_Size >= 32) return vecPairEqual<V::VType::V_AVX>(p_A, p_B, v_Size);
#endif
			if (v_Size >= 16) return vecPairEqual<V::VType::V_SSE>(p_A, p_B, v_Size);
			if (v_Size >= 8)
				return ((loadScalar<uint64_t>(p_A) ^ loadScalar<uint64_t>(p_B)) |
					(loadScalar<uint64_t>(p_A + v_Size - 8) ^ loadScalar<uint64_t>(p_B + v_Size - 8))) == 0;
			if (v_Size >= 4)
				return ((loadScalar<uint32_t>(p_A) ^ loadScalar<uint32_t>(p_B)) |
					(loadScalar<uint32_t>(p_A + v_Size - 4) ^ loadScalar<uint32_t>(p_B + v_Size - 4))) == 0;
			if (v_Size >= 2)
				return ((loadScalar<uint16_t>(p_A) ^ loadScalar<uint16_t>(p_B)) |
					(loadScalar<uint16_t>(p_A + v_Size - 2) ^ loadScalar<uint16_t>(p_B + v_Size - 2))) == 0;
			return v_Size == 0 || *p_A == *p_B;
		}

		int smallCompare(const uint8_t* p_A, const uint8_t* p_B, size_t v_Size) {
#if STL_AVX512BW_SUPPORT
			if (v_Size >= 64) return vecPairCompare<V::VType::V_AVX512>(p_A, p_B, v_Size);
#endif
#if STL_AVX2_SUPPORT
			if (v_Size >= 32) return vecPairCompare<V::VType::V_AVX>(p_A, p_B, v_Size);
#endif
			if (v_Size >= 16) return vecPairCompare<V::VType::V_SSE>(p_A, p_B, v_Size);
			if (v_Size >= 8) return compareScalarPair<uint64_t>(p_A, p_B, v_Size);
			if (v_Size >= 4) return compareScalarPair<uint32_t>(p_A, p_B, v_Size);
			if (v_Size == 0) return 0;
			// 1..3 bytes: [0], [n/2], [n-1] covers every byte in order, packed big-endian.
			const uint32_t x = (uint32_t(p_A[0]) << 16) | (uint32_t(p_A[v_Size >> 1]) << 8) | p_A[v_Size - 1];
			const uint32_t y = (uint32_t(p_B[0]) << 16) | (uint32_t(p_B[v_Size >> 1]) << 8) | p_B[v_Size - 1];
			return (x > y) - (x < y);
		}

		const uint8_t* smallFind(const uint8_t* p_Ptr, size_t v_Size, uint8_t v_Byte) {
#if STL_AVX512BW_SUPPORT
			if (v_Size >= 64) return vecPairFind<V::VType::V_AVX512>(p_Ptr, v_Size, v_Byte);
#endif
#if STL_AVX2_SUPPORT
			if (v_Size >= 32) return vecPairFind<V::VType::V_AVX>(p_Ptr, v_Size, v_Byte);
#endif
			if (v_Size >= 16) return vecPairFind<V::VType::V_SSE>(p_Ptr, v_Size, v_Byte);
			if (v_Size >= 8) {
				if (const size_t i = findScalar(loadScalar<uint64_t>(p_Ptr), v_Byte); i != SIZE_MAX) return p_Ptr + i;
				if (const size_t i = findScalar(loadScalar<uint64_t>(p_Ptr + v_Size - 8), v_Byte); i != SIZE_MAX) return p_Ptr + v_Size - 8 + i;
				return nullptr;
			}
			if (v_Size >= 4) {
				if (const size_t i = findScalar(loadScalar<uint32_t>(p_Ptr), v_Byte); i != SIZE_MAX) return p_Ptr + i;
				if (const size_t i = findScalar(loadScalar<uint32_t>(p_Ptr + v_Size - 4), v_Byte); i != SIZE_MAX) return p_Ptr + v_Size - 4 + i;
				return nullptr;
			}
			if (v_Size == 0) return nullptr;
			if (p_Ptr[0] == v_Byte) return p_Ptr;
			if (p_Ptr[v_Size >> 1] == v_Byte) return p_Ptr + (v_Size >> 1);
			return p_Ptr[v_Size - 1] == v_Byte ? p_Ptr + v_Size - 1 : nullptr;
		}

		// Every move helper below issues all of its loads before its first store, which is what makes it overlap-safe.

		template<typename T>
		STL_FORCEINLINE void moveScalarPair(uint8_t* p_Dst, const uint8_t* p_Src, size_t v_Size) {
			const T head = loadScalar<T>(p_Src);
			const T tail = loadScalar<T>(p_Src + v_Size - sizeof(T));
			std::memcpy(p_Dst, &head, sizeof(T));
			std::memcpy(p_Dst + v_Size - sizeof(T), &tail, sizeof(T));
		}

		// K windows from each end; covers any v_Size in [K * W, 2 * K * W].
		template<V::VType Type, size_t K>
		STL_FORCEINLINE void moveWindows(uint8_t* p_Dst, const uint8_t* p_Src, size_t v_Size) {
			using Ld = Internal::Loadu<Type, uint8_t>;
			using Stu = Internal::Storeu<Type, uint8_t>;
			constexpr size_t w = V::VIntrospect<Type>::kWidth;
			typename V::VIntrospect<Type>::template RType<uint8_t> lanes[2 * K];
			Unrolled::staticFor<0, K>([&](auto k) { lanes[k] = Ld::invoke(p_Src + k * w); });
			Unrolled::staticFor<0, K>([&](auto k) { lanes[K + k] = Ld::invoke(p_Src + v_Size - (K - k) * w); });
			Unrolled::staticFor<0, K>([&](auto k) { Stu::invoke(p_Dst + k * w, lanes[k]); });
			Unrolled::staticFor<0, K>([&](auto k) { Stu::invoke(p_Dst + v_Size - (K - k) * w, lanes[K + k]); });
		}

		void smallMove(uint8_t* p_Dst, const uint8_t* p_Src, size_t v_Size) {
#if STL_AVX512_SUPPORT
			if (v_Size >= 64) return moveWindows<V::VType::V_AVX512, 1>(p_Dst, p_Src, v_Size);
#endif
#if STL_AVX_SUPPORT
			if (v_Size >= 32) return moveWindows<V::VType::V_AVX, 1>(p_Dst, p_Src, v_Size);
#endif
			if (v_Size >= 16) return moveWindows<V::VType::V_SSE, 1>(p_Dst, p_Src, v_Size);
			if (v_Size >= 8) return moveScalarPair<uint64_t>(p_Dst, p_Src, v_Size);
			if (v_Size >= 4) return moveScalarPair<uint32_t>(p_Dst, p_Src, v_Size);
			if (v_Size >= 2) return moveScalarPair<uint16_t>(p_Dst, p_Src, v_Size);
			if (v_Size == 1) *p_Dst = *p_Src;
		}

		// rep movsb copies ascending by definition, so it is exact for dst < src.
		STL_FORCEINLINE void repMovsb(uint8_t* p_Dst, const uint8_t* p_Src, size_t v_Size) {
#if STL_COMPILER_MSVC
			__movsb(p_Dst, p_Src, v_Size);
#else
			__asm__ volatile("rep movsb" : "+D"(p_Dst), "+S"(p_Src), "+c"(v_Size) : : "memory");
#endif
		}

		// Body for v_Size > U vectors, walking away from the overlap: forward when dst < src, backward otherwise. In
		// that direction no load ever reads an address an earlier store wrote, down to single vectors, so loads and
		// stores can interleave freely and non-temporal Out stores are safe too. The caller covers the unaligned head
		// and tail.
		template<V::VType Type, typename Out>
		STL_FORCEINLINE void moveBody(uint8_t* p_Dst, const uint8_t* p_Src, size_t v_Size) {
			using introspect = V::VIntrospect<Type>;
			using Ld = Internal::Loadu<Type, uint8_t>;
			constexpr size_t w = introspect::kWidth;
			constexpr size_t u = introspect::UType::value;
			constexpr uintptr_t mask = introspect::kAlign - 1;
			static_assert(introspect::kAlign == w, "the aligned body assumes one vector per alignment unit");
			const uintptr_t d = reinterpret_cast<uintptr_t>(p_Dst);

			// Each U-vector block runs as groups of h vectors (load h, store h), so only h registers stay live.
			constexpr size_t h = u % 2 == 0 ? u / 2 : u;

			if (d < reinterpret_cast<uintptr_t>(p_Src)) {
				size_t i = ((d + w) & ~mask) - d;
				for (; i + u * w <= v_Size; i += u * w) {
					Unrolled::staticFor<0, u / h>([&](auto g) {
						typename introspect::template RType<uint8_t> lanes[h];
						Unrolled::staticFor<0, h>([&](auto k) { lanes[k] = Ld::invoke(p_Src + i + (g * h + k) * w); });
						Unrolled::staticFor<0, h>([&](auto k) { Out::invoke(p_Dst + i + (g * h + k) * w, lanes[k]); });
					});
				}
				for (; i + w <= v_Size; i += w)
					Out::invoke(p_Dst + i, Ld::invoke(p_Src + i));
			}
			else {
				size_t j = ((d + v_Size) & ~mask) - d;
				for (; j >= u * w + w; j -= u * w) {
					Unrolled::staticFor<0, u / h>([&](auto g) {
						typename introspect::template RType<uint8_t> lanes[h];
						Unrolled::staticFor<0, h>([&](auto k) { lanes[k] = Ld::invoke(p_Src + j - (g * h + k + 1) * w); });
						Unrolled::staticFor<0, h>([&](auto k) { Out::invoke(p_Dst + j - (g * h + k + 1) * w, lanes[k]); });
					});
				}
				for (; j > w; j -= w)
					Out::invoke(p_Dst + j - w, Ld::invoke(p_Src + j - w));
			}
		}

		// The medium and large tiers live out of line: their extra vector registers are callee-saved on Win64, and
		// an inlined copy would make every memMove call, small ones included, pay for saving them.

		// v_Size in (2W, U*W]: windows from both ends, all loads first.
		template<V::VType Type>
		STL_NOINLINE void moveMedium(uint8_t* p_Dst, const uint8_t* p_Src, size_t v_Size) {
			constexpr size_t W = V::VIntrospect<Type>::kWidth;
			constexpr size_t U = V::VIntrospect<Type>::UType::value;
			if (v_Size <= U / 2 * W) moveWindows<Type, U / 4>(p_Dst, p_Src, v_Size);
			else moveWindows<Type, U / 2>(p_Dst, p_Src, v_Size);
		}

		// v_Size > U*W (or > 2W when U doesn't split into quarters), ranges overlapping.
		template<V::VType Type>
		STL_NOINLINE void moveLarge(uint8_t* p_Dst, const uint8_t* p_Src, size_t v_Size) {
			using Ld = Internal::Loadu<Type, uint8_t>;
			using Stu = Internal::Storeu<Type, uint8_t>;
			constexpr size_t W = V::VIntrospect<Type>::kWidth;

			const uintptr_t d = reinterpret_cast<uintptr_t>(p_Dst);
			const uintptr_t s = reinterpret_cast<uintptr_t>(p_Src);
			const size_t dist = d < s ? s - d : d - s;

			// Overlapping ranges share most of their lines, so the cache footprint is size + distance, not 2 * size.
			// Streaming also needs the distance to exceed L2: closer than that, each destination line was read as
			// source a moment ago and is still cached, so a temporal store hits it and a non-temporal one evicts it.
			const bool stream = v_Size + dist > nonTemporalThreshold() && dist >= streamMinDistance();

			if (d < s && dist >= 256 && v_Size > 8192 && !stream) {
				repMovsb(p_Dst, p_Src, v_Size);
				return;
			}

			const auto head = Ld::invoke(p_Src);
			const auto tail = Ld::invoke(p_Src + v_Size - W);

			if (stream) {
				moveBody<Type, Internal::Stream<Type, uint8_t>>(p_Dst, p_Src, v_Size);
				Internal::Fence<Type>::invoke();
			}
			else {
				moveBody<Type, Internal::Store<Type, uint8_t>>(p_Dst, p_Src, v_Size);
			}

			Stu::invoke(p_Dst, head);
			Stu::invoke(p_Dst + v_Size - W, tail);
		}
	}

	// Tiers:
	//   disjoint                          -> memCopy (its restrict contract holds)
	//   <= 2 vectors / <= U vectors       -> windows from both ends, all loads first
	//   dst < src, distance >= 256, > 8 KiB, in cache -> rep movsb. At distance 8 fast strings switch off
	//                                        (~4 GiB/s), and up to 8 KiB its startup loses to vectors.
	//   otherwise                         -> moveBody, non-temporal once size + distance leaves the cache and the
	//                                        distance leaves L2
	// The body's first and last windows are loaded before it runs and stored after it, with their original bytes.
	void memMove(void* p_Dst, const void* p_Src, size_t v_Size) {
		constexpr auto backend = V::preferredBackend();
		constexpr size_t W = V::VIntrospect<backend>::kWidth;
		constexpr size_t U = V::VIntrospect<backend>::UType::value;

		auto* const dst = static_cast<uint8_t*>(p_Dst);
		const auto* const src = static_cast<const uint8_t*>(p_Src);
		if (v_Size == 0 || dst == src) return;

		const uintptr_t d = reinterpret_cast<uintptr_t>(dst);
		const uintptr_t s = reinterpret_cast<uintptr_t>(src);

		// Unsigned wrap makes each test cover one direction.
		if (d - s >= v_Size && s - d >= v_Size) {
			memCopy(p_Dst, p_Src, v_Size);
			return;
		}

		if (v_Size <= 2 * W) {
			smallMove(dst, src, v_Size);
			return;
		}

		// STL_UNROLL_WINDOW is user-configurable; window sizes that don't split into quarters just take the body.
		if constexpr (U >= 4 && U % 4 == 0) {
			if (v_Size <= U * W) {
				moveMedium<backend>(dst, src, v_Size);
				return;
			}
		}

		moveLarge<backend>(dst, src, v_Size);
	}

	bool memEqual(const void* STL_RESTRICT p_Left, const void* STL_RESTRICT p_Right, size_t v_Size) {
		if (v_Size < 2 * V::VIntrospect<V::preferredBackend()>::kWidth)
			return smallEqual(static_cast<const uint8_t*>(p_Left), static_cast<const uint8_t*>(p_Right), v_Size);
		return Internal::memEqual<V::preferredBackend()>(p_Left, p_Right, v_Size);
	}

	int memCompare(const void* STL_RESTRICT p_Left, const void* STL_RESTRICT p_Right, size_t v_Size) {
		if (v_Size < 2 * V::VIntrospect<V::preferredBackend()>::kWidth)
			return smallCompare(static_cast<const uint8_t*>(p_Left), static_cast<const uint8_t*>(p_Right), v_Size);
		return Internal::memCompare<V::preferredBackend()>(p_Left, p_Right, v_Size);
	}

	const void* memFindByte(const void* STL_RESTRICT p_Ptr, size_t v_Size, uint8_t v_Byte) {
		if (v_Size < 2 * V::VIntrospect<V::preferredBackend()>::kWidth)
			return smallFind(static_cast<const uint8_t*>(p_Ptr), v_Size, v_Byte);
		return Internal::memFindByte<V::preferredBackend()>(p_Ptr, v_Size, v_Byte);
	}

	void* memFindByte(void* STL_RESTRICT p_Ptr, size_t v_Size, uint8_t v_Byte) {
		return const_cast<void*>(memFindByte(static_cast<const void*>(p_Ptr), v_Size, v_Byte));
	}

	void prefetchRead(const void* STL_RESTRICT p_Ptr, int v_Locality) {
		switch (v_Locality) {
			case 0:
				Internal::PrefetchRead::invoke<0>(p_Ptr);
				break;
			case 1:
				Internal::PrefetchRead::invoke<1>(p_Ptr);
				break;
			case 2:
				Internal::PrefetchRead::invoke<2>(p_Ptr);
				break;
			case 3:
				Internal::PrefetchRead::invoke<3>(p_Ptr);
				break;
			default:
				break;
		}
	}

	void prefetchWrite(const void* STL_RESTRICT p_Ptr) {
		Internal::PrefetchWrite::invoke(p_Ptr);
	}
}