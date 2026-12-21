#pragma once
#include "StormSTL.h"
#include "StlDiagnostics.h"
#include "StlVUtils.h"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#if STL_COMPILER_MSVC && !STL_COMPILER_CLANG
#include <intrin.h>
#endif

namespace Stl::Core {
	// Size units. The parameter must be unsigned long long: size_t is a different type outside Win64.

	constexpr size_t operator ""_KiB(unsigned long long v_Units) noexcept {
		return static_cast<size_t>(v_Units * 1024ULL);
	}

	constexpr size_t operator ""_MiB(unsigned long long v_Units) noexcept {
		return static_cast<size_t>(v_Units * 1024ULL * 1024ULL);
	}

	constexpr size_t operator ""_GiB(unsigned long long v_Units) noexcept {
		return static_cast<size_t>(v_Units * 1024ULL * 1024ULL * 1024ULL);
	}

	constexpr size_t operator ""_KB(unsigned long long v_Units) noexcept {
		return static_cast<size_t>(v_Units * 1000ULL);
	}

	constexpr size_t operator ""_MB(unsigned long long v_Units) noexcept {
		return static_cast<size_t>(v_Units * 1000ULL * 1000ULL);
	}

	constexpr size_t operator ""_GB(unsigned long long v_Units) noexcept {
		return static_cast<size_t>(v_Units * 1000ULL * 1000ULL * 1000ULL);
	}

	// Hardware constants. Page sizes are not here, they are queried at runtime.

	inline constexpr size_t CACHE_LINE_SIZE = 64;
	inline constexpr size_t MAX_SIMD_ALIGN = V::VIntrospect<V::preferredBackend()>::kAlign;

	// Bit and alignment helpers. Every alignment v_A must be a power of two.

	constexpr bool isPow2(size_t v_V) noexcept {
		return v_V != 0 && (v_V & (v_V - 1)) == 0;
	}

	// v_V + v_A - 1 must not exceed SIZE_MAX.
	constexpr size_t alignUp(size_t v_V, size_t v_A) noexcept {
		STL_DEBUG_ASSERT(isPow2(v_A));
		STL_DEBUG_ASSERT(v_V <= SIZE_MAX - (v_A - 1));
		return (v_V + v_A - 1) & ~(v_A - 1);
	}

	constexpr size_t alignDown(size_t v_V, size_t v_A) noexcept {
		STL_DEBUG_ASSERT(isPow2(v_A));
		return v_V & ~(v_A - 1);
	}

	constexpr bool isAligned(size_t v_V, size_t v_A) noexcept {
		STL_DEBUG_ASSERT(isPow2(v_A));
		return (v_V & (v_A - 1)) == 0;
	}

	template<typename T>
	T* alignUp(T* p_Ptr, size_t v_A) noexcept {
		return reinterpret_cast<T*>(alignUp(reinterpret_cast<uintptr_t>(p_Ptr), v_A));
	}

	template<typename T>
	T* alignDown(T* p_Ptr, size_t v_A) noexcept {
		return reinterpret_cast<T*>(alignDown(reinterpret_cast<uintptr_t>(p_Ptr), v_A));
	}

	template<typename T>
	bool isAligned(T* p_Ptr, size_t v_A) noexcept {
		return isAligned(reinterpret_cast<uintptr_t>(p_Ptr), v_A);
	}

	// Smallest power of two >= v_V; 0 gives 1. Traps in every build when the result does not fit in size_t.
	constexpr size_t nextPow2(size_t v_V) noexcept {
		if (v_V <= 1) return 1;
		if (STL_UNLIKELY(v_V > SIZE_MAX / 2 + 1)) STL_TRAP();
		return size_t{ 1 } << std::bit_width(v_V - 1);
	}

	// v_V must not be 0.
	constexpr size_t log2Floor(size_t v_V) noexcept {
		STL_DEBUG_ASSERT(v_V != 0);
		return static_cast<size_t>(std::bit_width(v_V)) - 1;
	}

	// v_V must not be 0.
	constexpr size_t log2Ceil(size_t v_V) noexcept {
		STL_DEBUG_ASSERT(v_V != 0);
		return static_cast<size_t>(std::bit_width(v_V - 1));
	}

	// Overflow-checked arithmetic. True means it overflowed; r_Out then holds the wrapped result.

	STL_NODISCARD constexpr bool addOverflow(size_t v_A, size_t v_B, size_t& r_Out) noexcept {
		r_Out = v_A + v_B;
		return r_Out < v_A;
	}

	STL_NODISCARD constexpr bool mulOverflow(size_t v_A, size_t v_B, size_t& r_Out) noexcept {
#if STL_COMPILER_CLANG || STL_COMPILER_GCC
		return __builtin_mul_overflow(v_A, v_B, &r_Out);
#else
#if defined(_M_X64) || defined(_M_ARM64)
		// __umulh avoids the divide but is not constexpr.
		if (!std::is_constant_evaluated()) {
			r_Out = v_A * v_B;
			return __umulh(v_A, v_B) != 0;
		}
#endif
		r_Out = v_A * v_B;
		return v_B != 0 && v_A > SIZE_MAX / v_B;
#endif
	}

	// Growth

	// Nearest double to phi, bit pattern 0x3FF9E3779B97F4A8.
	inline constexpr double GOLDEN_RATIO = 0x1.9E3779B97F4A8p+0;

	// Next capacity after v_Capacity: floor(v_Capacity * phi), at least v_Capacity + 1 (phi stalls at 0 and 1)
	// and at least v_Required. Traps in every build when the grown capacity does not fit in size_t.
	STL_NODISCARD constexpr size_t growCapacity(size_t v_Capacity, size_t v_Required = 0) noexcept {
		const double l_scaled = static_cast<double>(v_Capacity) * GOLDEN_RATIO;
		if (STL_UNLIKELY(l_scaled >= static_cast<double>(SIZE_MAX))) STL_TRAP();

		size_t l_grown = static_cast<size_t>(l_scaled);
		if (l_grown <= v_Capacity) l_grown = v_Capacity + 1;
		return l_grown < v_Required ? v_Required : l_grown;
	}

	// Traits

	// True when moving a T is a byte copy to the new address with the source left undestroyed.
	// Specialize to std::true_type to opt in a type that is relocatable but not trivially copyable.
	template<typename T>
	struct IsTriviallyRelocatable : std::bool_constant<std::is_trivially_copyable_v<T>> {};

	template<typename T>
	inline constexpr bool IsTriviallyRelocatableV = IsTriviallyRelocatable<T>::value;
}
