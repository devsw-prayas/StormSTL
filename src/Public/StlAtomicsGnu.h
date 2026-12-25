#pragma once

// GCC/Clang backend. Every primitive is a one-line forward to the matching __atomic builtin at the raw width.

#include "StlAtomicsCore.h"
#include "StlCompiler.h"

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace Stl::Atomics::detail {
	constexpr int gnuOrder(MemoryOrder v_Order) noexcept {
		switch (v_Order) {
		case MemoryOrder::RELAXED: return __ATOMIC_RELAXED;
		case MemoryOrder::CONSUME: return __ATOMIC_CONSUME;
		case MemoryOrder::ACQUIRE: return __ATOMIC_ACQUIRE;
		case MemoryOrder::RELEASE: return __ATOMIC_RELEASE;
		case MemoryOrder::ACQ_REL: return __ATOMIC_ACQ_REL;
		case MemoryOrder::SEQ_CST: return __ATOMIC_SEQ_CST;
		}
		return __ATOMIC_SEQ_CST;
	}

	template<MemoryOrder Order, typename U>
	STL_FORCEINLINE U rawLoad(const U* p_Memory) noexcept { return __atomic_load_n(p_Memory, gnuOrder(Order)); }

	template<MemoryOrder Order, typename U>
	STL_FORCEINLINE void rawStore(U* p_Memory, U v_Value) noexcept { __atomic_store_n(p_Memory, v_Value, gnuOrder(Order)); }

	template<MemoryOrder Order, typename U>
	STL_FORCEINLINE U rawExchange(U* p_Memory, U v_Value) noexcept { return __atomic_exchange_n(p_Memory, v_Value, gnuOrder(Order)); }

	template<MemoryOrder Success, MemoryOrder Failure, typename U>
	STL_FORCEINLINE bool rawCompareExchange(U* p_Memory, U& r_Expected, U v_Desired) noexcept {
		return __atomic_compare_exchange_n(p_Memory, &r_Expected, v_Desired, false, gnuOrder(Success), gnuOrder(Failure));
	}

	template<MemoryOrder Order, typename U>
	STL_FORCEINLINE U rawFetchAdd(U* p_Memory, U v_Value) noexcept { return __atomic_fetch_add(p_Memory, v_Value, gnuOrder(Order)); }

	template<MemoryOrder Order, typename U>
	STL_FORCEINLINE U rawFetchAnd(U* p_Memory, U v_Value) noexcept { return __atomic_fetch_and(p_Memory, v_Value, gnuOrder(Order)); }

	template<MemoryOrder Order, typename U>
	STL_FORCEINLINE U rawFetchOr(U* p_Memory, U v_Value) noexcept { return __atomic_fetch_or(p_Memory, v_Value, gnuOrder(Order)); }

	template<MemoryOrder Order, typename U>
	STL_FORCEINLINE U rawFetchXor(U* p_Memory, U v_Value) noexcept { return __atomic_fetch_xor(p_Memory, v_Value, gnuOrder(Order)); }

	template<MemoryOrder Order, typename U>
	STL_FORCEINLINE U rawFetchNand(U* p_Memory, U v_Value) noexcept { return __atomic_fetch_nand(p_Memory, v_Value, gnuOrder(Order)); }

	template<MemoryOrder Order>
	STL_FORCEINLINE void fence() noexcept { if constexpr (Order != MemoryOrder::RELAXED) __atomic_thread_fence(gnuOrder(Order)); }

	STL_FORCEINLINE void compilerFence() noexcept { STL_COMPILER_BARRIER(); }

	STL_FORCEINLINE void pause() noexcept {
#if defined(__x86_64__) || defined(__i386__)
		_mm_pause();
#endif
	}
}
