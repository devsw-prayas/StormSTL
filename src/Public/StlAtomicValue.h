#pragma once

#include "StlAtomics.h"
#include "StlDiagnostics.h"

namespace Stl::Atomics {
	// One value, any 1/2/4/8 byte atomic word. sizeof(AtomicValue<T>) == sizeof(T): no padding to 4, no widening.
	template<AtomicWord T>
	struct STL_ALIGNAS(sizeof(T)) AtomicValue final {
	private:
		T m_Value;

	public:
		AtomicValue() noexcept = default;
		~AtomicValue() = default;

		explicit AtomicValue(T v_Value) noexcept : m_Value(v_Value) {}

		AtomicValue(const AtomicValue&) = default;
		AtomicValue& operator=(const AtomicValue&) = default;
		AtomicValue(AtomicValue&&) noexcept = default;
		AtomicValue& operator=(AtomicValue&&) noexcept = default;

		template<MemoryOrder Order = MemoryOrder::SEQ_CST> requires LoadOrder<Order>
		STL_NODISCARD STL_FORCEINLINE T load() const noexcept { return Atomics::load<Order>(&m_Value); }

		template<MemoryOrder Order = MemoryOrder::SEQ_CST> requires StoreOrder<Order>
		STL_FORCEINLINE void store(T v_Value) noexcept { Atomics::store<Order>(&m_Value, v_Value); }

		template<MemoryOrder Order = MemoryOrder::SEQ_CST>
		STL_NODISCARD STL_FORCEINLINE T exchange(T v_Value) noexcept { return Atomics::exchange<Order>(&m_Value, v_Value); }

		template<MemoryOrder Success = MemoryOrder::SEQ_CST, MemoryOrder Failure = detail::failureOrderFor(Success)>
			requires CasOrders<Success, Failure>
		STL_FORCEINLINE bool compareExchange(T& r_Expected, T v_Desired) noexcept {
			return Atomics::compareExchange<Success, Failure>(&m_Value, r_Expected, v_Desired);
		}

		template<MemoryOrder Order = MemoryOrder::SEQ_CST> requires AtomicInteger<T>
		STL_FORCEINLINE T fetchAdd(T v_Value) noexcept { return Atomics::fetchAdd<Order>(&m_Value, v_Value); }

		template<MemoryOrder Order = MemoryOrder::SEQ_CST> requires AtomicInteger<T>
		STL_FORCEINLINE T fetchSub(T v_Value) noexcept { return Atomics::fetchSub<Order>(&m_Value, v_Value); }

		template<MemoryOrder Order = MemoryOrder::SEQ_CST> requires AtomicInteger<T>
		STL_FORCEINLINE T fetchAnd(T v_Value) noexcept { return Atomics::fetchAnd<Order>(&m_Value, v_Value); }

		template<MemoryOrder Order = MemoryOrder::SEQ_CST> requires AtomicInteger<T>
		STL_FORCEINLINE T fetchOr(T v_Value) noexcept { return Atomics::fetchOr<Order>(&m_Value, v_Value); }

		template<MemoryOrder Order = MemoryOrder::SEQ_CST> requires AtomicInteger<T>
		STL_FORCEINLINE T fetchXor(T v_Value) noexcept { return Atomics::fetchXor<Order>(&m_Value, v_Value); }

		template<MemoryOrder Order = MemoryOrder::SEQ_CST> requires AtomicInteger<T>
		STL_FORCEINLINE T fetchNand(T v_Value) noexcept { return Atomics::fetchNand<Order>(&m_Value, v_Value); }

		template<MemoryOrder Order = MemoryOrder::SEQ_CST> requires AtomicInteger<T>
		STL_FORCEINLINE T fetchMin(T v_Value) noexcept { return Atomics::fetchMin<Order>(&m_Value, v_Value); }

		template<MemoryOrder Order = MemoryOrder::SEQ_CST> requires AtomicInteger<T>
		STL_FORCEINLINE T fetchMax(T v_Value) noexcept { return Atomics::fetchMax<Order>(&m_Value, v_Value); }

		// Return the NEW value, matching the legacy increment/decrement.
		template<MemoryOrder Order = MemoryOrder::SEQ_CST> requires AtomicInteger<T>
		STL_FORCEINLINE T increment() noexcept { return Atomics::increment<Order>(&m_Value); }

		template<MemoryOrder Order = MemoryOrder::SEQ_CST> requires AtomicInteger<T>
		STL_FORCEINLINE T decrement() noexcept { return Atomics::decrement<Order>(&m_Value); }

		// Return whether the bit was set before the operation.
		template<MemoryOrder Order = MemoryOrder::SEQ_CST> requires AtomicInteger<T>
		STL_FORCEINLINE bool testAndSet(unsigned v_Bit) noexcept { return Atomics::bitTestAndSet<Order>(&m_Value, v_Bit); }

		template<MemoryOrder Order = MemoryOrder::SEQ_CST> requires AtomicInteger<T>
		STL_FORCEINLINE bool testAndReset(unsigned v_Bit) noexcept { return Atomics::bitTestAndReset<Order>(&m_Value, v_Bit); }

		STL_FORCEINLINE T* data() noexcept { return &m_Value; }
		STL_FORCEINLINE const T* data() const noexcept { return &m_Value; }
	};

	STL_STATIC_ASSERT(sizeof(AtomicValue<uint8_t>) == 1 && sizeof(AtomicValue<uint16_t>) == 2
		&& sizeof(AtomicValue<uint32_t>) == 4 && sizeof(AtomicValue<uint64_t>) == 8, "AtomicValue must not widen");
}
