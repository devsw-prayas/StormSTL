#pragma once
#include "StormSTL.h"
#include "StlDiagnostics.h"
#include "StlCore.h"
#include "StlMemAllocator.h"
#include "StlAtomicValue.h"

#include <cstddef>
#include <cstdint>
#include <new>
#include <type_traits>
#include <utility>

#if STL_COMPILER_MSVC
STL_DIAGNOSTIC_PUSH
STL_DISABLE_WARNING(4324) // padded for the cache-line alignment, on purpose
#endif

namespace Stl {
	// Bounded multi-producer / multi-consumer ring (Vyukov). Any number of threads may call tryPush and tryPop at once.
	// Nobody waits: a push into a full ring or a pop from an empty one returns false. Lock-free on both sides; a thread
	// stalled inside a push or pop holds up only the partner of that one slot.
	//
	// Every slot carries a sequence number that says whose turn it is:
	//   seq == pos               free for the producer that claims pos
	//   seq == pos + 1           holds the element pushed at pos, ready for the consumer that claims pos
	//   seq == pos + capacity    free again, for the producer one lap later
	// A thread claims pos with a CAS on m_Tail (push) or m_Head (pop), then hands the slot over with a release store of seq.
	//
	// The buffer is allocated once, in the constructor, and never moves. When that allocation fails the ring has no
	// buffer: isValid() is false and every push returns false.
	//
	// PadSlots puts each slot on its own cache line: no false sharing between neighbouring slots under heavy contention,
	// at the cost of up to a cache line per slot.
	//
	// Alloc is a raw allocator: allocate(bytes, alignment) -> void*, null on failure, and deallocate(ptr, bytes).
	template<typename T, typename Alloc, bool PadSlots = false>
	class MpmcRing final {
		STL_STATIC_ASSERT(std::is_nothrow_destructible_v<T>, "MpmcRing elements must be nothrow destructible");

		using Order = Atomics::MemoryOrder;

		static constexpr size_t maxOf(size_t v_A, size_t v_B) noexcept {
			return v_A > v_B ? v_A : v_B;
		}

		static constexpr size_t SLOT_ALIGN = PadSlots
			? maxOf(Core::CACHE_LINE_SIZE, maxOf(alignof(T), alignof(size_t)))
			: maxOf(alignof(T), alignof(size_t));

		struct STL_ALIGNAS(SLOT_ALIGN) Slot {
			Atomics::AtomicValue<size_t> m_Seq;
			alignas(T) std::byte m_Storage[sizeof(T)];

			T* elem() noexcept {
				return std::launder(reinterpret_cast<T*>(m_Storage));
			}
		};

		// Cold line: written only by the constructor/destructor, read by everyone.
		Slot* m_Slots = nullptr;
		size_t m_Mask;
		STL_NO_UNIQUE_ADDRESS Alloc m_Alloc;

		// Counters never wrap to 0 at the end of the ring, only the slot (counter & m_Mask) does.
		STL_ALIGNAS(Core::CACHE_LINE_SIZE) Atomics::AtomicValue<size_t> m_Tail{0}; // next position to push
		STL_ALIGNAS(Core::CACHE_LINE_SIZE) Atomics::AtomicValue<size_t> m_Head{0}; // next position to pop

	public:
		// v_Capacity is rounded up to a power of two, at least 2 (with one slot "free" and "ready" would share a seq).
		explicit MpmcRing(size_t v_Capacity) noexcept requires std::is_default_constructible_v<Alloc> : m_Mask(Core::nextPow2(maxOf(v_Capacity, 2)) - 1), m_Alloc() {
			init();
		}

		MpmcRing(size_t v_Capacity, Alloc v_Alloc) noexcept : m_Mask(Core::nextPow2(maxOf(v_Capacity, 2)) - 1), m_Alloc(std::move(v_Alloc)) {
			init();
		}

		// Other threads hold references to the ring, so it never moves.
		MpmcRing(const MpmcRing&) = delete;
		MpmcRing& operator=(const MpmcRing&) = delete;
		MpmcRing(MpmcRing&&) = delete;
		MpmcRing& operator=(MpmcRing&&) = delete;

		// Must not run while any thread is still using the ring.
		~MpmcRing() {
			if (!m_Slots) return;
			if constexpr (!std::is_trivially_destructible_v<T>) {
				const size_t l_tail = m_Tail.load<Order::RELAXED>();
				for (size_t l_pos = m_Head.load<Order::RELAXED>(); l_pos != l_tail; ++l_pos) m_Slots[l_pos & m_Mask].elem()->~T();
			}
			m_Alloc.deallocate(static_cast<void*>(m_Slots), capacity() * sizeof(Slot));
		}

		// Constructs the element in place. False when the ring is full (or has no buffer).
		template<typename... Args>
		STL_NODISCARD bool tryPush(Args&&... u_Args) {
			if (STL_UNLIKELY(m_Slots == nullptr)) return false;
			size_t l_pos = m_Tail.load<Order::RELAXED>();
			Slot* l_slot;
			for (;;) {
				l_slot = &m_Slots[l_pos & m_Mask];
				const size_t l_seq = l_slot->m_Seq.template load<Order::ACQUIRE>();
				const intptr_t l_diff = static_cast<intptr_t>(l_seq - l_pos);
				if (l_diff == 0) {
					// On failure l_pos receives the current tail, and the loop retries from there.
					if (m_Tail.compareExchange<Order::RELAXED, Order::RELAXED>(l_pos, l_pos + 1)) break;
				} else if (l_diff < 0) {
					return false; // the slot still holds the element from one lap ago: full
				} else {
					l_pos = m_Tail.load<Order::RELAXED>(); // another producer took l_pos
				}
			}
			::new (static_cast<void*>(l_slot->m_Storage)) T(std::forward<Args>(u_Args)...);
			l_slot->m_Seq.template store<Order::RELEASE>(l_pos + 1);
			return true;
		}

		// Move-assigns the front element into r_Out and destroys the slot. False when the ring is empty.
		STL_NODISCARD bool tryPop(T& r_Out) {
			if (STL_UNLIKELY(m_Slots == nullptr)) return false;
			size_t l_pos = m_Head.load<Order::RELAXED>();
			Slot* l_slot;
			for (;;) {
				l_slot = &m_Slots[l_pos & m_Mask];
				const size_t l_seq = l_slot->m_Seq.template load<Order::ACQUIRE>();
				const intptr_t l_diff = static_cast<intptr_t>(l_seq - (l_pos + 1));
				if (l_diff == 0) {
					if (m_Head.compareExchange<Order::RELAXED, Order::RELAXED>(l_pos, l_pos + 1)) break;
				} else if (l_diff < 0) {
					return false; // nothing pushed at l_pos yet: empty
				} else {
					l_pos = m_Head.load<Order::RELAXED>(); // another consumer took l_pos
				}
			}
			T* l_elem = l_slot->elem();
			r_Out = std::move(*l_elem);
			l_elem->~T();
			l_slot->m_Seq.template store<Order::RELEASE>(l_pos + m_Mask + 1);
			return true;
		}

		STL_NODISCARD bool isValid() const noexcept {
			return m_Slots != nullptr;
		}

		// 0 when the allocation failed.
		STL_NODISCARD size_t capacity() const noexcept {
			return m_Slots ? m_Mask + 1 : 0;
		}

		// A snapshot from any thread; it may be stale by the time it returns. Counts claimed positions, so an element
		// whose push or pop is still in flight is already included or already left out.
		STL_NODISCARD size_t sizeApprox() const noexcept {
			// Head first: a tail read afterwards is never behind it, so the difference cannot underflow.
			const size_t l_head = m_Head.load<Order::ACQUIRE>();
			const size_t l_count = m_Tail.load<Order::ACQUIRE>() - l_head;
			const size_t l_capacity = capacity();
			return l_count < l_capacity ? l_count : l_capacity;
		}

		STL_NODISCARD bool isEmptyApprox() const noexcept {
			return sizeApprox() == 0;
		}

	private:
		void init() noexcept {
			STL_STATIC_ASSERT(alignof(MpmcRing) == Core::CACHE_LINE_SIZE && sizeof(MpmcRing) % Core::CACHE_LINE_SIZE == 0,
				"MpmcRing must occupy whole cache lines");
			const size_t l_capacity = m_Mask + 1;
			size_t l_bytes = 0;
			if (STL_UNLIKELY(Core::mulOverflow(l_capacity, sizeof(Slot), l_bytes))) STL_TRAP();
			void* l_raw = m_Alloc.allocate(l_bytes, maxOf(SLOT_ALIGN, Core::CACHE_LINE_SIZE));
			if (STL_UNLIKELY(l_raw == nullptr)) {
				if constexpr (!Memory::Allocators::IsFailureExpected<Alloc>) STL_DEBUG_ASSERT(false);
				return;
			}
			m_Slots = static_cast<Slot*>(l_raw);
			for (size_t l_i = 0; l_i < l_capacity; ++l_i) {
				::new (static_cast<void*>(&m_Slots[l_i])) Slot;
				m_Slots[l_i].m_Seq.template store<Order::RELAXED>(l_i);
			}
		}
	};
}

#if STL_COMPILER_MSVC
STL_DIAGNOSTIC_POP
#endif
