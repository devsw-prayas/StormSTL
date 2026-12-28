#pragma once
#include "StormSTL.h"
#include "StlDiagnostics.h"
#include "StlCore.h"
#include "StlElemOps.h"
#include "StlMemAllocator.h"
#include "StlAtomicValue.h"

#include <new>
#include <type_traits>
#include <utility>

#if STL_COMPILER_MSVC
STL_DIAGNOSTIC_PUSH
STL_DISABLE_WARNING(4324) // padded for the cache-line alignment, on purpose
#endif

namespace Stl {
	// Bounded single-producer / single-consumer ring. Exactly one thread calls tryPush and exactly one thread calls tryPop;
	// the two may be the same thread. Neither side ever waits: a push into a full ring or a pop from an empty one returns false.
	//
	// The buffer is allocated once, in the constructor (a lazy first-push allocation would race), and never moves.
	// When that allocation fails the ring has no capacity: isValid() is false and every push returns false.
	//
	// Alloc is a raw allocator: allocate(bytes, alignment) -> void*, null on failure, and deallocate(ptr, bytes).
	template<typename T, typename Alloc>
	class SpscRing final {
		STL_STATIC_ASSERT(std::is_nothrow_destructible_v<T>, "SpscRing elements must be nothrow destructible");

		using Order = Atomics::MemoryOrder;

		// Cold line: written only by the constructor/destructor, read by both sides.
		T* m_Data = nullptr;
		size_t m_Mask;
		size_t m_Capacity = 0; // 0 when the allocation failed, so the full test alone rejects every push
		STL_NO_UNIQUE_ADDRESS Alloc m_Alloc;

		// Producer line. The counters never wrap to 0 at the end of the ring, only the slot (counter & m_Mask) does.
		STL_ALIGNAS(Core::CACHE_LINE_SIZE) Atomics::AtomicValue<size_t> m_Tail{0};
		size_t m_CachedHead = 0; // producer's last view of m_Head

		// Consumer line.
		STL_ALIGNAS(Core::CACHE_LINE_SIZE) Atomics::AtomicValue<size_t> m_Head{0};
		size_t m_CachedTail = 0; // consumer's last view of m_Tail

	public:
		// v_Capacity is rounded up to a power of two, at least 1.
		explicit SpscRing(size_t v_Capacity) noexcept requires std::is_default_constructible_v<Alloc> : m_Mask(Core::nextPow2(v_Capacity) - 1), m_Alloc() {
			init();
		}

		SpscRing(size_t v_Capacity, Alloc v_Alloc) noexcept : m_Mask(Core::nextPow2(v_Capacity) - 1), m_Alloc(std::move(v_Alloc)) {
			init();
		}

		// Other threads hold references to the ring, so it never moves.
		SpscRing(const SpscRing&) = delete;
		SpscRing& operator=(const SpscRing&) = delete;
		SpscRing(SpscRing&&) = delete;
		SpscRing& operator=(SpscRing&&) = delete;

		// Must not run while either side is still using the ring.
		~SpscRing() {
			if (!m_Data) return;
			const size_t l_head = m_Head.load<Order::RELAXED>();
			const size_t l_count = m_Tail.load<Order::RELAXED>() - l_head;
			const size_t l_run = m_Capacity - (l_head & m_Mask);
			const size_t l_first = l_count < l_run ? l_count : l_run;
			Core::ElemOps<T>::destroy(slot(l_head), l_first);
			Core::ElemOps<T>::destroy(m_Data, l_count - l_first);
			m_Alloc.deallocate(static_cast<void*>(m_Data), m_Capacity * sizeof(T));
		}

		// Producer only. Constructs the element in place. False when the ring is full (or has no buffer).
		template<typename... Args>
		STL_NODISCARD bool tryPush(Args&&... u_Args) {
			const size_t l_tail = m_Tail.load<Order::RELAXED>();
			if (l_tail - m_CachedHead >= m_Capacity) {
				m_CachedHead = m_Head.load<Order::ACQUIRE>();
				if (l_tail - m_CachedHead >= m_Capacity) return false;
			}
			::new (static_cast<void*>(slot(l_tail))) T(std::forward<Args>(u_Args)...);
			m_Tail.store<Order::RELEASE>(l_tail + 1);
			return true;
		}

		// Consumer only. Move-assigns the front element into r_Out and destroys the slot. False when the ring is empty.
		STL_NODISCARD bool tryPop(T& r_Out) {
			const size_t l_head = m_Head.load<Order::RELAXED>();
			if (l_head == m_CachedTail) {
				m_CachedTail = m_Tail.load<Order::ACQUIRE>();
				if (l_head == m_CachedTail) return false;
			}
			T* l_elem = slot(l_head);
			r_Out = std::move(*l_elem);
			l_elem->~T();
			m_Head.store<Order::RELEASE>(l_head + 1);
			return true;
		}

		STL_NODISCARD bool isValid() const noexcept {
			return m_Data != nullptr;
		}

		// 0 when the allocation failed.
		STL_NODISCARD size_t capacity() const noexcept {
			return m_Capacity;
		}

		// A snapshot from any thread; it may be stale by the time it returns. Exact when called by either side while the other is idle.
		STL_NODISCARD size_t sizeApprox() const noexcept {
			// Head first: a tail read afterwards is never behind it, so the difference cannot underflow.
			const size_t l_head = m_Head.load<Order::ACQUIRE>();
			const size_t l_count = m_Tail.load<Order::ACQUIRE>() - l_head;
			return l_count < m_Capacity ? l_count : m_Capacity;
		}

		STL_NODISCARD bool isEmptyApprox() const noexcept {
			return sizeApprox() == 0;
		}

	private:
		static constexpr size_t bufferAlign() noexcept {
			return alignof(T) > Core::CACHE_LINE_SIZE ? alignof(T) : Core::CACHE_LINE_SIZE;
		}

		T* slot(size_t v_Counter) const noexcept {
			return m_Data + (v_Counter & m_Mask);
		}

		void init() noexcept {
			STL_STATIC_ASSERT(alignof(SpscRing) == Core::CACHE_LINE_SIZE && sizeof(SpscRing) % Core::CACHE_LINE_SIZE == 0,
				"SpscRing must occupy whole cache lines");
			const size_t l_capacity = m_Mask + 1;
			size_t l_bytes = 0;
			if (STL_UNLIKELY(Core::mulOverflow(l_capacity, sizeof(T), l_bytes))) STL_TRAP();
			m_Data = static_cast<T*>(m_Alloc.allocate(l_bytes, bufferAlign()));
			if (STL_LIKELY(m_Data != nullptr)) {
				m_Capacity = l_capacity;
			} else if constexpr (!Memory::Allocators::IsFailureExpected<Alloc>) {
				STL_DEBUG_ASSERT(false);
			}
		}
	};
}

#if STL_COMPILER_MSVC
STL_DIAGNOSTIC_POP
#endif
