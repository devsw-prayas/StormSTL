#pragma once
#include "StormSTL.h"
#include "StlDiagnostics.h"
#include "StlCore.h"
#include "StlElemOps.h"
#include "StlIDeque.h"
#include "StlIterable.h"
#include "StlMemAllocator.h"

#include <new>
#include <type_traits>
#include <utility>

namespace Stl {
	// Fixed-size deque over a power-of-two ring. The buffer is allocated once, on the first push, and never moves:
	// a pointer to an element stays valid until that element is popped. A push into a full ring returns false.
	//
	// Alloc is a raw allocator: allocate(bytes, alignment) -> void*, null on failure, and deallocate(ptr, bytes).
	template<typename T, typename Alloc>
	class RingDeque final : public IDeque<T, RingDeque<T, Alloc>> {
		friend struct Iterable::IterAccess;

		// The counters never wrap to 0 at the end of the ring, only the slot (counter & m_Mask) does. They may run past
		// SIZE_MAX or below 0, which is harmless with a power-of-two capacity.
		T* m_Data = nullptr;
		size_t m_Head = 0;
		size_t m_Tail = 0;
		size_t m_Mask;
		uint32_t m_Version = 0;
		STL_NO_UNIQUE_ADDRESS Alloc m_Alloc;

	public:
		// v_Capacity is rounded up to a power of two, at least 1.
		explicit RingDeque(size_t v_Capacity) noexcept requires std::is_default_constructible_v<Alloc> : m_Mask(Core::nextPow2(v_Capacity) - 1), m_Alloc() {}

		RingDeque(size_t v_Capacity, Alloc v_Alloc) noexcept : m_Mask(Core::nextPow2(v_Capacity) - 1), m_Alloc(std::move(v_Alloc)) {}

		RingDeque(const RingDeque&) = delete;
		RingDeque& operator=(const RingDeque&) = delete;

		// The source is left empty with the same capacity, and allocates again if it is pushed to.
		RingDeque(RingDeque&& r_Other) noexcept : m_Mask(r_Other.m_Mask), m_Alloc(std::move(r_Other.m_Alloc)) {
			steal(r_Other);
		}

		RingDeque& operator=(RingDeque&& r_Other) noexcept {
			if (this != &r_Other) {
				destroyRange(m_Head, count());
				release();
				m_Alloc = std::move(r_Other.m_Alloc);
				m_Mask = r_Other.m_Mask;
				steal(r_Other);
			}
			return *this;
		}

		~RingDeque() {
			destroyRange(m_Head, count());
			release();
		}

		T& operator[](size_t v_Index) noexcept {
			STL_DEBUG_ASSERT(v_Index < count());
			return *slot(m_Head + v_Index);
		}

		const T& operator[](size_t v_Index) const noexcept {
			STL_DEBUG_ASSERT(v_Index < count());
			return *slot(m_Head + v_Index);
		}

		// Null when out of range.
		T* at(size_t v_Index) noexcept {
			return v_Index < count() ? slot(m_Head + v_Index) : nullptr;
		}

		const T* at(size_t v_Index) const noexcept {
			return v_Index < count() ? slot(m_Head + v_Index) : nullptr;
		}

		STL_NODISCARD size_t capacity() const noexcept {
			return m_Mask + 1;
		}

		STL_NODISCARD bool isFull() const noexcept {
			return count() == capacity();
		}

		// Destroys the elements and keeps the buffer.
		void clear() noexcept {
			destroyRange(m_Head, count());
			m_Head = 0;
			m_Tail = 0;
			++m_Version;
		}

		// Makes r_Out a copy of this ring, capacity included. Returns false, leaving r_Out alone, when the allocation fails.
		STL_NODISCARD bool clone(RingDeque& r_Out) const {
			if (this == &r_Out) return true;
			const size_t l_size = count();
			if (r_Out.m_Mask != m_Mask || !r_Out.m_Data) {
				T* l_buffer = nullptr;
				if (l_size != 0) {
					l_buffer = r_Out.acquire(capacity());
					if (!l_buffer) return failed();
				}
				r_Out.clear();
				r_Out.release();
				r_Out.m_Data = l_buffer;
				r_Out.m_Mask = m_Mask;
			} else {
				r_Out.clear();
			}
			const size_t l_first = runFrom(m_Head, l_size);
			Core::ElemOps<T>::copy(r_Out.m_Data, slot(m_Head), l_first);
			Core::ElemOps<T>::copy(r_Out.m_Data + l_first, m_Data, l_size - l_first);
			r_Out.m_Tail = l_size;
			return true;
		}

		// Appends copies of v_Count elements, all or nothing. The source may be part of this ring.
		STL_NODISCARD bool pushBackN(const T* p_Src, size_t v_Count) {
			if (v_Count == 0) return true;
			if (v_Count > capacity() - count()) return false;
			if (!ensureBuffer()) return false;
			const size_t l_first = runFrom(m_Tail, v_Count);
			Core::ElemOps<T>::copy(slot(m_Tail), p_Src, l_first);
			Core::ElemOps<T>::copy(m_Data, p_Src + l_first, v_Count - l_first);
			m_Tail += v_Count;
			++m_Version;
			return true;
		}

		// Moves up to v_Count elements off the front into existing objects at p_Out. Returns how many.
		size_t popFrontN(T* p_Out, size_t v_Count) {
			const size_t l_size = count();
			const size_t l_count = v_Count < l_size ? v_Count : l_size;
			if (l_count == 0) return 0;
			if constexpr (std::is_trivially_copyable_v<T>) {
				const size_t l_first = runFrom(m_Head, l_count);
				Core::ElemOps<T>::relocate(p_Out, slot(m_Head), l_first);
				Core::ElemOps<T>::relocate(p_Out + l_first, m_Data, l_count - l_first);
			} else {
				for (size_t l_i = 0; l_i < l_count; ++l_i) p_Out[l_i] = std::move(*slot(m_Head + l_i));
				destroyRange(m_Head, l_count);
			}
			m_Head += l_count;
			++m_Version;
			return l_count;
		}

		// IDeque

		template<typename... Args>
		bool pushBackImpl(Args&&... u_Args) {
			if (isFull() || !ensureBuffer()) return false;
			::new (static_cast<void*>(slot(m_Tail))) T(std::forward<Args>(u_Args)...);
			++m_Tail;
			++m_Version;
			return true;
		}

		template<typename... Args>
		bool pushFrontImpl(Args&&... u_Args) {
			if (isFull() || !ensureBuffer()) return false;
			::new (static_cast<void*>(slot(m_Head - 1))) T(std::forward<Args>(u_Args)...);
			--m_Head;
			++m_Version;
			return true;
		}

		T popBackImpl() {
			T* l_last = slot(m_Tail - 1);
			T l_value(std::move(*l_last));
			l_last->~T();
			--m_Tail;
			++m_Version;
			return l_value;
		}

		T popFrontImpl() {
			T* l_first = slot(m_Head);
			T l_value(std::move(*l_first));
			l_first->~T();
			++m_Head;
			++m_Version;
			return l_value;
		}

		T& peekBackImpl() noexcept {
			return *slot(m_Tail - 1);
		}

		const T& peekBackImpl() const noexcept {
			return *slot(m_Tail - 1);
		}

		T& peekFrontImpl() noexcept {
			return *slot(m_Head);
		}

		const T& peekFrontImpl() const noexcept {
			return *slot(m_Head);
		}

		bool isEmptyImpl() const noexcept {
			return m_Head == m_Tail;
		}

		size_t sizeImpl() const noexcept {
			return count();
		}

	private:
		static constexpr size_t bufferAlign() noexcept {
			return alignof(T) > Core::CACHE_LINE_SIZE ? alignof(T) : Core::CACHE_LINE_SIZE;
		}

		size_t count() const noexcept {
			return m_Tail - m_Head;
		}

		T* slot(size_t v_Counter) const noexcept {
			return m_Data + (v_Counter & m_Mask);
		}

		// How many of v_Count slots starting at v_Counter come before the end of the buffer; the rest start at slot 0.
		size_t runFrom(size_t v_Counter, size_t v_Count) const noexcept {
			const size_t l_run = capacity() - (v_Counter & m_Mask);
			return v_Count < l_run ? v_Count : l_run;
		}

		void destroyRange(size_t v_Counter, size_t v_Count) noexcept {
			const size_t l_first = runFrom(v_Counter, v_Count);
			Core::ElemOps<T>::destroy(slot(v_Counter), l_first);
			Core::ElemOps<T>::destroy(m_Data, v_Count - l_first);
		}

		T* acquire(size_t v_Capacity) {
			size_t l_bytes = 0;
			if (STL_UNLIKELY(Core::mulOverflow(v_Capacity, sizeof(T), l_bytes))) STL_TRAP();
			return static_cast<T*>(m_Alloc.allocate(l_bytes, bufferAlign()));
		}

		void release() {
			if (m_Data) m_Alloc.deallocate(static_cast<void*>(m_Data), capacity() * sizeof(T));
			m_Data = nullptr;
		}

		// Running out of memory. A full ring is not a failure and never gets here.
		static bool failed() noexcept {
			if constexpr (!Memory::Allocators::IsFailureExpected<Alloc>) STL_DEBUG_ASSERT(false);
			return false;
		}

		bool ensureBuffer() {
			if (STL_LIKELY(m_Data != nullptr)) return true;
			m_Data = acquire(capacity());
			return m_Data ? true : failed();
		}

		// Expects this ring to own nothing.
		void steal(RingDeque& r_Other) noexcept {
			m_Data = std::exchange(r_Other.m_Data, nullptr);
			m_Head = std::exchange(r_Other.m_Head, 0);
			m_Tail = std::exchange(r_Other.m_Tail, 0);
			++m_Version;
			++r_Other.m_Version;
		}
	};

	template<typename T, typename Alloc>
	struct Iterable::IterIntrospect<RingDeque<T, Alloc>> final {
		using Tags = TagTup<RingIter<RingDeque<T, Alloc>>, ReverseRingIter<RingDeque<T, Alloc>>>;
	};
}
