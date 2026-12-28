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
	enum class WindowEnd : uint8_t {
		Front, Back
	};

	enum class WindowAction : uint8_t {
		None, Slide, Grow, Shrink
	};

	struct WindowPlan final {
		size_t m_Capacity;
		size_t m_Head;
		WindowAction m_Action;
	};

	// Decides how a window [head, tail) inside a flat buffer makes room for a push. Sizes in, decision out.
	struct WindowOps final {
		static constexpr size_t MIN_CAPACITY = 16;

		// Buffer size that holds v_Count elements without growing, whichever ends are used.
		// Sliding stays cheap up to about 2/3 full, hence the extra half.
		static constexpr size_t reserveCapacity(size_t v_Count) noexcept {
			size_t l_capacity = 0;
			if (STL_UNLIKELY(Core::addOverflow(v_Count, 2 * quarterUp(v_Count), l_capacity))) STL_TRAP();
			return l_capacity < MIN_CAPACITY ? MIN_CAPACITY : l_capacity;
		}

		// v_Reserved: element count promised by reserve(). The buffer never grows while the elements fit in it, and never
		// shrinks below reserveCapacity(v_Reserved).
		// v_CanResize = false plans inside the current buffer only; Grow then means the push does not fit.
		static constexpr WindowPlan plan(size_t v_Head, size_t v_Tail, size_t v_Capacity, size_t v_Reserved, size_t v_Count, WindowEnd v_End, bool v_CanResize = true) noexcept {
			const bool l_isBack = v_End == WindowEnd::Back;
			const size_t l_live = v_Tail - v_Head;
			const size_t l_back = v_Capacity - v_Tail;
			const size_t l_near = l_isBack ? l_back : v_Head;
			const size_t l_far = l_isBack ? v_Head : l_back;
			const size_t l_quarter = v_Capacity / 4;

			size_t l_needed = 0;
			if (STL_UNLIKELY(Core::addOverflow(l_live, v_Count, l_needed))) STL_TRAP();

			if (v_CanResize && l_needed <= l_quarter && (l_near < l_quarter || l_far < l_quarter)) {
				const size_t l_floor = reserveCapacity(v_Reserved);
				if (v_Capacity > l_floor) {
					const size_t l_capacity = shrinkCapacity(v_Capacity, l_needed, l_floor);
					// A window used from one end only stays pinned to the other.
					const size_t l_farAfter = l_far == 0 ? 0 : (l_capacity - l_live) / 2;
					return { l_capacity, l_isBack ? l_farAfter : l_capacity - l_farAfter - l_live, WindowAction::Shrink };
				}
			}

			if (l_near >= v_Count) return { v_Capacity, v_Head, WindowAction::None };

			// Slide by half the difference between the gaps, which centres the window, or further if the push needs it.
			const size_t l_missing = v_Count - l_near;
			if (l_far >= l_missing) {
				size_t l_slide = l_far > l_near ? (l_far - l_near) / 2 : 0;
				if (l_slide < l_missing) l_slide = l_missing;
				// At most 4 elements moved per slot freed, unless growing is off the table.
				if (l_slide >= quarterUp(l_live) || l_needed <= v_Reserved || !v_CanResize) {
					return { v_Capacity, l_isBack ? v_Head - l_slide : v_Head + l_slide, WindowAction::Slide };
				}
			}

			if (!v_CanResize) return { v_Capacity, v_Head, WindowAction::Grow };

			const size_t l_capacity = Core::growCapacity(v_Capacity, l_needed < MIN_CAPACITY ? MIN_CAPACITY : l_needed);
			const size_t l_spare = l_capacity - l_needed;
			const size_t l_farAfter = l_far < l_spare ? l_far : l_spare;
			return { l_capacity, l_isBack ? l_farAfter : l_capacity - l_farAfter - l_live, WindowAction::Grow };
		}

		// The common case of plan(..., 1, ...) without working out the rest: true only when the answer is None.
		// v_Near is the gap at the end being pushed to.
		static constexpr bool fitsInPlace(size_t v_Near, size_t v_Live, size_t v_Capacity, size_t v_Reserved) noexcept {
			if (v_Near == 0) return false;
			// Too full to shrink, or already at the smallest size. reserveCapacity has checked v_Reserved for overflow.
			return v_Live >= v_Capacity / 4 || v_Capacity <= MIN_CAPACITY || v_Capacity <= v_Reserved + 2 * quarterUp(v_Reserved);
		}

	private:
		static constexpr size_t quarterUp(size_t v_V) noexcept {
			return v_V / 4 + (v_V % 4 != 0);
		}

		// Straight to the size where v_Needed is more than a quarter, in golden-ratio steps.
		static constexpr size_t shrinkCapacity(size_t v_Capacity, size_t v_Needed, size_t v_Floor) noexcept {
			size_t l_capacity = v_Capacity;
			do {
				l_capacity = static_cast<size_t>(static_cast<double>(l_capacity) / Core::GOLDEN_RATIO);
			} while (l_capacity > v_Floor && v_Needed <= l_capacity / 4);
			return l_capacity < v_Floor ? v_Floor : l_capacity;
		}
	};

	// Growable deque whose elements always sit in one flat run, a window that slides inside its buffer.
	// Any push may move the elements, so it invalidates pointers and iterators. A pop only invalidates what it removed,
	// never moves the rest and never calls the allocator. Manages its own memory; reserve() is the only control.
	//
	// Alloc is a raw allocator: allocate(bytes, alignment) -> void*, null on failure, and deallocate(ptr, bytes).
	template<typename T, typename Alloc>
	class UnboundedDeque final : public IDeque<T, UnboundedDeque<T, Alloc>> {
		friend struct Iterable::IterAccess;

		T* m_Buffer = nullptr;
		T* m_Data = nullptr;
		size_t m_Size = 0;
		size_t m_Capacity = 0;
		size_t m_Reserved = 0;
		uint32_t m_Version = 0;
		STL_NO_UNIQUE_ADDRESS Alloc m_Alloc;

	public:
		UnboundedDeque() noexcept requires std::is_default_constructible_v<Alloc> : m_Alloc() {}

		explicit UnboundedDeque(Alloc v_Alloc) noexcept : m_Alloc(std::move(v_Alloc)) {}

		UnboundedDeque(const UnboundedDeque&) = delete;
		UnboundedDeque& operator=(const UnboundedDeque&) = delete;

		UnboundedDeque(UnboundedDeque&& r_Other) noexcept : m_Alloc(std::move(r_Other.m_Alloc)) {
			steal(r_Other);
		}

		UnboundedDeque& operator=(UnboundedDeque&& r_Other) noexcept {
			if (this != &r_Other) {
				Core::ElemOps<T>::destroy(m_Data, m_Size);
				release(m_Buffer, m_Capacity);
				m_Alloc = std::move(r_Other.m_Alloc);
				steal(r_Other);
			}
			return *this;
		}

		~UnboundedDeque() {
			Core::ElemOps<T>::destroy(m_Data, m_Size);
			release(m_Buffer, m_Capacity);
		}

		T& operator[](size_t v_Index) noexcept {
			STL_DEBUG_ASSERT(v_Index < m_Size);
			return m_Data[v_Index];
		}

		const T& operator[](size_t v_Index) const noexcept {
			STL_DEBUG_ASSERT(v_Index < m_Size);
			return m_Data[v_Index];
		}

		// Null when out of range.
		T* at(size_t v_Index) noexcept {
			return v_Index < m_Size ? m_Data + v_Index : nullptr;
		}

		const T* at(size_t v_Index) const noexcept {
			return v_Index < m_Size ? m_Data + v_Index : nullptr;
		}

		// All elements, front to back.
		T* data() noexcept {
			return m_Data;
		}

		const T* data() const noexcept {
			return m_Data;
		}

		STL_NODISCARD size_t capacity() const noexcept {
			return m_Capacity;
		}

		// Makes room so the deque does not grow until it holds more than v_Count elements, and never shrinks below that.
		// 0 drops the reservation. Returns false, changing nothing, when the allocation fails.
		STL_NODISCARD bool reserve(size_t v_Count) {
			const size_t l_capacity = WindowOps::reserveCapacity(v_Count);
			if (v_Count != 0 && m_Capacity < l_capacity) {
				T* l_buffer = acquire(l_capacity);
				if (!l_buffer) return failed();
				moveTo(l_buffer, l_capacity, head() == 0 ? 0 : (l_capacity - m_Size) / 2);
				++m_Version;
			}
			m_Reserved = v_Count;
			return true;
		}

		// Destroys the elements and keeps the buffer.
		void clear() noexcept {
			Core::ElemOps<T>::destroy(m_Data, m_Size);
			m_Data = m_Buffer;
			m_Size = 0;
			++m_Version;
		}

		// Replaces r_Out's elements with copies of these. Returns false, leaving r_Out alone, when the allocation fails.
		STL_NODISCARD bool clone(UnboundedDeque& r_Out) const {
			if (this == &r_Out) return true;
			if (r_Out.m_Capacity < m_Size) {
				const size_t l_capacity = m_Size < WindowOps::MIN_CAPACITY ? WindowOps::MIN_CAPACITY : m_Size;
				T* l_buffer = r_Out.acquire(l_capacity);
				if (!l_buffer) return r_Out.failed();
				r_Out.clear();
				r_Out.moveTo(l_buffer, l_capacity, 0);
			} else {
				r_Out.clear();
			}
			Core::ElemOps<T>::copy(r_Out.m_Data, m_Data, m_Size);
			r_Out.m_Size = m_Size;
			return true;
		}

		// Appends copies of v_Count elements, all or nothing. The source may be part of this deque.
		STL_NODISCARD bool pushBackN(const T* p_Src, size_t v_Count) {
			if (v_Count == 0) return true;
			WindowPlan l_plan = planFor(v_Count, WindowEnd::Back, true);
			if (l_plan.m_Action == WindowAction::Grow || l_plan.m_Action == WindowAction::Shrink) {
				if (T* l_buffer = acquire(l_plan.m_Capacity)) {
					// Copied before the old elements move, in case the source is among them.
					Core::ElemOps<T>::copy(l_buffer + l_plan.m_Head + m_Size, p_Src, v_Count);
					moveTo(l_buffer, l_plan.m_Capacity, l_plan.m_Head);
					return commit(v_Count);
				}
				l_plan = planFor(v_Count, WindowEnd::Back, false);
				if (l_plan.m_Action == WindowAction::Grow) return failed();
			}
			if (l_plan.m_Action == WindowAction::Slide) {
				const uintptr_t l_src = reinterpret_cast<uintptr_t>(p_Src);
				const bool l_isOwn = l_src >= reinterpret_cast<uintptr_t>(m_Data) && l_src < reinterpret_cast<uintptr_t>(m_Data + m_Size);
				const size_t l_index = l_isOwn ? static_cast<size_t>(p_Src - m_Data) : 0;
				slideTo(l_plan.m_Head);
				if (l_isOwn) p_Src = m_Data + l_index;
			}
			Core::ElemOps<T>::copy(m_Data + m_Size, p_Src, v_Count);
			return commit(v_Count);
		}

		// Moves up to v_Count elements off the front into existing objects at p_Out. Returns how many.
		size_t popFrontN(T* p_Out, size_t v_Count) {
			const size_t l_count = v_Count < m_Size ? v_Count : m_Size;
			if (l_count == 0) return 0;
			if constexpr (std::is_trivially_copyable_v<T>) {
				Core::ElemOps<T>::relocate(p_Out, m_Data, l_count);
			} else {
				for (size_t l_i = 0; l_i < l_count; ++l_i) p_Out[l_i] = std::move(m_Data[l_i]);
				Core::ElemOps<T>::destroy(m_Data, l_count);
			}
			m_Data += l_count;
			m_Size -= l_count;
			++m_Version;
			return l_count;
		}

		// IDeque

		template<typename... Args>
		bool pushBackImpl(Args&&... u_Args) {
			return push<WindowEnd::Back>(std::forward<Args>(u_Args)...);
		}

		template<typename... Args>
		bool pushFrontImpl(Args&&... u_Args) {
			return push<WindowEnd::Front>(std::forward<Args>(u_Args)...);
		}

		T popBackImpl() {
			T* l_last = m_Data + m_Size - 1;
			T l_value(std::move(*l_last));
			l_last->~T();
			--m_Size;
			++m_Version;
			return l_value;
		}

		T popFrontImpl() {
			T l_value(std::move(*m_Data));
			m_Data->~T();
			++m_Data;
			--m_Size;
			++m_Version;
			return l_value;
		}

		T& peekBackImpl() noexcept {
			return m_Data[m_Size - 1];
		}

		const T& peekBackImpl() const noexcept {
			return m_Data[m_Size - 1];
		}

		T& peekFrontImpl() noexcept {
			return *m_Data;
		}

		const T& peekFrontImpl() const noexcept {
			return *m_Data;
		}

		bool isEmptyImpl() const noexcept {
			return m_Size == 0;
		}

		size_t sizeImpl() const noexcept {
			return m_Size;
		}

	private:
		static constexpr size_t bufferAlign() noexcept {
			return alignof(T) > Core::CACHE_LINE_SIZE ? alignof(T) : Core::CACHE_LINE_SIZE;
		}

		size_t head() const noexcept {
			return static_cast<size_t>(m_Data - m_Buffer);
		}

		WindowPlan planFor(size_t v_Count, WindowEnd v_End, bool v_CanResize) const noexcept {
			return WindowOps::plan(head(), head() + m_Size, m_Capacity, m_Reserved, v_Count, v_End, v_CanResize);
		}

		T* acquire(size_t v_Capacity) {
			size_t l_bytes = 0;
			if (STL_UNLIKELY(Core::mulOverflow(v_Capacity, sizeof(T), l_bytes))) STL_TRAP();
			return static_cast<T*>(m_Alloc.allocate(l_bytes, bufferAlign()));
		}

		void release(T* p_Buffer, size_t v_Capacity) {
			if (p_Buffer) m_Alloc.deallocate(static_cast<void*>(p_Buffer), v_Capacity * sizeof(T));
		}

		// The one place an operation gives up for lack of memory.
		static bool failed() noexcept {
			if constexpr (!Memory::Allocators::IsFailureExpected<Alloc>) STL_DEBUG_ASSERT(false);
			return false;
		}

		void moveTo(T* p_Buffer, size_t v_Capacity, size_t v_Head) {
			Core::ElemOps<T>::relocate(p_Buffer + v_Head, m_Data, m_Size);
			release(m_Buffer, m_Capacity);
			m_Buffer = p_Buffer;
			m_Data = p_Buffer + v_Head;
			m_Capacity = v_Capacity;
		}

		void slideTo(size_t v_Head) noexcept {
			Core::ElemOps<T>::shift(m_Buffer + v_Head, m_Data, m_Size);
			m_Data = m_Buffer + v_Head;
		}

		bool commit(size_t v_Count) noexcept {
			m_Size += v_Count;
			++m_Version;
			return true;
		}

		template<WindowEnd End, typename... Args>
		bool push(Args&&... u_Args) {
			const size_t l_near = End == WindowEnd::Back ? m_Capacity - head() - m_Size : head();
			if (STL_LIKELY(WindowOps::fitsInPlace(l_near, m_Size, m_Capacity, m_Reserved))) return pushInPlace<End>(std::forward<Args>(u_Args)...);
			return pushPlanned<End>(std::forward<Args>(u_Args)...);
		}

		template<WindowEnd End, typename... Args>
		bool pushInPlace(Args&&... u_Args) {
			if constexpr (End == WindowEnd::Back) {
				::new (static_cast<void*>(m_Data + m_Size)) T(std::forward<Args>(u_Args)...);
			} else {
				::new (static_cast<void*>(m_Data - 1)) T(std::forward<Args>(u_Args)...);
				--m_Data;
			}
			return commit(1);
		}

		// The arguments may refer to an element of this deque, so the new element is always built before the others move.
		template<WindowEnd End, typename... Args>
		STL_NOINLINE bool pushPlanned(Args&&... u_Args) {
			WindowPlan l_plan = planFor(1, End, true);
			if (l_plan.m_Action == WindowAction::None) return pushInPlace<End>(std::forward<Args>(u_Args)...);
			if (l_plan.m_Action != WindowAction::Slide) {
				if (T* l_buffer = acquire(l_plan.m_Capacity)) {
					T* l_data = l_buffer + l_plan.m_Head;
					::new (static_cast<void*>(End == WindowEnd::Back ? l_data + m_Size : l_data - 1)) T(std::forward<Args>(u_Args)...);
					moveTo(l_buffer, l_plan.m_Capacity, l_plan.m_Head);
					if constexpr (End == WindowEnd::Front) --m_Data;
					return commit(1);
				}
				// No memory: use what is free in the current buffer, however far the elements have to move.
				l_plan = planFor(1, End, false);
				if (l_plan.m_Action == WindowAction::Grow) return failed();
				if (l_plan.m_Action == WindowAction::None) return pushInPlace<End>(std::forward<Args>(u_Args)...);
			}
			T l_value(std::forward<Args>(u_Args)...);
			slideTo(l_plan.m_Head);
			return pushInPlace<End>(std::move(l_value));
		}

		// Expects this deque to own nothing.
		void steal(UnboundedDeque& r_Other) noexcept {
			m_Buffer = std::exchange(r_Other.m_Buffer, nullptr);
			m_Data = std::exchange(r_Other.m_Data, nullptr);
			m_Size = std::exchange(r_Other.m_Size, 0);
			m_Capacity = std::exchange(r_Other.m_Capacity, 0);
			m_Reserved = std::exchange(r_Other.m_Reserved, 0);
			++m_Version;
			++r_Other.m_Version;
		}
	};

	template<typename T, typename Alloc>
	struct Iterable::IterIntrospect<UnboundedDeque<T, Alloc>> final {
		using Tags = TagTup<ContiguousIter<UnboundedDeque<T, Alloc>>, ReverseContiguousIter<UnboundedDeque<T, Alloc>>>;
	};
}
