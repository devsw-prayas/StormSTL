#pragma once
#include "StormSTL.h"
#include "StlDiagnostics.h"
#include "StlCore.h"
#include "StlElemOps.h"
#include "StlIDeque.h"
#include "StlIterable.h"
#include "StlMemAllocator.h"
#include "StlUnboundedDeque.h"

#include <new>
#include <type_traits>
#include <utility>

namespace Stl {
	// Growable deque over fixed-size blocks. Growing adds a block and only ever moves the table of block pointers, so a
	// pointer to an element stays valid until that element is popped. Iterators do not survive a push.
	// Emptied blocks are given back as elements are popped, except one spare and whatever reserve() asked to keep.
	//
	// Alloc is a raw allocator: allocate(bytes, alignment) -> void*, null on failure, and deallocate(ptr, bytes).
	// The table and the blocks each hold a copy of it, so it must be copyable: stateless, or an AllocatorRef.
	template<typename T, typename Alloc>
	class BlockDeque final : public IDeque<T, BlockDeque<T, Alloc>> {
		STL_STATIC_ASSERT(std::is_copy_constructible_v<Alloc>, "BlockDeque: Alloc must be copyable, pass a stateful allocator through AllocatorRef");
		friend struct Iterable::IterAccess;

		// Lives in the memory of a block that holds no elements.
		struct SpareBlock final {
			SpareBlock* m_Next;
		};

		// Exactly the blocks that hold at least one element, in order.
		UnboundedDeque<T*, Alloc> m_Table;
		SpareBlock* m_Spares = nullptr;
		size_t m_SpareCount = 0;
		size_t m_Offset = 0;
		size_t m_Size = 0;
		size_t m_KeepBlocks = 0;
		uint32_t m_Version = 0;
		STL_NO_UNIQUE_ADDRESS Alloc m_Alloc;

	public:
		// Elements per block: about 4 KiB worth, a power of two, at least 16.
		static constexpr size_t blockSize() noexcept {
			constexpr size_t BLOCK_BYTES = 4096;
			constexpr size_t MIN_BLOCK = 16;
			return sizeof(T) > BLOCK_BYTES / MIN_BLOCK ? MIN_BLOCK : size_t{ 1 } << Core::log2Floor(BLOCK_BYTES / sizeof(T));
		}

		BlockDeque() noexcept requires std::is_default_constructible_v<Alloc> : m_Table(), m_Alloc() {}

		explicit BlockDeque(Alloc v_Alloc) noexcept : m_Table(v_Alloc), m_Alloc(std::move(v_Alloc)) {}

		BlockDeque(const BlockDeque&) = delete;
		BlockDeque& operator=(const BlockDeque&) = delete;

		BlockDeque(BlockDeque&& r_Other) noexcept : m_Table(std::move(r_Other.m_Table)), m_Alloc(std::move(r_Other.m_Alloc)) {
			steal(r_Other);
		}

		BlockDeque& operator=(BlockDeque&& r_Other) noexcept {
			if (this != &r_Other) {
				releaseAll();
				m_Table = std::move(r_Other.m_Table);
				m_Alloc = std::move(r_Other.m_Alloc);
				steal(r_Other);
			}
			return *this;
		}

		~BlockDeque() {
			releaseAll();
		}

		T& operator[](size_t v_Index) noexcept {
			STL_DEBUG_ASSERT(v_Index < m_Size);
			return *slot(m_Offset + v_Index);
		}

		const T& operator[](size_t v_Index) const noexcept {
			STL_DEBUG_ASSERT(v_Index < m_Size);
			return *slot(m_Offset + v_Index);
		}

		// Null when out of range.
		T* at(size_t v_Index) noexcept {
			return v_Index < m_Size ? slot(m_Offset + v_Index) : nullptr;
		}

		const T* at(size_t v_Index) const noexcept {
			return v_Index < m_Size ? slot(m_Offset + v_Index) : nullptr;
		}

		// Slots in every block held, spares included.
		STL_NODISCARD size_t capacity() const noexcept {
			return blocksHeld() * blockSize();
		}

		// Holds enough blocks that no push allocates until there are more than v_Count elements.
		// 0 drops the reservation. Returns false, keeping the old one, when an allocation fails.
		STL_NODISCARD bool reserve(size_t v_Count) {
			// v_Count elements can start on the last slot of a block.
			const size_t l_blocks = v_Count == 0 ? 0 : (v_Count - 1) / blockSize() + (v_Count > 1 ? 2 : 1);
			return keepBlocks(l_blocks);
		}

		// Destroys the elements. Blocks go back as if everything had been popped.
		void clear() noexcept {
			while (m_Size != 0) {
				const size_t l_run = frontRun(m_Size);
				Core::ElemOps<T>::destroy(slot(m_Offset), l_run);
				dropFront(l_run);
			}
			++m_Version;
		}

		// Replaces r_Out's elements with copies of these. Returns false, leaving r_Out alone, when an allocation fails.
		STL_NODISCARD bool clone(BlockDeque& r_Out) const {
			if (this == &r_Out) return true;
			BlockDeque l_copy(r_Out.m_Alloc);
			if (!l_copy.keepBlocks(r_Out.m_KeepBlocks)) return false;
			for (size_t l_done = 0; l_done < m_Size;) {
				const size_t l_position = m_Offset + l_done;
				const size_t l_room = blockSize() - l_position % blockSize();
				const size_t l_run = l_room < m_Size - l_done ? l_room : m_Size - l_done;
				if (!l_copy.pushBackN(slot(l_position), l_run)) return false;
				l_done += l_run;
			}
			r_Out = std::move(l_copy);
			return true;
		}

		// Appends copies of v_Count elements, all or nothing. The source may be part of this deque.
		STL_NODISCARD bool pushBackN(const T* p_Src, size_t v_Count) {
			if (v_Count == 0) return true;
			const size_t l_free = m_Table.size() * blockSize() - (m_Offset + m_Size);
			const size_t l_added = v_Count <= l_free ? 0 : (v_Count - l_free - 1) / blockSize() + 1;
			for (size_t l_i = 0; l_i < l_added; ++l_i) {
				if (addBlock<true>()) continue;
				while (l_i-- > 0) retire(m_Table.popBack());
				return false;
			}
			while (v_Count != 0) {
				const size_t l_position = m_Offset + m_Size;
				const size_t l_room = blockSize() - l_position % blockSize();
				const size_t l_run = l_room < v_Count ? l_room : v_Count;
				Core::ElemOps<T>::copy(slot(l_position), p_Src, l_run);
				m_Size += l_run;
				p_Src += l_run;
				v_Count -= l_run;
			}
			++m_Version;
			return true;
		}

		// Moves up to v_Count elements off the front into existing objects at p_Out. Returns how many.
		size_t popFrontN(T* p_Out, size_t v_Count) {
			const size_t l_count = v_Count < m_Size ? v_Count : m_Size;
			for (size_t l_done = 0; l_done < l_count;) {
				const size_t l_run = frontRun(l_count - l_done);
				T* l_src = slot(m_Offset);
				if constexpr (std::is_trivially_copyable_v<T>) {
					Core::ElemOps<T>::relocate(p_Out + l_done, l_src, l_run);
				} else {
					for (size_t l_i = 0; l_i < l_run; ++l_i) p_Out[l_done + l_i] = std::move(l_src[l_i]);
					Core::ElemOps<T>::destroy(l_src, l_run);
				}
				dropFront(l_run);
				l_done += l_run;
			}
			if (l_count != 0) ++m_Version;
			return l_count;
		}

		// IDeque

		template<typename... Args>
		bool pushBackImpl(Args&&... u_Args) {
			if (m_Offset + m_Size == m_Table.size() * blockSize() && !addBlock<true>()) return false;
			::new (static_cast<void*>(slot(m_Offset + m_Size))) T(std::forward<Args>(u_Args)...);
			++m_Size;
			++m_Version;
			return true;
		}

		template<typename... Args>
		bool pushFrontImpl(Args&&... u_Args) {
			if (m_Offset == 0) {
				if (!addBlock<false>()) return false;
				m_Offset = blockSize();
			}
			::new (static_cast<void*>(slot(m_Offset - 1))) T(std::forward<Args>(u_Args)...);
			--m_Offset;
			++m_Size;
			++m_Version;
			return true;
		}

		T popBackImpl() {
			T* l_last = slot(m_Offset + m_Size - 1);
			T l_value(std::move(*l_last));
			l_last->~T();
			--m_Size;
			if (m_Size == 0) {
				dropLast();
			} else if (m_Offset + m_Size == (m_Table.size() - 1) * blockSize()) {
				retire(m_Table.popBack());
			}
			++m_Version;
			return l_value;
		}

		T popFrontImpl() {
			T* l_first = slot(m_Offset);
			T l_value(std::move(*l_first));
			l_first->~T();
			dropFront(1);
			++m_Version;
			return l_value;
		}

		T& peekBackImpl() noexcept {
			return *slot(m_Offset + m_Size - 1);
		}

		const T& peekBackImpl() const noexcept {
			return *slot(m_Offset + m_Size - 1);
		}

		T& peekFrontImpl() noexcept {
			return *slot(m_Offset);
		}

		const T& peekFrontImpl() const noexcept {
			return *slot(m_Offset);
		}

		bool isEmptyImpl() const noexcept {
			return m_Size == 0;
		}

		size_t sizeImpl() const noexcept {
			return m_Size;
		}

	private:
		static constexpr size_t blockAlign() noexcept {
			return alignof(T) > Core::CACHE_LINE_SIZE ? alignof(T) : Core::CACHE_LINE_SIZE;
		}

		// v_Position counts slots from the start of the first block.
		T* slot(size_t v_Position) const noexcept {
			return m_Table.data()[v_Position / blockSize()] + v_Position % blockSize();
		}

		size_t blocksHeld() const noexcept {
			return m_Table.size() + m_SpareCount;
		}

		bool keepBlocks(size_t v_Blocks) {
			while (blocksHeld() < v_Blocks) {
				T* l_block = acquire();
				if (!l_block) {
					trimSpares();
					return failed();
				}
				addSpare(l_block);
			}
			if (!m_Table.reserve(v_Blocks)) {
				trimSpares();
				return false;
			}
			m_KeepBlocks = v_Blocks;
			trimSpares();
			return true;
		}

		// How many of the first v_Count elements are in the first block.
		size_t frontRun(size_t v_Count) const noexcept {
			const size_t l_room = blockSize() - m_Offset;
			return v_Count < l_room ? v_Count : l_room;
		}

		// Forgets v_Count already destroyed elements, all in the first block.
		void dropFront(size_t v_Count) {
			m_Offset += v_Count;
			m_Size -= v_Count;
			if (m_Size == 0) {
				dropLast();
			} else if (m_Offset == blockSize()) {
				retire(m_Table.popFront());
				m_Offset = 0;
			}
		}

		// The last element is gone, so one block is left and it is empty.
		void dropLast() {
			retire(m_Table.popBack());
			m_Offset = 0;
		}

		T* acquire() {
			return static_cast<T*>(m_Alloc.allocate(blockSize() * sizeof(T), blockAlign()));
		}

		void release(T* p_Block) {
			m_Alloc.deallocate(static_cast<void*>(p_Block), blockSize() * sizeof(T));
		}

		static bool failed() noexcept {
			if constexpr (!Memory::Allocators::IsFailureExpected<Alloc>) STL_DEBUG_ASSERT(false);
			return false;
		}

		void addSpare(T* p_Block) noexcept {
			STL_STATIC_ASSERT(blockSize() * sizeof(T) >= sizeof(SpareBlock), "BlockDeque: a block must be able to hold a pointer");
			m_Spares = ::new (static_cast<void*>(p_Block)) SpareBlock{ m_Spares };
			++m_SpareCount;
		}

		T* takeSpare() noexcept {
			SpareBlock* l_spare = m_Spares;
			m_Spares = l_spare->m_Next;
			--m_SpareCount;
			return reinterpret_cast<T*>(l_spare);
		}

		// Keeps one spare, so going back and forth over a block edge does not allocate, or more if reserved.
		void trimSpares() {
			while (m_SpareCount > 1 && blocksHeld() > m_KeepBlocks) release(takeSpare());
		}

		// For a block already out of the table.
		void retire(T* p_Block) {
			addSpare(p_Block);
			trimSpares();
		}

		template<bool Back>
		bool addBlock() {
			T* l_block = m_SpareCount != 0 ? takeSpare() : acquire();
			if (!l_block) return failed();
			if (Back ? m_Table.pushBack(l_block) : m_Table.pushFront(l_block)) return true;
			retire(l_block);
			return false;
		}

		void releaseAll() {
			clear();
			while (m_SpareCount != 0) release(takeSpare());
		}

		// Expects this deque to own no blocks; the table is moved by the caller.
		void steal(BlockDeque& r_Other) noexcept {
			m_Spares = std::exchange(r_Other.m_Spares, nullptr);
			m_SpareCount = std::exchange(r_Other.m_SpareCount, 0);
			m_Offset = std::exchange(r_Other.m_Offset, 0);
			m_Size = std::exchange(r_Other.m_Size, 0);
			m_KeepBlocks = std::exchange(r_Other.m_KeepBlocks, 0);
			++m_Version;
			++r_Other.m_Version;
		}
	};

	template<typename T, typename Alloc>
	struct Iterable::IterIntrospect<BlockDeque<T, Alloc>> final {
		using Tags = TagTup<BlockIter<BlockDeque<T, Alloc>>, ReverseBlockIter<BlockDeque<T, Alloc>>>;
	};
}
