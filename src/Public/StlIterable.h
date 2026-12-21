#pragma once
#include "StormSTL.h"
#include "StlDiagnostics.h"
#include <concepts>
#include <cstdint>

namespace Stl::Iterable {
	template<typename... T>
	struct TagTup {};

	template<typename X, typename T>
	inline constexpr bool IsTagType = false;

	template<typename X, typename... T>
	inline constexpr bool IsTagType<X, TagTup<T...>> = (std::is_same_v<X, T> || ...);

	template<typename D>
	struct IterIntrospect final {
		using Tags = TagTup<>;
	};

	struct IterAccess final {
		template<typename D>
		static constexpr bool IsContiguous = requires(D& r_Ds) {
			{ r_Ds.m_Data };
			{ r_Ds.m_Size } -> std::convertible_to<size_t>;
		} || requires { requires std::is_array_v<decltype(D::m_Data)>; };

		template<typename D> requires IsContiguous<D>
		static auto data(D& r_Ds) noexcept {
			using Elem = std::remove_pointer_t<std::decay_t<decltype(D::m_Data)>>;
			using Ptr = std::conditional_t<std::is_const_v<D>, const Elem*, Elem*>;
			return static_cast<Ptr>(r_Ds.m_Data);
		}

		template<typename D>
		static constexpr bool HasVersion = requires(D& r_Ds) {
			{&	r_Ds.m_Version} -> std::convertible_to<const uint32_t*>;
		};

		template<typename D> requires IsContiguous<D>
		static size_t size(D& r_Ds) noexcept {
			if constexpr (std::is_array_v<decltype(D::m_Data)>) {
				return std::extent_v<decltype(D::m_Data)>;
			} else {
				return static_cast<size_t>(r_Ds.m_Size);
			}
		}

		// Ring: m_Head and m_Tail count up without wrapping, the slot of either is counter & m_Mask.
		// A ring must not also have an m_Size, it would pass for contiguous.
		template<typename D>
		static constexpr bool IsRing = requires(D& r_Ds) {
			{ *r_Ds.m_Data };
			{ r_Ds.m_Head } -> std::convertible_to<size_t>;
			{ r_Ds.m_Tail } -> std::convertible_to<size_t>;
			{ r_Ds.m_Mask } -> std::convertible_to<size_t>;
		} && !IsContiguous<D>;

		template<typename D> requires IsRing<D>
		static auto ringData(D& r_Ds) noexcept {
			using Elem = std::remove_pointer_t<decltype(D::m_Data)>;
			using Ptr = std::conditional_t<std::is_const_v<D>, const Elem*, Elem*>;
			return static_cast<Ptr>(r_Ds.m_Data);
		}

		template<typename D> requires IsRing<D>
		static size_t ringHead(D& r_Ds) noexcept {
			return static_cast<size_t>(r_Ds.m_Head);
		}

		template<typename D> requires IsRing<D>
		static size_t ringTail(D& r_Ds) noexcept {
			return static_cast<size_t>(r_Ds.m_Tail);
		}

		template<typename D> requires IsRing<D>
		static size_t ringMask(D& r_Ds) noexcept {
			return static_cast<size_t>(r_Ds.m_Mask);
		}

		// Blocked: m_Table.data() lists the blocks in order, blockSize() slots each. The first element is m_Offset slots
		// into the first block and m_Size elements follow without gaps.
		template<typename D>
		static constexpr bool IsBlocked = requires(D& r_Ds) {
			{ **r_Ds.m_Table.data() };
			{ r_Ds.m_Offset } -> std::convertible_to<size_t>;
			{ r_Ds.m_Size } -> std::convertible_to<size_t>;
			{ D::blockSize() } -> std::convertible_to<size_t>;
		};

		template<typename D> requires IsBlocked<D>
		static auto blockTable(D& r_Ds) noexcept {
			using Elem = std::remove_pointer_t<std::remove_cvref_t<decltype(*r_Ds.m_Table.data())>>;
			using Block = std::conditional_t<std::is_const_v<D>, const Elem*, Elem*>;
			return static_cast<const Block*>(r_Ds.m_Table.data());
		}

		template<typename D> requires IsBlocked<D>
		static size_t blockOffset(D& r_Ds) noexcept {
			return static_cast<size_t>(r_Ds.m_Offset);
		}

		template<typename D> requires IsBlocked<D>
		static size_t blockCount(D& r_Ds) noexcept {
			return static_cast<size_t>(r_Ds.m_Size);
		}

		// Wrapper: a container in front of another one, held as m_Deque by value or by pointer. Iterating it iterates that one.
		template<typename D>
		static constexpr bool IsWrapper = requires(D& r_Ds) { r_Ds.m_Deque; };

		// A const wrapper gives a const container, through a pointer too.
		template<typename D> requires IsWrapper<D>
		static auto& wrapped(D& r_Ds) noexcept {
			if constexpr (std::is_pointer_v<decltype(D::m_Deque)>) {
				using Inner = std::remove_pointer_t<decltype(D::m_Deque)>;
				return static_cast<std::conditional_t<std::is_const_v<D>, const Inner&, Inner&>>(*r_Ds.m_Deque);
			} else {
				return r_Ds.m_Deque;
			}
		}

		template<typename D> requires HasVersion<D>
		static const uint32_t* version(D& r_Ds) noexcept {
			return &r_Ds.m_Version;
		}
	};

	template<typename D>
	concept ContiguousLayout = IterAccess::IsContiguous<std::remove_cv_t<D>>;

	template<typename D>
	using ContiguousElemType = std::remove_pointer_t<decltype(IterAccess::data(std::declval<D&>()))>;

	template<typename D>
	concept RingLayout = IterAccess::IsRing<std::remove_cv_t<D>>;

	template<typename D>
	using RingElemType = std::remove_pointer_t<decltype(IterAccess::ringData(std::declval<D&>()))>;

	template<typename D>
	concept BlockLayout = IterAccess::IsBlocked<std::remove_cv_t<D>>;

	template<typename D>
	using BlockElemType = std::remove_reference_t<decltype(**IterAccess::blockTable(std::declval<D&>()))>;

	enum class IterDir : uint8_t {
		Forward, Reverse
	};

	struct IterEnd final {};

	// Present in every build so on() returns the same type per config; the version check exists only in Debug.
	template<typename It>
	class IteratorGuard final {
		It m_It;
#if STL_BUILD_DEBUG
		const uint32_t* m_VersionPtr = nullptr;
		uint32_t m_Snapshot = 0;
#endif

		void checkVersion() const noexcept {
#if STL_BUILD_DEBUG
			STL_DEBUG_ASSERT(!m_VersionPtr || *m_VersionPtr == m_Snapshot);
#endif
		}

	public:
		template<typename DS>
		IteratorGuard(It&& r_It, DS& r_Ds) noexcept : m_It(static_cast<It&&>(r_It)) {
#if STL_BUILD_DEBUG
			if constexpr (IterAccess::HasVersion<DS>) {
				m_VersionPtr = IterAccess::version(r_Ds);
				m_Snapshot = *m_VersionPtr;
			}
#else
			STL_UNUSED(r_Ds);
#endif
		}

		decltype(auto) operator*() const noexcept {
			checkVersion();
			return *m_It;
		}

		IteratorGuard& operator++() noexcept {
			checkVersion();
			++m_It;
			return *this;
		}

		bool operator==(IterEnd v_End) const noexcept {
			return m_It == v_End;
		}

		IteratorGuard begin() const noexcept {
			return *this;
		}

		IterEnd end() const noexcept {
			return {};
		}
	};

	struct Iterate final {
		template<template<typename> class As, typename DS> requires IterAccess::IsWrapper<DS>
		static auto on(DS& r_Ds) noexcept {
			return on<As>(IterAccess::wrapped(r_Ds));
		}

		template<template<typename> class As, typename DS> requires (!IterAccess::IsWrapper<DS>)
		static IteratorGuard<As<DS>> on(DS& r_Ds) noexcept {
			using Bare = std::remove_cv_t<DS>;
			STL_STATIC_ASSERT((IsTagType<As<Bare>, typename IterIntrospect<Bare>::Tags>), "Iterate::on: iterator not allowed for this container, or the container is not iterable");
			return IteratorGuard<As<DS>>(As<DS>(r_Ds), r_Ds);
		}

		// DS& binds a const temporary, which would leave the iterator pointing into dead storage.
		template<template<typename> class As, typename DS>
		static void on(const DS&&) = delete;
	};

	template<typename D, IterDir Dir = IterDir::Forward>
	class ContiguousIter final {
		STL_STATIC_ASSERT(ContiguousLayout<D>, "ContiguousIter: D must befriend Iterable::IterAccess and use m_Data/m_Size (or a C array m_Data)");

		using E = ContiguousElemType<D>;
		E* m_Cur;
		E* m_Stop;

	public:
		explicit ContiguousIter(D& r_Ds) noexcept {
			E* l_data = IterAccess::data(r_Ds);
			E* l_end = l_data + IterAccess::size(r_Ds);
			if constexpr (Dir == IterDir::Forward) {
				m_Cur = l_data;
				m_Stop = l_end;
			} else {
				m_Cur = l_end;
				m_Stop = l_data;
			}
		}

		E& operator*() const noexcept {
			if constexpr (Dir == IterDir::Forward) {
				return *m_Cur;
			} else {
				return *(m_Cur - 1);
			}
		}

		ContiguousIter& operator++() noexcept {
			if constexpr (Dir == IterDir::Forward) {
				++m_Cur;
			} else {
				--m_Cur;
			}
			return *this;
		}

		bool operator==(IterEnd) const noexcept {
			return m_Cur == m_Stop;
		}

		ContiguousIter begin() const noexcept {
			return *this;
		}

		IterEnd end() const noexcept {
			return {};
		}
	};

	template<typename D>
	using ReverseContiguousIter = ContiguousIter<D, IterDir::Reverse>;

	template<typename D, IterDir Dir = IterDir::Forward>
	class RingIter final {
		STL_STATIC_ASSERT(RingLayout<D>, "RingIter: D must befriend Iterable::IterAccess and use m_Data/m_Head/m_Tail/m_Mask");

		using E = RingElemType<D>;
		E* m_Data;
		size_t m_Mask;
		size_t m_Cur;
		size_t m_Stop;

	public:
		explicit RingIter(D& r_Ds) noexcept : m_Data(IterAccess::ringData(r_Ds)), m_Mask(IterAccess::ringMask(r_Ds)) {
			if constexpr (Dir == IterDir::Forward) {
				m_Cur = IterAccess::ringHead(r_Ds);
				m_Stop = IterAccess::ringTail(r_Ds);
			} else {
				m_Cur = IterAccess::ringTail(r_Ds);
				m_Stop = IterAccess::ringHead(r_Ds);
			}
		}

		E& operator*() const noexcept {
			if constexpr (Dir == IterDir::Forward) {
				return m_Data[m_Cur & m_Mask];
			} else {
				return m_Data[(m_Cur - 1) & m_Mask];
			}
		}

		RingIter& operator++() noexcept {
			if constexpr (Dir == IterDir::Forward) {
				++m_Cur;
			} else {
				--m_Cur;
			}
			return *this;
		}

		bool operator==(IterEnd) const noexcept {
			return m_Cur == m_Stop;
		}

		RingIter begin() const noexcept {
			return *this;
		}

		IterEnd end() const noexcept {
			return {};
		}
	};

	template<typename D>
	using ReverseRingIter = RingIter<D, IterDir::Reverse>;

	// Walks each block as a flat run and only looks at the table when crossing into the next one.
	template<typename D, IterDir Dir = IterDir::Forward>
	class BlockIter final {
		STL_STATIC_ASSERT(BlockLayout<D>, "BlockIter: D must befriend Iterable::IterAccess and use m_Table/m_Offset/m_Size with a static blockSize()");

		using E = BlockElemType<D>;
		E* const* m_Block = nullptr;
		E* m_Cur = nullptr;
		E* m_Edge = nullptr;
		size_t m_Left;

	public:
		explicit BlockIter(D& r_Ds) noexcept : m_Left(IterAccess::blockCount(r_Ds)) {
			if (m_Left == 0) return;
			constexpr size_t BLOCK = D::blockSize();
			const size_t l_offset = IterAccess::blockOffset(r_Ds);
			if constexpr (Dir == IterDir::Forward) {
				m_Block = IterAccess::blockTable(r_Ds);
				m_Cur = *m_Block + l_offset;
				m_Edge = *m_Block + BLOCK;
			} else {
				const size_t l_last = l_offset + m_Left - 1;
				m_Block = IterAccess::blockTable(r_Ds) + l_last / BLOCK;
				m_Cur = *m_Block + l_last % BLOCK + 1;
				m_Edge = *m_Block;
			}
		}

		E& operator*() const noexcept {
			if constexpr (Dir == IterDir::Forward) {
				return *m_Cur;
			} else {
				return *(m_Cur - 1);
			}
		}

		BlockIter& operator++() noexcept {
			constexpr size_t BLOCK = D::blockSize();
			--m_Left;
			if constexpr (Dir == IterDir::Forward) {
				if (++m_Cur == m_Edge && m_Left != 0) {
					m_Cur = *++m_Block;
					m_Edge = m_Cur + BLOCK;
				}
			} else {
				if (--m_Cur == m_Edge && m_Left != 0) {
					m_Edge = *--m_Block;
					m_Cur = m_Edge + BLOCK;
				}
			}
			return *this;
		}

		bool operator==(IterEnd) const noexcept {
			return m_Left == 0;
		}

		BlockIter begin() const noexcept {
			return *this;
		}

		IterEnd end() const noexcept {
			return {};
		}
	};

	template<typename D>
	using ReverseBlockIter = BlockIter<D, IterDir::Reverse>;
}
