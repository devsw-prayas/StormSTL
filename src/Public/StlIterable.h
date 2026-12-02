#pragma once
#include "StormSTL.h"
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

		template<typename D> requires IsContiguous<D>
		static size_t size(D& r_Ds) noexcept {
			if constexpr (std::is_array_v<decltype(D::m_Data)>) {
				return std::extent_v<decltype(D::m_Data)>;
			} else {
				return static_cast<size_t>(r_Ds.m_Size);
			}
		}
	};

	template<typename D>
	concept ContiguousLayout = IterAccess::IsContiguous<std::remove_cv_t<D>>;

	template<typename D>
	using ContiguousElemType = std::remove_pointer_t<decltype(IterAccess::data(std::declval<D&>()))>;

	struct Iterate final {
		template<template<typename> class As, typename DS>
		static As<DS> on(DS& r_Ds) noexcept {
			using Bare = std::remove_cv_t<DS>;
			static_assert(IsTagType<As<Bare>, typename IterIntrospect<Bare>::Tags>, "Iterate::on: iterator not allowed for this container, or the container is not iterable");
			return As<DS>(r_Ds);
		}
	};

	enum class IterDir : uint8_t {
		Forward, Reverse
	};

	struct IterEnd final {};

	template<typename D, IterDir Dir = IterDir::Forward>
	class ContiguousIter final {
		static_assert(ContiguousLayout<D>, "ContiguousIter: D must befriend Iterable::IterAccess and use m_Data/m_Size (or a C array m_Data)");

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
}
