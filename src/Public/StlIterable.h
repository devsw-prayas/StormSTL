#pragma once
#include "StormSTL.h"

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

	struct Iterate final {
		template<template<typename> class As, typename DS>
		static As<DS> on(DS& r_Ds) noexcept {
			using Bare = std::remove_cv_t<DS>;
			static_assert(IsTagType<As<Bare>, typename IterIntrospect<Bare>::Tags>, "Iterate::on: iterator not allowed for this container, or the container is not iterable");
			return As<DS>(r_Ds);
		}
	};
}
