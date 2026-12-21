#pragma once
#include "StormSTL.h"
#include "StlDiagnostics.h"
#include "StlCore.h"
#include "StlMemOps.h"

#include <new>
#include <type_traits>
#include <utility>

// Bulk element operations shared by the containers. Stateless: everything comes in as an argument.
//
// p_Dst is always raw memory. After relocate or shift, a source slot that is not also a destination
// slot is dead and must not be destroyed again. A count of 0 is valid, null pointers included.
namespace Stl::Core {
	// Trivially copyable T: whole-range byte operations.
	template<typename T>
	struct ValOps final {
		// The ranges must not overlap.
		static void relocate(T* STL_RESTRICT p_Dst, T* STL_RESTRICT p_Src, size_t v_Count) noexcept {
			STL_STATIC_ASSERT(std::is_trivially_copyable_v<T>, "ValOps: T must be trivially copyable, use ObjOps");
			Memory::memCopy(static_cast<void*>(p_Dst), static_cast<const void*>(p_Src), v_Count * sizeof(T));
		}

		// The ranges may overlap.
		static void shift(T* p_Dst, T* p_Src, size_t v_Count) noexcept {
			STL_STATIC_ASSERT(std::is_trivially_copyable_v<T>, "ValOps: T must be trivially copyable, use ObjOps");
			Memory::memMove(static_cast<void*>(p_Dst), static_cast<const void*>(p_Src), v_Count * sizeof(T));
		}

		// The ranges must not overlap. The source stays alive.
		static void copy(T* STL_RESTRICT p_Dst, const T* STL_RESTRICT p_Src, size_t v_Count) noexcept {
			STL_STATIC_ASSERT(std::is_trivially_copyable_v<T>, "ValOps: T must be trivially copyable, use ObjOps");
			// A move-only type can still be trivially copyable.
			STL_STATIC_ASSERT(std::is_copy_constructible_v<T>, "ValOps::copy: T must be copy constructible");
			Memory::memCopy(static_cast<void*>(p_Dst), static_cast<const void*>(p_Src), v_Count * sizeof(T));
		}

		static void destroy(T* p_Ptr, size_t v_Count) noexcept {
			STL_UNUSED(p_Ptr);
			STL_UNUSED(v_Count);
		}
	};

	// Any other T: element by element, except that a type opted into IsTriviallyRelocatable still moves in bulk.
	template<typename T>
	struct ObjOps final {
		// The ranges must not overlap.
		static void relocate(T* STL_RESTRICT p_Dst, T* STL_RESTRICT p_Src, size_t v_Count) noexcept {
			if constexpr (IsTriviallyRelocatableV<T>) {
				Memory::memCopy(static_cast<void*>(p_Dst), static_cast<const void*>(p_Src), v_Count * sizeof(T));
			} else {
				for (size_t l_i = 0; l_i < v_Count; ++l_i) relocateOne(p_Dst + l_i, p_Src + l_i);
			}
		}

		// The ranges may overlap. Walks away from the overlap, so each destination slot is already dead when written.
		static void shift(T* p_Dst, T* p_Src, size_t v_Count) noexcept {
			if constexpr (IsTriviallyRelocatableV<T>) {
				Memory::memMove(static_cast<void*>(p_Dst), static_cast<const void*>(p_Src), v_Count * sizeof(T));
			} else {
				if (p_Dst == p_Src) return;
				if (p_Dst < p_Src) {
					for (size_t l_i = 0; l_i < v_Count; ++l_i) relocateOne(p_Dst + l_i, p_Src + l_i);
				} else {
					for (size_t l_i = v_Count; l_i > 0; --l_i) relocateOne(p_Dst + l_i - 1, p_Src + l_i - 1);
				}
			}
		}

		// The ranges must not overlap. The source stays alive.
		static void copy(T* STL_RESTRICT p_Dst, const T* STL_RESTRICT p_Src, size_t v_Count) noexcept {
			STL_STATIC_ASSERT(std::is_copy_constructible_v<T>, "ObjOps::copy: T must be copy constructible");
			for (size_t l_i = 0; l_i < v_Count; ++l_i) ::new (static_cast<void*>(p_Dst + l_i)) T(p_Src[l_i]);
		}

		static void destroy(T* p_Ptr, size_t v_Count) noexcept {
			for (size_t l_i = 0; l_i < v_Count; ++l_i) p_Ptr[l_i].~T();
		}

	private:
		static void relocateOne(T* p_Dst, T* p_Src) noexcept {
			STL_STATIC_ASSERT(std::is_nothrow_move_constructible_v<T>, "ObjOps: T must be nothrow move constructible, or opt into IsTriviallyRelocatable");
			::new (static_cast<void*>(p_Dst)) T(std::move(*p_Src));
			p_Src->~T();
		}
	};

	// Name this only inside function bodies: it needs T complete, and a container of an incomplete T must still compile.
	template<typename T>
	using ElemOps = std::conditional_t<std::is_trivially_copyable_v<T>, ValOps<T>, ObjOps<T>>;
}
