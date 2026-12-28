#pragma once
#include "StormSTL.h"
#include "StlDiagnostics.h"

#include <concepts>
#include <type_traits>
#include <utility>

namespace Stl {
	// What a deque D over T has to implement. The push Impls build the element in place from any arguments.
	template<typename D, typename T>
	concept DequeImpl = requires(D& r_D, const D& ro_D, T&& u_Value) {
		{ r_D.pushBackImpl(static_cast<T&&>(u_Value)) } -> std::same_as<bool>;
		{ r_D.pushFrontImpl(static_cast<T&&>(u_Value)) } -> std::same_as<bool>;
		{ r_D.popBackImpl() } -> std::same_as<T>;
		{ r_D.popFrontImpl() } -> std::same_as<T>;
		{ r_D.peekBackImpl() } -> std::same_as<T&>;
		{ r_D.peekFrontImpl() } -> std::same_as<T&>;
		{ ro_D.peekBackImpl() } -> std::same_as<const T&>;
		{ ro_D.peekFrontImpl() } -> std::same_as<const T&>;
		{ ro_D.isEmptyImpl() } -> std::same_as<bool>;
		{ ro_D.sizeImpl() } -> std::same_as<size_t>;
	};

	// The double-ended contract every deque meets, and all that the Stack and Queue adapters rely on.
	// A push returns false when it could not get room; the deque and the arguments are then untouched.
	// Wrap it in STL_UNUSED to ignore that on purpose.
	template<typename T, typename D>
	class IDeque {
		using derived_ = D;

		derived_& self() noexcept {
			return *static_cast<derived_*>(this);
		}

		const derived_& self() const noexcept {
			return *static_cast<const derived_*>(this);
		}

	public:
		using ElemType = T;

		IDeque() noexcept {
			STL_STATIC_ASSERT((DequeImpl<D, T>), "Deque must implement pushBack/pushFront/popBack/popFront/peekBack/peekFront/isEmpty/size as xxxImpl, see DequeImpl");
		}

		IDeque(const IDeque&) noexcept = default;
		IDeque& operator=(const IDeque&) noexcept = default;
		~IDeque() = default;

		STL_NODISCARD bool pushBack(const T& ro_Value) {
			return self().pushBackImpl(ro_Value);
		}

		STL_NODISCARD bool pushBack(T&& r_Value) {
			return self().pushBackImpl(std::move(r_Value));
		}

		STL_NODISCARD bool pushFront(const T& ro_Value) {
			return self().pushFrontImpl(ro_Value);
		}

		STL_NODISCARD bool pushFront(T&& r_Value) {
			return self().pushFrontImpl(std::move(r_Value));
		}

		template<typename... Args>
		STL_NODISCARD bool emplaceBack(Args&&... u_Args) {
			return self().pushBackImpl(std::forward<Args>(u_Args)...);
		}

		template<typename... Args>
		STL_NODISCARD bool emplaceFront(Args&&... u_Args) {
			return self().pushFrontImpl(std::forward<Args>(u_Args)...);
		}

		// Popping or peeking an empty deque is a caller bug: Debug traps, Release does not check.
		T popBack() {
			STL_DEBUG_ASSERT(!isEmpty());
			return self().popBackImpl();
		}

		T popFront() {
			STL_DEBUG_ASSERT(!isEmpty());
			return self().popFrontImpl();
		}

		// For when empty is normal: returns false and leaves r_Out alone.
		bool tryPopBack(T& r_Out) {
			if (isEmpty()) return false;
			r_Out = self().popBackImpl();
			return true;
		}

		bool tryPopFront(T& r_Out) {
			if (isEmpty()) return false;
			r_Out = self().popFrontImpl();
			return true;
		}

		T& peekBack() noexcept {
			STL_DEBUG_ASSERT(!isEmpty());
			return self().peekBackImpl();
		}

		const T& peekBack() const noexcept {
			STL_DEBUG_ASSERT(!isEmpty());
			return self().peekBackImpl();
		}

		T& peekFront() noexcept {
			STL_DEBUG_ASSERT(!isEmpty());
			return self().peekFrontImpl();
		}

		const T& peekFront() const noexcept {
			STL_DEBUG_ASSERT(!isEmpty());
			return self().peekFrontImpl();
		}

		STL_NODISCARD bool isEmpty() const noexcept {
			return self().isEmptyImpl();
		}

		STL_NODISCARD size_t size() const noexcept {
			return self().sizeImpl();
		}
	};
}
