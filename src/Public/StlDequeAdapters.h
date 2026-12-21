#pragma once
#include "StormSTL.h"
#include "StlDiagnostics.h"
#include "StlIDeque.h"
#include "StlIterable.h"
#include "StlUnboundedDeque.h"

#include <concepts>
#include <type_traits>
#include <utility>

namespace Stl {
	// Any type that meets the IDeque contract.
	template<typename D>
	concept DequeType = requires { typename D::ElemType; } && std::derived_from<D, IDeque<typename D::ElemType, D>>;

	// A deque that forwards to another one it does not own. Copyable, one pointer wide.
	// The deque must outlive it, and must not be moved from while it is in use.
	template<DequeType D>
	class DequeRef final : public IDeque<typename D::ElemType, DequeRef<D>> {
		friend struct Iterable::IterAccess;

		using T = typename D::ElemType;
		D* m_Deque;

	public:
		explicit DequeRef(D& r_Deque) noexcept : m_Deque(&r_Deque) {}

		// A temporary deque would be gone before the first use.
		explicit DequeRef(const D&&) = delete;

		template<typename... Args>
		bool pushBackImpl(Args&&... u_Args) {
			return m_Deque->emplaceBack(std::forward<Args>(u_Args)...);
		}

		template<typename... Args>
		bool pushFrontImpl(Args&&... u_Args) {
			return m_Deque->emplaceFront(std::forward<Args>(u_Args)...);
		}

		T popBackImpl() {
			return m_Deque->popBack();
		}

		T popFrontImpl() {
			return m_Deque->popFront();
		}

		T& peekBackImpl() noexcept {
			return m_Deque->peekBack();
		}

		const T& peekBackImpl() const noexcept {
			return m_Deque->peekBack();
		}

		T& peekFrontImpl() noexcept {
			return m_Deque->peekFront();
		}

		const T& peekFrontImpl() const noexcept {
			return m_Deque->peekFront();
		}

		bool isEmptyImpl() const noexcept {
			return m_Deque->isEmpty();
		}

		size_t sizeImpl() const noexcept {
			return m_Deque->size();
		}
	};

	// Last in, first out, over the back of any deque. Owns a D held by value, or views one when D is a DequeRef.
	// Iterating it iterates the deque underneath, bottom to top; use the reverse iterator for pop order.
	template<DequeType D>
	class StackAdapter final {
		friend struct Iterable::IterAccess;

		using T = typename D::ElemType;
		D m_Deque;

	public:
		using ElemType = T;

		StackAdapter() noexcept requires std::is_default_constructible_v<D> = default;

		// Takes whatever D is constructed from: an allocator, a capacity, a deque to move in, or a deque to view.
		template<typename First, typename... Rest>
			requires (!std::same_as<std::remove_cvref_t<First>, StackAdapter> && std::is_constructible_v<D, First, Rest...>)
		explicit StackAdapter(First&& u_First, Rest&&... u_Rest) noexcept : m_Deque(std::forward<First>(u_First), std::forward<Rest>(u_Rest)...) {}

		STL_NODISCARD bool push(const T& ro_Value) {
			return m_Deque.pushBack(ro_Value);
		}

		STL_NODISCARD bool push(T&& r_Value) {
			return m_Deque.pushBack(std::move(r_Value));
		}

		template<typename... Args>
		STL_NODISCARD bool emplace(Args&&... u_Args) {
			return m_Deque.emplaceBack(std::forward<Args>(u_Args)...);
		}

		T pop() {
			return m_Deque.popBack();
		}

		bool tryPop(T& r_Out) {
			return m_Deque.tryPopBack(r_Out);
		}

		T& top() noexcept {
			return m_Deque.peekBack();
		}

		const T& top() const noexcept {
			return m_Deque.peekBack();
		}

		STL_NODISCARD bool isEmpty() const noexcept {
			return m_Deque.isEmpty();
		}

		STL_NODISCARD size_t size() const noexcept {
			return m_Deque.size();
		}

		// Present when the deque underneath has them, so never on a view.

		STL_NODISCARD bool isFull() const noexcept requires requires(const D& ro_D) { ro_D.isFull(); } {
			return m_Deque.isFull();
		}

		STL_NODISCARD size_t capacity() const noexcept requires requires(const D& ro_D) { ro_D.capacity(); } {
			return m_Deque.capacity();
		}

		STL_NODISCARD bool reserve(size_t v_Count) requires requires(D& r_D) { r_D.reserve(v_Count); } {
			return m_Deque.reserve(v_Count);
		}

		void clear() noexcept requires requires(D& r_D) { r_D.clear(); } {
			m_Deque.clear();
		}

		STL_NODISCARD bool clone(StackAdapter& r_Out) const requires requires(const D& ro_D, D& r_D) { ro_D.clone(r_D); } {
			return m_Deque.clone(r_Out.m_Deque);
		}
	};

	// First in, first out: in at the back of any deque, out at the front. Owns a D held by value, or views one when D is a
	// DequeRef. Iterating it iterates the deque underneath, in dequeue order.
	template<DequeType D>
	class QueueAdapter final {
		friend struct Iterable::IterAccess;

		using T = typename D::ElemType;
		D m_Deque;

	public:
		using ElemType = T;

		QueueAdapter() noexcept requires std::is_default_constructible_v<D> = default;

		// Takes whatever D is constructed from: an allocator, a capacity, a deque to move in, or a deque to view.
		template<typename First, typename... Rest>
			requires (!std::same_as<std::remove_cvref_t<First>, QueueAdapter> && std::is_constructible_v<D, First, Rest...>)
		explicit QueueAdapter(First&& u_First, Rest&&... u_Rest) noexcept : m_Deque(std::forward<First>(u_First), std::forward<Rest>(u_Rest)...) {}

		STL_NODISCARD bool enqueue(const T& ro_Value) {
			return m_Deque.pushBack(ro_Value);
		}

		STL_NODISCARD bool enqueue(T&& r_Value) {
			return m_Deque.pushBack(std::move(r_Value));
		}

		template<typename... Args>
		STL_NODISCARD bool emplace(Args&&... u_Args) {
			return m_Deque.emplaceBack(std::forward<Args>(u_Args)...);
		}

		T dequeue() {
			return m_Deque.popFront();
		}

		bool tryDequeue(T& r_Out) {
			return m_Deque.tryPopFront(r_Out);
		}

		T& peekFront() noexcept {
			return m_Deque.peekFront();
		}

		const T& peekFront() const noexcept {
			return m_Deque.peekFront();
		}

		STL_NODISCARD bool isEmpty() const noexcept {
			return m_Deque.isEmpty();
		}

		STL_NODISCARD size_t size() const noexcept {
			return m_Deque.size();
		}

		// Present when the deque underneath has them, so never on a view.

		STL_NODISCARD bool isFull() const noexcept requires requires(const D& ro_D) { ro_D.isFull(); } {
			return m_Deque.isFull();
		}

		STL_NODISCARD size_t capacity() const noexcept requires requires(const D& ro_D) { ro_D.capacity(); } {
			return m_Deque.capacity();
		}

		STL_NODISCARD bool reserve(size_t v_Count) requires requires(D& r_D) { r_D.reserve(v_Count); } {
			return m_Deque.reserve(v_Count);
		}

		void clear() noexcept requires requires(D& r_D) { r_D.clear(); } {
			m_Deque.clear();
		}

		STL_NODISCARD bool clone(QueueAdapter& r_Out) const requires requires(const D& ro_D, D& r_D) { ro_D.clone(r_D); } {
			return m_Deque.clone(r_Out.m_Deque);
		}
	};

	// Owning, over an UnboundedDeque. For another deque name the adapter: QueueAdapter<RingDeque<T, Alloc>>.
	template<typename T, typename Alloc>
	using Stack = StackAdapter<UnboundedDeque<T, Alloc>>;

	template<typename T, typename Alloc>
	using Queue = QueueAdapter<UnboundedDeque<T, Alloc>>;

	// Views of an existing deque of any type D.
	template<DequeType D>
	using StackView = StackAdapter<DequeRef<D>>;

	template<DequeType D>
	using QueueView = QueueAdapter<DequeRef<D>>;
}
