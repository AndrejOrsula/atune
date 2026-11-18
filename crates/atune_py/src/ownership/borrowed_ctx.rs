//! Guarded access to a core context borrowed from the objective stack.

use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, ThreadId};

use atune_facade::objective::TrialCtx;
use pyo3::prelude::{PyErr, PyResult};

use crate::errors::AtuneError;
use core::mem;

/// A non-owning view of the worker-stack context used by `optimize`.
///
/// The pointer is only dereferenced after the creating-thread check **and** the
/// re-entrancy check, which are two different exclusions: the first rules out a
/// second thread, the second rules out this thread calling in twice through a
/// garbage-collector finalizer. The wrapper is `Send` because Python may release
/// its final reference elsewhere; moving the wrapper does not move or access the
/// referent, and its only cross-thread action is an atomic liveness flip.
#[derive(Debug)]
pub(crate) struct BorrowedCtx {
    ptr: NonNull<TrialCtx<'static>>,
    owner_thread: ThreadId,
    active: Arc<AtomicBool>,
    /// Set while [`BorrowedCtx::with_ctx`] holds the `&mut`.
    ///
    /// The owner-thread check alone does **not** establish exclusivity, because
    /// the thread can re-enter itself. Any Python allocation inside the closure
    /// can drive a garbage collection, an arbitrary `__del__` can run there, and
    /// that finalizer can call another `Trial` method — producing a second
    /// `&mut` to the same context while the first is live. `Trial.params` is the
    /// concrete case: it iterates `ctx.params()` while building a `dict`, so a
    /// re-entrant `suggest` would insert into the map being iterated.
    ///
    /// Atomic rather than `Cell` only so the manual `Sync` impl stays true; the
    /// flag is written by the owner thread alone.
    entered: AtomicBool,
}

#[allow(
    unsafe_code,
    reason = "the SAFETY comment below states why this is sound"
)]
// SAFETY: the pointer is never dereferenced unless `owner_thread` matches the
// current thread. Cross-thread destruction only updates `active` atomically.
unsafe impl Send for BorrowedCtx {}

#[allow(
    unsafe_code,
    reason = "the SAFETY comment below states why this is sound"
)]
// SAFETY: sharing the wrapper cannot create two mutable accesses. Only the
// unique creating thread passes the owner check and dereferences the pointer;
// every other thread can only observe or clear the atomic liveness flag. That
// alone bounds it to one thread but not to one *frame*, so `entered` bounds it
// to one frame as well — see the field, and `with_ctx`.
unsafe impl Sync for BorrowedCtx {}

impl BorrowedCtx {
    pub(crate) fn new(ctx: &mut TrialCtx<'_>) -> (Self, Arc<AtomicBool>) {
        let ptr = NonNull::from(ctx).cast();
        let active = Arc::new(AtomicBool::new(true));
        (
            Self {
                ptr,
                owner_thread: thread::current().id(),
                active: Arc::clone(&active),
                entered: AtomicBool::new(false),
            },
            active,
        )
    }

    #[allow(
        unsafe_code,
        reason = "dereferences the borrowed context; the `unsafe` block carries its SAFETY argument"
    )]
    pub(crate) fn with_ctx<R>(
        &self,
        f: impl FnOnce(&mut TrialCtx<'static>) -> PyResult<R>,
    ) -> PyResult<R> {
        if thread::current().id() != self.owner_thread {
            return Err(wrong_thread("Trial"));
        }
        if !self.active.load(Ordering::SeqCst) {
            return Err(expired_trial());
        }
        // Claimed before the dereference and released by `Drop` on every exit,
        // so the `&mut` below is the only one in existence for its whole life.
        // See the field's documentation for the path this closes.
        let _entered = EntryGuard::claim(&self.entered).ok_or_else(reentrant_trial)?;
        // SAFETY: three conditions hold at this point and together give the
        // `&mut` its exclusivity. The owner-thread check rejects every other
        // thread, so no second *thread* can be here. The entry guard rejects
        // this thread re-entering itself, so no second *frame* can be here.
        // `active` is cleared before the core returns or drops the stack context
        // this points at, so the referent outlives the borrow. The pointer came
        // from a live `&mut TrialCtx`, so it is aligned and non-null.
        f(unsafe { &mut *self.ptr.as_ptr() })
    }

    pub(crate) fn retire(&self) {
        self.active.store(false, Ordering::SeqCst);
    }
}

/// Error returned when a live handle is used after terminalization.
pub(crate) fn expired_trial() -> PyErr {
    AtuneError::new_err(
        "this trial is no longer active: its objective has already returned to atune",
    )
}

/// Error returned instead of entering a live context that is already entered.
///
/// The situation is always the same shape: a `Trial` method is running, that
/// method allocates a Python object, the allocation drives a garbage collection,
/// and the collection runs a `__del__` that reaches back into the same `Trial`
/// on the same thread. Nothing about it is the caller's fault in an obvious way,
/// so the message names the mechanism rather than blaming the call.
pub(crate) fn reentrant_trial() -> PyErr {
    AtuneError::new_err(
        "this trial is already in use on this thread: a Trial method was re-entered \
         from inside another one (usually a `__del__` run by the garbage collector \
         during a Trial call). Move the work out of the finalizer, or call \
         `gc.disable()` around the objective.",
    )
}

/// Clears the re-entrancy flag however the guarded call leaves — return, Python
/// error, or a panic pyo3 catches at the boundary.
struct EntryGuard<'entry_flag>(&'entry_flag AtomicBool);

impl Drop for EntryGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

impl<'entry_flag> EntryGuard<'entry_flag> {
    /// Claims `flag`, or `None` if the context is already entered.
    fn claim(flag: &'entry_flag AtomicBool) -> Option<Self> {
        flag.compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .ok()
            .map(|_| Self(flag))
    }
}

/// Error returned instead of dereferencing a live context from another thread.
pub(crate) fn wrong_thread(kind: &str) -> PyErr {
    AtuneError::new_err(format!(
        "{kind} belongs to another thread and cannot be used from this thread"
    ))
}

/// Erases the context borrow after the parked owner has retained the core
/// `Study` in its finalizer. The context is dropped before that `Arc` field.
#[allow(
    unsafe_code,
    reason = "erases the context borrow's lifetime; the `unsafe` block carries its SAFETY argument"
)]
pub(super) fn erase_ctx_lifetime(ctx: TrialCtx<'_>) -> TrialCtx<'static> {
    // SAFETY: `ParkedTrial::try_new` stores the returned context in a field that is
    // dropped before `OwnerFinalizer::study`, which owns the core study borrowed
    // by this context. The owner state is itself held by every live `Trial` and
    // by the `Study`'s parked slot, so neither can outlive the borrowed core.
    unsafe { mem::transmute::<TrialCtx<'_>, TrialCtx<'static>>(ctx) }
}
