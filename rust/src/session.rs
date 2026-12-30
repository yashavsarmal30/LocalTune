// SPDX-License-Identifier: Apache-2.0
//! Thread-safe session lifecycle state machine and bounded event queue.
//!
//! Mirrors `lt_session_state`, `lt_event_kind`, `lt_event`, and `SessionImpl`
//! from `native/include/localtune/localtune.h` and `native/runtime/session.cpp`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use crate::exit_code;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

const DEFAULT_EVENT_QUEUE: usize = 64;
const MAX_EVENT_QUEUE: usize = 4_096;
const MAX_EVENT_MESSAGE_BYTES: usize = 159;

/// Session lifecycle states matching `lt_session_state` in `localtune.h`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionState {
    /// Newly created session with no inspected model.
    New = 0,
    /// Model directory validated.
    Inspected = 1,
    /// Training plan admitted within memory and disk limits.
    Planned = 2,
    /// Active training loop executing.
    Running = 3,
    /// Pause requested; waiting for current optimizer step boundary.
    Pausing = 4,
    /// Cleanly paused with durable checkpoint committed.
    Paused = 5,
    /// Evaluating a committed generation.
    Evaluating = 6,
    /// Completed generation ready for activation.
    Candidate = 7,
    /// Activated generation.
    Active = 8,
    /// Session cancelled.
    Cancelled = 9,
    /// Session failed with error.
    Failed = 10,
}

impl SessionState {
    /// Canonical lowercase string matching `lt_session_state_string`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::New => "new",
            Self::Inspected => "inspected",
            Self::Planned => "planned",
            Self::Running => "running",
            Self::Pausing => "pausing",
            Self::Paused => "paused",
            Self::Evaluating => "evaluating",
            Self::Candidate => "candidate",
            Self::Active => "active",
            Self::Cancelled => "cancelled",
            Self::Failed => "failed",
        }
    }

    /// Return whether this state is treated as terminal for event retention.
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Paused | Self::Candidate | Self::Active | Self::Cancelled | Self::Failed
        )
    }
}

/// Session event categories matching `lt_event_kind` in `localtune.h`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventKind {
    /// Placeholder / empty event.
    None = 0,
    /// Lifecycle state transition event.
    StateChange = 1,
    /// Step progress update.
    Progress = 2,
    /// Non-fatal warning notification.
    Warning = 3,
    /// Terminal event (never silently dropped while non-terminal events exist).
    Terminal = 4,
}

/// Structured session event matching `lt_event` semantics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionEvent {
    /// Event category.
    pub kind: EventKind,
    /// Session state when the event was emitted.
    pub state: SessionState,
    /// Status/exit code (`0` for OK, matching `crate::exit_code`).
    pub status: i32,
    /// Monotonic 1-based sequence counter.
    pub sequence: u64,
    /// Optimizer step associated with this event (`0` if not applicable).
    pub step: u64,
    /// Sanitized UTF-8 message truncated to at most 159 bytes.
    pub message: String,
}

struct SessionInner {
    state: SessionState,
    next_seq: u64,
    overflow_count: u64,
    events: VecDeque<SessionEvent>,
}

/// Thread-safe LocalTune session state machine with bounded event delivery.
pub struct Session {
    max_event_queue: usize,
    cancelled: AtomicBool,
    pause_requested: AtomicBool,
    inner: Mutex<SessionInner>,
}

impl Default for Session {
    fn default() -> Self {
        Self::new(DEFAULT_EVENT_QUEUE)
    }
}

fn truncate_utf8(msg: &str, max_bytes: usize) -> String {
    if msg.len() <= max_bytes {
        return msg.to_string();
    }
    let mut end = max_bytes;
    while !msg.is_char_boundary(end) {
        end -= 1;
    }
    msg[..end].to_string()
}

fn can_transition(from: SessionState, to: SessionState) -> bool {
    if to == SessionState::Cancelled {
        return true;
    }
    match from {
        SessionState::New => matches!(to, SessionState::Inspected | SessionState::Failed),
        SessionState::Inspected => matches!(
            to,
            SessionState::Inspected | SessionState::Planned | SessionState::Failed
        ),
        SessionState::Planned => matches!(
            to,
            SessionState::Inspected
                | SessionState::Planned
                | SessionState::Running
                | SessionState::Failed
        ),
        SessionState::Running => matches!(
            to,
            SessionState::Pausing
                | SessionState::Paused
                | SessionState::Evaluating
                | SessionState::Candidate
                | SessionState::Active
                | SessionState::Failed
        ),
        SessionState::Pausing => matches!(
            to,
            SessionState::Paused | SessionState::Candidate | SessionState::Failed
        ),
        SessionState::Paused => matches!(
            to,
            SessionState::Running
                | SessionState::Evaluating
                | SessionState::Candidate
                | SessionState::Active
                | SessionState::Failed
        ),
        SessionState::Evaluating => matches!(
            to,
            SessionState::Candidate
                | SessionState::Active
                | SessionState::Paused
                | SessionState::Failed
        ),
        SessionState::Candidate => matches!(
            to,
            SessionState::Active | SessionState::Evaluating | SessionState::Failed
        ),
        SessionState::Active => matches!(
            to,
            SessionState::Evaluating
                | SessionState::Candidate
                | SessionState::Active
                | SessionState::Failed
        ),
        SessionState::Cancelled | SessionState::Failed => false,
    }
}

impl Session {
    /// Create a new session with a bounded event queue (`0` defaults to `64`, capped at `4096`).
    pub fn new(max_event_queue: usize) -> Self {
        let cap = if max_event_queue == 0 {
            DEFAULT_EVENT_QUEUE
        } else {
            max_event_queue.min(MAX_EVENT_QUEUE)
        };
        Self {
            max_event_queue: cap,
            cancelled: AtomicBool::new(false),
            pause_requested: AtomicBool::new(false),
            inner: Mutex::new(SessionInner {
                state: SessionState::New,
                next_seq: 1,
                overflow_count: 0,
                events: VecDeque::new(),
            }),
        }
    }

    fn lock_inner(&self) -> std::sync::MutexGuard<'_, SessionInner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn push_event_locked(
        &self,
        inner: &mut SessionInner,
        kind: EventKind,
        state: SessionState,
        status: i32,
        step: u64,
        message: &str,
    ) {
        let ev = SessionEvent {
            kind,
            state,
            status,
            sequence: inner.next_seq,
            step,
            message: truncate_utf8(message, MAX_EVENT_MESSAGE_BYTES),
        };
        inner.next_seq = inner.next_seq.saturating_add(1);

        if inner.events.len() >= self.max_event_queue {
            if kind == EventKind::Terminal || state.is_terminal() {
                if let Some(idx) = inner
                    .events
                    .iter()
                    .position(|e| e.kind != EventKind::Terminal && !e.state.is_terminal())
                {
                    inner.events.remove(idx);
                    inner.overflow_count = inner.overflow_count.saturating_add(1);
                } else if !inner.events.is_empty() {
                    inner.events.pop_front();
                    inner.overflow_count = inner.overflow_count.saturating_add(1);
                }
            } else {
                inner.overflow_count = inner.overflow_count.saturating_add(1);
                return;
            }
        }
        inner.events.push_back(ev);
    }

    /// Return the current session state.
    pub fn state(&self) -> SessionState {
        self.lock_inner().state
    }

    /// Return whether cancellation has been requested (lock-free).
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    /// Return whether a pause has been requested (lock-free).
    pub fn is_pause_requested(&self) -> bool {
        self.pause_requested.load(Ordering::Acquire)
    }

    /// Return the number of dropped/evicted events due to queue overflow.
    pub fn overflow_count(&self) -> u64 {
        self.lock_inner().overflow_count
    }

    /// Pop the next queued event, if available.
    pub fn poll_event(&self) -> Option<SessionEvent> {
        self.lock_inner().events.pop_front()
    }

    /// Transition to `SessionState::Inspected` after successful model inspection.
    pub fn mark_inspected(&self, msg: &str) -> Result<(), (i32, String)> {
        self.transition(
            SessionState::Inspected,
            EventKind::StateChange,
            exit_code::OK,
            0,
            msg,
        )
    }

    /// Transition to `SessionState::Planned` from `Inspected` or `Planned`.
    pub fn mark_planned(&self, msg: &str) -> Result<(), (i32, String)> {
        let mut inner = self.lock_inner();
        if self.is_cancelled() || inner.state == SessionState::Cancelled {
            return Err((exit_code::CANCELLED, "session is cancelled".to_string()));
        }
        if !matches!(inner.state, SessionState::Inspected | SessionState::Planned) {
            return Err((
                exit_code::DATA_OR_ARG,
                "inspect a model before planning".to_string(),
            ));
        }
        inner.state = SessionState::Planned;
        self.push_event_locked(
            &mut inner,
            EventKind::StateChange,
            SessionState::Planned,
            exit_code::OK,
            0,
            msg,
        );
        Ok(())
    }

    /// Transition to `SessionState::Running` from `Planned` or `Paused`.
    pub fn start(&self, msg: &str) -> Result<(), (i32, String)> {
        let mut inner = self.lock_inner();
        if self.is_cancelled() || inner.state == SessionState::Cancelled {
            return Err((exit_code::CANCELLED, "session is cancelled".to_string()));
        }
        if !matches!(inner.state, SessionState::Planned | SessionState::Paused) {
            return Err((
                exit_code::DATA_OR_ARG,
                "session must be planned or paused before starting".to_string(),
            ));
        }
        self.pause_requested.store(false, Ordering::Release);
        inner.state = SessionState::Running;
        self.push_event_locked(
            &mut inner,
            EventKind::StateChange,
            SessionState::Running,
            exit_code::OK,
            0,
            msg,
        );
        Ok(())
    }

    /// Transition the session state machine and enqueue a corresponding event.
    pub fn transition(
        &self,
        next: SessionState,
        kind: EventKind,
        status: i32,
        step: u64,
        msg: &str,
    ) -> Result<(), (i32, String)> {
        if next == SessionState::Cancelled {
            self.cancelled.store(true, Ordering::Release);
        }
        let mut inner = self.lock_inner();
        if (self.is_cancelled() || inner.state == SessionState::Cancelled)
            && next != SessionState::Cancelled
        {
            return Err((exit_code::CANCELLED, "session is cancelled".to_string()));
        }
        if !can_transition(inner.state, next) {
            return Err((
                exit_code::DATA_OR_ARG,
                format!(
                    "invalid session state transition: {} -> {}",
                    inner.state.as_str(),
                    next.as_str()
                ),
            ));
        }
        inner.state = next;
        self.push_event_locked(&mut inner, kind, next, status, step, msg);
        Ok(())
    }

    /// Emit a non-terminal progress event for the current state.
    pub fn emit_progress(&self, step: u64, msg: &str) {
        let mut inner = self.lock_inner();
        if inner.state == SessionState::Cancelled {
            return;
        }
        let st = inner.state;
        self.push_event_locked(
            &mut inner,
            EventKind::Progress,
            st,
            exit_code::OK,
            step,
            msg,
        );
    }

    /// Emit a non-terminal warning event for the current state.
    pub fn emit_warning(&self, msg: &str) {
        let mut inner = self.lock_inner();
        let st = inner.state;
        self.push_event_locked(&mut inner, EventKind::Warning, st, exit_code::OK, 0, msg);
    }

    /// Request a graceful pause at the next step boundary.
    pub fn request_pause(&self) -> Result<(), (i32, String)> {
        let mut inner = self.lock_inner();
        if self.is_cancelled() || inner.state == SessionState::Cancelled {
            return Err((exit_code::CANCELLED, "session is cancelled".to_string()));
        }
        self.pause_requested.store(true, Ordering::Release);
        if inner.state == SessionState::Running {
            inner.state = SessionState::Pausing;
            self.push_event_locked(
                &mut inner,
                EventKind::StateChange,
                SessionState::Pausing,
                exit_code::OK,
                0,
                "pause requested",
            );
        }
        Ok(())
    }

    /// Cancel the session immediately and enqueue a preserved terminal event.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
        let mut inner = self.lock_inner();
        inner.state = SessionState::Cancelled;
        self.push_event_locked(
            &mut inner,
            EventKind::Terminal,
            SessionState::Cancelled,
            exit_code::CANCELLED,
            0,
            "session cancelled",
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifecycle_transitions_and_pause() {
        let s = Session::new(8);
        assert_eq!(s.state(), SessionState::New);
        assert!(s.mark_planned("too early").is_err());

        s.mark_inspected("model inspected").unwrap();
        assert_eq!(s.state(), SessionState::Inspected);

        s.mark_planned("plan accepted").unwrap();
        assert_eq!(s.state(), SessionState::Planned);

        s.start("training started").unwrap();
        assert_eq!(s.state(), SessionState::Running);
        assert!(!s.is_pause_requested());

        s.request_pause().unwrap();
        assert!(s.is_pause_requested());
        assert_eq!(s.state(), SessionState::Pausing);

        s.transition(
            SessionState::Paused,
            EventKind::Terminal,
            exit_code::OK,
            1,
            "paused cleanly",
        )
        .unwrap();
        assert_eq!(s.state(), SessionState::Paused);

        // Resume clears pause_requested.
        s.start("resumed").unwrap();
        assert!(!s.is_pause_requested());
        assert_eq!(s.state(), SessionState::Running);
    }

    #[test]
    fn bounded_queue_preserves_terminal_event_and_counts_overflow() {
        let s = Session::new(2);
        s.emit_progress(1, "p1");
        s.emit_progress(2, "p2");
        s.emit_progress(3, "p3"); // dropped
        assert_eq!(s.overflow_count(), 1);

        s.cancel(); // evicts oldest non-terminal event so terminal event is preserved
        assert!(s.is_cancelled());
        assert_eq!(s.state(), SessionState::Cancelled);
        assert_eq!(s.overflow_count(), 2);

        let e1 = s.poll_event().unwrap();
        let e2 = s.poll_event().unwrap();
        assert!(s.poll_event().is_none());
        assert_eq!(e1.kind, EventKind::Progress);
        assert_eq!(e1.step, 2);
        assert_eq!(e2.kind, EventKind::Terminal);
        assert_eq!(e2.state, SessionState::Cancelled);
        assert_eq!(e2.status, exit_code::CANCELLED);
    }

    #[test]
    fn utf8_message_truncation_is_boundary_safe() {
        let s = Session::new(4);
        let msg = "é".repeat(100); // 200 UTF-8 bytes
        s.emit_warning(&msg);
        let ev = s.poll_event().unwrap();
        assert!(ev.message.len() <= MAX_EVENT_MESSAGE_BYTES);
        assert_eq!(ev.message.len() % 2, 0);
    }

    #[test]
    fn concurrent_progress_and_cancel_preserve_terminal_event() {
        let s = Session::new(4);
        s.mark_inspected("ok").unwrap();
        s.mark_planned("ok").unwrap();
        s.start("ok").unwrap();

        std::thread::scope(|scope| {
            for t in 0..4u64 {
                let s_ref = &s;
                scope.spawn(move || {
                    for i in 0..25u64 {
                        s_ref.emit_progress(t * 100 + i, "step");
                    }
                });
            }
            s.cancel();
        });

        assert!(s.is_cancelled());
        assert_eq!(s.state(), SessionState::Cancelled);
        let mut saw_terminal = false;
        while let Some(ev) = s.poll_event() {
            if ev.kind == EventKind::Terminal && ev.state == SessionState::Cancelled {
                saw_terminal = true;
            }
        }
        assert!(saw_terminal);
    }
}
