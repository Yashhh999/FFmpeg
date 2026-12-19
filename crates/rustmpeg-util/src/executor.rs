//! `libavutil/executor.c` + `executor.h` (release/9.1) port: a small task
//! executor with an optional worker-thread pool.
//!
//! API mapping vs the C header:
//! * `AVTaskCallbacks` keeps the C callback set, but `user_data` is
//!   `Arc<U>` instead of `void *` and the callbacks are Rust `fn` pointers
//!   (`priority_higher(&T, &T)`, `ready(&T, &U)`, `run(&mut T, &mut [u8], &U)`).
//!   C hands out a mutable `void *user_data`; here callbacks see `&U`, so
//!   shared mutable state lives behind interior mutability (`Mutex`,
//!   atomics, ...), which also makes the callback object `Send + Sync`.
//! * `AVTask` nodes are owned by the executor: `av_executor_execute()` takes
//!   `Option<T>` (C takes an intrusive `AVTask *`, still owned by the caller).
//! * `av_executor_free()` takes `&mut Option<AVExecutor<..>>` and sets it to
//!   `NULL`; dropping an executor joins its workers.
//!
//! The scheduling algorithm is the literal port: the queue is priority
//! ordered (`priority_higher` first), a worker scans front to back for the
//! first `ready` task, runs it with the thread's local context and no queue
//! lock, and sleeps on the condition variable when nothing is ready. With
//! `thread_count == 0` the caller drains the queue itself, guarded against
//! recursion by `recursive`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use crate::mem::av_mallocz;

/// `AVTaskCallbacks` (executor.h): user data plus the three task callbacks.
pub struct AVTaskCallbacks<T, U> {
    /// C `void *user_data`; the executor rejects NULL, impossible here.
    pub user_data: Arc<U>,
    /// Bytes of per-thread local context handed to `run`.
    pub local_context_size: usize,
    /// Return `true` if `a`'s priority is higher than `b`'s.
    pub priority_higher: fn(&T, &T) -> bool,
    /// Task is ready to run.
    pub ready: fn(&T, &U) -> bool,
    /// Run the task with the thread's local context.
    pub run: fn(&mut T, &mut [u8], &U),
}

struct QueueState<T> {
    die: bool,
    tasks: Vec<T>,
}

struct TaskQueue<T> {
    state: Mutex<QueueState<T>>,
    cond: Condvar,
}

/// `AVExecutor` (executor.h).
pub struct AVExecutor<T: Send + 'static, U: Send + Sync + 'static> {
    cb: Arc<AVTaskCallbacks<T, U>>,
    thread_count: i32,
    recursive: AtomicBool,
    queue: Arc<TaskQueue<T>>,
    local_contexts: Mutex<Vec<u8>>,
    threads: Vec<JoinHandle<()>>,
}

/// `executor_worker_task()`: one worker loop.
fn executor_worker_task<T, U>(
    queue: Arc<TaskQueue<T>>,
    cb: Arc<AVTaskCallbacks<T, U>>,
    mut local_context: Vec<u8>,
) where
    T: Send + 'static,
    U: Send + Sync + 'static,
{
    loop {
        let mut state = queue.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.die {
            return;
        }
        let idx = state
            .tasks
            .iter()
            .position(|task| (cb.ready)(task, &cb.user_data));
        match idx {
            Some(i) => {
                let mut task = state.tasks.remove(i);
                drop(state);
                (cb.run)(&mut task, &mut local_context, &cb.user_data);
            }
            None => {
                // No task in one loop.
                let _state = queue.cond.wait(state).unwrap_or_else(|e| e.into_inner());
            }
        }
    }
}

/// `run_one_task()`: run the first ready task, if any.
fn run_one_task<T, U>(e: &AVExecutor<T, U>, local_context: &mut [u8]) -> bool
where
    T: Send + 'static,
    U: Send + Sync + 'static,
{
    let task = {
        let mut state = e.queue.state.lock().unwrap_or_else(|e| e.into_inner());
        let idx = state
            .tasks
            .iter()
            .position(|task| (e.cb.ready)(task, &e.cb.user_data));
        match idx {
            Some(i) => state.tasks.remove(i),
            None => return false,
        }
    };
    let mut task = task;
    (e.cb.run)(&mut task, local_context, &e.cb.user_data);
    true
}

impl<T, U> AVExecutor<T, U>
where
    T: Send + 'static,
    U: Send + Sync + 'static,
{
    /// `av_executor_alloc()`.
    pub fn alloc(cb: AVTaskCallbacks<T, U>, thread_count: i32) -> Option<Self> {
        let local_context_size = cb.local_context_size;
        let local_count = thread_count.max(1) as usize;
        // e->local_contexts = av_calloc(FFMAX(thread_count, 1), size).
        av_mallocz(local_count.checked_mul(local_context_size)?)?;
        // e->threads = av_calloc(FFMAX(thread_count, 1), sizeof(*e->threads)).
        av_mallocz(local_count.checked_mul(2 * std::mem::size_of::<usize>())?)?;

        let mut e = Self {
            cb: Arc::new(cb),
            thread_count,
            recursive: AtomicBool::new(false),
            queue: Arc::new(TaskQueue {
                state: Mutex::new(QueueState {
                    die: false,
                    tasks: Vec::new(),
                }),
                cond: Condvar::new(),
            }),
            local_contexts: Mutex::new(vec![0u8; local_context_size]),
            threads: Vec::new(),
        };

        if thread_count == 0 {
            return Some(e);
        }

        for i in 0..thread_count.max(0) {
            let queue = Arc::clone(&e.queue);
            let cb = Arc::clone(&e.cb);
            let local_context = vec![0u8; cb.local_context_size];
            match std::thread::Builder::new()
                .name(format!("av-executor-{i}"))
                .spawn(move || executor_worker_task(queue, cb, local_context))
            {
                Ok(handle) => e.threads.push(handle),
                // e is dropped here: it signals the already-spawned workers
                // and joins them, like the C free_executor path.
                Err(_) => return None,
            }
        }
        Some(e)
    }

    /// `av_executor_execute()`: queue `task` (or just wake one worker when
    /// `None`) and, without worker threads, drain every ready task.
    pub fn execute(&self, task: Option<T>) {
        {
            let mut state = self.queue.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(task) = task {
                let mut pos = 0;
                while pos < state.tasks.len() && (self.cb.priority_higher)(&state.tasks[pos], &task)
                {
                    pos += 1;
                }
                state.tasks.insert(pos, task);
            }
            if self.thread_count != 0 {
                self.queue.cond.notify_one();
                return;
            }
        }

        if self.recursive.load(Ordering::Relaxed) {
            return;
        }
        self.recursive.store(true, Ordering::Relaxed);
        {
            let mut local_context = self
                .local_contexts
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            while run_one_task(self, local_context.as_mut_slice()) {}
        }
        self.recursive.store(false, Ordering::Relaxed);
    }
}

impl<T, U> Drop for AVExecutor<T, U>
where
    T: Send + 'static,
    U: Send + Sync + 'static,
{
    fn drop(&mut self) {
        if self.thread_count != 0 {
            // Signal die.
            let mut state = self.queue.state.lock().unwrap_or_else(|e| e.into_inner());
            state.die = true;
            self.queue.cond.notify_all();
        }
        for handle in self.threads.drain(..) {
            let _ = handle.join();
        }
    }
}

/// `av_executor_alloc()`.
pub fn av_executor_alloc<T, U>(
    cb: AVTaskCallbacks<T, U>,
    thread_count: i32,
) -> Option<AVExecutor<T, U>>
where
    T: Send + 'static,
    U: Send + Sync + 'static,
{
    AVExecutor::alloc(cb, thread_count)
}

/// `av_executor_free()`: frees the executor and sets the handle to `NULL`.
pub fn av_executor_free<T, U>(executor: &mut Option<AVExecutor<T, U>>)
where
    T: Send + 'static,
    U: Send + Sync + 'static,
{
    *executor = None;
}

/// `av_executor_execute()`.
pub fn av_executor_execute<T, U>(e: &AVExecutor<T, U>, task: Option<T>)
where
    T: Send + 'static,
    U: Send + Sync + 'static,
{
    e.execute(task);
}
