//! Validated execution-device state shared by loading and generation.

use candle_core::{DType, Device};

#[cfg(not(target_family = "wasm"))]
use std::sync::Arc;
#[cfg(not(target_family = "wasm"))]
use std::sync::atomic::{AtomicBool, Ordering};

use crate::CandleError;
#[cfg(not(target_family = "wasm"))]
use rig_core::error::ProviderError;

/// CPU execution state owned by a loaded model.
///
/// Keeping the tensor device and KV-cache dtype together prevents loading and
/// generation paths from silently selecting incompatible defaults.
#[derive(Debug, Clone)]
pub(crate) struct RuntimeDevice {
    device: Device,
    cache_dtype: DType,
}

#[cfg(all(test, not(target_family = "wasm")))]
pub(crate) struct TestControl {
    gate: std::sync::Mutex<bool>,
    gate_changed: std::sync::Condvar,
    entered: AtomicBool,
    entered_notification: tokio::sync::Notify,
    panic_after_gate: AtomicBool,
    delivery_attempts: std::sync::atomic::AtomicUsize,
    delivery_notification: tokio::sync::Notify,
}

#[cfg(all(test, not(target_family = "wasm")))]
impl TestControl {
    pub(crate) fn new(blocked: bool, panic_after_gate: bool) -> Self {
        Self {
            gate: std::sync::Mutex::new(blocked),
            gate_changed: std::sync::Condvar::new(),
            entered: AtomicBool::new(false),
            entered_notification: tokio::sync::Notify::new(),
            panic_after_gate: AtomicBool::new(panic_after_gate),
            delivery_attempts: std::sync::atomic::AtomicUsize::new(0),
            delivery_notification: tokio::sync::Notify::new(),
        }
    }

    pub(crate) fn enter_generation(&self) -> Result<(), CandleError> {
        self.entered.store(true, Ordering::Release);
        self.entered_notification.notify_waiters();
        let mut blocked = self
            .gate
            .lock()
            .map_err(|_| CandleError::Inference("test generation gate was poisoned".to_string()))?;
        while *blocked {
            blocked = self.gate_changed.wait(blocked).map_err(|_| {
                CandleError::Inference("test generation gate was poisoned".to_string())
            })?;
        }
        if self.panic_after_gate.load(Ordering::Acquire) {
            std::panic::resume_unwind(Box::new("intentional blocking-task test panic"));
        }
        Ok(())
    }

    pub(crate) async fn wait_until_entered(&self) {
        loop {
            let notified = self.entered_notification.notified();
            if self.entered.load(Ordering::Acquire) {
                return;
            }
            notified.await;
        }
    }

    pub(crate) fn release(&self) -> Result<(), CandleError> {
        let mut blocked = self
            .gate
            .lock()
            .map_err(|_| CandleError::Inference("test generation gate was poisoned".to_string()))?;
        *blocked = false;
        self.gate_changed.notify_all();
        Ok(())
    }

    pub(crate) fn record_delivery_attempt(&self) {
        self.delivery_attempts.fetch_add(1, Ordering::AcqRel);
        self.delivery_notification.notify_waiters();
    }

    pub(crate) fn delivery_attempt_count(&self) -> usize {
        self.delivery_attempts.load(Ordering::Acquire)
    }

    pub(crate) async fn wait_for_delivery_attempts(&self, expected: usize) {
        loop {
            let notified = self.delivery_notification.notified();
            if self.delivery_attempts.load(Ordering::Acquire) >= expected {
                return;
            }
            notified.await;
        }
    }
}

#[cfg(not(target_family = "wasm"))]
#[derive(Clone, Default)]
pub(crate) struct CancellationSignal(Arc<AtomicBool>);

#[cfg(not(target_family = "wasm"))]
impl CancellationSignal {
    pub(crate) fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

#[cfg(target_family = "wasm")]
#[derive(Clone, Default)]
pub(crate) struct CancellationSignal;

#[cfg(target_family = "wasm")]
impl CancellationSignal {
    pub(crate) fn is_cancelled(&self) -> bool {
        false
    }
}

/// Signals cancellation when dropped. Cancelling a worker that has already
/// finished is harmless, so the guard is never disarmed.
#[cfg(not(target_family = "wasm"))]
pub(crate) struct CancelOnDrop(pub(crate) CancellationSignal);

#[cfg(not(target_family = "wasm"))]
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

pub(crate) fn check_cancellation(signal: &CancellationSignal) -> Result<(), CandleError> {
    if signal.is_cancelled() {
        Err(CandleError::Cancelled)
    } else {
        Ok(())
    }
}

/// Capacity of the bounded channel between a blocking worker and its stream.
#[cfg(not(target_family = "wasm"))]
pub(crate) const STREAM_CHANNEL_CAPACITY: usize = 8;

/// Run `produce` on a blocking worker that holds `permit` until it exits,
/// delivering its items through a bounded channel. A worker that fails to
/// join delivers [`CandleError::BlockingTaskJoin`] as its last item.
/// Dropping the returned stream signals cancellation to the worker.
#[cfg(not(target_family = "wasm"))]
pub(crate) fn spawn_stream<T: Send + 'static>(
    permit: tokio::sync::OwnedSemaphorePermit,
    produce: impl FnOnce(&CancellationSignal, &Sender<T>) + Send + 'static,
) -> ReceiverStream<Result<T, ProviderError>> {
    let cancellation = CancellationSignal::default();
    let (sender, receiver) = tokio::sync::mpsc::channel(STREAM_CHANNEL_CAPACITY);
    let producer = sender.clone();
    let signal = cancellation.clone();
    let task = tokio::task::spawn_blocking(move || {
        produce(&signal, &producer);
        drop(permit);
    });
    tokio::spawn(async move {
        if let Err(error) = task.await {
            let error = CandleError::BlockingTaskJoin(error.to_string());
            let _ = sender.send(Err(error.into())).await;
        }
    });
    ReceiverStream {
        receiver,
        cancellation,
    }
}

/// The sending half a [`spawn_stream`] producer delivers through.
#[cfg(not(target_family = "wasm"))]
pub(crate) type Sender<T> = tokio::sync::mpsc::Sender<Result<T, ProviderError>>;

/// A bounded channel's receiver as a stream. Dropping it signals
/// cancellation to the worker that feeds it.
#[cfg(not(target_family = "wasm"))]
pub(crate) struct ReceiverStream<T> {
    receiver: tokio::sync::mpsc::Receiver<T>,
    cancellation: CancellationSignal,
}

#[cfg(not(target_family = "wasm"))]
impl<T> futures::Stream for ReceiverStream<T> {
    type Item = T;

    fn poll_next(
        self: std::pin::Pin<&mut Self>,
        context: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<T>> {
        self.get_mut().receiver.poll_recv(context)
    }
}

#[cfg(not(target_family = "wasm"))]
impl<T> Drop for ReceiverStream<T> {
    fn drop(&mut self) {
        self.cancellation.cancel();
    }
}

/// Validated admission gate shared by completion and pose models.
/// Native builds enforce the limit through a Tokio semaphore; WASM builds
/// run synchronously and keep a zero-sized placeholder.
#[derive(Clone)]
pub(crate) struct ConcurrencyGate {
    #[cfg(not(target_family = "wasm"))]
    semaphore: Arc<tokio::sync::Semaphore>,
    #[cfg(target_family = "wasm")]
    _private: (),
}

impl ConcurrencyGate {
    pub(crate) const DEFAULT_LIMIT: usize = 1;

    pub(crate) fn new(limit: usize) -> Result<Self, CandleError> {
        if limit == 0 {
            return Err(CandleError::InvalidConcurrencyLimit);
        }
        #[cfg(not(target_family = "wasm"))]
        {
            if limit > tokio::sync::Semaphore::MAX_PERMITS {
                return Err(CandleError::InvalidConcurrencyLimit);
            }
            Ok(Self {
                semaphore: Arc::new(tokio::sync::Semaphore::new(limit)),
            })
        }
        #[cfg(target_family = "wasm")]
        Ok(Self { _private: () })
    }

    pub(crate) fn check_open(&self) -> Result<(), CandleError> {
        #[cfg(not(target_family = "wasm"))]
        if self.semaphore.is_closed() {
            return Err(CandleError::ConcurrencyControllerClosed);
        }
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) async fn acquire(&self) -> Result<tokio::sync::OwnedSemaphorePermit, CandleError> {
        Arc::clone(&self.semaphore)
            .acquire_owned()
            .await
            .map_err(|_| CandleError::ConcurrencyControllerClosed)
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
impl ConcurrencyGate {
    pub(crate) fn available_permits(&self) -> usize {
        self.semaphore.available_permits()
    }

    pub(crate) fn close(&self) {
        self.semaphore.close();
    }

    pub(crate) fn try_acquire(
        &self,
    ) -> Result<tokio::sync::OwnedSemaphorePermit, tokio::sync::TryAcquireError> {
        Arc::clone(&self.semaphore).try_acquire_owned()
    }
}

impl RuntimeDevice {
    pub(crate) fn cpu() -> Self {
        Self {
            device: Device::Cpu,
            cache_dtype: DType::F32,
        }
    }

    pub(crate) fn device(&self) -> &Device {
        &self.device
    }

    pub(crate) fn cache_dtype(&self) -> DType {
        self.cache_dtype
    }

    #[cfg(test)]
    pub(crate) fn is_consistent_cpu(&self) -> bool {
        self.device.is_cpu() && self.cache_dtype == DType::F32
    }
}
