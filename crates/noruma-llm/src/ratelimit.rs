//! Shared token-bucket request-rate limiter for a [`Provider`].

use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::future::BoxFuture;
use tokio::time::Instant;

use crate::context::{BoxStream, Ctx};
use crate::error::Result;
use crate::provider::{Completion, Provider};
use crate::types::{CompletionRequest, StreamEvent};

/// Called once per acquired request with how long it waited.
pub type OnWait = Arc<dyn Fn(Duration) + Send + Sync>;

/// Per-second and/or per-minute request limits; zero or `None` means unlimited.
#[derive(Clone, Default)]
pub struct RateLimit {
    /// Max requests per second (0.0 = unlimited).
    pub per_second: f64,
    /// Max requests per minute (0.0 = unlimited).
    pub per_minute: f64,
    /// Per-second bucket capacity; 0.0 defaults to `per_second`.
    pub burst: f64,
    /// Observability hook.
    pub on_wait: Option<OnWait>,
}

impl RateLimit {
    /// Wraps `provider` with a shared [`RateLimiter`]; returns `provider` unchanged when unlimited.
    #[must_use]
    pub fn wrap(&self, provider: Arc<dyn Provider>) -> Arc<dyn Provider> {
        match RateLimiter::new(self) {
            None => provider,
            Some(l) => Arc::new(RateLimitedProvider {
                p: provider,
                l: Arc::new(l),
            }),
        }
    }
}

impl fmt::Debug for RateLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RateLimit")
            .field("per_second", &self.per_second)
            .field("per_minute", &self.per_minute)
            .field("burst", &self.burst)
            .field("on_wait", &self.on_wait.is_some())
            .finish()
    }
}

/// Dual-window token bucket limiter.
pub struct RateLimiter {
    sec: Option<Bucket>,
    min: Option<Bucket>,
    on_wait: Option<OnWait>,
}

impl RateLimiter {
    /// Returns `None` when `rl` imposes no limit.
    #[must_use]
    pub fn new(rl: &RateLimit) -> Option<Self> {
        if rl.per_second <= 0.0 && rl.per_minute <= 0.0 {
            return None;
        }
        let sec = (rl.per_second > 0.0).then(|| {
            let burst = if rl.burst <= 0.0 {
                rl.per_second
            } else {
                rl.burst
            };
            Bucket::new(rl.per_second, burst)
        });
        let min = (rl.per_minute > 0.0).then(|| Bucket::new(rl.per_minute / 60.0, rl.per_minute));
        Some(Self {
            sec,
            min,
            on_wait: rl.on_wait.clone(),
        })
    }

    /// Blocks until both windows permit one request or `ctx` ends.
    pub async fn wait(&self, ctx: &Ctx) -> Result<()> {
        let mut d = Duration::ZERO;
        if let Some(b) = &self.sec {
            d = b.reserve();
        }
        if let Some(b) = &self.min {
            d = d.max(b.reserve());
        }
        if d.is_zero() {
            self.report(Duration::ZERO);
            return Ok(());
        }
        tokio::select! {
            () = ctx.done() => Err(ctx.into_error()),
            () = crate::context::sleep(d) => {
                self.report(d);
                Ok(())
            }
        }
    }

    fn report(&self, d: Duration) {
        if let Some(f) = &self.on_wait {
            f(d);
        }
    }
}

struct Bucket {
    rate: f64,
    burst: f64,
    state: Mutex<(f64, Instant)>,
}

impl Bucket {
    fn new(rate: f64, burst: f64) -> Self {
        Self {
            rate,
            burst,
            state: Mutex::new((burst, Instant::now())),
        }
    }

    fn reserve(&self) -> Duration {
        let mut g = self
            .state
            .lock()
            .expect("bucket lock: no code panics while holding it");
        let now = Instant::now();
        let (tokens, last) = &mut *g;
        *tokens += now.duration_since(*last).as_secs_f64() * self.rate;
        if *tokens > self.burst {
            *tokens = self.burst;
        }
        *last = now;
        *tokens -= 1.0;
        if *tokens >= 0.0 {
            return Duration::ZERO;
        }
        Duration::from_secs_f64((-*tokens / self.rate).max(0.0))
    }
}

struct RateLimitedProvider {
    p: Arc<dyn Provider>,
    l: Arc<RateLimiter>,
}

impl Provider for RateLimitedProvider {
    fn context_window(&self, extended: bool) -> Option<u64> {
        self.p.context_window(extended)
    }

    fn stream(&self, ctx: &Ctx, req: CompletionRequest) -> BoxStream<StreamEvent> {
        let (p, l, ctx) = (Arc::clone(&self.p), Arc::clone(&self.l), ctx.clone());
        Box::pin(async_stream::stream! {
            if let Err(e) = l.wait(&ctx).await {
                yield Err(e);
                return;
            }
            let mut inner = p.stream(&ctx, req);
            while let Some(item) = futures::StreamExt::next(&mut inner).await {
                yield item;
            }
        })
    }

    fn complete<'a>(
        &'a self,
        ctx: &'a Ctx,
        req: CompletionRequest,
    ) -> BoxFuture<'a, Result<Completion>> {
        Box::pin(async move {
            self.l.wait(ctx).await?;
            self.p.complete(ctx, req).await
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bucket_reserves_into_debt() {
        let b = Bucket::new(2.0, 1.0);
        assert_eq!(b.reserve(), Duration::ZERO, "the burst token is free");
        let d = b.reserve();
        assert!(
            (Duration::from_millis(400)..=Duration::from_millis(500)).contains(&d),
            "second request waits ~0.5s, got {d:?}"
        );
        assert!(RateLimiter::new(&RateLimit::default()).is_none());
    }

    #[tokio::test]
    async fn wait_reports_and_cancels() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let s2 = Arc::clone(&seen);
        let rl = RateLimit {
            per_second: 1000.0,
            burst: 1.0,
            on_wait: Some(Arc::new(move |d: Duration| {
                s2.lock().expect("test lock").push(d);
            })),
            ..Default::default()
        };
        let l = RateLimiter::new(&rl).expect("limited");
        let ctx = Ctx::background();
        assert!(l.wait(&ctx).await.is_ok());
        assert!(l.wait(&ctx).await.is_ok());
        let seen = seen.lock().expect("test lock").clone();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0], Duration::ZERO);
        let (c, cancel) = ctx.with_cancel();
        cancel.cancel();
        let slow = RateLimiter::new(&RateLimit {
            per_minute: 1.0,
            ..Default::default()
        })
        .expect("limited");
        assert!(
            slow.wait(&c).await.is_ok(),
            "first token is free even when cancelled"
        );
        let err = slow.wait(&c).await.unwrap_err();
        assert!(err.is_canceled());
        assert_eq!(err.to_string(), "context canceled");
    }
}
