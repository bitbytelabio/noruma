//! Typed async wrapper for ShardX's engine-native `Motion.*` CDP domain, plus
//! standard CDP `Input.dispatch*` fallbacks for non-ShardX Chromium or `human=false`.
//!
//! All `Motion.*` commands target a page session (`sessionId`), never the browser target.

use std::time::Duration;

use noruma_llm::context::Ctx;
use serde_json::{Value, json};

use crate::cdp::CdpClient;
use crate::error::Result;

/// Human-like motion client scoped to one attached page `session_id`.
pub struct MotionClient<'a> {
    cdp: &'a CdpClient,
    ctx: &'a Ctx,
    session_id: &'a str,
    timeout: Duration,
}

impl<'a> MotionClient<'a> {
    /// Creates a motion client targeting a page CDP session.
    #[must_use]
    pub const fn new(
        cdp: &'a CdpClient,
        ctx: &'a Ctx,
        session_id: &'a str,
        timeout: Duration,
    ) -> Self {
        Self {
            cdp,
            ctx,
            session_id,
            timeout,
        }
    }

    async fn call(&self, method: &str, params: Value) -> Result<Value> {
        self.cdp
            .call(
                self.ctx,
                (!self.session_id.is_empty()).then_some(self.session_id),
                method,
                params,
                self.timeout,
            )
            .await
    }

    fn duration_ms(v: &Value) -> f64 {
        v.get("durationMs").and_then(Value::as_f64).unwrap_or(0.0)
    }

    // ---------------------------------------------------------------- Desktop pointer

    /// Initializes the engine's virtual pointer at `(x, y)` before gliding.
    pub async fn create_pointer(
        &self,
        x: f64,
        y: f64,
        pace_scale: Option<f64>,
        seed: Option<i64>,
    ) -> Result<()> {
        let mut p = json!({ "x": x, "y": y });
        if let Some(v) = pace_scale {
            p["paceScale"] = json!(v);
        }
        if let Some(v) = seed {
            p["seed"] = json!(v);
        }
        self.call("Motion.createPointer", p).await?;
        Ok(())
    }

    /// Glides the pointer along a Fitts-law human curve to `(x, y)`.
    pub async fn glide_to(&self, x: f64, y: f64, target_width: Option<f64>) -> Result<f64> {
        let mut p = json!({ "x": x, "y": y });
        if let Some(w) = target_width {
            p["targetWidth"] = json!(w);
        }
        Ok(Self::duration_ms(&self.call("Motion.glideTo", p).await?))
    }

    /// Presses and releases `button` (`"left"`, `"right"`, `"middle"`) at the current pointer position.
    pub async fn tap(&self, button: &str, click_count: u8) -> Result<f64> {
        let p = json!({ "button": button, "clickCount": click_count });
        Ok(Self::duration_ms(&self.call("Motion.tap", p).await?))
    }

    /// Holds `button` at the current pointer position, drags to `(x, y)`, and releases.
    pub async fn drag_to(
        &self,
        x: f64,
        y: f64,
        target_width: Option<f64>,
        button: &str,
    ) -> Result<f64> {
        let mut p = json!({ "x": x, "y": y, "button": button });
        if let Some(w) = target_width {
            p["targetWidth"] = json!(w);
        }
        Ok(Self::duration_ms(&self.call("Motion.dragTo", p).await?))
    }

    /// Scrolls at the current pointer position using the profile's platform scroll physics.
    pub async fn wheel(&self, delta_y: f64, delta_x: Option<f64>) -> Result<f64> {
        let mut p = json!({ "deltaY": delta_y });
        if let Some(dx) = delta_x {
            p["deltaX"] = json!(dx);
        }
        Ok(Self::duration_ms(&self.call("Motion.wheel", p).await?))
    }

    /// Types text key-by-key using the profile's natural cadence.
    pub async fn enter_text(&self, text: &str, allow_typos: bool) -> Result<f64> {
        let p = json!({ "text": text, "allowTypos": allow_typos });
        Ok(Self::duration_ms(&self.call("Motion.enterText", p).await?))
    }

    /// Presses a named key (e.g. `"Enter"`, `"Tab"`, `"ArrowDown"`) or character with optional modifiers.
    pub async fn press_key(&self, key: &str, modifiers: &[String]) -> Result<f64> {
        let mut p = json!({ "key": key });
        if !modifiers.is_empty() {
            p["modifiers"] = json!(modifiers);
        }
        Ok(Self::duration_ms(&self.call("Motion.pressKey", p).await?))
    }

    /// Destroys the active virtual pointer.
    pub async fn destroy_pointer(&self) -> Result<()> {
        self.call("Motion.destroyPointer", json!({})).await?;
        Ok(())
    }

    // ---------------------------------------------------------------- Mobile touch

    /// Taps at `(x, y)` on mobile/touchscreen profiles.
    pub async fn touch_tap(
        &self,
        x: f64,
        y: f64,
        target_width: Option<f64>,
        tap_count: u8,
    ) -> Result<f64> {
        let mut p = json!({ "x": x, "y": y, "tapCount": tap_count });
        if let Some(w) = target_width {
            p["targetWidth"] = json!(w);
        }
        Ok(Self::duration_ms(&self.call("Motion.touchTap", p).await?))
    }

    /// Long-presses at `(x, y)` on mobile profiles.
    pub async fn touch_long_press(&self, x: f64, y: f64, hold_ms: Option<f64>) -> Result<f64> {
        let mut p = json!({ "x": x, "y": y });
        if let Some(v) = hold_ms {
            p["holdMs"] = json!(v);
        }
        Ok(Self::duration_ms(
            &self.call("Motion.touchLongPress", p).await?,
        ))
    }

    /// Swipes from `from` to `to` on mobile profiles.
    pub async fn touch_swipe(
        &self,
        from: (f64, f64),
        to: (f64, f64),
        flick: Option<bool>,
    ) -> Result<f64> {
        let mut p = json!({
            "fromX": from.0,
            "fromY": from.1,
            "toX": to.0,
            "toY": to.1,
        });
        if let Some(v) = flick {
            p["flick"] = json!(v);
        }
        Ok(Self::duration_ms(&self.call("Motion.touchSwipe", p).await?))
    }

    /// Long-press drag from `from` to `to` on mobile profiles.
    pub async fn touch_drag(
        &self,
        from: (f64, f64),
        to: (f64, f64),
        hold_ms: Option<f64>,
    ) -> Result<f64> {
        let mut p = json!({
            "fromX": from.0,
            "fromY": from.1,
            "toX": to.0,
            "toY": to.1,
        });
        if let Some(v) = hold_ms {
            p["holdMs"] = json!(v);
        }
        Ok(Self::duration_ms(&self.call("Motion.touchDrag", p).await?))
    }

    /// Two-finger pinch/zoom centered at `(x, y)`.
    pub async fn pinch(&self, x: f64, y: f64, scale: f64, rotation: Option<f64>) -> Result<f64> {
        let mut p = json!({ "x": x, "y": y, "scale": scale });
        if let Some(v) = rotation {
            p["rotation"] = json!(v);
        }
        Ok(Self::duration_ms(&self.call("Motion.pinch", p).await?))
    }

    /// Rotates a mobile profile's physical orientation (`0`, `90`, `180`, `270`).
    pub async fn set_orientation(&self, angle: i32, turn_ms: Option<f64>) -> Result<Value> {
        let mut p = json!({ "angle": angle });
        if let Some(v) = turn_ms {
            p["turnMs"] = json!(v);
        }
        self.call("Motion.setOrientation", p).await
    }

    // ---------------------------------------------------------------- Standard Input.* fallbacks

    /// Standard CDP click (`mouseMoved` -> `mousePressed` -> `mouseReleased`).
    pub async fn fallback_click(
        &self,
        x: f64,
        y: f64,
        button: &str,
        click_count: u8,
    ) -> Result<()> {
        let buttons = button_mask(button);
        self.call(
            "Input.dispatchMouseEvent",
            json!({ "type": "mouseMoved", "x": x, "y": y }),
        )
        .await?;
        for n in 1..=click_count.max(1) {
            self.call(
                "Input.dispatchMouseEvent",
                json!({
                    "type": "mousePressed",
                    "x": x,
                    "y": y,
                    "button": button,
                    "buttons": buttons,
                    "clickCount": n,
                }),
            )
            .await?;
            self.call(
                "Input.dispatchMouseEvent",
                json!({
                    "type": "mouseReleased",
                    "x": x,
                    "y": y,
                    "button": button,
                    "buttons": 0,
                    "clickCount": n,
                }),
            )
            .await?;
        }
        Ok(())
    }

    /// Standard CDP drag (`mouseMoved` -> `mousePressed` -> interpolated moves -> `mouseReleased`).
    pub async fn fallback_drag(
        &self,
        from: (f64, f64),
        to: (f64, f64),
        button: &str,
    ) -> Result<()> {
        let buttons = button_mask(button);
        self.call(
            "Input.dispatchMouseEvent",
            json!({ "type": "mouseMoved", "x": from.0, "y": from.1 }),
        )
        .await?;
        self.call(
            "Input.dispatchMouseEvent",
            json!({
                "type": "mousePressed",
                "x": from.0,
                "y": from.1,
                "button": button,
                "buttons": buttons,
                "clickCount": 1,
            }),
        )
        .await?;
        const STEPS: usize = 5;
        for step in 1..=STEPS {
            let t = step as f64 / STEPS as f64;
            let nx = from.0 + (to.0 - from.0) * t;
            let ny = from.1 + (to.1 - from.1) * t;
            self.call(
                "Input.dispatchMouseEvent",
                json!({
                    "type": "mouseMoved",
                    "x": nx,
                    "y": ny,
                    "button": button,
                    "buttons": buttons,
                }),
            )
            .await?;
        }
        self.call(
            "Input.dispatchMouseEvent",
            json!({
                "type": "mouseReleased",
                "x": to.0,
                "y": to.1,
                "button": button,
                "buttons": 0,
                "clickCount": 1,
            }),
        )
        .await?;
        Ok(())
    }

    /// Standard CDP mouse wheel scroll.
    pub async fn fallback_wheel(&self, x: f64, y: f64, delta_x: f64, delta_y: f64) -> Result<()> {
        self.call(
            "Input.dispatchMouseEvent",
            json!({
                "type": "mouseWheel",
                "x": x,
                "y": y,
                "deltaX": delta_x,
                "deltaY": delta_y,
            }),
        )
        .await?;
        Ok(())
    }

    /// Standard CDP text insertion.
    pub async fn fallback_type_text(&self, text: &str) -> Result<()> {
        self.call("Input.insertText", json!({ "text": text }))
            .await?;
        Ok(())
    }

    /// Standard CDP key down + key up.
    pub async fn fallback_press_key(&self, key: &str, modifiers: &[String]) -> Result<()> {
        let mod_mask = modifiers_mask(modifiers);
        let (norm_key, code, vk, text) = resolve_key(key);
        let mut down = json!({
            "type": if text.is_some() { "keyDown" } else { "rawKeyDown" },
            "key": norm_key,
            "code": code,
            "windowsVirtualKeyCode": vk,
            "nativeVirtualKeyCode": vk,
            "modifiers": mod_mask,
        });
        if let Some(t) = text {
            down["text"] = json!(t);
            down["unmodifiedText"] = json!(t);
        }
        self.call("Input.dispatchKeyEvent", down).await?;
        self.call(
            "Input.dispatchKeyEvent",
            json!({
                "type": "keyUp",
                "key": norm_key,
                "code": code,
                "windowsVirtualKeyCode": vk,
                "nativeVirtualKeyCode": vk,
                "modifiers": mod_mask,
            }),
        )
        .await?;
        Ok(())
    }

    /// Standard CDP single touch tap (`touchStart` -> `touchEnd`).
    pub async fn fallback_touch_tap(&self, x: f64, y: f64) -> Result<()> {
        self.call(
            "Input.dispatchTouchEvent",
            json!({
                "type": "touchStart",
                "touchPoints": [{ "x": x, "y": y }],
            }),
        )
        .await?;
        self.call(
            "Input.dispatchTouchEvent",
            json!({
                "type": "touchEnd",
                "touchPoints": [],
            }),
        )
        .await?;
        Ok(())
    }
}

fn button_mask(button: &str) -> i64 {
    match button {
        "right" => 2,
        "middle" => 4,
        _ => 1,
    }
}

fn modifiers_mask(modifiers: &[String]) -> i64 {
    let mut mask = 0;
    for m in modifiers {
        match m.to_ascii_lowercase().as_str() {
            "alt" | "option" => mask |= 1,
            "ctrl" | "control" => mask |= 2,
            "meta" | "cmd" | "command" | "super" => mask |= 4,
            "shift" => mask |= 8,
            _ => {}
        }
    }
    mask
}

fn resolve_key(key: &str) -> (&str, String, i64, Option<&str>) {
    match key {
        "Enter" | "Return" => ("Enter", "Enter".into(), 13, Some("\r")),
        "Tab" => ("Tab", "Tab".into(), 9, None),
        "Escape" | "Esc" => ("Escape", "Escape".into(), 27, None),
        "Backspace" => ("Backspace", "Backspace".into(), 8, None),
        "Delete" => ("Delete", "Delete".into(), 46, None),
        "ArrowUp" => ("ArrowUp", "ArrowUp".into(), 38, None),
        "ArrowDown" => ("ArrowDown", "ArrowDown".into(), 40, None),
        "ArrowLeft" => ("ArrowLeft", "ArrowLeft".into(), 37, None),
        "ArrowRight" => ("ArrowRight", "ArrowRight".into(), 39, None),
        "Home" => ("Home", "Home".into(), 36, None),
        "End" => ("End", "End".into(), 35, None),
        "PageUp" => ("PageUp", "PageUp".into(), 33, None),
        "PageDown" => ("PageDown", "PageDown".into(), 34, None),
        "Space" | " " => (" ", "Space".into(), 32, Some(" ")),
        other => {
            let mut chars = other.chars();
            if let (Some(ch), None) = (chars.next(), chars.next()) {
                let code = if ch.is_ascii_alphabetic() {
                    format!("Key{}", ch.to_ascii_uppercase())
                } else if ch.is_ascii_digit() {
                    format!("Digit{ch}")
                } else {
                    String::new()
                };
                // Other characters' codes are those of other keys (`.` is Delete, `'` an arrow).
                let vk = if ch.is_ascii_alphanumeric() {
                    i64::from(ch.to_ascii_uppercase() as u32)
                } else {
                    0
                };
                (other, code, vk, Some(other))
            } else {
                (other, other.to_owned(), 0, None)
            }
        }
    }
}
