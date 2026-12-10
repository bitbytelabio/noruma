//! OSC 7501 agent-status reports for terminal multiplexers (spec rev 0.4).

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;

/// What a blocked agent waits for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BlockKind {
    Permission,
    Question,
}

/// Agent state reported to the multiplexer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MuxStatus {
    Idle,
    Working,
    Blocked(BlockKind),
    Done,
    Error,
}

/// Longest `msg` payload, in bytes before base64.
const MSG_MAX: usize = 2048;

/// Resets the multiplexer's status for this pane.
pub(crate) const CLEAR: &str = "\x1b]7501;state=clear\x1b\\";

/// Encodes `ESC ] 7501 ; state=<s>[:kind=<k>]:app=noruma[:msg=<b64>] ESC \`.
///
/// `msg` loses its C0/C1 control characters and is cut to 2048 bytes on a char boundary; the
/// `msg` key is omitted when nothing is left.
#[must_use]
pub fn encode_status(status: MuxStatus, msg: Option<&str>) -> String {
    let (state, kind) = match status {
        MuxStatus::Idle => ("idle", None),
        MuxStatus::Working => ("working", None),
        MuxStatus::Blocked(BlockKind::Permission) => ("blocked", Some("permission")),
        MuxStatus::Blocked(BlockKind::Question) => ("blocked", Some("question")),
        MuxStatus::Done => ("done", None),
        MuxStatus::Error => ("error", None),
    };
    let mut out = format!("\x1b]7501;state={state}");
    if let Some(kind) = kind {
        out.push_str(":kind=");
        out.push_str(kind);
    }
    out.push_str(":app=noruma");
    let msg = msg.map(sanitize).unwrap_or_default();
    if !msg.is_empty() {
        out.push_str(":msg=");
        STANDARD.encode_string(msg, &mut out);
    }
    out.push_str("\x1b\\");
    out
}

fn sanitize(msg: &str) -> String {
    let mut out = String::with_capacity(msg.len().min(MSG_MAX));
    for c in msg
        .chars()
        .filter(|c| !matches!(c, '\u{0}'..='\u{1f}' | '\u{7f}'..='\u{9f}'))
    {
        if out.len() + c.len_utf8() > MSG_MAX {
            break;
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_states_kinds_and_messages() {
        assert_eq!(
            encode_status(
                MuxStatus::Blocked(BlockKind::Permission),
                Some("Approve Bash")
            ),
            "\x1b]7501;state=blocked:kind=permission:app=noruma:msg=QXBwcm92ZSBCYXNo\x1b\\"
        );
        assert!(encode_status(MuxStatus::Working, Some("a\x07b")).contains(":msg=YWI=\x1b"));
        assert_eq!(
            encode_status(MuxStatus::Idle, None),
            "\x1b]7501;state=idle:app=noruma\x1b\\"
        );
        assert_eq!(
            encode_status(MuxStatus::Done, Some("\x1b\u{85}")),
            "\x1b]7501;state=done:app=noruma\x1b\\"
        );
    }

    #[test]
    fn message_is_cut_on_a_char_boundary() {
        let long = "é".repeat(MSG_MAX);
        let cut = sanitize(&long);
        assert_eq!(cut.len(), MSG_MAX);
        assert!(cut.chars().all(|c| c == 'é'));
        let odd = format!("a{long}");
        assert_eq!(sanitize(&odd).len(), MSG_MAX - 1);
    }
}
