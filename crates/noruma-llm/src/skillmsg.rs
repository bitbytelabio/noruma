//! Self-identifying `<system-reminder>` user messages (skill instructions, todo reminders).

use crate::boundary::last_boundary_index;
use crate::types::{ContentBlock, Message, Role};

const SKILL_REMINDER_LEAD: &str =
    "The following skill was invoked in this session. Continue to follow these guidelines:";
const SKILL_OPEN_PREFIX: &str = "<invoked-skill name=\"";
const SKILL_FOOTER: &str = "\n</invoked-skill>\n</system-reminder>";
const SKILL_TRUNC_NOTE: &str = "\n…[skill instructions truncated to save context — re-read the skill's base directory for the full text]";

/// Builds the user message carrying a skill's instructions.
#[must_use]
pub fn skill_invocation_message(name: &str, path: &str, body: &str) -> Message {
    let mut b = String::with_capacity(256 + name.len() + 2 * path.len() + body.len());
    b.push_str("<system-reminder>\n");
    b.push_str(SKILL_REMINDER_LEAD);
    b.push_str("\n\n");
    b.push_str(SKILL_OPEN_PREFIX);
    b.push_str(name);
    b.push('"');
    if !path.is_empty() {
        b.push_str(" path=\"");
        b.push_str(path);
        b.push('"');
    }
    b.push_str(">\n");
    if !path.is_empty() {
        b.push_str("Base directory: ");
        b.push_str(path);
        b.push_str("\n\n");
    }
    b.push_str(body);
    b.push_str(SKILL_FOOTER);
    Message::new(Role::User, vec![ContentBlock::text(b)])
}

fn single_user_text(m: &Message) -> Option<&str> {
    if !m.role.is_user() {
        return None;
    }
    match m.blocks() {
        [ContentBlock::Text { text }] => Some(text.as_str()),
        _ => None,
    }
}

/// Returns the invoked skill's name if `m` is a skill invocation message.
#[must_use]
pub fn skill_invocation_name(m: &Message) -> Option<String> {
    let t = single_user_text(m)?;
    let start = t.find(SKILL_OPEN_PREFIX)? + SKILL_OPEN_PREFIX.len();
    let rest = &t[start..];
    let end = rest.find('"')?;
    let name = &rest[..end];
    (!name.is_empty()).then(|| name.to_owned())
}

/// The skills whose instructions stand in the active part of `msgs`, after the last compaction
/// boundary.
#[must_use]
pub fn loaded_skills(msgs: &[Message]) -> Vec<String> {
    msgs[last_boundary_index(msgs).unwrap_or(0)..]
        .iter()
        .filter_map(skill_invocation_name)
        .collect()
}

/// Clips the body so the message stays within about `max_bytes` bytes (on a UTF-8 char boundary),
/// keeping the envelope and adding a truncation note.
#[must_use]
pub fn truncate_skill_message(m: &Message, max_bytes: usize) -> Message {
    if max_bytes == 0 {
        return m.clone();
    }
    let [ContentBlock::Text { text }] = m.blocks() else {
        return m.clone();
    };
    if text.len() <= max_bytes {
        return m.clone();
    }
    let mut head = match text.rfind(SKILL_FOOTER) {
        Some(k) => &text[..k],
        None => text.as_str(),
    };
    if head.len() > max_bytes {
        let cut = head.floor_char_boundary(max_bytes);
        head = &head[..cut];
    }
    let mut out = String::with_capacity(head.len() + SKILL_TRUNC_NOTE.len() + SKILL_FOOTER.len());
    out.push_str(head);
    out.push_str(SKILL_TRUNC_NOTE);
    out.push_str(SKILL_FOOTER);
    Message::new(m.role.clone(), vec![ContentBlock::text(out)])
}

const TODO_REMINDER_LEAD: &str = "The TodoWrite tool hasn't been used recently. If you're working on tasks that would benefit from tracking progress, consider using the TodoWrite tool to track progress. Also consider cleaning up the todo list if it has become stale and no longer matches what you are working on. Only use it if it's relevant to the current work. This is just a gentle reminder - ignore if not applicable. Make sure that you NEVER mention this reminder to the user.";

/// Builds a todo-list reminder user message.
#[must_use]
pub fn todo_reminder_message(list_text: &str) -> Message {
    let mut b = String::with_capacity(TODO_REMINDER_LEAD.len() + list_text.len() + 96);
    b.push_str("<system-reminder>\n");
    b.push_str(TODO_REMINDER_LEAD);
    b.push_str("\n\nHere are the existing contents of your todo list:\n\n");
    b.push_str(list_text);
    b.push_str("\n</system-reminder>");
    Message::new(Role::User, vec![ContentBlock::text(b)])
}

/// Returns `true` when `m` is a todo reminder message.
#[must_use]
pub fn is_todo_reminder(m: &Message) -> bool {
    single_user_text(m)
        .is_some_and(|t| t.starts_with("<system-reminder>") && t.contains(TODO_REMINDER_LEAD))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skill_round_trip_and_truncate() {
        let m = skill_invocation_message("pdf", "/s", &"x".repeat(500));
        assert_eq!(skill_invocation_name(&m).as_deref(), Some("pdf"));
        let t = truncate_skill_message(&m, 200);
        let text = t.text();
        assert!(text.ends_with(SKILL_FOOTER), "envelope kept: {text}");
        assert!(text.contains("truncated to save context"));
        assert_eq!(skill_invocation_name(&Message::user_text("plain")), None);
    }

    #[test]
    fn truncate_keeps_char_boundary() {
        let m = Message::user_text("日本");
        let t = truncate_skill_message(&m, 4);
        assert!(t.text().starts_with("日\n"));
    }

    #[test]
    fn todo_detection() {
        assert!(is_todo_reminder(&todo_reminder_message("- a")));
        assert!(!is_todo_reminder(&Message::user_text("hi")));
    }
}
