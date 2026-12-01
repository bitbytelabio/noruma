//! Self-identifying `<system-reminder>` user messages (skill instructions, todo reminders).

use super::types::{BLOCK_TEXT, Message, ROLE_USER, text_block};

const SKILL_REMINDER_LEAD: &str =
    "The following skill was invoked in this session. Continue to follow these guidelines:";
const SKILL_OPEN_PREFIX: &str = "<invoked-skill name=\"";
const SKILL_FOOTER: &str = "\n</invoked-skill>\n</system-reminder>";
const SKILL_TRUNC_NOTE: &str = "\n…[skill instructions truncated to save context — re-read the skill's base directory for the full text]";

/// Builds the user message carrying a skill's instructions.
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
    Message::new(ROLE_USER, vec![text_block(b)])
}

fn single_user_text(m: &Message) -> Option<&str> {
    let b = m.blocks();
    (m.role == ROLE_USER && b.len() == 1 && b[0].r#type == BLOCK_TEXT).then(|| b[0].text.as_str())
}

/// Returns the invoked skill's name if `m` is a skill invocation message.
pub fn skill_invocation_name(m: &Message) -> Option<String> {
    let t = single_user_text(m)?;
    let start = t.find(SKILL_OPEN_PREFIX)? + SKILL_OPEN_PREFIX.len();
    let rest = &t[start..];
    let end = rest.find('"')?;
    let name = &rest[..end];
    (!name.is_empty()).then(|| name.to_owned())
}

/// Clips the body so the message stays within about `max_chars` bytes (on a UTF-8 char boundary),
/// keeping the envelope and adding a truncation note.
pub fn truncate_skill_message(m: &Message, max_chars: i64) -> Message {
    let b = m.blocks();
    if max_chars <= 0 || b.len() != 1 || b[0].r#type != BLOCK_TEXT {
        return m.clone();
    }
    let text = b[0].text.as_str();
    let max = usize::try_from(max_chars).unwrap_or(usize::MAX);
    if text.len() <= max {
        return m.clone();
    }
    let mut head = match text.rfind(SKILL_FOOTER) {
        Some(k) => &text[..k],
        None => text,
    };
    if head.len() > max {
        let cut = head
            .char_indices()
            .take_while(|(i, c)| *i + c.len_utf8() <= max)
            .last()
            .map_or(0, |(i, c)| i + c.len_utf8());
        head = &head[..cut];
    }
    let mut out = String::with_capacity(head.len() + SKILL_TRUNC_NOTE.len() + SKILL_FOOTER.len());
    out.push_str(head);
    out.push_str(SKILL_TRUNC_NOTE);
    out.push_str(SKILL_FOOTER);
    Message::new(m.role.clone(), vec![text_block(out)])
}

const TODO_REMINDER_LEAD: &str = "The TodoWrite tool hasn't been used recently. If you're working on tasks that would benefit from tracking progress, consider using the TodoWrite tool to track progress. Also consider cleaning up the todo list if it has become stale and no longer matches what you are working on. Only use it if it's relevant to the current work. This is just a gentle reminder - ignore if not applicable. Make sure that you NEVER mention this reminder to the user.";

/// Builds a todo-list reminder user message.
pub fn todo_reminder_message(list_text: &str) -> Message {
    let mut b = String::with_capacity(TODO_REMINDER_LEAD.len() + list_text.len() + 96);
    b.push_str("<system-reminder>\n");
    b.push_str(TODO_REMINDER_LEAD);
    b.push_str("\n\nHere are the existing contents of your todo list:\n\n");
    b.push_str(list_text);
    b.push_str("\n</system-reminder>");
    Message::new(ROLE_USER, vec![text_block(b)])
}

/// Returns true when `m` is a todo reminder message.
pub fn is_todo_reminder(m: &Message) -> bool {
    single_user_text(m)
        .is_some_and(|t| t.starts_with("<system-reminder>") && t.contains(TODO_REMINDER_LEAD))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::user_text;

    #[test]
    fn skill_round_trip_and_truncate() {
        let m = skill_invocation_message("pdf", "/s", &"x".repeat(500));
        assert_eq!(skill_invocation_name(&m).as_deref(), Some("pdf"));
        let t = truncate_skill_message(&m, 200);
        let text = t.text();
        assert!(text.ends_with(SKILL_FOOTER), "envelope kept: {text}");
        assert!(text.contains("truncated to save context"));
        assert_eq!(skill_invocation_name(&user_text("plain")), None);
    }

    #[test]
    fn truncate_keeps_char_boundary() {
        let m = user_text("日本");
        let t = truncate_skill_message(&m, 4);
        assert!(t.text().starts_with("日\n"));
    }

    #[test]
    fn todo_detection() {
        assert!(is_todo_reminder(&todo_reminder_message("- a")));
        assert!(!is_todo_reminder(&user_text("hi")));
    }
}
