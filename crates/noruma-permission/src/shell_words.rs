//! What a shell command runs, whatever its spelling: `\rm`, `r''m`, `/bin/rm`, `sudo rm`,
//! `xargs rm` and `bash -c 'rm …'` all run `rm`. Used by deny rules only, so a doubtful reading
//! counts. Variables and globs in the program name are not resolved.

use crate::rules::parse_shell_command;

/// Wrappers and shells inside one another followed before the command counts as denied.
const MAX_DEPTH: usize = 8;

/// Programs that run the command given in their arguments, with the number of arguments standing
/// before it apart from options.
const WRAPPERS: &[(&str, usize)] = &[
    ("bwrap", 0),
    ("busybox", 0),
    ("builtin", 0),
    ("chroot", 1),
    ("chrt", 1),
    ("command", 0),
    ("doas", 0),
    ("env", 0),
    ("exec", 0),
    ("fakeroot", 0),
    ("flock", 1),
    ("ionice", 0),
    ("ltrace", 0),
    ("nice", 0),
    ("nohup", 0),
    ("nsenter", 0),
    ("parallel", 0),
    ("runuser", 0),
    ("setsid", 0),
    ("stdbuf", 0),
    ("strace", 0),
    ("sudo", 0),
    ("systemd-run", 0),
    ("taskset", 1),
    ("time", 0),
    ("timeout", 1),
    ("toybox", 0),
    ("unbuffer", 0),
    ("unshare", 0),
    ("watch", 0),
    ("xargs", 0),
];
/// Programs that run the script following `-c`.
const SHELLS: &[&str] = &[
    "ash", "bash", "dash", "fish", "ksh", "mksh", "runuser", "script", "sh", "su", "zsh",
];
/// Words that may stand before a command inside a compound one.
const RESERVED: &[&str] = &[
    "!", "coproc", "do", "elif", "else", "if", "then", "time", "until", "while", "{", "}",
];

/// Whether `hit` accepts one of the command lines that running `segment` amounts to, or the
/// nesting is too deep to tell.
pub(crate) fn any_run(segment: &str, hit: &dyn Fn(&str) -> bool) -> bool {
    runs(&words(segment), hit, 0)
}

fn runs(words: &[String], hit: &dyn Fn(&str) -> bool, depth: usize) -> bool {
    if depth > MAX_DEPTH {
        return true;
    }
    let mut words = words;
    while let Some(first) = words.first() {
        let skip = if is_assignment(first) || RESERVED.contains(&first.as_str()) {
            1
        } else {
            redirection_words(first)
        };
        if skip == 0 {
            break;
        }
        words = words.get(skip..).unwrap_or_default();
    }
    let Some((first, args)) = words.split_first() else {
        return false;
    };
    if hit(&words.join(" ")) {
        return true;
    }
    let program = base_name(first);
    if program != first && hit(&[&[program.to_owned()], args].concat().join(" ")) {
        return true;
    }
    if program == "eval" {
        return script_runs(&args.join(" "), hit, depth);
    }
    if program == "find" {
        return args.iter().enumerate().any(|(i, a)| {
            matches!(a.as_str(), "-exec" | "-execdir" | "-ok" | "-okdir")
                && runs(&args[i + 1..], hit, depth + 1)
        });
    }
    if SHELLS.contains(&program) {
        let script = args
            .iter()
            .position(|a| a.starts_with('-') && !a.starts_with("--") && a.contains('c'))
            .and_then(|i| args[i + 1..].iter().find(|a| !a.starts_with('-')));
        if let Some(script) = script {
            return script_runs(script, hit, depth);
        }
    }
    let Some(&(_, mut operands)) = WRAPPERS.iter().find(|(name, _)| *name == program) else {
        return false;
    };
    // Whether a word after an option is its value or the command depends on the program, so
    // both readings count.
    let mut after_option = false;
    for (i, arg) in args.iter().enumerate() {
        if arg.starts_with('-') || is_assignment(arg) {
            after_option = arg.starts_with('-');
            continue;
        }
        if operands == 0 || after_option {
            // `watch` and `parallel` take their command as one word, too.
            let one_word = matches!(program, "watch" | "parallel") && arg.contains(' ');
            if runs(&args[i..], hit, depth + 1) || (one_word && script_runs(arg, hit, depth)) {
                return true;
            }
        }
        if !after_option {
            if operands == 0 {
                break;
            }
            operands -= 1;
        }
        after_option = false;
    }
    false
}

fn script_runs(script: &str, hit: &dyn Fn(&str) -> bool, depth: usize) -> bool {
    let parsed = parse_shell_command(script);
    parsed.too_deep
        || parsed
            .segments
            .iter()
            .chain(&parsed.subcommands)
            .any(|s| runs(&words(s), hit, depth + 1))
}

fn base_name(word: &str) -> &str {
    word.rsplit('/').next().unwrap_or(word)
}

fn is_assignment(word: &str) -> bool {
    let Some((name, _)) = word.split_once('=') else {
        return false;
    };
    let name = name.strip_suffix('+').unwrap_or(name);
    name.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Words taken by a redirection starting with `word` (`>file`, `2> file`); 0 when it is none.
fn redirection_words(word: &str) -> usize {
    let op = word.trim_start_matches(|c: char| c.is_ascii_digit() || c == '&');
    if !op.starts_with(['<', '>']) {
        return 0;
    }
    if op.trim_start_matches(['<', '>', '&', '|']).is_empty() {
        2
    } else {
        1
    }
}

/// Splits `s` into words with quotes, escapes and comments removed. `$IFS` separates words and
/// `{a,b}` yields its items, as in the shell; other expansions stay as written.
fn words(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut word = String::new();
    // Quotes make a word even when it is empty; braces inside them do not expand.
    let (mut in_word, mut quoted) = (false, false);
    let mut push = |word: &mut String, quoted: &mut bool| {
        let w = std::mem::take(word);
        let items = w
            .strip_prefix('{')
            .and_then(|w| w.strip_suffix('}'))
            .filter(|w| !*quoted && w.contains(','));
        match items {
            Some(items) => out.extend(items.split(',').map(str::to_owned)),
            None => out.push(w),
        }
        *quoted = false;
    };
    let mut rest = s;
    while let Some(c) = rest.chars().next() {
        rest = &rest[c.len_utf8()..];
        let ifs = (c == '$')
            .then(|| {
                rest.strip_prefix("{IFS")
                    .and_then(|r| r.split_once('}').map(|(_, after)| after))
                    .or_else(|| {
                        rest.strip_prefix("IFS")
                            .filter(|r| !r.starts_with(|c: char| c.is_alphanumeric() || c == '_'))
                    })
            })
            .flatten();
        if let Some(after) = ifs {
            rest = after;
        }
        if c.is_whitespace() || ifs.is_some() {
            if std::mem::take(&mut in_word) {
                push(&mut word, &mut quoted);
            }
            continue;
        }
        if c == '#' && !in_word {
            rest = rest.find('\n').map_or("", |i| &rest[i..]);
            continue;
        }
        match c {
            '\\' => {
                let Some(next) = rest.chars().next() else {
                    break;
                };
                rest = &rest[next.len_utf8()..];
                if next == '\n' {
                    continue;
                }
                word.push(next);
            }
            '\'' => {
                let (text, after) = rest.split_once('\'').unwrap_or((rest, ""));
                word.push_str(text);
                rest = after;
                quoted = true;
            }
            '$' if rest.starts_with('\'') => {
                rest = ansi_c(&rest[1..], &mut word);
                quoted = true;
            }
            // `$"…"` is a double-quoted string.
            '$' if rest.starts_with('"') => {}
            '"' => {
                rest = double_quoted(rest, &mut word);
                quoted = true;
            }
            _ => word.push(c),
        }
        in_word = true;
    }
    if in_word {
        push(&mut word, &mut quoted);
    }
    out
}

/// Appends the text of a double-quoted string starting after its quote; returns what follows it.
fn double_quoted<'a>(s: &'a str, out: &mut String) -> &'a str {
    let mut chars = s.char_indices();
    while let Some((i, c)) = chars.next() {
        match c {
            '"' => return &s[i + 1..],
            '\\' => match chars.next() {
                Some((_, '\n')) | None => {}
                Some((_, n @ ('"' | '\\' | '$' | '`'))) => out.push(n),
                Some((_, n)) => out.extend(['\\', n]),
            },
            _ => out.push(c),
        }
    }
    ""
}

/// Appends the text of a `$'…'` string starting after its quote; returns what follows it.
fn ansi_c<'a>(s: &'a str, out: &mut String) -> &'a str {
    let mut rest = s;
    while let Some(c) = rest.chars().next() {
        rest = &rest[c.len_utf8()..];
        match c {
            '\'' => return rest,
            '\\' => {
                let Some(e) = rest.chars().next() else {
                    break;
                };
                let (radix, prefix, max) = match e {
                    'x' => (16, 1, 2),
                    'u' => (16, 1, 4),
                    'U' => (16, 1, 8),
                    '0'..='7' => (8, 0, 3),
                    _ => (0, e.len_utf8(), 0),
                };
                rest = &rest[prefix..];
                if radix == 0 {
                    out.push(match e {
                        'n' => '\n',
                        't' => '\t',
                        'r' => '\r',
                        'e' | 'E' => '\x1b',
                        _ => e,
                    });
                    continue;
                }
                let digits = rest
                    .bytes()
                    .take(max)
                    .take_while(|b| char::from(*b).is_digit(radix))
                    .count();
                if let Some(decoded) = u32::from_str_radix(&rest[..digits], radix)
                    .ok()
                    .and_then(char::from_u32)
                {
                    out.push(decoded);
                }
                rest = &rest[digits..];
            }
            _ => out.push(c),
        }
    }
    ""
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_are_what_the_shell_sees() {
        for (s, want) in [
            (r"r\m -rf  x", &["rm", "-rf", "x"][..]),
            (r#"r""m '-r'f "a b""#, &["rm", "-rf", "a b"]),
            (r"$'\x72\155' $'a\'b'", &["rm", "a'b"]),
            ("rm${IFS}-rf$IFS/x $IFSX", &["rm", "-rf", "/x", "$IFSX"]),
            ("{rm,-rf,x} '{a,b}'", &["rm", "-rf", "x", "{a,b}"]),
            ("r\\\nm x # it's a comment", &["rm", "x"]),
            ("echo '' a#b", &["echo", "", "a#b"]),
            (r#""a\"b\c" 'open"#, &["a\"b\\c", "open"]),
        ] {
            assert_eq!(words(s), want, "{s}");
        }
    }
}
