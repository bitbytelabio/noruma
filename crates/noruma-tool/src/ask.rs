//! The AskUserQuestion tool, bound to a host callback.

use std::sync::Arc;

use noruma_llm::context::{BoxFuture, Ctx, Error};
use noruma_permission::pipeline as permission;
use serde::Deserialize;
use serde_json::value::RawValue;

use super::input::decode;
use super::schema::{Value, any_strings, map, prop, s};
use super::tool::{Spec, Tool, ToolResult, build, errorf, run_fn, text};

/// One selectable choice.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QuestionOption {
    pub label: String,
    pub description: String,
}

/// One structured question posed mid-task.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Question {
    pub header: String,
    pub question: String,
    pub options: Vec<QuestionOption>,
    pub multi_select: bool,
}

/// Chosen option labels (or free-form text).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Answer {
    pub selected: Vec<String>,
}

/// Host question callback; the tool awaits its answer.
pub type AskUserFunc = Arc<dyn Fn(&Ctx, Question) -> BoxFuture<'static, Answer> + Send + Sync>;

/// Pauses a task to ask the user structured questions.
pub fn new_ask_user_question(ask: Option<AskUserFunc>) -> Tool {
    let opt_items = Value::Object(map([
        ("type", s("object")),
        (
            "properties",
            Value::Object(map([
                ("label", Value::Object(map([("type", s("string"))]))),
                ("description", Value::Object(map([("type", s("string"))]))),
            ])),
        ),
        ("required", any_strings(&["label"])),
    ]));
    build(Spec {
        name: "AskUserQuestion".into(),
        description: "Asks the user one or more multiple-choice questions and returns their answers. Use it when you genuinely need the user to decide between options to proceed — not for things you can determine yourself or sensible defaults.".into(),
        prompt: "Provide each question with a short header, the question text, and 2-4 concise options (label + one-line description). Set multiSelect when several options may apply. Ask only when blocked on a decision that is the user's to make.".into(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                Value::Object(map([(
                    "questions",
                    Value::Object(map([
                        ("type", s("array")),
                        ("description", s("1-4 questions to ask.")),
                        (
                            "items",
                            Value::Object(map([
                                ("type", s("object")),
                                (
                                    "properties",
                                    Value::Object(map([
                                        ("header", prop("string", "Very short label (≤12 chars).")),
                                        ("question", prop("string", "The question to ask.")),
                                        ("multiSelect", prop("boolean", "Allow multiple selections.")),
                                        ("options", Value::Object(map([("type", s("array")), ("items", opt_items)]))),
                                    ])),
                                ),
                                ("required", any_strings(&["question", "options"])),
                            ])),
                        ),
                    ])),
                )])),
            ),
            ("required", any_strings(&["questions"])),
        ])),
        read_only: None,
        concurrent: None,
        permissions: Some(Arc::new(|_, _, _| permission::allowed())),
        run: run_fn(move |ctx, input, _| {
            let ask = ask.clone();
            Box::pin(async move { run_ask(ask, ctx, input).await })
        }),
        raw_input: false,
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct AskIn {
    questions: Vec<QuestionIn>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct QuestionIn {
    header: String,
    question: String,
    #[serde(rename = "multiSelect")]
    multi_select: bool,
    options: Vec<OptionIn>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct OptionIn {
    label: String,
    description: String,
}

async fn run_ask(
    ask: Option<AskUserFunc>,
    ctx: &Ctx,
    input: &RawValue,
) -> Result<ToolResult, Error> {
    let r#in: AskIn = decode(input)?;
    let questions: Vec<Question> = r#in
        .questions
        .into_iter()
        .map(|q| Question {
            header: q.header,
            question: q.question,
            options: q
                .options
                .into_iter()
                .map(|o| QuestionOption {
                    label: o.label,
                    description: o.description,
                })
                .collect(),
            multi_select: q.multi_select,
        })
        .collect();
    if questions.is_empty() {
        return Ok(errorf("Error: no questions provided"));
    }
    let Some(ask) = ask else {
        return Ok(errorf(
            "Error: no question handler is configured; ask the user in plain text instead",
        ));
    };
    let mut b = String::new();
    for q in questions {
        let question = q.question.clone();
        let ans = ask(ctx, q).await;
        b.push_str(&format!(
            "Q: {question}\nA: {}\n\n",
            ans.selected.join(", ")
        ));
    }
    Ok(text(b.trim()))
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::super::schema::validate_input;
    use super::*;

    fn raw(s: &str) -> Box<RawValue> {
        RawValue::from_string(s.to_owned()).unwrap()
    }

    /// Handler answering from `answers` in order and recording each question.
    fn scripted(answers: Vec<Vec<&'static str>>, seen: Arc<Mutex<Vec<Question>>>) -> AskUserFunc {
        let answers = Arc::new(Mutex::new(answers.into_iter()));
        Arc::new(move |_ctx, q| {
            seen.lock().unwrap().push(q);
            let selected = answers
                .lock()
                .unwrap()
                .next()
                .unwrap_or_default()
                .into_iter()
                .map(str::to_owned)
                .collect();
            Box::pin(async move { Answer { selected } })
        })
    }

    async fn call(ask: Option<AskUserFunc>, input: &str) -> Result<ToolResult, Error> {
        new_ask_user_question(ask)
            .call(&Ctx::background(), &raw(input), None)
            .await
    }

    #[tokio::test]
    async fn empty_questions() {
        for input in ["{}", r#"{"questions":[]}"#] {
            let r = call(None, input).await.unwrap();
            assert!(r.is_error);
            assert_eq!(r.flatten(), "Error: no questions provided");
        }
    }

    #[tokio::test]
    async fn no_handler() {
        let r = call(None, r#"{"questions":[{"question":"q","options":[]}]}"#)
            .await
            .unwrap();
        assert!(r.is_error);
        assert_eq!(
            r.flatten(),
            "Error: no question handler is configured; ask the user in plain text instead"
        );
    }

    #[tokio::test]
    async fn formats_and_trims() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let ask = scripted(vec![vec!["A", "B"], vec![]], Arc::clone(&seen));
        let r = call(
            Some(ask),
            r#"{"questions":[{"question":"Pick","options":[]},{"question":"Two","options":[]}]}"#,
        )
        .await
        .unwrap();
        assert!(!r.is_error);
        assert_eq!(r.flatten(), "Q: Pick\nA: A, B\n\nQ: Two\nA:");
        let order: Vec<String> = seen
            .lock()
            .unwrap()
            .iter()
            .map(|q| q.question.clone())
            .collect();
        assert_eq!(order, ["Pick", "Two"]);
    }

    #[tokio::test]
    async fn maps_camel_case_multi_select() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let ask = scripted(vec![vec!["x"], vec!["y"]], Arc::clone(&seen));
        call(
            Some(ask),
            r#"{"questions":[
                {"header":"H","question":"Q","multiSelect":true,"options":[{"label":"L","description":"D"}]},
                {"question":"Q2","multi_select":true,"options":[]}
            ]}"#,
        )
        .await
        .unwrap();
        let seen = seen.lock().unwrap();
        assert_eq!(
            seen[0],
            Question {
                header: "H".into(),
                question: "Q".into(),
                options: vec![QuestionOption {
                    label: "L".into(),
                    description: "D".into(),
                }],
                multi_select: true,
            }
        );
        assert!(!seen[1].multi_select);
    }

    #[tokio::test]
    async fn bad_shape_is_err() {
        let err = call(None, r#"{"questions":"x"}"#).await.err().unwrap();
        assert!(!err.to_string().is_empty());
    }

    #[test]
    fn schema_requires_options() {
        let tool = new_ask_user_question(None);
        assert_eq!(
            validate_input(tool.input_schema(), r#"{"questions":[{"question":"q"}]}"#),
            Err("questions[0]: missing required property \"options\"".into())
        );
    }
}
