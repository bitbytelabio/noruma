//! `debate`: two models argue over a question, and the host decides who speaks.
//!
//! The author (Claude) answers, the critic (ChatGPT Codex) attacks the answer, the author repairs
//! it, and the critic gives a verdict. Both use the OAuth accounts of the pool (see `mini_agent`):
//!
//! ```sh
//! cargo run -p noruma --example debate -- "Should a CLI read its config from the environment?"
//! ```
//!
//! Transcripts are kept under `$NORUMA_HOME/transcripts/debate`. Interrupt the program and start it
//! again with the same question: finished turns come back from the transcripts, the open one goes on.

use std::hash::{DefaultHasher, Hash as _, Hasher as _};
use std::sync::Arc;

use noruma::agentcore::Options;
use noruma::agentcore::debate::{Debate, DebateOptions, Side, spent};
use noruma::auth::{CHECK_MODEL_CODEX, Pool};
use noruma::llm::{self, Ctx, ProviderFormat};
use noruma::transcript::Store as TranscriptStore;
use serde_json::json;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let question = std::env::args().skip(1).collect::<Vec<_>>().join(" ");
    if question.is_empty() {
        return Err("usage: debate QUESTION".into());
    }
    let home = llm::noruma_home();
    let pool = Pool::open(&home).await?;
    let transcripts = Arc::new(TranscriptStore::open(home.join("transcripts/debate")));
    let mut hasher = DefaultHasher::new();
    question.hash(&mut hasher);
    let id = hasher.finish();
    let side = |name: &str, format, model: &str, role: &str| -> noruma::Result<Options> {
        Ok(Options {
            provider: Some(pool.provider(format, model)?),
            system_prompt: vec![role.to_owned()],
            tools: Some(Vec::new()),
            transcript: Some(Arc::clone(&transcripts)),
            session_id: Some(format!("{id:016x}-{name}")),
            ..Options::default()
        })
    };
    let author = side(
        "author",
        ProviderFormat::Anthropic,
        "claude-sonnet-4-6",
        "You answer questions in a few plain sentences and defend or repair your answer.",
    )?;
    let critic = side(
        "critic",
        ProviderFormat::OpenAiCodex,
        CHECK_MODEL_CODEX,
        "You try to refute answers. Concede what holds.",
    )?;

    let answer = json!({
        "type": "object",
        "required": ["answer"],
        "properties": {"answer": {"type": "string"}},
    });
    let verdict = json!({
        "type": "object",
        "required": ["stands", "why"],
        "properties": {"stands": {"type": "boolean"}, "why": {"type": "string"}},
    });
    // A host with rules a schema cannot express checks them here.
    let any = |_: &serde_json::Value| Ok(());
    let ctx = Ctx::background();
    let opts = DebateOptions {
        author_budget: Some(50_000),
        critic_budget: Some(50_000),
        ..DebateOptions::default()
    };
    let mut debate = Debate::open(author, critic, opts).await?;
    let first = debate
        .turn(&ctx, Side::Author, "answer", &question, &answer, &any)
        .await?;
    println!("author: {}", first.value["answer"]);
    let message = format!("Question: {question}\nAnswer: {}\nRefute it.", first.value);
    let attack = debate
        .turn(&ctx, Side::Critic, "attack", &message, &verdict, &any)
        .await?;
    println!("critic: {}", attack.value["why"]);
    let message = format!("The critic says: {}\nAnswer again.", attack.value["why"]);
    let second = debate
        .turn(&ctx, Side::Author, "repair", &message, &answer, &any)
        .await?;
    println!("author: {}", second.value["answer"]);
    let message = format!("The new answer: {}\nDoes it stand?", second.value);
    let last = debate
        .turn(&ctx, Side::Critic, "verdict", &message, &verdict, &any)
        .await?;
    println!("stands: {} ({})", last.value["stands"], last.value["why"]);
    for side in [Side::Author, Side::Critic] {
        println!("{side}: {} tokens", spent(debate.usage(side)));
    }
    debate.close().await;
    Ok(())
}
