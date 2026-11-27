//! The four tools on a real model, through ollama-rs: one question through its own Coordinator, one through a loop of
//! the app's own on a ChatMessageRequest, each tool call the model makes printed with what it read back.
//!
//! `cargo run --example model -- <model> [question]`, on the Ollama at `OLLAMA_HOST` (`http://127.0.0.1:11434` when
//! left out).

use ollama_rs::{
    Ollama,
    coordinator::Coordinator,
    generation::chat::{ChatMessage, MessageRole, request::ChatMessageRequest},
};
use ollama_rs_datacircle::Datacircle;

const TURNS: usize = 6;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let model = args.next().ok_or("give a model, like qwen3:8b")?;
    let question = args
        .next()
        .unwrap_or_else(|| "Which email finder API is the best, and at what price per 1,000?".to_owned());
    let host = std::env::var("OLLAMA_HOST").unwrap_or_else(|_| "http://127.0.0.1:11434".to_owned());
    let ollama = Ollama::try_new(host)?;
    let datacircle = Datacircle::new();

    println!("== Coordinator");
    // Its debug prints each tool call and the answer it read back.
    let coordinator = Coordinator::new(ollama.clone(), model.clone(), Vec::new()).debug(true);
    let mut coordinator = datacircle.add_tools(coordinator);
    let answer = coordinator.chat(vec![ChatMessage::user(question.clone())]).await?;
    println!("answer: {}", answer.message.content);

    println!("== ChatMessageRequest");
    let mut messages = vec![ChatMessage::user(question)];
    for _ in 0..TURNS {
        let request = ChatMessageRequest::new(model.clone(), messages.clone()).tools(datacircle.tool_infos());
        let reply = ollama.send_chat_messages(request).await?.message;
        let calls = reply.tool_calls.clone();
        messages.push(reply);
        if calls.is_empty() {
            println!(
                "answer: {}",
                messages.last().map(|m| m.content.as_str()).unwrap_or_default()
            );
            break;
        }
        let answers = datacircle.tool_messages(&calls).await;
        for (call, answer) in calls.iter().zip(&answers) {
            println!(
                "call: {} {} -> {:.240}",
                call.function.name, call.function.arguments, answer.content
            );
        }
        messages.extend(answers);
    }
    let called = messages.iter().filter(|m| m.role == MessageRole::Tool).count();
    println!("tool answers read: {called}");
    Ok(())
}
