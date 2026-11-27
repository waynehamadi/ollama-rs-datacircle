//! The four tools through ollama-rs itself, on a scripted Ollama on 127.0.0.1 and a stub of the API: ollama-rs's own
//! Coordinator, all four beside a tool of the app's own, and a loop of the app's own on a ChatMessageRequest, whole and
//! streamed. What each request sent Ollama is read back: the tools, then each answer in the call's order.

mod common;

use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use ollama_rs::{
    Ollama,
    coordinator::Coordinator,
    generation::{
        chat::{ChatMessage, request::ChatMessageRequest},
        tools::Tool,
    },
};
use ollama_rs_datacircle::{Datacircle, NAMES};
use serde_json::{Value, json};
use tokio_stream::StreamExt;

/// A tool of the app's own, as ollama-rs's README makes one.
#[derive(serde::Deserialize, schemars::JsonSchema)]
struct WeatherParams {
    /// The city
    city: String,
}

struct Weather;

impl Tool for Weather {
    type Params = WeatherParams;

    fn name() -> &'static str {
        "get_weather"
    }

    fn description() -> &'static str {
        "The weather in a city"
    }

    async fn call(&mut self, params: WeatherParams) -> ollama_rs::generation::tools::Result<String> {
        Ok(format!("sunny in {}", params.city))
    }
}

fn assistant(calls: Value) -> Value {
    json!({"role": "assistant", "content": "", "tool_calls": calls})
}

fn call(name: &str, arguments: Value) -> Value {
    json!({"function": {"name": name, "arguments": arguments}})
}

/// The scripted Ollama, made as every ollama-rs the crate takes makes one.
fn ollama(port: u16) -> Ollama {
    Ollama::try_new(format!("http://127.0.0.1:{port}")).unwrap()
}

async fn datacircle() -> Datacircle {
    let base = common::api(Arc::new(Mutex::new(Vec::new()))).await;
    Datacircle::builder()
        .base_url(base)
        .timeout(Duration::from_secs(2))
        .build()
}

/// The messages a request sent, from the `skip`th on: each one's role and text.
fn sent(request: &Value, skip: usize) -> Vec<(String, String)> {
    request["messages"].as_array().unwrap()[skip..]
        .iter()
        .map(|message| {
            (
                message["role"].as_str().unwrap().to_owned(),
                message["content"].as_str().unwrap().to_owned(),
            )
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn coordinator() {
    let datacircle = datacircle().await;
    let requests = Arc::new(Mutex::new(Vec::new()));
    let port = common::ollama(
        vec![
            assistant(json!([
                call("datacircle_best_plans", json!({"slug": "email-finder", "limit": 2})),
                call("get_weather", json!({"city": "Paris"})),
                call("datacircle_provider", json!({"slug": "Bright Data"})),
            ])),
            // No arguments at all, and a count written as text, as small models send them.
            assistant(json!([
                call("datacircle_list_apis", Value::Null),
                call("datacircle_search_plans", json!({"query": "bright-data", "limit": "3"})),
            ])),
            // Arguments no type of the tool takes: its words, never the chat's end.
            assistant(json!([call(
                "datacircle_best_plans",
                json!({"slug": {"type": "string"}})
            )])),
            json!({"role": "assistant", "content": "A is the best email finder."}),
        ],
        Arc::clone(&requests),
    )
    .await;
    // The app's own tool first, then the four, then nothing more: the Coordinator holds all five.
    let coordinator = Coordinator::new(ollama(port), "m".to_owned(), Vec::new()).add_tool(Weather);
    let mut coordinator = datacircle.add_tools(coordinator);
    let answer = coordinator
        .chat(vec![ChatMessage::user("Which email finder API is best?".to_owned())])
        .await
        .unwrap();
    assert_eq!(answer.message.content, "A is the best email finder.");

    let requests = requests.lock().unwrap().clone();
    assert_eq!(requests.len(), 4);
    let names: Vec<&str> = requests[0]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|tool| tool["function"]["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["get_weather", NAMES[0], NAMES[1], NAMES[2], NAMES[3]]);
    // The four as the Coordinator sends them are what tool_infos gives a request of the app's own.
    assert_eq!(
        requests[0]["tools"].as_array().unwrap()[1..],
        serde_json::to_value(datacircle.tool_infos())
            .unwrap()
            .as_array()
            .unwrap()[..]
    );

    let first = sent(&requests[1], 2);
    assert_eq!(first.len(), 3, "{first:?}");
    assert!(first.iter().all(|(role, _)| role == "tool"));
    assert!(first[0].1.contains(r#""provider":"A""#), "{}", first[0].1);
    assert_eq!(first[1].1, "sunny in Paris");
    assert!(first[2].1.contains("Bright Data has plans on 2 APIs"), "{}", first[2].1);

    let second = sent(&requests[2], 6);
    assert_eq!(second.len(), 2, "{second:?}");
    assert!(second[0].1.contains(r#""total":2"#), "{}", second[0].1);
    assert!(second[1].1.contains(r#""provider":"Bright Data""#), "{}", second[1].1);

    let third = sent(&requests[3], 9);
    assert!(
        third[0].1.starts_with(r#"{"error":"Give an API's slug"#),
        "{}",
        third[0].1
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn own_loop() {
    let datacircle = datacircle().await;
    let requests = Arc::new(Mutex::new(Vec::new()));
    let port = common::ollama(
        vec![
            assistant(json!([
                call(
                    "datacircle_search_plans",
                    json!({"api": "Email-finder", "sort": "price"})
                ),
                call("get_weather", json!({"city": "Lyon"})),
            ])),
            assistant(json!([
                call("datacircle_best_plans", json!({"slug": "email-finder"})),
                call("datacircle_provider", json!({"slug": "nope"})),
            ])),
            json!({"role": "assistant", "content": "Done."}),
        ],
        Arc::clone(&requests),
    )
    .await;
    let ollama = ollama(port);
    let mut messages = vec![ChatMessage::user("Cheapest email finder?".to_owned())];
    let answer = loop {
        let request = ChatMessageRequest::new("m".to_owned(), messages.clone()).tools(datacircle.tool_infos());
        let reply = ollama.send_chat_messages(request).await.unwrap().message;
        let calls = reply.tool_calls.clone();
        messages.push(reply);
        if calls.is_empty() {
            break messages.last().unwrap().content.clone();
        }
        if calls.iter().all(|call| Datacircle::handles(&call.function.name)) {
            messages.extend(datacircle.tool_messages(&calls).await);
            continue;
        }
        for call in &calls {
            let text = match datacircle.answer(call).await {
                Some(text) => text,
                None => format!("sunny in {}", call.function.arguments["city"].as_str().unwrap_or("?")),
            };
            messages.push(ChatMessage::tool(text));
        }
    };
    assert_eq!(answer, "Done.");

    let requests = requests.lock().unwrap().clone();
    assert_eq!(requests.len(), 3);
    assert_eq!(requests[0]["tools"].as_array().unwrap().len(), 4);
    let first = sent(&requests[1], 2);
    assert!(first[0].1.contains(r#""total":1"#), "{}", first[0].1);
    assert_eq!(first[1].1, "sunny in Lyon");
    let second = sent(&requests[2], 5);
    assert!(second[0].1.contains(r#""provider":"A""#), "{}", second[0].1);
    assert!(
        second[1].1.starts_with(r#"{"error":"no provider has the slug nope"#),
        "{}",
        second[1].1
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn streamed() {
    let datacircle = datacircle().await;
    let requests = Arc::new(Mutex::new(Vec::new()));
    let port = common::ollama(
        vec![
            assistant(json!([
                call("datacircle_list_apis", json!({"query": "email"})),
                call("datacircle_provider", json!({"slug": "bright-data", "limit": 1})),
            ])),
            json!({"role": "assistant", "content": "Bright Data ranks 4 on Employee email."}),
        ],
        Arc::clone(&requests),
    )
    .await;
    let ollama = ollama(port);
    let mut messages = vec![ChatMessage::user("Where does Bright Data rank?".to_owned())];
    let mut text = String::new();
    for _ in 0..2 {
        let request = ChatMessageRequest::new("m".to_owned(), messages.clone()).tools(datacircle.tool_infos());
        let mut stream = ollama.send_chat_messages_stream(request).await.unwrap();
        let (mut said, mut calls) = (String::new(), Vec::new());
        while let Some(Ok(chunk)) = stream.next().await {
            said.push_str(&chunk.message.content);
            calls.extend(chunk.message.tool_calls);
        }
        let mut reply = ChatMessage::assistant(said.clone());
        reply.tool_calls = calls.clone();
        messages.push(reply);
        if calls.is_empty() {
            text = said;
            break;
        }
        messages.extend(datacircle.tool_messages(&calls).await);
    }
    assert_eq!(text, "Bright Data ranks 4 on Employee email.");
    let requests = requests.lock().unwrap().clone();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[1]["messages"][1]["tool_calls"].as_array().unwrap().len(), 2);
    let answers = sent(&requests[1], 2);
    assert!(answers[0].1.contains(r#""slug":"email-finder""#), "{}", answers[0].1);
    assert!(
        answers[1].1.contains("Its best rank: 4, on Employee email."),
        "{}",
        answers[1].1
    );
}
