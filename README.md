# Datacircle tools for ollama-rs

Find the best GTM APIs. We benchmark all the GTM APIs and we put the results on our website: https://datacircle.dev

This Rust crate gives [ollama-rs](https://github.com/pepperoni21/ollama-rs) four tools on Datacircle's open API, https://api.datacircle.dev/v1. You need no key and no account.

| Tool | What the tool gives | Call |
| --- | --- | --- |
| `datacircle_list_apis` | Every GTM API on Datacircle, with the API's slug, number of plans, number of providers and best plan | `GET /apis` |
| `datacircle_best_plans` | One API's plans, sorted by score out of 100, best first. Each plan comes with a rank and a price per 1,000 calls | `GET /apis/{slug}/best` |
| `datacircle_search_plans` | Plans that match a provider or plan name, on all APIs or on one API. Sort by score, provider or price | `GET /plans` |
| `datacircle_provider` | The APIs a provider sells, the provider's rank on each API and its best plan there | `GET /providers/{slug}?plans=best` |

## Install

```sh
cargo add ollama-rs-datacircle --git https://github.com/waynehamadi/ollama-rs-datacircle --tag v0.1.1
```

It works with ollama-rs 0.3.3 to 0.3.6 and Rust 1.88 or later. The crate uses your app's own ollama-rs and turns on none of its features.

## Coordinator

`add_tools` adds the four tools to a `Coordinator`. Your own tools go beside them, with `add_tool` before or after:

```rust,no_run
use ollama_rs::{Ollama, coordinator::Coordinator, generation::chat::ChatMessage};
use ollama_rs_datacircle::Datacircle;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let coordinator = Coordinator::new(Ollama::default(), "qwen3:8b".to_string(), Vec::new());
    let mut coordinator = Datacircle::new().add_tools(coordinator);
    let question = ChatMessage::user("Which 3 providers are best for an email finder API?".to_string());
    let answer = coordinator.chat(vec![question]).await?;
    println!("{}", answer.message.content);
    Ok(())
}
```

`tools()` gives the four one by one (`ListApisTool`, `BestPlansTool`, `SearchPlansTool` and `ProviderTool`), each an ollama-rs `Tool`.

## A loop of your own

`tool_infos` gives the four tools for a `ChatMessageRequest`'s `tools`. `tool_messages` runs the model's calls of the four and gives the tool messages that answer them:

```rust,no_run
use ollama_rs::{
    Ollama,
    generation::chat::{ChatMessage, request::ChatMessageRequest},
};
use ollama_rs_datacircle::Datacircle;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ollama = Ollama::default();
    let datacircle = Datacircle::new();
    let mut messages = vec![ChatMessage::user("Which 3 providers are best for an email finder API?".to_string())];
    loop {
        let request = ChatMessageRequest::new("qwen3:8b".to_string(), messages.clone()).tools(datacircle.tool_infos());
        let reply = ollama.send_chat_messages(request).await?.message;
        let calls = reply.tool_calls.clone();
        messages.push(reply);
        if calls.is_empty() {
            println!("{}", messages[messages.len() - 1].content);
            break;
        }
        messages.extend(datacircle.tool_messages(&calls).await);
    }
    Ok(())
}
```

Ollama matches the answers to the calls by their order. If your own tools are in `tools` too, answer each call in turn: `datacircle.answer(&call).await` gives the text for a call of the four and `None` for a call of yours. A streamed reply works the same way: collect the tool calls of its chunks, then give them to `tool_messages`.

## Call a tool yourself

`call` runs one call by its name and its arguments, as the model wrote them, and gives the text to send back. The typed calls give the JSON:

```rust,no_run
use ollama_rs_datacircle::{BestPlansArgs, Datacircle};
use serde_json::json;

#[tokio::main]
async fn main() -> Result<(), ollama_rs_datacircle::Error> {
    let datacircle = Datacircle::new();
    println!("{}", datacircle.call("datacircle_best_plans", &json!({"slug": "email-finder", "limit": 3})).await);
    let plans = datacircle
        .best_plans(BestPlansArgs { slug: Some("email-finder".into()), limit: Some(3) })
        .await?;
    println!("{plans}");
    Ok(())
}
```

## What a tool gives

Each tool gives back a JSON object. Each plan comes with its rank, provider, plan, score, price per 1,000 (`perThousand`, in dollars) and its page on datacircle.dev. That page lists every field. A tool also takes an API's or a provider's name where it asks for a slug.

When the API gives no data, like for a slug it doesn't know, the model gets `{"error": "..."}` with the API's own words and what to send instead, so the model can call again. A network failure is given the same way. A tool never returns an `Err`, which would end the `Coordinator`'s chat. For the same reason, an argument of the wrong type, like a limit that is no number, is left out. The typed calls give a failure as an `Error`, with `status()` and `is_retryable()`.

## Settings

```rust,no_run
use std::time::Duration;
use ollama_rs_datacircle::Datacircle;

let datacircle = Datacircle::builder()
    .timeout(Duration::from_secs(10)) // 30 s when left out
    .build();
```

`.http_client(...)` takes a `reqwest::Client` of your own (a proxy, your TLS), of reqwest 0.12 as ollama-rs uses it. The crate's calls use rustls. The `native-tls` feature uses your system's TLS instead: `default-features = false, features = ["native-tls"]`.

## Network

Each tool call makes one HTTPS GET request to https://api.datacircle.dev/v1, or a few when a tool tries a name again another way, and nothing else. The request holds only the tool's own arguments: no key, no config, nothing from your chats. The API takes up to 60 calls a minute from one IP address. The tool waits once, for a minute at most, when the API asks the tool to wait. The crate stores nothing.

## Links

- Datacircle: https://datacircle.dev
- The API: https://datacircle.dev/api
- The API's spec: https://api.datacircle.dev/v1/openapi.json
- What each key means: https://datacircle.dev/fields

MIT license.
