//! The four tools as ollama-rs takes them: their definitions, each call by name with a model's arguments, and the tool
//! messages that carry the answers back. On a stub of the API on 127.0.0.1: its answers, its failures (404, 400, 429,
//! 502, HTML, down, a timeout) and what the model reads of each. `DATACIRCLE_LIVE=1` calls the API itself too.

mod common;

use std::{
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use ollama_rs::generation::tools::{Tool, ToolCall};
use ollama_rs_datacircle::{BestPlansArgs, BestPlansTool, Datacircle, NAMES, ProviderArgs};
use serde_json::{Value, json};

fn datacircle(base: &str) -> Datacircle {
    Datacircle::builder()
        .base_url(base)
        .timeout(Duration::from_secs(2))
        .build()
}

/// A call's text as JSON.
async fn call(datacircle: &Datacircle, name: &str, arguments: Value) -> Value {
    let text = datacircle.call(name, &arguments).await;
    serde_json::from_str(&text).unwrap_or_else(|_| panic!("{name}: its text is JSON: {text}"))
}

/// The words of a call that gave no data.
async fn failure(datacircle: &Datacircle, name: &str, arguments: Value) -> String {
    let answer = call(datacircle, name, arguments).await;
    assert_eq!(answer.as_object().map(|object| object.len()), Some(1), "{answer}");
    answer["error"]
        .as_str()
        .unwrap_or_else(|| panic!("an error: {answer}"))
        .to_owned()
}

#[test]
fn definitions() {
    let infos = serde_json::to_value(Datacircle::new().tool_infos()).unwrap();
    let infos = infos.as_array().unwrap();
    assert_eq!(infos.len(), 4);
    for (i, name) in NAMES.iter().enumerate() {
        let function = &infos[i]["function"];
        assert_eq!(function["name"], *name);
        assert!(
            function["description"]
                .as_str()
                .unwrap()
                .contains("https://datacircle.dev"),
            "{name}"
        );
        let parameters = &function["parameters"];
        assert_eq!(parameters["type"], "object", "{parameters}");
        assert!(
            parameters["properties"]["limit"]["description"].is_string(),
            "{parameters}"
        );
        assert!(Datacircle::handles(name));
    }
    assert!(!Datacircle::handles("get_weather"));
    let required = |i: usize| infos[i]["function"]["parameters"].get("required").cloned();
    assert_eq!(required(0), None);
    assert_eq!(required(1), Some(json!(["slug"])));
    assert_eq!(required(2), None);
    assert_eq!(required(3), Some(json!(["slug"])));
    assert_eq!(
        infos[2]["function"]["parameters"]["properties"]["sort"]["enum"],
        json!(["score", "provider", "price"])
    );
    assert_eq!(BestPlansTool::name(), "datacircle_best_plans");
    println!("{}", infos[1]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn calls() {
    let paths = Arc::new(Mutex::new(Vec::new()));
    let base = common::api(Arc::clone(&paths)).await;
    let datacircle = datacircle(&base);
    let apis = call(&datacircle, "datacircle_list_apis", json!({"query": "email"})).await;
    assert_eq!(apis["total"], 1);
    assert_eq!(apis["apis"][0]["slug"], "email-finder");
    for none in [json!({}), json!(null)] {
        let all = call(&datacircle, "datacircle_list_apis", none).await;
        assert_eq!(all["total"], 2, "no arguments at all, as some models send");
        assert!(all["apis"][0].get("best").is_none(), "a best of null left out");
    }
    let none = call(&datacircle, "datacircle_list_apis", json!({"query": "Bright Data"})).await;
    assert!(none["note"].as_str().unwrap().contains("datacircle_search_plans"));

    let best = call(
        &datacircle,
        "datacircle_best_plans",
        json!({"slug": "Email Finder", "limit": "2"}),
    )
    .await;
    assert_eq!(best["plans"][0]["provider"], "A");
    assert!(
        best["plans"][0].get("terms").is_none(),
        "only the keys that choose a plan"
    );
    assert!(
        paths
            .lock()
            .unwrap()
            .iter()
            .any(|path| path == "/apis/email-finder/best?limit=2")
    );
    // Arguments written as text, as some models send them; a limit that is no number left out.
    let text = call(
        &datacircle,
        "datacircle_best_plans",
        json!(r#"{"slug": "email-finder", "limit": [1]}"#),
    )
    .await;
    assert_eq!(text["plans"][0]["provider"], "A");
    assert_eq!(paths.lock().unwrap().last().unwrap(), "/apis/email-finder/best");

    let named = call(&datacircle, "datacircle_search_plans", json!({"api": "Bright Data"})).await;
    assert!(named["note"].as_str().unwrap().contains("No API is named"));
    let cased = call(
        &datacircle,
        "datacircle_search_plans",
        json!({"api": "Email-finder", "sort": "price"}),
    )
    .await;
    assert_eq!(cased["total"], 1);
    assert!(
        paths
            .lock()
            .unwrap()
            .iter()
            .any(|path| path == "/plans?api=email-finder&sort=price")
    );
    let slug = call(
        &datacircle,
        "datacircle_search_plans",
        json!({"query": "bright-data", "limit": null}),
    )
    .await;
    assert_eq!(slug["plans"][0]["provider"], "Bright Data");
    assert!(
        slug["note"]
            .as_str()
            .unwrap()
            .contains(r#"whose name holds "bright data""#)
    );
    assert_eq!(
        failure(
            &datacircle,
            "datacircle_search_plans",
            json!({"api": "Bright Data", "query": "growth"})
        )
        .await,
        r#"No API is named "Bright Data". datacircle_list_apis gives every API's name and slug."#
    );

    let provider = call(&datacircle, "datacircle_provider", json!({"slug": "Bright Data"})).await;
    assert_eq!(provider["apis"][0]["api"], "Employee email", "its best rank first");
    assert_eq!(provider["apis"][0]["best"]["plan"], "A");
    assert_eq!(provider["apis"][0]["plans"], 2, "its count from planCount");
    assert_eq!(provider["ranked"], 1);
    assert!(
        paths
            .lock()
            .unwrap()
            .iter()
            .any(|path| path == "/providers/bright-data?plans=best"),
        "its best plans alone"
    );
    let bare = call(&datacircle, "datacircle_provider", json!({"slug": "bare"})).await;
    assert_eq!(bare["apis"][0]["plans"], 5);
    assert!(bare["apis"][0].get("best").is_none(), "no plans key, no best");
    assert!(
        provider["about"]
            .as_str()
            .unwrap()
            .starts_with("Bright Data has plans on 2 APIs")
    );

    // The typed calls give the same, and so does each tool's own call.
    let typed = datacircle
        .provider(ProviderArgs {
            slug: Some("bright-data".into()),
            limit: None,
        })
        .await
        .unwrap();
    assert_eq!(typed, provider);
    let (_, mut best_tool, _, mut provider_tool) = datacircle.tools();
    let own = provider_tool
        .call(ProviderArgs {
            slug: Some("Bright Data".into()),
            limit: None,
        })
        .await
        .unwrap();
    assert_eq!(serde_json::from_str::<Value>(&own).unwrap(), provider);
    let refused = best_tool.call(BestPlansArgs::default()).await.unwrap();
    assert!(refused.starts_with(r#"{"error":"Give an API's slug"#), "{refused}");

    // Failures, as the model reads them.
    let unknown = failure(&datacircle, "datacircle_best_plans", json!({"slug": "nope"})).await;
    assert!(
        unknown.starts_with("no API has the slug nope. datacircle_list_apis gives every API's slug."),
        "{unknown}"
    );
    assert_eq!(
        failure(&datacircle, "datacircle_best_plans", json!({"slug": "Bright Data"})).await,
        "Bright Data is a provider, not an API: datacircle_provider with slug bright-data gives its rank and best plan \
         on each API. datacircle_list_apis gives every API's slug."
    );
    assert!(
        paths
            .lock()
            .unwrap()
            .iter()
            .any(|path| path == "/providers/bright-data?plans=none"),
        "its name alone, no plans"
    );
    for none in [json!({}), json!({"slug": {"type": "string"}}), json!(null)] {
        assert!(
            failure(&datacircle, "datacircle_best_plans", none)
                .await
                .starts_with("Give an API's slug")
        );
    }
    assert!(
        failure(&datacircle, "datacircle_provider", json!({"slug": "  "}))
            .await
            .starts_with("Give a provider's slug")
    );
    let unknown = failure(&datacircle, "datacircle_provider", json!({"slug": "nope"})).await;
    assert!(unknown.ends_with("datacircle_search_plans with words of its name as query gives each plan's provider."));
    assert!(
        failure(&datacircle, "get_weather", json!({}))
            .await
            .starts_with(r#"No Datacircle tool is named "get_weather""#)
    );
    assert_eq!(
        failure(&datacircle, "datacircle_provider", json!({"slug": "down"})).await,
        "Datacircle's API answered 502: try again later"
    );
    assert!(
        failure(&datacircle, "datacircle_provider", json!({"slug": "html"}))
            .await
            .starts_with("Datacircle's API answered no JSON")
    );
    let started = Instant::now();
    assert_eq!(
        failure(&datacircle, "datacircle_provider", json!({"slug": "slow"})).await,
        "Datacircle's API did not answer in time: try again later"
    );
    assert!(started.elapsed() < Duration::from_secs(4));
    // One 429 waited for, as its Retry-After says; a second one given to the model.
    let started = Instant::now();
    assert_eq!(
        call(&datacircle, "datacircle_provider", json!({"slug": "busy"})).await["provider"],
        "Busy"
    );
    assert!(started.elapsed() >= Duration::from_secs(1));
    assert_eq!(
        failure(&datacircle, "datacircle_provider", json!({"slug": "full"})).await,
        "60 calls a minute at most"
    );
    let error = datacircle
        .provider(ProviderArgs {
            slug: Some("full".into()),
            limit: None,
        })
        .await
        .unwrap_err();
    assert_eq!(error.status(), Some(429));
    assert!(error.is_retryable());

    let down = Datacircle::builder().base_url(common::closed_address().await).build();
    assert!(
        failure(&down, "datacircle_list_apis", json!({}))
            .await
            .starts_with("Datacircle's API could not be reached")
    );
}

/// Every call asks for a packed answer and reads it unpacked, by each way a call is made and on an app's own
/// reqwest::Client: some of the API's answers pass 10 MB whole.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn gzip() {
    let asked = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&asked);
    let base = common::serve(move |request: common::Request| {
        let seen = Arc::clone(&seen);
        async move {
            seen.lock().unwrap().push((request.target.clone(), request.gzip()));
            // 2,000 APIs: about 200 kB whole, a few kB packed.
            let many: Vec<String> = (0..2000)
                .map(|n| format!(r#"{{"api":"API {n}","slug":"api-{n}","plans":3,"sheetPage":"https://datacircle.dev/{n}"}}"#))
                .collect();
            match request.path() {
                "/apis" => common::Answer::json(200, format!("[{}]", many.join(","))),
                "/apis/email-finder/best" => {
                    common::Answer::json(200, r#"{"api":"Employee email","plans":[{"provider":"A","rank":1}]}"#)
                }
                "/plans" => common::Answer::json(200, r#"{"total":1,"plans":[{"provider":"Bright Data","rank":2}]}"#),
                _ => common::Answer::json(
                    200,
                    r#"{"provider":"Bright Data","apis":[{"api":"Employee email","rank":4,"planCount":2,"plans":[{"plan":"A","rank":4}]}]}"#,
                ),
            }
        }
    })
    .await;
    let own = Datacircle::builder()
        .base_url(&base)
        .http_client(reqwest::Client::new())
        .build();
    for datacircle in [datacircle(&base), own] {
        asked.lock().unwrap().clear();
        let apis = call(&datacircle, "datacircle_list_apis", json!({})).await;
        assert_eq!(apis["total"], 2000);
        let best = datacircle
            .best_plans(BestPlansArgs {
                slug: Some("email-finder".into()),
                limit: None,
            })
            .await
            .unwrap();
        assert_eq!(best["plans"][0]["provider"], "A");
        let (_, _, mut search_tool, _) = datacircle.tools();
        let plans = search_tool
            .call(serde_json::from_value(json!({"query": "bright"})).unwrap())
            .await
            .unwrap();
        assert!(plans.contains(r#""provider":"Bright Data""#), "{plans}");
        let calls: Vec<ToolCall> = serde_json::from_value(json!([
            {"function": {"name": "datacircle_provider", "arguments": {"slug": "bright-data"}}},
        ]))
        .unwrap();
        let messages = serde_json::to_value(datacircle.tool_messages(&calls).await).unwrap();
        let provider: Value = serde_json::from_str(messages[0]["content"].as_str().unwrap()).unwrap();
        assert_eq!(provider["apis"][0]["plans"], 2);
        let asked = asked.lock().unwrap().clone();
        assert_eq!(asked.len(), 4, "{asked:?}");
        assert!(asked.iter().all(|(_, gzip)| *gzip), "a call asked no gzip: {asked:?}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn answers_carried_back() {
    let base = common::api(Arc::new(Mutex::new(Vec::new()))).await;
    let datacircle = datacircle(&base);
    // A reply's tool calls as Ollama sends them, two of ours and one of the app's.
    let calls: Vec<ToolCall> = serde_json::from_value(json!([
        {"function": {"name": "datacircle_best_plans", "arguments": {"slug": "email-finder"}}},
        {"function": {"name": "get_weather", "arguments": {"city": "Paris"}}},
        {"function": {"name": "datacircle_provider", "arguments": {"slug": "nope"}}},
    ]))
    .unwrap();
    assert!(
        datacircle.answer(&calls[1]).await.is_none(),
        "the app's own call left to it"
    );
    let first = datacircle.answer(&calls[0]).await.unwrap();
    assert!(first.contains(r#""provider":"A""#), "{first}");
    let messages = serde_json::to_value(datacircle.tool_messages(&calls).await).unwrap();
    assert_eq!(messages.as_array().unwrap().len(), 2);
    assert_eq!(messages[0]["role"], "tool");
    assert_eq!(messages[0]["content"], first.as_str());
    assert!(
        messages[1]["content"]
            .as_str()
            .unwrap()
            .starts_with(r#"{"error":"no provider has the slug nope"#)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn live() {
    if std::env::var("DATACIRCLE_LIVE").as_deref() != Ok("1") {
        return;
    }
    let datacircle = Datacircle::new();
    let apis = call(
        &datacircle,
        "datacircle_list_apis",
        json!({"query": "email finder", "limit": 3}),
    )
    .await;
    assert!(apis["total"].as_u64().unwrap() >= 1, "{apis}");
    let slug = apis["apis"][0]["slug"].as_str().unwrap().to_owned();
    let best = datacircle
        .best_plans(BestPlansArgs {
            slug: Some(slug.clone()),
            limit: Some(3),
        })
        .await
        .unwrap();
    assert_eq!(best["slug"], slug.as_str());
    assert!(best["plans"][0]["perThousand"].is_number(), "{best}");
    let plans = call(
        &datacircle,
        "datacircle_search_plans",
        json!({"query": "bright data", "sort": "price", "limit": 3}),
    )
    .await;
    assert!(
        plans["plans"]
            .as_array()
            .unwrap()
            .iter()
            .all(|plan| plan["provider"] == "Bright Data"),
        "{plans}"
    );
    let provider = call(
        &datacircle,
        "datacircle_provider",
        json!({"slug": "Bright Data", "limit": 3}),
    )
    .await;
    assert!(
        provider["about"]
            .as_str()
            .unwrap()
            .starts_with("Bright Data has plans on"),
        "{provider}"
    );
    assert!(provider["apis"][0]["plans"].as_u64().unwrap_or(0) >= 1, "{provider}");
    assert!(provider["total"].as_u64().unwrap_or(0) > 3, "{provider}");
    let wrong = failure(&datacircle, "datacircle_best_plans", json!({"slug": "bright data"})).await;
    assert!(wrong.starts_with("Bright Data is a provider, not an API"), "{wrong}");
    let unknown = failure(&datacircle, "datacircle_best_plans", json!({"slug": "no-such-api"})).await;
    assert!(unknown.starts_with("no API has the slug no-such-api"), "{unknown}");
    println!(
        "live: {slug} best {} at ${}",
        best["plans"][0]["provider"], best["plans"][0]["perThousand"]
    );
}
