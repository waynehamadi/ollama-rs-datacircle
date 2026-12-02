//! Four [ollama-rs](https://github.com/pepperoni21/ollama-rs) tools on Datacircle's open API: find the best GTM APIs.
//!
//! We benchmark all the GTM APIs and we put the results on our website, <https://datacircle.dev>. The API needs no key
//! and no account: <https://api.datacircle.dev/v1> (its spec: <https://api.datacircle.dev/v1/openapi.json>).
//!
//! | Tool | Call | What it gives |
//! |---|---|---|
//! | `datacircle_list_apis` | `GET /apis` | every API on the sheet, its slug and its best plan |
//! | `datacircle_best_plans` | `GET /apis/{slug}/best` | an API's plans, best first |
//! | `datacircle_search_plans` | `GET /plans` | plans by API, provider or plan name, by score, name or price |
//! | `datacircle_provider` | `GET /providers/{slug}?plans=best` | the APIs one provider sells, its rank and best plan on each |
//!
//! Each one is an ollama-rs [`Tool`]: [`Datacircle::add_tools`] adds the four to a [`Coordinator`], beside its own.
//! [`Datacircle::tool_infos`] gives them for a [`ChatMessageRequest`]'s tools and [`Datacircle::tool_messages`] answers
//! the model's calls of them, for a loop of the app's own. [`Datacircle::call`] runs one call by its name and arguments.
//!
//! [`ChatMessageRequest`]: ollama_rs::generation::chat::request::ChatMessageRequest
//!
//! ```no_run
//! use ollama_rs::{Ollama, coordinator::Coordinator, generation::chat::ChatMessage};
//! use ollama_rs_datacircle::Datacircle;
//!
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let coordinator = Coordinator::new(Ollama::default(), "qwen3:8b".to_string(), Vec::new());
//! let mut coordinator = Datacircle::new().add_tools(coordinator);
//! let question = ChatMessage::user("Which email finder API is the best?".to_string());
//! let answer = coordinator.chat(vec![question]).await?;
//! println!("{}", answer.message.content);
//! # Ok(())
//! # }
//! ```

// The README's examples, compiled as doc tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

mod client;
mod error;
mod logic;
mod tools;

pub use client::BASE_URL;
pub use error::Error;
pub use logic::{BestPlansArgs, ListApisArgs, ProviderArgs, SearchPlansArgs};

use std::{sync::Arc, time::Duration};

use ollama_rs::{
    coordinator::Coordinator,
    generation::{
        chat::ChatMessage,
        tools::{Tool, ToolCall, ToolFunctionInfo, ToolInfo, ToolType},
    },
    history::ChatHistory,
};
use schemars::generate::SchemaSettings;
use serde_json::Value;

/// The four tools' names, in the order the crate gives them.
pub const NAMES: [&str; 4] = [
    tools::LIST_APIS,
    tools::BEST_PLANS,
    tools::SEARCH_PLANS,
    tools::PROVIDER,
];

/// Datacircle's open API: its tools as ollama-rs takes them, and its calls as a model asks for them. Cheap to clone:
/// its clones share one HTTP client.
#[derive(Clone, Debug)]
pub struct Datacircle {
    client: Arc<client::Client>,
}

impl Default for Datacircle {
    fn default() -> Self {
        Self::new()
    }
}

impl Datacircle {
    /// Calls [`BASE_URL`], each call waiting 30 s at most.
    pub fn new() -> Self {
        Self::builder().build()
    }

    /// Sets where the tools call, and how long a call may take.
    pub fn builder() -> DatacircleBuilder {
        DatacircleBuilder::default()
    }

    /// The four tools, each its own [`Tool`], for a [`Coordinator`]'s `add_tool`.
    pub fn tools(&self) -> (ListApisTool, BestPlansTool, SearchPlansTool, ProviderTool) {
        (
            ListApisTool(self.clone()),
            BestPlansTool(self.clone()),
            SearchPlansTool(self.clone()),
            ProviderTool(self.clone()),
        )
    }

    /// The [`Coordinator`] with the four tools added, beside the tools it holds and those added after.
    pub fn add_tools<C: ChatHistory>(&self, coordinator: Coordinator<C>) -> Coordinator<C> {
        let (list_apis, best_plans, search_plans, provider) = self.tools();
        coordinator
            .add_tool(list_apis)
            .add_tool(best_plans)
            .add_tool(search_plans)
            .add_tool(provider)
    }

    /// The four tools' definitions for a `ChatMessageRequest`'s `tools`, beside an app's own: the same a
    /// [`Coordinator`] sends.
    pub fn tool_infos(&self) -> Vec<ToolInfo> {
        vec![
            info::<ListApisTool>(),
            info::<BestPlansTool>(),
            info::<SearchPlansTool>(),
            info::<ProviderTool>(),
        ]
    }

    /// Whether a tool call's function is one of the four.
    pub fn handles(name: &str) -> bool {
        NAMES.contains(&name)
    }

    /// Runs one tool call by its function's name and its arguments as the model wrote them: the text to send the model
    /// back, the answer's JSON, or `{"error": ...}` saying what to send instead (an unknown tool, a call with no slug,
    /// the API's refusal or no answer).
    pub async fn call(&self, name: &str, arguments: &Value) -> String {
        tools::output(tools::call(&self.client, name, arguments).await)
    }

    /// The text that answers one tool call, if it is a call of the four, and `None` for a call of another tool, which
    /// the app answers itself.
    pub async fn answer(&self, call: &ToolCall) -> Option<String> {
        if !Self::handles(&call.function.name) {
            return None;
        }
        Some(self.call(&call.function.name, &call.function.arguments).await)
    }

    /// The tool messages that answer a reply's calls of the four, in their order, the calls run at once. Ollama tells
    /// the answers apart by their order alone: when the reply also calls tools of the app's own, answer each call in
    /// turn with [`Self::answer`] instead.
    pub async fn tool_messages(&self, calls: &[ToolCall]) -> Vec<ChatMessage> {
        let answers = futures_util::future::join_all(calls.iter().map(|call| self.answer(call))).await;
        answers.into_iter().flatten().map(ChatMessage::tool).collect()
    }

    /// `datacircle_list_apis`: the APIs on the sheet, those whose name holds the most of `query`'s words first.
    pub async fn list_apis(&self, args: ListApisArgs) -> Result<Value, Error> {
        logic::list_apis(&self.client, args).await
    }

    /// `datacircle_best_plans`: an API's plans, best first.
    pub async fn best_plans(&self, args: BestPlansArgs) -> Result<Value, Error> {
        logic::best_plans(&self.client, args).await
    }

    /// `datacircle_search_plans`: the plans of every API or one, by provider or plan name.
    pub async fn search_plans(&self, args: SearchPlansArgs) -> Result<Value, Error> {
        logic::search_plans(&self.client, args).await
    }

    /// `datacircle_provider`: the APIs one provider sells and its rank on each, its best rank first.
    pub async fn provider(&self, args: ProviderArgs) -> Result<Value, Error> {
        logic::provider(&self.client, args).await
    }
}

/// A tool's definition as ollama-rs's own `ToolInfo::new` makes it (draft 7, subschemas inlined), which only its 0.3.6
/// gives apps.
fn info<T: Tool>() -> ToolInfo {
    let mut settings = SchemaSettings::draft07();
    settings.inline_subschemas = true;
    ToolInfo {
        tool_type: ToolType::Function,
        function: ToolFunctionInfo {
            name: T::name().to_owned(),
            description: T::description().to_owned(),
            parameters: settings.into_generator().into_root_schema_for::<T::Params>(),
        },
    }
}

/// The four tools, each a type of its own as ollama-rs's [`Tool`] asks. A call gives the model the answer's JSON, or
/// `{"error": ...}` with what to send instead: never an `Err`, which would end the [`Coordinator`]'s chat.
macro_rules! tool {
    ($(#[$doc:meta])* $tool:ident, $args:ty, $index:expr, $run:ident) => {
        $(#[$doc])*
        #[derive(Clone, Debug, Default)]
        pub struct $tool(Datacircle);

        impl Tool for $tool {
            type Params = $args;

            fn name() -> &'static str {
                tools::ABOUT[$index].0
            }

            fn description() -> &'static str {
                tools::ABOUT[$index].1
            }

            async fn call(&mut self, args: $args) -> ollama_rs::generation::tools::Result<String> {
                Ok(tools::output(self.0.$run(args).await))
            }
        }
    };
}

tool!(
    /// `datacircle_list_apis`, from [`Datacircle::tools`].
    ListApisTool,
    ListApisArgs,
    0,
    list_apis
);
tool!(
    /// `datacircle_best_plans`, from [`Datacircle::tools`].
    BestPlansTool,
    BestPlansArgs,
    1,
    best_plans
);
tool!(
    /// `datacircle_search_plans`, from [`Datacircle::tools`].
    SearchPlansTool,
    SearchPlansArgs,
    2,
    search_plans
);
tool!(
    /// `datacircle_provider`, from [`Datacircle::tools`].
    ProviderTool,
    ProviderArgs,
    3,
    provider
);

/// Builds a [`Datacircle`]: where it calls and how long a call may take.
#[derive(Debug, Default)]
pub struct DatacircleBuilder {
    base_url: Option<String>,
    timeout: Option<Duration>,
    http: Option<reqwest::Client>,
}

impl DatacircleBuilder {
    /// The API's address, [`BASE_URL`] when left out.
    pub fn base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    /// How long one call may take, 30 s when left out. A 429 is waited for once on top of it, as its Retry-After
    /// says, a minute at most.
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// An HTTP client of the app's own (its proxy, its TLS), like the one its `Ollama` was made with: its own timeout
    /// then holds, [`Self::timeout`] none.
    pub fn http_client(mut self, http: reqwest::Client) -> Self {
        self.http = Some(http);
        self
    }

    /// The [`Datacircle`] these settings make.
    pub fn build(self) -> Datacircle {
        let base = self
            .base_url
            .unwrap_or_else(|| BASE_URL.to_owned())
            .trim_end_matches('/')
            .to_owned();
        let http = self.http.unwrap_or_else(|| {
            reqwest::Client::builder()
                .timeout(self.timeout.unwrap_or(Duration::from_secs(30)))
                .build()
                .unwrap_or_default()
        });
        Datacircle {
            client: Arc::new(client::Client::new(base, http)),
        }
    }
}
