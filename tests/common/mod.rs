//! A small HTTP server on 127.0.0.1 for the tests: each request handed to a function, its answer written back (packed
//! when the request asked gzip), the connection closed.

#![allow(dead_code)]

use std::{future::Future, io::Write, sync::Arc, time::Duration};

use flate2::{Compression, write::GzEncoder};

use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
};

/// A request as the server read it.
#[derive(Clone, Debug)]
pub struct Request {
    pub method: String,
    /// Its path and query, as sent.
    pub target: String,
    /// Its headers, each name in lowercase.
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Request {
    pub fn path(&self) -> &str {
        self.target.split('?').next().unwrap_or_default()
    }

    /// A query parameter, decoded.
    pub fn query(&self, key: &str) -> Option<String> {
        let url = reqwest::Url::parse(&format!("http://x{}", self.target)).ok()?;
        url.query_pairs().find(|(k, _)| k == key).map(|(_, v)| v.into_owned())
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::from_slice(&self.body).unwrap_or_default()
    }

    /// A header's value, by its name in any case.
    pub fn header(&self, name: &str) -> Option<&str> {
        let name = name.to_ascii_lowercase();
        self.headers.iter().find(|(n, _)| *n == name).map(|(_, v)| v.as_str())
    }

    /// Whether it asked for a packed answer.
    pub fn gzip(&self) -> bool {
        self.header("accept-encoding")
            .is_some_and(|accepted| accepted.contains("gzip"))
    }
}

/// An answer: its status, its headers, its body, and how long to wait before it.
#[derive(Clone, Debug, Default)]
pub struct Answer {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    pub delay: Option<Duration>,
}

impl Answer {
    pub fn json(status: u16, body: impl Into<String>) -> Self {
        Self {
            status,
            headers: vec![("Content-Type".into(), "application/json".into())],
            body: body.into().into_bytes(),
            delay: None,
        }
    }

    pub fn status(status: u16) -> Self {
        Self {
            status,
            ..Self::default()
        }
    }

    pub fn header(mut self, name: &str, value: &str) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    pub fn after(mut self, delay: Duration) -> Self {
        self.delay = Some(delay);
        self
    }
}

/// Serves `handle` on 127.0.0.1 until the test ends: its address, like `http://127.0.0.1:41234`.
pub async fn serve<F, Fut>(handle: F) -> String
where
    F: Fn(Request) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Answer> + Send + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port on 127.0.0.1");
    let address = format!("http://{}", listener.local_addr().expect("its address"));
    let handle = Arc::new(handle);
    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            let handle = Arc::clone(&handle);
            tokio::spawn(async move {
                let Some(request) = read(&mut socket).await else { return };
                let gzip = request.gzip();
                let mut answer = handle(request).await;
                if let Some(delay) = answer.delay {
                    tokio::time::sleep(delay).await;
                }
                if gzip && !answer.body.is_empty() {
                    let mut packer = GzEncoder::new(Vec::new(), Compression::default());
                    packer.write_all(&answer.body).expect("packed");
                    answer.body = packer.finish().expect("packed");
                    answer.headers.push(("Content-Encoding".into(), "gzip".into()));
                }
                let mut head = format!(
                    "HTTP/1.1 {} X\r\nContent-Length: {}\r\nConnection: close\r\n",
                    answer.status,
                    answer.body.len()
                );
                for (name, value) in &answer.headers {
                    head.push_str(&format!("{name}: {value}\r\n"));
                }
                head.push_str("\r\n");
                let _ = socket.write_all(head.as_bytes()).await;
                let _ = socket.write_all(&answer.body).await;
                let _ = socket.shutdown().await;
            });
        }
    });
    address
}

async fn read(socket: &mut tokio::net::TcpStream) -> Option<Request> {
    let mut data = Vec::new();
    let mut chunk = [0u8; 8192];
    let end = loop {
        let n = socket.read(&mut chunk).await.ok()?;
        if n == 0 {
            return None;
        }
        data.extend_from_slice(&chunk[..n]);
        if let Some(at) = data.windows(4).position(|w| w == b"\r\n\r\n") {
            break at + 4;
        }
    };
    let head = String::from_utf8_lossy(&data[..end]).to_string();
    let mut lines = head.split("\r\n");
    let mut first = lines.next()?.split(' ');
    let method = first.next()?.to_owned();
    let target = first.next()?.to_owned();
    let headers: Vec<(String, String)> = lines
        .filter_map(|line| line.split_once(':'))
        .map(|(name, value)| (name.trim().to_ascii_lowercase(), value.trim().to_owned()))
        .collect();
    let length = headers
        .iter()
        .find(|(name, _)| name == "content-length")
        .and_then(|(_, value)| value.parse::<usize>().ok())
        .unwrap_or(0);
    let mut body = data[end..].to_vec();
    while body.len() < length {
        let n = socket.read(&mut chunk).await.ok()?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..n]);
    }
    Some(Request {
        method,
        target,
        headers,
        body,
    })
}

/// An address nothing answers on: a port bound, then let go.
pub async fn closed_address() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port on 127.0.0.1");
    let address = format!("http://{}", listener.local_addr().expect("its address"));
    drop(listener);
    address
}

/// A stub of Datacircle's API: a few of its answers and each failure, each request's path and query kept in `paths`.
pub async fn api(paths: Arc<std::sync::Mutex<Vec<String>>>) -> String {
    let tries = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    serve(move |request: Request| {
        let (paths, tries) = (Arc::clone(&paths), Arc::clone(&tries));
        async move {
            paths.lock().unwrap().push(request.target.clone());
            let api = request.query("api").unwrap_or_default();
            let query = request.query("query").unwrap_or_default();
            match request.path() {
                "/apis" => Answer::json(
                    200,
                    r#"[{"api":"Employee profile","slug":"linkedin-profile","plans":4,"sheetPage":"s","best":null},{"api":"Employee email","slug":"email-finder","plans":3,"providers":2,"best":{"provider":"A","plan":"P","score":70.5,"perThousand":1.5}}]"#,
                ),
                "/apis/email-finder/best" => Answer::json(
                    200,
                    r#"{"api":"Employee email","slug":"email-finder","sheetPage":"s","bestPage":null,"total":3,"plans":[{"provider":"A","rank":1,"score":70.5,"perThousand":1.5,"terms":"long","website":null}]}"#,
                ),
                "/plans" if ["Bright Data", "bright-data", "Email-finder", "employee email"].contains(&api.as_str()) => {
                    Answer::json(400, r#"{"error":"api must be one of: Employee email"}"#)
                }
                "/plans" if query.contains('-') => Answer::json(200, r#"{"total":0,"offset":0,"plans":[]}"#),
                "/plans" => Answer::json(
                    200,
                    r#"{"total":1,"offset":0,"plans":[{"provider":"Bright Data","rank":2,"pay":49.99,"page":"p"}]}"#,
                ),
                // As the API answers plans=best: each API's best plan alone, and how many it has there.
                "/providers/bright-data" if request.query("plans").as_deref() == Some("best") => Answer::json(
                    200,
                    r#"{"provider":"Bright Data","slug":"bright-data","website":null,"apis":[{"api":"Employee profile","slug":"linkedin-profile","rank":null,"planCount":1,"plans":[{"plan":"C"}]},{"api":"Employee email","slug":"email-finder","rank":4,"planCount":2,"plans":[{"plan":"A","rank":4,"score":60}]}]}"#,
                ),
                "/providers/bright-data" if request.query("plans").as_deref() == Some("none") => Answer::json(
                    200,
                    r#"{"provider":"Bright Data","slug":"bright-data","apis":[{"api":"Employee email","rank":4,"planCount":2}]}"#,
                ),
                // An API's entry with no plans key, as plans=none gives it.
                "/providers/bare" => Answer::json(
                    200,
                    r#"{"provider":"Bare","apis":[{"api":"Employee email","rank":2,"planCount":5}]}"#,
                ),
                "/providers/bright-data" => Answer::json(
                    200,
                    r#"{"provider":"Bright Data","slug":"bright-data","website":null,"apis":[{"api":"Employee profile","slug":"linkedin-profile","rank":null,"plans":[{"plan":"C"}]},{"api":"Employee email","slug":"email-finder","rank":4,"plans":[{"plan":"B","rank":9},{"plan":"A","rank":4,"score":60}]}]}"#,
                ),
                "/providers/down" => Answer::status(502),
                "/providers/html" => Answer::status(200).header("Content-Type", "text/html"),
                "/providers/slow" => Answer::json(200, "{}").after(Duration::from_secs(5)),
                "/providers/busy" => {
                    if tries.fetch_add(1, std::sync::atomic::Ordering::SeqCst) % 2 == 0 {
                        Answer::json(429, r#"{"error":"too many calls"}"#).header("Retry-After", "1")
                    } else {
                        Answer::json(200, r#"{"provider":"Busy","apis":[]}"#)
                    }
                }
                "/providers/full" => Answer::json(429, r#"{"error":"60 calls a minute at most"}"#).header("Retry-After", "1"),
                path if path.starts_with("/apis/") => Answer::json(404, r#"{"error":"no API has the slug nope"}"#),
                _ => Answer::json(404, r#"{"error":"no provider has the slug nope"}"#),
            }
        }
    })
    .await
}

/// A scripted Ollama: each POST of /api/chat answered with the next of `replies`, an assistant message as Ollama's
/// own JSON writes it, whole or streamed as the request asks; each request's body kept in `requests`. Its port.
pub async fn ollama(replies: Vec<serde_json::Value>, requests: Arc<std::sync::Mutex<Vec<serde_json::Value>>>) -> u16 {
    let replies = Arc::new(std::sync::Mutex::new(std::collections::VecDeque::from(replies)));
    let address = serve(move |request: Request| {
        let (replies, requests) = (Arc::clone(&replies), Arc::clone(&requests));
        async move {
            if request.method != "POST" || request.path() != "/api/chat" {
                return Answer::json(404, r#"{"error":"not found"}"#);
            }
            let body = request.json();
            let stream = body["stream"] == true;
            requests.lock().unwrap().push(body);
            let Some(message) = replies.lock().unwrap().pop_front() else {
                return Answer::json(500, r#"{"error":"no reply left"}"#);
            };
            let done = serde_json::json!({
                "model": "m", "created_at": "2026-11-28T00:00:00Z", "done": true, "done_reason": "stop",
                "total_duration": 1, "load_duration": 1, "prompt_eval_count": 1, "prompt_eval_duration": 1,
                "eval_count": 1, "eval_duration": 1,
            });
            if !stream {
                let mut whole = done;
                whole["message"] = message;
                return Answer::json(200, whole.to_string());
            }
            // As Ollama streams a reply: its text a word a line, its tool calls in a line of their own, then the
            // last line, done, with an empty message.
            let mut lines = Vec::new();
            let chunk = |content: &str, calls: &serde_json::Value| {
                serde_json::json!({
                    "model": "m", "created_at": "2026-11-28T00:00:00Z", "done": false,
                    "message": {"role": "assistant", "content": content, "tool_calls": calls},
                })
                .to_string()
            };
            for word in message["content"].as_str().unwrap_or_default().split_inclusive(' ') {
                lines.push(chunk(word, &serde_json::json!([])));
            }
            if message["tool_calls"].as_array().is_some_and(|calls| !calls.is_empty()) {
                lines.push(chunk("", &message["tool_calls"]));
            }
            let mut last = done;
            last["message"] = serde_json::json!({"role": "assistant", "content": ""});
            lines.push(last.to_string());
            let mut answer = Answer::json(200, lines.join("\n") + "\n");
            answer.headers = vec![("Content-Type".into(), "application/x-ndjson".into())];
            answer
        }
    })
    .await;
    address
        .rsplit(':')
        .next()
        .and_then(|port| port.parse().ok())
        .expect("its port")
}
