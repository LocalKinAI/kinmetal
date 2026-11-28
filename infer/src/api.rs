//! The requests kinfer answers, in the two ways clients speak them (Ollama's and OpenAI's): what is
//! asked read out of a request, and the answers written. No network here: bytes in, text out.
use crate::json::{self, quoted, Value};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Way {
    /// POST /api/chat
    OllamaChat,
    /// POST /api/generate
    OllamaGenerate,
    /// POST /v1/chat/completions
    OpenAi,
}

#[derive(Debug)]
pub struct Ask {
    pub way: Way,
    /// the text the model is to continue
    pub prompt: String,
    /// the answer as it is written, piece by piece, or all at the end
    pub stream: bool,
    /// tokens at most
    pub most: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: Option<u64>,
}

/// What a reply cost, for the answers that say so.
pub struct Cost {
    /// tokens in what was asked
    pub asked: usize,
    /// of them read now (the rest was in mind from the request before)
    pub read: usize,
    pub read_s: f64,
    pub written: usize,
    pub written_s: f64,
    pub ended: bool,
}

/// A message's text: a string, or (OpenAI) a list of parts of which the text ones count.
fn text(v: &Value) -> String {
    match v {
        Value::Str(s) => s.clone(),
        Value::Arr(parts) => parts.iter().filter_map(|p| p.get("text").and_then(|t| t.str())).collect::<Vec<_>>().join(""),
        _ => String::new(),
    }
}

/// The request at `path` with `body`, as something to ask the model. `system`: what the model is told
/// when the conversation does not begin by telling it something.
pub fn ask(path: &str, body: &[u8], system: &str) -> Result<Ask, String> {
    let way = match path {
        "/api/chat" => Way::OllamaChat,
        "/api/generate" => Way::OllamaGenerate,
        "/v1/chat/completions" => Way::OpenAi,
        _ => return Err("no such place".to_string()),
    };
    let v = json::parse(body).map_err(|e| e.to_string())?;
    let opts = v.get("options");
    let num = |ollama: &str, openai: &[&str]| -> Option<f64> {
        if way == Way::OpenAi {
            openai.iter().find_map(|k| v.get(k).and_then(|x| x.num()))
        } else {
            opts.and_then(|o| o.get(ollama)).and_then(|x| x.num())
        }
    };
    let mut turns: Vec<(String, String)> = Vec::new();
    if way == Way::OllamaGenerate {
        if let Some(s) = v.get("system").and_then(|s| s.str()) {
            turns.push(("system".to_string(), s.to_string()));
        }
        turns.push(("user".to_string(), v.get("prompt").and_then(|p| p.str()).ok_or("no prompt")?.to_string()));
    } else {
        for m in v.get("messages").and_then(|m| m.arr()).ok_or("no messages")? {
            let role = match m.get("role").and_then(|r| r.str()) {
                Some("system") | Some("developer") => "system",
                Some("assistant") => "assistant",
                _ => "user",
            };
            turns.push((role.to_string(), m.get("content").map(text).unwrap_or_default()));
        }
    }
    if turns.is_empty() {
        return Err("nothing was said".to_string());
    }
    let mut prompt = String::new();
    // (an empty `system`: the model's template puts nothing of its own there)
    if turns[0].0 != "system" && !system.is_empty() {
        prompt.push_str(&format!("<|im_start|>system\n{}<|im_end|>\n", system));
    }
    for (role, t) in &turns {
        prompt.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", role, t));
    }
    prompt.push_str("<|im_start|>assistant\n");
    let most = num("num_predict", &["max_completion_tokens", "max_tokens"]).filter(|n| *n >= 1.0).map(|n| n as usize).unwrap_or(usize::MAX);
    Ok(Ask {
        way,
        prompt,
        stream: v.get("stream").and_then(|s| s.bool()).unwrap_or(way != Way::OpenAi),
        most,
        temperature: num("temperature", &["temperature"]).unwrap_or(0.8) as f32,
        top_p: num("top_p", &["top_p"]).unwrap_or(0.9) as f32,
        seed: num("seed", &["seed"]).map(|s| s as u64),
    })
}

impl Ask {
    pub fn content_type(&self) -> &'static str {
        match (self.way, self.stream) {
            (Way::OpenAi, true) => "text/event-stream",
            (_, true) => "application/x-ndjson",
            _ => "application/json",
        }
    }

    /// A piece of the answer, as one element of the stream.
    pub fn piece(&self, model: &str, when: &str, text: &str) -> String {
        match self.way {
            Way::OllamaChat => format!("{{\"model\":{},\"created_at\":{},\"message\":{{\"role\":\"assistant\",\"content\":{}}},\"done\":false}}\n", quoted(model), quoted(when), quoted(text)),
            Way::OllamaGenerate => format!("{{\"model\":{},\"created_at\":{},\"response\":{},\"done\":false}}\n", quoted(model), quoted(when), quoted(text)),
            Way::OpenAi => format!(
                "data: {{\"id\":\"chatcmpl-bare\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
                quoted(model),
                quoted(text)
            ),
        }
    }

    /// The counts and times at the end of an answer in Ollama's dialect.
    pub fn numbers(c: &Cost) -> String {
        let ns = |s: f64| (s * 1e9) as u64;
        format!(
            "\"done\":true,\"done_reason\":\"{}\",\"total_duration\":{},\"load_duration\":0,\"prompt_eval_count\":{},\"prompt_eval_cached\":{},\"prompt_eval_duration\":{},\"eval_count\":{},\"eval_duration\":{}",
            if c.ended { "stop" } else { "length" },
            ns(c.read_s + c.written_s),
            c.asked,
            c.asked - c.read.min(c.asked),
            ns(c.read_s),
            c.written,
            ns(c.written_s)
        )
    }

    /// What ends the stream.
    pub fn last(&self, model: &str, when: &str, c: &Cost) -> String {
        match self.way {
            Way::OllamaChat => format!("{{\"model\":{},\"created_at\":{},\"message\":{{\"role\":\"assistant\",\"content\":\"\"}},{}}}\n", quoted(model), quoted(when), Self::numbers(c)),
            Way::OllamaGenerate => format!("{{\"model\":{},\"created_at\":{},\"response\":\"\",{}}}\n", quoted(model), quoted(when), Self::numbers(c)),
            Way::OpenAi => format!(
                "data: {{\"id\":\"chatcmpl-bare\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{}\"}}]}}\n\ndata: [DONE]\n\n",
                quoted(model),
                if c.ended { "stop" } else { "length" }
            ),
        }
    }

    /// The whole answer at once.
    pub fn whole(&self, model: &str, when: &str, text: &str, c: &Cost) -> String {
        match self.way {
            Way::OllamaChat => format!("{{\"model\":{},\"created_at\":{},\"message\":{{\"role\":\"assistant\",\"content\":{}}},{}}}\n", quoted(model), quoted(when), quoted(text), Self::numbers(c)),
            Way::OllamaGenerate => format!("{{\"model\":{},\"created_at\":{},\"response\":{},{}}}\n", quoted(model), quoted(when), quoted(text), Self::numbers(c)),
            Way::OpenAi => format!(
                "{{\"id\":\"chatcmpl-bare\",\"object\":\"chat.completion\",\"created\":0,\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}}},\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}\n",
                quoted(model),
                quoted(text),
                if c.ended { "stop" } else { "length" },
                c.asked,
                c.written,
                c.asked + c.written
            ),
        }
    }
}

/// GET /api/tags
pub fn tags(model: &str, bytes: u64, when: &str) -> String {
    format!(
        "{{\"models\":[{{\"name\":{m},\"model\":{m},\"modified_at\":{w},\"size\":{bytes},\"digest\":\"\",\"details\":{{\"format\":\"gguf\",\"family\":\"llama\",\"parameter_size\":\"\",\"quantization_level\":\"Q8_0\"}}}}]}}\n",
        m = quoted(model),
        w = quoted(when)
    )
}

/// GET /v1/models
pub fn models(model: &str) -> String {
    format!("{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":0,\"owned_by\":\"kinfer-bare\"}}]}}\n", quoted(model))
}

/// Seconds since 1970 as 2026-11-27T08:15:30Z.
pub fn when(epoch: u64) -> String {
    let (days, rest) = (epoch / 86400, epoch % 86400);
    // days to a date (Howard Hinnant's civil_from_days)
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!("{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z", y, m, d, rest / 3600, rest % 3600 / 60, rest % 60)
}
