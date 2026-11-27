//! Functions a model may ask to have run ("tools"), for the family that writes its asking as
//!   <tool_call>\n<function=name>\n<parameter=key>\nvalue\n</parameter>\n</function>\n</tool_call>
//! Done the way kinfer itself does it for this family (internal/tools and internal/chat `fold` there), so that a
//! conversation with functions is the same text here as there: the functions are told at the end of the
//! system line, an earlier asking is written back as the model wrote it, and a function's result is a user's
//! turn inside <tool_response>. What kinfer has and this has not: a grammar holding the reply to that form.
use kinfer_core::json::{self, Value};

/// A string as Go's encoding/json writes it (which is what kinfer puts in the prompt): the usual escapes, and
/// <, > and & as <, > and &.
fn quote(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn number(n: f64, out: &mut String) {
    if n.is_finite() && n.fract() == 0.0 && n.abs() < 1e15 {
        out.push_str(&format!("{}", n as i64));
    } else {
        out.push_str(&format!("{}", n));
    }
}

/// A value as JSON with nothing between its parts, an object's fields in the order they came.
pub fn write(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Num(n) => number(*n, out),
        Value::Str(s) => quote(s, out),
        Value::Arr(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write(x, out);
            }
            out.push(']');
        }
        Value::Obj(o) => {
            out.push('{');
            for (i, (k, x)) in o.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                quote(k, out);
                out.push(':');
                write(x, out);
            }
            out.push('}');
        }
    }
}

pub fn written(v: &Value) -> String {
    let mut s = String::new();
    write(v, &mut s);
    s
}

/// A message's text: a string, or a list of parts of which the text ones count.
fn text(v: Option<&Value>) -> String {
    match v {
        Some(Value::Str(s)) => s.clone(),
        Some(Value::Arr(parts)) => parts.iter().filter_map(|p| p.get("text").and_then(|t| t.str())).collect::<Vec<_>>().join(""),
        _ => String::new(),
    }
}

/// The function inside a tool or a call (both dialects nest it; a bare one is taken as it is).
fn function(t: &Value) -> &Value {
    t.get("function").unwrap_or(t)
}

/// What is put at the end of the system line when a request declares functions.
pub fn declare(tools: &[Value]) -> String {
    if tools.is_empty() {
        return String::new();
    }
    let mut b = String::from("\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>");
    for t in tools {
        let f = function(t);
        b.push_str("\n{\"type\":");
        quote(t.get("type").and_then(|x| x.str()).unwrap_or(""), &mut b);
        b.push_str(",\"function\":{\"name\":");
        quote(f.get("name").and_then(|x| x.str()).unwrap_or(""), &mut b);
        if let Some(d) = f.get("description").and_then(|x| x.str()).filter(|d| !d.is_empty()) {
            b.push_str(",\"description\":");
            quote(d, &mut b);
        }
        if let Some(p) = f.get("parameters").filter(|p| **p != Value::Null) {
            b.push_str(",\"parameters\":");
            write(p, &mut b);
        }
        b.push_str("}}");
    }
    b.push_str("\n</tools>");
    b.push_str("\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n");
    b.push_str("<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n");
    b.push_str("<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\n");
    b.push_str("multiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n");
    b.push_str("- Function calls MUST follow the specified format: an inner <function=...></function> block ");
    b.push_str("must be nested within <tool_call></tool_call> XML tags\n");
    b.push_str("- Required parameters MUST be specified\n");
    b.push_str("- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n");
    b.push_str("- If there is no function call available, answer the question like normal with your current knowledge ");
    b.push_str("and do not tell the user about function calls\n</IMPORTANT>");
    b
}

/// A call's arguments as an object: Ollama's dialect sends an earlier turn's back as an object, OpenAI's as a
/// string holding one.
fn arguments(call: &Value) -> Vec<(String, Value)> {
    match function(call).get("arguments") {
        Some(Value::Obj(o)) => o.clone(),
        Some(Value::Str(s)) => match json::parse(s.as_bytes()) {
            Ok(Value::Obj(o)) => o,
            _ => Vec::new(),
        },
        _ => Vec::new(),
    }
}

/// An earlier turn's askings as the text the model wrote them in.
fn render_calls(calls: &[Value]) -> String {
    let mut b = String::new();
    for c in calls {
        b.push_str(&format!("\n<tool_call>\n<function={}>\n", function(c).get("name").and_then(|x| x.str()).unwrap_or("")));
        for (k, v) in arguments(c) {
            let shown = match &v {
                Value::Str(s) => s.clone(),
                other => written(other),
            };
            b.push_str(&format!("<parameter={k}>\n{shown}\n</parameter>\n"));
        }
        b.push_str("</function>\n</tool_call>");
    }
    b
}

/// The conversation of a request as the text the model is to continue: the family's turns (ChatML), every turn
/// of the model's own with an empty thinking before it (thinking is off), the functions told at the end of the
/// system line (one is added if the conversation has none), a function's result as a user's turn.
pub fn prompt(messages: &[Value], tools: &[Value]) -> Result<String, String> {
    if messages.is_empty() {
        return Err("nothing was said".into());
    }
    let mut decl = declare(tools);
    let mut turns: Vec<(String, String)> = Vec::new();
    let first = messages[0].get("role").and_then(|r| r.str()).unwrap_or("user");
    if !decl.is_empty() && first != "system" && first != "developer" {
        turns.push(("system".into(), decl.trim_start_matches('\n').to_string()));
        decl.clear();
    }
    for m in messages {
        let role = match m.get("role").and_then(|r| r.str()) {
            Some("system") | Some("developer") => "system",
            Some("assistant") => "assistant",
            Some("tool") => "tool",
            _ => "user",
        };
        let mut content = text(m.get("content"));
        match role {
            "system" if !decl.is_empty() => {
                content.push_str(&decl);
                decl.clear();
            }
            "assistant" => {
                if let Some(calls) = m.get("tool_calls").and_then(|c| c.arr()) {
                    content.push_str(&render_calls(calls));
                }
            }
            "tool" => content = format!("<tool_response>\n{content}\n</tool_response>"),
            _ => {}
        }
        turns.push((if role == "tool" { "user" } else { role }.to_string(), content));
    }
    let mut p = String::new();
    for (role, content) in &turns {
        let think = if role == "assistant" { "<think>\n\n</think>\n\n" } else { "" };
        p.push_str(&format!("<|im_start|>{role}\n{think}{}<|im_end|>\n", content.trim()));
    }
    p.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
    Ok(p)
}

/// A parameter's text as the JSON kind it looks like (a number stays a number), else a string.
fn value(s: &str) -> Value {
    match s {
        "true" => return Value::Bool(true),
        "false" => return Value::Bool(false),
        "null" => return Value::Null,
        _ => {}
    }
    if s.starts_with(['{', '[', '-']) || s.starts_with(|c: char| c.is_ascii_digit()) {
        if let Ok(v) = json::parse(s.as_bytes()) {
            return v;
        }
    }
    Value::Str(s.to_string())
}

pub struct Call {
    pub name: String,
    pub arguments: Vec<(String, Value)>,
}

fn parse_call(body: &str) -> Option<Call> {
    let rest = &body[body.find("<function=")? + "<function=".len()..];
    let end = rest.find('>')?;
    let name = rest[..end].trim().to_string();
    if name.is_empty() {
        return None;
    }
    let mut rest = &rest[end + 1..];
    let mut arguments = Vec::new();
    while let Some(a) = rest.find("<parameter=") {
        rest = &rest[a + "<parameter=".len()..];
        let Some(b) = rest.find('>') else { break };
        let key = rest[..b].trim().to_string();
        rest = &rest[b + 1..];
        let Some(c) = rest.find("</parameter>") else { break };
        let v = value(rest[..c].trim());
        match arguments.iter_mut().find(|(k, _): &&mut (String, Value)| *k == key) {
            Some(slot) => slot.1 = v,
            None => arguments.push((key, v)),
        }
        rest = &rest[c + "</parameter>".len()..];
    }
    Some(Call { name, arguments })
}

/// A reply split into what the model said and the functions it asked for. What is between the tags and cannot
/// be read as an asking is left in what it said (a reply cut off in the middle of one is to be seen, not lost).
/// A parameter its function declares a boolean, written True or False as Python prints them, is made one.
pub fn parse(reply: &str, tools: &[Value]) -> (String, Vec<Call>) {
    let (open, close) = ("<tool_call>", "</tool_call>");
    if !reply.contains(open) {
        return (reply.to_string(), Vec::new());
    }
    let (mut said, mut calls, mut rest) = (String::new(), Vec::new(), reply);
    loop {
        let Some(i) = rest.find(open) else {
            said.push_str(rest);
            break;
        };
        let Some(j) = rest[i..].find(close).map(|j| j + i) else {
            said.push_str(rest);
            break;
        };
        said.push_str(&rest[..i]);
        match parse_call(rest[i + open.len()..j].trim()) {
            Some(c) => calls.push(c),
            None => said.push_str(&rest[i..j + close.len()]),
        }
        rest = &rest[j + close.len()..];
    }
    for c in calls.iter_mut() {
        let Some(t) = tools.iter().find(|t| function(t).get("name").and_then(|n| n.str()) == Some(c.name.as_str())) else { continue };
        let props = function(t).get("parameters").and_then(|p| p.get("properties"));
        for (k, v) in c.arguments.iter_mut() {
            let boolean = props.and_then(|p| p.get(k)).and_then(|s| s.get("type")).and_then(|t| t.str()) == Some("boolean");
            if let (true, Value::Str(s)) = (boolean, &*v) {
                match s.trim().to_lowercase().as_str() {
                    "true" => *v = Value::Bool(true),
                    "false" => *v = Value::Bool(false),
                    _ => {}
                }
            }
        }
    }
    (said.trim().to_string(), calls)
}

/// The askings as Ollama's dialect answers them (arguments an object), or OpenAI's (arguments a string holding
/// one, each asking with a name of its own and its place).
pub fn calls_json(calls: &[Call], openai: bool, streamed: bool) -> String {
    let mut b = String::from("[");
    for (i, c) in calls.iter().enumerate() {
        if i > 0 {
            b.push(',');
        }
        let args = written(&Value::Obj(c.arguments.clone()));
        if openai {
            if streamed {
                b.push_str(&format!("{{\"index\":{i},"));
            } else {
                b.push('{');
            }
            b.push_str(&format!("\"id\":\"call_{:08x}\",\"type\":\"function\",\"function\":{{\"name\":", i + 1));
            quote(&c.name, &mut b);
            b.push_str(",\"arguments\":");
            quote(&args, &mut b);
            b.push_str("}}");
        } else {
            b.push_str("{\"function\":{\"name\":");
            quote(&c.name, &mut b);
            b.push_str(&format!(",\"arguments\":{args}}}}}"));
        }
    }
    b.push(']');
    b
}
