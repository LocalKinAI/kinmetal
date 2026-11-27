use kinfer_core::{api, json};

#[test]
fn json_reads_what_requests_hold() {
    // escapes written as code points: one of the basic plane, one made of two halves
    let src = [r#"{"a": [1, -2.5e1, true, null], "s": "x\n\"y\" "#, "\\", "u4f60", "\\", "ud83d", "\\", "ude00", r#"", "o": {"k": false}}"#].concat();
    let v = json::parse(src.as_bytes()).unwrap();
    assert_eq!(v.get("a").unwrap().arr().unwrap()[1].num(), Some(-25.0));
    assert_eq!(v.get("s").unwrap().str(), Some("x\n\"y\" 你😀"));
    assert_eq!(v.get("o").unwrap().get("k").unwrap().bool(), Some(false));
    assert!(json::parse(b"{\"a\": 1,}").is_ok()); // a comma before the close is let through
    assert!(json::parse(b"{\"a\" 1}").is_err());
    assert_eq!(json::quoted("a\"b\\c\nd\u{1}"), "\"a\\\"b\\\\c\\nd\\u0001\"");
    // what is written can be read back
    let s = "tab\there, quote\" and 你好";
    assert_eq!(json::parse(json::quoted(s).as_bytes()).unwrap().str(), Some(s));
}

#[test]
fn asks_in_both_ways() {
    let a = api::ask("/api/chat", br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"options":{"temperature":0,"num_predict":5}}"#, "SYS").unwrap();
    assert_eq!(a.prompt, "<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n");
    assert!(a.stream && a.most == 5 && a.temperature == 0.0);
    let a = api::ask("/v1/chat/completions", br#"{"messages":[{"role":"system","content":"S"},{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}],"max_tokens":7}"#, "SYS").unwrap();
    assert_eq!(a.prompt, "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nab<|im_end|>\n<|im_start|>assistant\n");
    assert!(!a.stream && a.most == 7 && a.temperature == 0.8);
    assert!(api::ask("/api/chat", b"{}", "").is_err());
    assert!(api::ask("/nowhere", b"{}", "").is_err());
    // every answer is JSON a client can read
    let c = api::Cost { asked: 9, read: 3, read_s: 0.5, written: 2, written_s: 0.25, ended: true };
    for way in ["/api/chat", "/api/generate", "/v1/chat/completions"] {
        let a = api::ask(way, br#"{"prompt":"p","messages":[{"role":"user","content":"hi"}]}"#, "").unwrap();
        let whole = a.whole("m", "t", "say \"x\"\n", &c);
        assert!(json::parse(whole.trim().as_bytes()).is_ok(), "{whole}");
        let piece = a.piece("m", "t", "a\"b");
        assert!(json::parse(piece.trim().trim_start_matches("data: ").as_bytes()).is_ok(), "{piece}");
    }
    assert!(json::parse(api::tags("m", 5, "t").trim().as_bytes()).is_ok());
    assert!(json::parse(api::models("m").trim().as_bytes()).is_ok());
}

#[test]
fn dates() {
    assert_eq!(api::when(0), "1970-01-01T00:00:00Z");
    assert_eq!(api::when(951_782_400), "2000-02-29T00:00:00Z");
    assert_eq!(api::when(1_795_767_330), "2026-11-27T08:15:30Z");
}
