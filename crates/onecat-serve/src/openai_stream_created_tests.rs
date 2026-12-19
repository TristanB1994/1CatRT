// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Regression tests for SSE per-chunk `created` timestamps (#1948).
// Split from openai_stream_tests.rs to respect the 800-LOC cap.

use super::*;
use crate::parsers::ParserFamily;
#[test]
fn test_chat_sse_driver_created_timestamps_advance_per_chunk() {
    // Regression test for issue #1948: `created` must not be frozen at request
    // start. The first chunk carries the request-start timestamp; every later
    // chunk is stamped at emission time. Here we anchor the request-start
    // timestamp 100s in the past — a frozen driver would keep emitting the
    // stale value forever.
    let parser = OutputStreamParser::new(ParserFamily::Qwen, false, false, false);
    let mut driver = ChatSseDriver::new(
        "chatcmpl-tsp".to_string(),
        "qwen4".to_string(),
        unix_now().saturating_sub(100),
        true,
        4,
        parser,
    );

    let mut payloads = Vec::new();
    for (txt, ct) in [("Hel", 1), ("lo ", 2), ("wor", 3)] {
        payloads.extend(driver.push_token(txt, None, 4, ct));
    }
    payloads.extend(driver.push_token("ld", Some(FinishReason::Stop), 4, 4));

    let chunks: Vec<Value> = payloads
        .iter()
        .map(|p| serde_json::from_str::<Value>(p).unwrap())
        .collect();
    assert!(
        chunks.len() >= 4,
        "expected >=4 chunks, got {}",
        chunks.len()
    );

    let first = chunks[0]["created"].as_u64().unwrap();
    let last = chunks[chunks.len() - 1]["created"].as_u64().unwrap();
    assert_eq!(
        first,
        unix_now().saturating_sub(100),
        "first chunk must carry the request-start created"
    );
    assert!(
        last >= unix_now().saturating_sub(100),
        "last chunk timestamp must be fresh"
    );
    // With a 100s-stale anchor, a per-chunk stamp must beat the stale anchor by
    // a wide margin — this is the property that #1948 broke.
    assert!(
        last > first + 50,
        "per-chunk created must advance (first={first}, last={last})"
    );
}
