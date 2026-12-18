// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc. & contributors

//! Persistent keep-alive HTTP client for `POST /v1beta/decisions`.

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde_json::Value;
use thiserror::Error;

use crate::types::{DecisionRequest, DecisionResponse};
use crate::DecisionConfig;

#[derive(Debug, Error)]
pub enum DecisionError {
    #[error("GEMINI_API_KEY is not set; configure it before calling Decision 2 tools")]
    MissingApiKey,
    #[error("invalid Decision 2 request: {0}")]
    InvalidRequest(String),
    #[error("Decision 2 safety/content block ({code}): {message}")]
    SafetyBlocked { code: String, message: String },
    #[error("Decision 2 API HTTP {status}: {message}")]
    HttpError { status: u16, message: String },
    #[error("Decision 2 transport error: {0}")]
    Transport(String),
    #[error("Decision 2 response parse error: {0}")]
    Parse(String),
}

#[async_trait]
pub trait DecisionClient: Send + Sync {
    async fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse, DecisionError>;
}

/// Real Gemini Decisions API client backed by a pooled keep-alive `ureq::Agent`
/// (rustls TLS, zero OpenSSL dependency, connection reuse across steps).
#[derive(Clone)]
pub struct GeminiDecisionClient {
    config: DecisionConfig,
    agent: Arc<ureq::Agent>,
}

impl GeminiDecisionClient {
    pub fn new(config: DecisionConfig) -> Self {
        let ureq_cfg = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_millis(config.timeout_ms)))
            .http_status_as_error(false)
            .build();
        Self {
            config,
            agent: Arc::new(ureq::Agent::new_with_config(ureq_cfg)),
        }
    }

    pub fn from_env() -> Result<Self, DecisionError> {
        Ok(Self::new(DecisionConfig::from_env()?))
    }

    pub fn config(&self) -> &DecisionConfig {
        &self.config
    }
}

#[async_trait]
impl DecisionClient for GeminiDecisionClient {
    async fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse, DecisionError> {
        let url = self.config.decisions_endpoint();
        let api_key = self.config.api_key.clone();
        let agent = Arc::clone(&self.agent);
        let body = serde_json::to_value(req)
            .map_err(|e| DecisionError::InvalidRequest(format!("serialize request: {e}")))?;

        tokio::task::spawn_blocking(move || {
            let mut resp = agent
                .post(&url)
                .header("x-goog-api-key", &api_key)
                .header("content-type", "application/json")
                .send_json(&body)
                .map_err(|e| DecisionError::Transport(e.to_string()))?;

            let status = resp.status().as_u16();
            let raw = resp
                .body_mut()
                .read_to_string()
                .map_err(|e| DecisionError::Transport(format!("read response body: {e}")))?;

            if !(200..300).contains(&status) {
                return Err(parse_error_response(status, &raw));
            }

            serde_json::from_str::<DecisionResponse>(&raw)
                .map_err(|e| DecisionError::Parse(format!("{e}; body={raw}")))
        })
        .await
        .map_err(|e| DecisionError::Transport(format!("blocking worker join error: {e}")))?
    }
}

fn parse_error_response(status: u16, raw: &str) -> DecisionError {
    if let Ok(json) = serde_json::from_str::<Value>(raw) {
        let err = json.get("error").unwrap_or(&json);
        let code = err
            .get("code")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let message = err
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or(raw)
            .to_owned();
        if matches!(
            code.as_str(),
            "safety" | "prohibited_content" | "blocklist" | "image_safety" | "content_blocked"
        ) {
            return DecisionError::SafetyBlocked { code, message };
        }
        return DecisionError::HttpError { status, message };
    }
    DecisionError::HttpError {
        status,
        message: raw.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{DecisionAnswer, DecisionInputBlock, DecisionQuestion};
    use std::collections::BTreeMap;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    #[tokio::test]
    async fn posts_valid_v1beta_decisions_payload_and_parses_response() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut raw = Vec::new();
            let mut chunk = [0u8; 4096];
            loop {
                let n = stream.read(&mut chunk).unwrap();
                if n == 0 {
                    break;
                }
                raw.extend_from_slice(&chunk[..n]);
                if let Some(hdr_end) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                    let headers = String::from_utf8_lossy(&raw[..hdr_end]);
                    let content_len = headers
                        .lines()
                        .find_map(|line| {
                            let (k, v) = line.split_once(':')?;
                            k.eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse::<usize>().ok())
                                .flatten()
                        })
                        .unwrap_or(0);
                    if raw.len() >= hdr_end + 4 + content_len {
                        break;
                    }
                }
            }
            let req_str = String::from_utf8_lossy(&raw).to_string();
            assert!(req_str.starts_with("POST /v1beta/decisions HTTP/1.1"));
            assert!(req_str
                .to_ascii_lowercase()
                .contains("x-goog-api-key: test-key-123"));
            assert!(req_str.contains("\"gemini-decision-2\""));

            let body = serde_json::json!({
                "answers": {
                    "target": {
                        "type": "choice",
                        "choice": "e001",
                        "probabilities": {"e000": 0.04, "e001": 0.96},
                        "confidence": 0.96
                    }
                },
                "usage": {
                    "total_input_tokens": 420,
                    "total_output_tokens": 0,
                    "total_tokens": 420
                }
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(resp.as_bytes()).unwrap();
        });

        let client = GeminiDecisionClient::new(DecisionConfig {
            api_key: "test-key-123".into(),
            model: "gemini-decision-2".into(),
            base_url: format!("http://{addr}"),
            timeout_ms: 5_000,
        });

        let mut criteria = BTreeMap::new();
        criteria.insert("e000".into(), "".into());
        criteria.insert("e001".into(), "".into());
        let mut questions = BTreeMap::new();
        questions.insert(
            "target".into(),
            DecisionQuestion::Choice {
                instructions: "Pick the Save button.".into(),
                criteria,
            },
        );
        let req = DecisionRequest {
            model: "gemini-decision-2".into(),
            input: vec![DecisionInputBlock::Text {
                text: "[e000] button \"Cancel\"\n[e001] button \"Save\"".into(),
            }],
            questions,
        };

        let res = client.decide(&req).await.unwrap();
        server.join().unwrap();
        assert_eq!(res.usage.total_input_tokens, 420);
        assert_eq!(res.usage.total_output_tokens, 0);
        match res.answers.get("target") {
            Some(DecisionAnswer::Choice {
                choice, confidence, ..
            }) => {
                assert_eq!(choice, "e001");
                assert!((*confidence - 0.96).abs() < 1e-6);
            }
            other => panic!("unexpected answer: {other:?}"),
        }
    }
}
