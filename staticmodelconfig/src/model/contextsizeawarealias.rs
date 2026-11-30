//! Alias ⇄ (model, context size) encoding.
//!
//! The alias is the only thing a client sends, so it also carries the context size the process
//! should be built with: `…-max` = 262144, `…-large` = 131072, `…-moderate` = 65536,
//! `…-small` = 32768, `…-tiny` = 16384, `…-min` = 8192, `…-<digits>` = that value.
//!
//! Parsing is deliberately permissive: if the part after the last `-` is neither a known hint nor
//! a number, the whole string is the model name (`…-iq4-xs` stays one name). Consequence: a name
//! that happens to end in a number (`…-fast-0`) parses as a custom context of 0, which llama.cpp
//! reads as "use the model's own context".
//!
//! This module only *decodes*. Whether a requested size is allowed is decided by
//! `LoadedProfile::ctx_for`: a request may ask for less than the agent's configured maximum, never
//! more.

use inference_backends::ContextSize;

const CTX_SIZE_HINT_T262144: &str = "max";
const CTX_SIZE_HINT_T131072: &str = "large";
const CTX_SIZE_HINT_T65536: &str = "moderate";
const CTX_SIZE_HINT_T32768: &str = "small";
const CTX_SIZE_HINT_T16384: &str = "tiny";
const CTX_SIZE_HINT_T8192: &str = "min";

pub struct ContextSizeAwareAlias(String, ContextSize);

impl ContextSizeAwareAlias {
    /// Parse a bare context-size **variant spelling** — the value a profile's `listed-variants`
    /// entry holds (`"max"`, `"large"`, `"131072"`, …).
    ///
    /// This is exactly the suffix half of a request id, so an entry that parses here is guaranteed
    /// to resolve at request time through the same [`TryFrom`] path a client takes. A profile does
    /// not have to know its own name to validate an entry, which is why the probe name `x` is
    /// used: only the part after the last `-` is inspected.
    ///
    /// Rejects (a) anything that is neither a known hint nor a number, and (b) a zero context size
    /// (`-0` decodes to `Custom(0)`, which llama.cpp reads as “use the model’s own context”, not a
    /// real variant).
    pub fn parse_variant(entry: &str) -> Result<ContextSize, String> {
        let decoded = ContextSizeAwareAlias::try_from(format!("x-{entry}"))?;
        if u64::from(&decoded.context_size()) == 0 {
            return Err(format!(
                "variant '{entry}' is not a positive context size (0 means the model's own context)"
            ));
        }
        Ok(decoded.context_size())
    }

    pub fn model(&self) -> String {
        self.0.clone()
    }
    pub fn context_size(&self) -> ContextSize {
        self.1
    }
    pub fn alias(&self) -> String {
        if let ContextSize::Custom(c) = self.context_size() {
            format!("{}-{c}", self.0)
        } else {
            let suffix = match self.context_size() {
                ContextSize::T262144 => CTX_SIZE_HINT_T262144,
                ContextSize::T131072 => CTX_SIZE_HINT_T131072,
                ContextSize::T65536 => CTX_SIZE_HINT_T65536,
                ContextSize::T32768 => CTX_SIZE_HINT_T32768,
                ContextSize::T16384 => CTX_SIZE_HINT_T16384,
                ContextSize::T8192 => CTX_SIZE_HINT_T8192,
                ContextSize::Custom(_) => unreachable!(
                    "this is handled in the then-branch of the surrounding conditional; we're in the else-branch"
                ),
            };
            format!("{}-{suffix}", self.0)
        }
    }
}

impl From<(String, ContextSize)> for ContextSizeAwareAlias {
    fn from(value: (String, ContextSize)) -> Self {
        Self(value.0, value.1)
    }
}

impl TryFrom<String> for ContextSizeAwareAlias {
    type Error = String;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        if let Some((alias, context_size_hint)) = value.rsplit_once("-") {
            let context_size = match context_size_hint {
                CTX_SIZE_HINT_T262144 => ContextSize::T262144,
                CTX_SIZE_HINT_T131072 => ContextSize::T131072,
                CTX_SIZE_HINT_T65536 => ContextSize::T65536,
                CTX_SIZE_HINT_T32768 => ContextSize::T32768,
                CTX_SIZE_HINT_T16384 => ContextSize::T16384,
                CTX_SIZE_HINT_T8192 => ContextSize::T8192,
                custom_value => {
                    let val = custom_value.parse::<u64>().map_err(|_| format!(
                        "value '{value}' contains invalid content-size-hint '{context_size_hint}'"
                    ))?;
                    ContextSize::Custom(val)
                }
            };
            Ok(ContextSizeAwareAlias(alias.into(), context_size))
        } else {
            Err(format!(
                "value '{value}' does not contain context-size-hint"
            ))
        }
    }
}
