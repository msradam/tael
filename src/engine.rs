use std::num::NonZeroU32;
use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{AddBos, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::{send_logs_to_tracing, LogOptions};

use crate::prompt;

const SEED: u32 = 42;

pub struct EngineConfig {
    pub model_path: PathBuf,
    pub n_ctx: u32,
    pub max_tokens: i32,
    pub temperature: f32,
}

pub struct Engine {
    backend: LlamaBackend,
    model: LlamaModel,
    n_ctx: u32,
    max_tokens: i32,
    temperature: f32,
}

impl Engine {
    pub fn load(cfg: &EngineConfig) -> Result<Self> {
        send_logs_to_tracing(LogOptions::default().with_logs_enabled(false));

        let backend = LlamaBackend::init().context("failed to initialize llama backend")?;

        let model_params = LlamaModelParams::default();
        #[cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]
        let model_params = model_params.with_n_gpu_layers(999);

        let model = LlamaModel::load_from_file(&backend, &cfg.model_path, &model_params)
            .with_context(|| format!("failed to load model from {}", cfg.model_path.display()))?;

        Ok(Self {
            backend,
            model,
            n_ctx: cfg.n_ctx,
            max_tokens: cfg.max_tokens,
            temperature: cfg.temperature,
        })
    }

    pub fn generate(&self, request: &str) -> Result<String> {
        let prompt_text = prompt::build_prompt(request);
        let tokens = self
            .model
            .str_to_token(&prompt_text, AddBos::Never)
            .context("failed to tokenize prompt")?;

        let n_ctx = NonZeroU32::new(self.n_ctx).context("context size must be non-zero")?;
        let ctx_params = LlamaContextParams::default().with_n_ctx(Some(n_ctx));
        let mut ctx = self
            .model
            .new_context(&self.backend, ctx_params)
            .context("failed to create llama context")?;

        let n_ctx = ctx.n_ctx() as i32;
        if tokens.len() as i32 >= n_ctx {
            bail!("prompt is longer than the context window ({n_ctx} tokens)");
        }

        let batch_size = tokens.len().max(512);
        let mut batch = LlamaBatch::new(batch_size, 1);
        let last = tokens.len() as i32 - 1;
        for (i, token) in (0i32..).zip(tokens.iter().copied()) {
            batch.add(token, i, &[0], i == last)?;
        }
        ctx.decode(&mut batch).context("failed to decode prompt")?;

        let mut sampler = self.sampler();
        let mut decoder = encoding_rs::UTF_8.new_decoder();
        let mut out = String::new();
        let mut n_cur = batch.n_tokens();
        let mut produced = 0;

        while produced < self.max_tokens && n_cur < n_ctx {
            let token = sampler.sample(&ctx, batch.n_tokens() - 1);
            sampler.accept(token);

            if self.model.is_eog_token(token) {
                break;
            }

            let piece = self.model.token_to_piece(token, &mut decoder, true, None)?;
            out.push_str(&piece);
            if !out.trim().is_empty() && out.contains('\n') {
                break;
            }

            batch.clear();
            batch.add(token, n_cur, &[0], true)?;
            n_cur += 1;
            produced += 1;
            ctx.decode(&mut batch).context("failed to decode token")?;
        }

        Ok(out)
    }

    fn sampler(&self) -> LlamaSampler {
        if self.temperature <= 0.0 {
            LlamaSampler::greedy()
        } else {
            LlamaSampler::chain_simple([
                LlamaSampler::top_k(40),
                LlamaSampler::top_p(0.95, 1),
                LlamaSampler::temp(self.temperature),
                LlamaSampler::dist(SEED),
            ])
        }
    }
}
