use crate::stablediffusioncpp::{
    StableDiffusionJob,
    stablediffusionjob::{
        FlashAttentionMode, SamplingMethod, Scheduler, TextEncoder, VisionEncoder,
    },
};

impl StableDiffusionJob {
    pub fn qwen_image_21_job() -> Self {
        Self {
            //path_to_model: "/model_data/huggingface/KasugaiSakura/Qwen-Image-2.1-Uncensored-Abenzerps-GGUF/qwen-image-2.1-UC-Q8_0.gguf".into(),
            path_to_model: "/model_data/huggingface/KasugaiSakura/Qwen-Image-2.1-Uncensored-Abenzerps-GGUF/qwen-image-2.1-UC-Q4_K_M.gguf".into(),
            path_to_vae: "/model_data/huggingface/Comfy-Org/Qwen-Image-2.1/vae/qwen_image_2.1_vae_bf16.safetensors".into(),
            text_encoder: TextEncoder::llm("/model_data/huggingface/HauhauCS/Qwen3VL-8B-Uncensored-HauhauCS-Aggressive/Qwen3VL-8B-Uncensored-HauhauCS-Aggressive-BF16.gguf"),
            vision_encoder: VisionEncoder::llm_vision("/model_data/huggingface/HauhauCS/Qwen3VL-8B-Uncensored-HauhauCS-Aggressive/Qwen3VL-8B-Uncensored-HauhauCS-Aggressive-mmproj-f16.gguf"),
            cfg_scale: 1.0,
            guidance: 1.0,
            scheduler: Scheduler::Simple,
            sampling_method: SamplingMethod::Euler,
            offload_to_cpu: false,
            flash_attention_mode: FlashAttentionMode::Full,
            //flash_attention_mode: FlashAttentionMode::DiffusionOnly,
            //backend_routing: BackendRouting::default().te(BackendMode::Cpu).vae(BackendMode::Cpu),
            steps: 25,
            width: 1024,
            height: 1024,
            prompt: "A Logo in white on black background saying 'Qwen Image 2.1' in capitals using a classic computer terminal font. Text is centered horizontally and vertically".into(),
            ..Default::default()
        }
    }
}
