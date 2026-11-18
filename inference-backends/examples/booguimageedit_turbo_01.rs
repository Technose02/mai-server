use inference_backends::stablediffusioncpp::{
    StableDiffusionCppConfig, StableDiffusionEvent, StableDiffusionJob,
};
use tracing::level_filters::LevelFilter;

const VALID_PATH_TO_EXECUTABLE: &str =
    "/data0/inference/stable-diffusion.cpp/build-rocm/bin/sd-cli";
//const VALID_PATH_TO_EXECUTABLE: &str = "/data0/inference/stable-diffusion.cpp/build-vulkan/bin/sd-cli";

const GENERATED_IMAGE_FILE: &str = "booguimageedit_turbo_01_generated.png";
const EDITED_IMAGE_FILE: &str = "booguimageedit_turbo_01_edited.png";
const ULI_REFERENCE_FILE: &str = "uli_ref_a.png";

const INPUT_PATH: &str = "inference-backends/examples/in/";
const OUTPUT_PATH: &str = "inference-backends/examples/out/";

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_max_level(LevelFilter::INFO)
        .init();

    let mut sdcfg =
        StableDiffusionCppConfig::init_with_temp_dir(VALID_PATH_TO_EXECUTABLE, "/tmp").unwrap();

    let uli_reference_image = std::fs::read(format!("{INPUT_PATH}/{ULI_REFERENCE_FILE}"))
        .expect("failed to read uli-reference-image");

    let mut generated_image_data =
        std::fs::read(format!("{INPUT_PATH}/{GENERATED_IMAGE_FILE}")).unwrap_or_default();
    if generated_image_data.is_empty() {
        // 1) generate image of an owl
        let generation_job = StableDiffusionJob::boogu_image_turbo_job()
        .with_width(1024)
        .with_height(1024)
        .with_prompt(
            r#"
high quality photo of a boreal owl sitting on a table inside a stylish coffee shop holding a mug of cappuchino with just its wings.
"#,
        );

        let (mut event_receiver, _job_idle) = sdcfg
            .run(&generation_job)
            .expect("failed to run generation job");

        while let Some(event) = event_receiver.recv().await {
            match event {
                StableDiffusionEvent::GenerationFinished {
                    boxed_data: image_data,
                    duration: _,
                } => {
                    generated_image_data = *image_data;
                    std::fs::write(
                        format!("{INPUT_PATH}/{GENERATED_IMAGE_FILE}"),
                        &generated_image_data,
                    )
                    .expect("failed to write generated image to file");
                    println!("image generated and saved as {INPUT_PATH}/{GENERATED_IMAGE_FILE}");
                }
                StableDiffusionEvent::GenerationStarted {
                    seed: _,
                    started_at: _,
                } => println!("generating image to edit..."),
                StableDiffusionEvent::Error(e) => panic!("aborting due to error: {e}"),
                StableDiffusionEvent::Killed => panic!("aborting, since sd-cli was stopped"),
                StableDiffusionEvent::Progress {
                    step,
                    nsteps,
                    duration: _,
                } => println!("generating (step {step}/{nsteps})"),
                _ => {}
            }
        }
    }

    // 2) edit generated image

    let edit_job = StableDiffusionJob::boogu_image_edit_turbo_job()
        .with_width(1024)
        .with_height(1024)
        .with_ref_png_1(generated_image_data)
        .with_ref_png_2(uli_reference_image)
        .with_prompt(
            r#"
replace the owl with the owl character from reference image 2 preserving everything else.
the owl is holding the mug with its flush wings and stands on its dark brown felted feet.
there are no talons, claws, fingers, hands or paws are shown in the image.
"#,
        );

    sdcfg.stop().await;

    let (mut event_receiver, _job_idle) = sdcfg.run(&edit_job).expect("failed to run edit job");
    while let Some(event) = event_receiver.recv().await {
        match event {
            StableDiffusionEvent::GenerationFinished {
                boxed_data: image_data,
                duration: _,
            } => {
                std::fs::write(format!("{OUTPUT_PATH}/{EDITED_IMAGE_FILE}"), *image_data)
                    .expect("failed to write edited image to file");
                println!("image generated and saved as {OUTPUT_PATH}/{EDITED_IMAGE_FILE}");
            }
            StableDiffusionEvent::GenerationStarted {
                seed: _,
                started_at: _,
            } => println!("editing image..."),
            StableDiffusionEvent::Error(e) => panic!("aborting due to error: {e}"),
            StableDiffusionEvent::Killed => panic!("aborting, since sd-cli was stopped"),
            StableDiffusionEvent::Progress {
                step,
                nsteps,
                duration: _,
            } => println!("editing (step {step}/{nsteps})"),

            StableDiffusionEvent::StdOutLine(out) => println!("[STABLEDIFFUSION::STDOUT] {out}"),
            StableDiffusionEvent::StdErrLine(out) => println!("[STABLEDIFFUSION::STDERR] {out}"),
        }
    }
}
