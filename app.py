import tempfile

import gradio as gr
import matplotlib.pyplot as plt
import noisereduce as nr
import soundfile as sf

from audio_analysis.analyze import compute_mel, load_audio, plot_mel, plot_waveform
from studio.clone import LANGUAGES, MAX_CHARS, check_inputs, clone
from studio.watermark import watermark


def temp_wav():
    return tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name


def comparison_figure(original, generated):
    fig, axes = plt.subplots(2, 2, figsize=(12, 6))
    for col, (title, path) in enumerate([("Original", original), ("Generated", generated)]):
        y, sr = load_audio(path)
        plot_waveform(y, sr, axes[0, col], f"{title} waveform")
        plot_mel(compute_mel(y, sr), sr, axes[1, col])
        axes[1, col].set_title(f"{title} Mel-spectrogram")
    fig.tight_layout()
    plt.close(fig)
    return fig


def generate(reference, text, language, denoise, consent):
    if not consent:
        raise gr.Error("Confirm that this is your voice or you have the speaker's permission.")
    if not reference:
        raise gr.Error("Record or upload a voice sample first.")
    try:
        y, sr = load_audio(reference)
        if denoise:
            y = nr.reduce_noise(y=y, sr=sr)
        cleaned = temp_wav()
        sf.write(cleaned, y, sr)
        check_inputs(cleaned, text, language)
        generated = watermark(clone(cleaned, text, temp_wav(), language))
    except ValueError as e:
        raise gr.Error(str(e))
    return generated, comparison_figure(reference, generated)


with gr.Blocks(title="Voice Cloning Studio") as demo:
    gr.Markdown("# Voice Cloning Studio\n"
                "Generated audio starts with a double beep and is labelled as AI-generated.")
    reference = gr.Audio(type="filepath", sources=["upload", "microphone"],
                         label="Voice sample (5-10 s of clear speech)")
    text = gr.Textbox(label="Text to speak", max_length=MAX_CHARS)
    language = gr.Dropdown(LANGUAGES, value="en", label="Language")
    denoise = gr.Checkbox(True, label="Reduce background noise in the sample")
    consent = gr.Checkbox(False, label="This is my voice, or I have the speaker's permission")
    button = gr.Button("Generate speech", variant="primary")
    audio = gr.Audio(label="Generated speech")
    plot = gr.Plot(label="Original vs generated")
    button.click(generate, [reference, text, language, denoise, consent], [audio, plot])

if __name__ == "__main__":
    demo.launch(share=True)
