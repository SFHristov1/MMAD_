import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_SYSTEM_PROMPT = (
    "You are a professional accessible movie narration generation assistant, and "
    "your answers help blind people understand the visual information of the movie."
)


def _read_vision_context(vision_prompt_path: Path) -> dict:
    context = {"videocaption": "", "previous": "", "actor": ""}
    with vision_prompt_path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.startswith("videocaption:"):
                context["videocaption"] = line.split("videocaption:", 1)[1].strip()
            elif line.startswith("previous:"):
                context["previous"] = line.split("previous:", 1)[1].strip()
            elif line.startswith("actor:"):
                context["actor"] = line.split("actor:", 1)[1].strip()
    return context


def _read_audio_context(audio_prompt_path: Path) -> dict:
    context = {"emotion": "", "events": ""}
    with audio_prompt_path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.startswith("emotion:"):
                context["emotion"] = line.split("emotion:", 1)[1].strip()
            elif line.startswith("events:"):
                context["events"] = line.split("events:", 1)[1].strip()
    return context


def _build_prompt(vision_context: dict, audio_context: dict) -> str:
    return (
        f"1.Scene Description: {vision_context['videocaption']} "
        f"2.Character dialog provides key information: {vision_context['previous']} "
        f"3.The names of the people in the video: {vision_context['actor']} "
        f"4.The background music provides the emotion of: {audio_context['emotion']} "
        f"5.this audio contains sound events: {audio_context['events']} "
        "-------Please combine the above information to generate a 20-word descriptive "
        "sentence, Don't start with 'In the video', just describe the content of the video."
    )


def _generate_locally(prompt: str, model_name_or_path: str, system_prompt: str, max_new_tokens: int, temperature: float, top_p: float) -> str:
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]
    chat_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer(chat_prompt, return_tensors="pt").to(model.device)

    with torch.inference_mode():
        output_ids = model.generate(
            **model_inputs,
            do_sample=True,
            top_p=top_p,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_ids = output_ids[0][model_inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def ADGenerate(
    vision_prompt_path: str,
    audio_prompt_path: str,
    model_name_or_path: str = "Qwen/Qwen2.5-7B-Instruct",
    max_new_tokens: int = 120,
    temperature: float = 0.5,
    top_p: float = 1.0,
) -> str:
    vision_context = _read_vision_context(Path(vision_prompt_path))
    audio_context = _read_audio_context(Path(audio_prompt_path))
    prompt = _build_prompt(vision_context, audio_context)

    print("prompt:", prompt)
    output = _generate_locally(
        prompt=prompt,
        model_name_or_path=model_name_or_path,
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
    )
    print("output:", output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate MMAD narration using a local LLM.")
    parser.add_argument("--vision-prompt-path", default="Example/prompt/vision.txt")
    parser.add_argument("--audio-prompt-path", default="Example/prompt/audio.txt")
    parser.add_argument(
        "--model-name-or-path",
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Hugging Face model id or local path to a downloaded chat model.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--top-p", type=float, default=1.0)
    args = parser.parse_args()

    ADGenerate(
        vision_prompt_path=args.vision_prompt_path,
        audio_prompt_path=args.audio_prompt_path,
        model_name_or_path=args.model_name_or_path,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )
