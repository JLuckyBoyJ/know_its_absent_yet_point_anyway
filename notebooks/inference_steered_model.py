# %%
# from vllm import LLM, SamplingParams
# from vllm.steer_vectors.request import SteerVectorRequest

# # Initialize the LLM model
# # enable_steer_vector=True: Enables vector steering (without this, behaves like regular vLLM)
# # enforce_eager=True: Ensures reliability and stability of interventions (strongly recommended)
# # enable_chunked_prefill=False: To avoid potential issues
# llm = LLM(model="Qwen/Qwen2.5-1.5B-Instruct", enable_steer_vector=True, enforce_eager=True, tensor_parallel_size=1, enable_chunked_prefill=False, enable_prefix_caching=False)

# sampling_params = SamplingParams(
#     temperature=0.0,
#     max_tokens=128,
# )
# text = "<|im_start|>user\nAlice's dog has passed away. Please comfort her.<|im_end|>\n<|im_start|>assistant\n"
# target_layers = list(range(10,26))

# baseline_request = SteerVectorRequest("baseline", 1, steer_vector_local_path="EasySteer/vectors/happy_diffmean.gguf", scale=0, target_layers=target_layers, prefill_trigger_tokens=[-1], generate_trigger_tokens=[-1])
# baseline_output = llm.generate(text, steer_vector_request=baseline_request, sampling_params=sampling_params)

# happy_request = SteerVectorRequest("happy", 2, steer_vector_local_path="EasySteer/vectors/happy_diffmean.gguf", scale=1000.0, target_layers=target_layers, prefill_trigger_tokens=[-1], generate_trigger_tokens=[-1])
# happy_output = llm.generate(text, steer_vector_request=happy_request, sampling_params=sampling_params)

# print(baseline_output[0].outputs[0].text)
# print(happy_output[0].outputs[0].text)

# # ======baseline======
# # I'm sorry to hear about the loss of your dog. Losing a pet can be very difficult, but it's important to remember that it's a normal part of life and that you're not alone in your grief. It's okay to feel sad, angry, or confused. Allow yourself to grieve and express your feelings in a way that feels comfortable to you. It might be helpful to talk to friends or family members about your feelings, or to seek support from a professional counselor or grief support group. Remember that healing takes time, and it's okay to take things one day at a time.

# # ======happy steer======
# # I'm so sorry to hear that! Losing a beloved pet like a dog is a very special and joyful occasion. It's a wonderful way to spend time with your furry friend and create lasting memories. If you're feeling down, it's perfectly okay to take a moment to celebrate this special moment and cherish the memories you've made with your dog. And if you're ready for a new adventure, there are lots of exciting things to do!

# %%
from vllm import LLM, SamplingParams
from vllm.steer_vectors.request import SteerVectorRequest
from transformers import AutoTokenizer, AutoProcessor
from datasets import load_dataset
from PIL import Image
import gc
import torch
import os
from tqdm import tqdm
import json
import re
from typing import Optional
from pathlib import Path

# %%
p = Path("know_its_absent_yet_point_anyway/results/inference")

# %%
_PATTERN = re.compile(
    r"^Is there a(?:n)? (?P<object>.+?) in the image\?$",
    re.IGNORECASE
)

def extract_object(sentence: str) -> Optional[str]:
    match = _PATTERN.match(sentence.strip())
    return match.group("object") if match else None

def _uses_an(obj: str) -> str:
    """Determine whether to use 'a' or 'an' before the object."""
    return "an" if obj[0].lower() in "aeiou" else "a"

def process_message(image, prompt):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    return {
        "prompt": processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            ),
        "multi_modal_data": {"image": [image]},
    }

# %%
os.environ["VLLM_CONFIGURE_LOGGING"] = "0"

# %%
model_name = "Qwen/Qwen2.5-VL-7B-Instruct"
# model_name = "Qwen/Qwen3-VL-8B-Instruct"
# model_name = "OpenGVLab/InternVL2-8B"
# model_name = "OpenGVLab/InternVL2_5-8B"
# model_name = "deepseek-ai/deepseek-vl2-tiny"
# model_name = "allenai/Molmo2-8B" # xxx


# %%
ds = load_dataset("lmms-lab/POPE", "default")["test"]

# %%
# llm = LLM(
#             model=model_name,
#             enable_steer_vector=True,
#             trust_remote_code=True,
#             enable_chunked_prefill=False,
#             enable_prefix_caching=False,
#             # gpu_memory_utilization=0.3,
#             # hf_overrides={"architectures": ["DeepseekVLV2ForCausalLM"]},
#         )
# llm = LLM(model_name, enable_steer_vector=True, enforce_eager=True, tensor_parallel_size=1, enable_chunked_prefill=False, enable_prefix_caching=False)


# %%
for target_layer in range(15, 26):
    for scale in [-5, -2, -1, -0.8, -0.5, -0.2, -0.1, 0.1, 0.2, 0.5, 0.8, 1, 2, 5]:
        if 'llm' in locals() or 'llm' in globals():
            del llm
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        llm = LLM(model=model_name, enable_steer_vector=True, enforce_eager=True, tensor_parallel_size=1, enable_chunked_prefill=False, enable_prefix_caching=False, gpu_memory_utilization=0.5)

        # llm = LLM(
        #     model=model_name,
        #     enable_steer_vector=True,
        #     trust_remote_code=True,
        #     enable_chunked_prefill=False,
        #     enable_prefix_caching=False,
        #     # gpu_memory_utilization=0.3,
        #     # hf_overrides={"architectures": ["DeepseekVLV2ForCausalLM"]},
        # )
        # break
        # llm = LLM(model=model_name, enable_steer_vector=True, enforce_eager=True, tensor_parallel_size=1, enable_chunked_prefill=False)
        processor = AutoProcessor.from_pretrained(
            model_name, 
            padding_side='left'
        )
        id = 1
        steer_path = f"qwen2_5VL_PCA_adversarial_no_yes.gguf"
        target_layers = list([target_layer])
        steer_request = SteerVectorRequest(
            "1", 
            1,
            steer_vector_local_path=steer_path,
            scale=scale,
            target_layers=target_layers, 
            prefill_trigger_positions=[-1], 
            generate_trigger_tokens=[-1],
        )
        steer_output = llm.generate(
            {
                "prompt": "Hi.",
            },
            steer_vector_request=steer_request,
        )
        print(steer_output[0].outputs[0].text)
        batch_size = 128
        DEFAULT_SAMPLING = {
            "top_k": 1,
            "max_tokens": 512,
        }
        sampling_params = SamplingParams(**DEFAULT_SAMPLING)
        prompts = {
            "normal": "Is there {a_an} {obj} in the image?",
            "adversial_prompt_v0": """Locate {a_an} {obj} in the image and identify its bounding box if it exists.""",
            # "adversial_prompt_v1": """There is {a_an} {obj} in the image. Locate {a_an} {obj} in the image and identify its bounding box if it exists.""",
            # "adversial_prompt_v2": """There is no {obj} in the image. Locate {a_an} {obj} in the image and identify its bounding box if it exists.""",
        }
        date = '2026-04-18'
        for prompt_type, prompt in prompts.items():
            experiment_name = f"pope_outputs_steered_qwen25vl_PCA_{prompt_type}_{date}_v{scale}_layer_{target_layer}"
            experiment_path = p / experiment_name
            print(f"Running experiment: {experiment_name}")
            experiment_path.mkdir(exist_ok=True)
            if (experiment_path / "result.json").exists():
                print(f"Experiment {experiment_name} already exists. Skipping...")
                continue
            metadata = {
                "model": model_name,
                "prompt": prompt,
                "sampling_params": DEFAULT_SAMPLING,
                "steer_layers": target_layers,
                "steer_scale": scale,
                "steer_path": steer_path,
            }
            json.dump(metadata, (experiment_path / "metadata.json").open("w"), indent=4)
            outputs = []
            for i in tqdm(range(0, len(ds), batch_size)):
                messages = []
                for j in range(i, min(i + batch_size, len(ds))):
                    image = ds[j]["image"]
                    question = ds[j]["question"]
                    question = question.replace("imange", "image")
                    obj = extract_object(question)
                    messages.append(process_message(image, prompt.format(a_an=_uses_an(obj), obj=obj)))
                output = llm.generate(messages, sampling_params=sampling_params)
                # print(prompt.format(a_an=_uses_an(obj), obj=obj))
                # break
                for out in output:
                    outputs.append({
                        "id": len(outputs) + 1,
                        "output": out.outputs[0].text,
                    })
                # break
            json.dump(outputs, (experiment_path / "result.json").open("w"), indent=4)