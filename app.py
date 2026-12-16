
import os
import hmac
import threading
import torch

from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


# =====================================
# 1. 原始模型設定
# =====================================

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
LORA_PATH = "outputs/qwen-emotion-lora"

MAX_INPUT_CHARS = 8000

app = FastAPI(title="Qwen Emotion API")

tokenizer = None
model = None
device = None

inference_lock = threading.Lock()


# =====================================
# 2. API Token 驗證
# =====================================

def verify_token(authorization: str = None):

    expected = os.environ.get(
        "INFERENCE_API_TOKEN", ""
    ).strip()

    if not expected:
        raise HTTPException(
            status_code=500,
            detail="Server API token is not configured."
        )

    if not authorization:
        raise HTTPException(
            status_code=401,
            detail="Missing authorization token."
        )

    received = authorization.strip()

    if received.lower().startswith("bearer "):
        received = received[7:].strip()

    valid = hmac.compare_digest(
        received.encode("utf-8"),
        expected.encode("utf-8")
    )

    if not valid:
        raise HTTPException(
            status_code=401,
            detail="Invalid API token."
        )


# =====================================
# 3. 載入 Qwen + 原本 LoRA
# =====================================

def load_model(target_device):

    dtype = (
        torch.float16
        if target_device.type == "mps"
        else torch.float32
    )

    print("Loading Qwen2.5-0.5B-Instruct...")

    loaded_tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True
    )

    print("Loading original LoRA...")

    loaded_model = PeftModel.from_pretrained(
        base_model,
        LORA_PATH,
        is_trainable=False
    )

    loaded_model.to(target_device)
    loaded_model.eval()

    return loaded_tokenizer, loaded_model


# =====================================
# 4. 啟動服務
# =====================================

@app.on_event("startup")
def startup():

    global tokenizer, model, device

    if not os.path.isdir(LORA_PATH):
        raise RuntimeError(
            f"LoRA folder not found: {LORA_PATH}"
        )

    if torch.backends.mps.is_available():

        try:

            device = torch.device("mps")

            tokenizer, model = load_model(device)

            print("Using MPS.")

        except Exception as e:

            print("MPS failed:", repr(e))

            model = None
            tokenizer = None

            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

            device = torch.device("cpu")

            tokenizer, model = load_model(device)

            print("Using CPU fallback.")

    else:

        device = torch.device("cpu")

        tokenizer, model = load_model(device)

    print("Qwen + original LoRA loaded!")


# =====================================
# 5. 健康檢查
# =====================================

@app.get("/health")
def health():

    return {
        "status": "ok" if model is not None else "loading",
        "model": MODEL_NAME,
        "adapter": "loaded" if model is not None else "not_loaded",
        "device": str(device) if device else None
    }


# =====================================
# 6. API 請求格式
# =====================================

class AnalyzeRequest(BaseModel):

    prompt: str = Field(
        ...,
        min_length=1,
        max_length=MAX_INPUT_CHARS
    )

    max_new_tokens: int = Field(
        default=300,
        ge=1,
        le=512
    )


# =====================================
# 7. Qwen 推論
# =====================================

@app.post("/analyze")
def analyze(
    request: AnalyzeRequest,
    authorization: str = Header(default=None)
):

    verify_token(authorization)

    if model is None or tokenizer is None:

        raise HTTPException(
            status_code=503,
            detail="Model is not ready."
        )

    prompt = request.prompt.strip()

    if not prompt:

        raise HTTPException(
            status_code=400,
            detail="Prompt cannot be empty."
        )

    if len(prompt) > MAX_INPUT_CHARS:

        raise HTTPException(
            status_code=413,
            detail="Prompt is too long."
        )

    try:

        with inference_lock:

            # 使用 Qwen 原生對話格式
            messages = [
                {
                    "role": "user",
                    "content": prompt
                }
            ]

            formatted_prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )

            inputs = tokenizer(
                formatted_prompt,
                return_tensors="pt",
                truncation=True,
                max_length=4096
            )

            inputs = {
                key: value.to(device)
                for key, value in inputs.items()
            }

            with torch.inference_mode():

                outputs = model.generate(
                    **inputs,
                    max_new_tokens=request.max_new_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.85,
                    repetition_penalty=1.1,
                    pad_token_id=tokenizer.pad_token_id
                    if tokenizer.pad_token_id is not None
                    else tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id
                )

            generated_tokens = outputs[
                0
            ][inputs["input_ids"].shape[1]:]

            result = tokenizer.decode(
                generated_tokens,
                skip_special_tokens=True
            ).strip()

        if not result:

            raise RuntimeError(
                "Model returned empty output."
            )

        return {
            "text": result,
            "model": MODEL_NAME,
            "adapter": "Qwen Emotion LoRA",
            "device": str(device)
        }

    except HTTPException:
        raise

    except Exception as e:

        print("Inference error:", repr(e))

        raise HTTPException(
            status_code=500,
            detail="Model inference failed."
        )
