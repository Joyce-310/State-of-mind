            
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import requests
import json
import re
import hmac
import uuid
import ast
import html

from datetime import datetime, date


# =========================================================
# 1. 系統設定
# =========================================================

st.set_page_config(
    page_title="AI 情緒智慧分析系統",
    page_icon="💗",
    layout="wide",
)

EMOTIONS = [
    "開心", "悲傷", "憤怒",
    "恐懼", "平靜", "焦慮"
]

EMOTION_INFO = {
    "開心": {
        "emoji": "😊",
        "color": "#FFD166",
        "animation": "happy",
        "advice": "很棒！可以把這份好心情分享給身邊的人，也記得好好享受當下。"
    },
    "悲傷": {
        "emoji": "🥺",
        "color": "#8EACD8",
        "animation": "sad",
        "advice": "先給自己一點時間，不需要急著讓自己好起來。可以找信任的人聊聊。"
    },
    "憤怒": {
        "emoji": "😠",
        "color": "#F28B82",
        "animation": "angry",
        "advice": "先深呼吸，讓自己冷靜一下。等情緒穩定後，再思考怎麼表達自己的感受。"
    },
    "恐懼": {
        "emoji": "😨",
        "color": "#B39DDB",
        "animation": "fear",
        "advice": "害怕是正常的，可以先把問題拆成小步驟，一次處理一件事。"
    },
    "平靜": {
        "emoji": "😌",
        "color": "#81C995",
        "animation": "calm",
        "advice": "保持現在穩定的步調，給自己一些休息與整理思緒的時間。"
    },
    "焦慮": {
        "emoji": "😟",
        "color": "#F6B26B",
        "animation": "anxious",
        "advice": "試著把擔心的事情寫下來，先處理目前能控制的部分，不用一次解決所有問題。"
    }
}


# =========================================================
# 2. Session State
# =========================================================

defaults = {
    "history": [],
    "custom_avatars": {},
    "analysis_result": None,
    "session_id": str(uuid.uuid4()),
    "admin_authenticated": False,
    "submitted_feedback": [],
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# 3. Secrets 設定
# =========================================================

def get_secret(name, default=""):

    try:
        value = st.secrets.get(name, default)

        if value is None:
            return default

        return str(value).strip()

    except Exception:
        return default


INFERENCE_API_URL = get_secret(
    "INFERENCE_API_URL"
).rstrip("/")

INFERENCE_API_TOKEN = get_secret(
    "INFERENCE_API_TOKEN"
)

SUPABASE_URL = get_secret("SUPABASE_URL")
SUPABASE_KEY = get_secret("SUPABASE_KEY")
SUPABASE_SERVICE_ROLE_KEY = get_secret("SUPABASE_SERVICE_ROLE_KEY")

print("===== Supabase 金鑰診斷 =====")
print("SUPABASE_KEY 存在：", bool(SUPABASE_KEY))
print("SUPABASE_KEY 開頭：", str(SUPABASE_KEY or "")[:15])
print("SUPABASE_KEY 長度：", len(str(SUPABASE_KEY or "")))
print("SUPABASE_SERVICE_ROLE_KEY 存在：", bool(SUPABASE_SERVICE_ROLE_KEY))
print("============================")

SUPABASE_SERVICE_ROLE_KEY = get_secret(
    "SUPABASE_SERVICE_ROLE_KEY"
)

ADMIN_PASSWORD = get_secret("ADMIN_PASSWORD")


# =========================================================
# 4. Supabase 資料庫
# =========================================================


def get_supabase_headers(admin=False):
    key = (
        SUPABASE_SERVICE_ROLE_KEY
        if admin
        else SUPABASE_KEY
    )

    if not key:
        raise Exception("Supabase 金鑰未設定")

    return {
        "apikey": key,
        "Content-Type": "application/json",
        "Accept": "application/json"
    }

def get_supabase_url(table_name="emotion_records"):

    allowed_tables = [
        "emotion_records",
        "emotion_feedback"
    ]

    if table_name not in allowed_tables:
        raise RuntimeError("不允許存取此資料表。")

    base_url = SUPABASE_URL.strip().rstrip("/")

    if not base_url.startswith("https://"):
        raise RuntimeError("Supabase URL 格式錯誤。")

    if "/rest/v1" in base_url:
        raise RuntimeError(
            "SUPABASE_URL 請只填 Project URL。"
        )

    return f"{base_url}/rest/v1/{table_name}"


def supabase_request(
    method,
    params=None,
    payload=None,
    extra_headers=None,
    table_name="emotion_records",
    admin=False
):

    url = get_supabase_url(table_name)

    headers = get_supabase_headers(admin)

    headers["Accept"] = "application/json"

    if method.upper() == "POST":
        headers["Content-Profile"] = "public"
    else:
        headers["Accept-Profile"] = "public"

    if extra_headers:
        headers.update(extra_headers)

    try:

        response = requests.request(
            method=method.upper(),
            url=url,
            headers=headers,
            params=params,
            json=payload,
            timeout=30,
            allow_redirects=False
        )

        if not response.ok:

            raise RuntimeError(
                f"Supabase HTTP {response.status_code}\n"
                f"{response.text[:2000]}"
            )

        if not response.text.strip():
            return []

        return response.json()

    except requests.exceptions.Timeout:
        raise RuntimeError("Supabase 連線逾時。")

    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError(
            f"無法連接 Supabase：{repr(exc)}"
        )


# =========================================================
# 5. 儲存情緒分析紀錄
# =========================================================


def save_record(record):

    required_fields = [
        "input_text",
        "emotion",
        "text_type",
        "reason",
        "intensity",
        "advice"
    ]

    if not isinstance(record, dict):
        return False, "分析資料格式錯誤。"

    missing = [
        field for field in required_fields
        if field not in record
    ]

    if missing:
        return False, f"缺少必要欄位：{missing}"

    try:
        row = {
            "session_id": st.session_state.session_id,
            "input_text": str(record["input_text"]),
            "emotion": str(record["emotion"]),
            "text_type": str(record["text_type"]),
            "reason": str(record["reason"]),
            "intensity": int(record["intensity"]),
            "advice": str(record["advice"]),
            "created_at": datetime.now().astimezone().isoformat()
        }

        supabase_request(
            method="POST",
            payload=row,
            table_name="emotion_records",
            extra_headers={
                "Prefer": "return=representation"
            },
            admin=True
        )

        return True, "資料已成功儲存。"

    except Exception as exc:
        return False, f"資料庫寫入失敗：{exc}"


# =========================================================
# 6. 儲存使用者文字回饋
# =========================================================

def save_feedback(result, user_feedback, rating):

    try:

        row = {
            "analysis_id": result["analysis_id"],
            "session_id": st.session_state.session_id,
            "input_text": result["input_text"],
            "emotion": result["emotion"],
            "ai_feedback": result.get("feedback", ""),
            "user_feedback": user_feedback,
            "rating": int(rating),
            "created_at": datetime.now().astimezone().isoformat()
        }

        supabase_request(
            method="POST",
            payload=row,
            extra_headers={
                "Prefer": "return=representation"
            },
            table_name="emotion_feedback"
        )

        return True, "感謝你的回饋，已成功儲存！"

    except Exception as exc:

        return False, f"回饋儲存失敗：{exc}"


def fetch_all_feedback():

    result = supabase_request(
        method="GET",
        params={
            "select": "*",
            "order": "created_at.desc",
            "limit": "5000"
        },
        table_name="emotion_feedback",
        admin=True
    )

    if not isinstance(result, list):
        raise RuntimeError("回饋資料格式錯誤。")

    return result


# =========================================================
# 7. 讀取情緒紀錄
# =========================================================

def fetch_my_records():

    result = supabase_request(
        method="GET",
        params={
            "select": "*",
            "session_id": f"eq.{st.session_state.session_id}",
            "order": "created_at.desc",
            "limit": "500"
        }
    )

    return result if isinstance(result, list) else []


def fetch_all_records():

    rows = []
    start = 0
    page_size = 500

    while True:

        result = supabase_request(
            method="GET",
            params={
                "select": "*",
                "order": "created_at.desc",
                "limit": str(page_size),
                "offset": str(start)
            }
        )

        if not isinstance(result, list):
            raise RuntimeError("Supabase 回傳格式錯誤。")

        rows.extend(result)

        if len(result) < page_size:
            break

        start += page_size

    return rows


# =========================================================
# 8. Mac Qwen + LoRA API
# =========================================================



def generate_text(prompt, max_new_tokens=180):

    if not INFERENCE_API_URL:
        raise RuntimeError("INFERENCE_API_URL 尚未設定。")

    if not INFERENCE_API_TOKEN:
        raise RuntimeError("INFERENCE_API_TOKEN 尚未設定。")

    try:
        max_new_tokens = int(max_new_tokens)
    except (TypeError, ValueError):
        max_new_tokens = 180

    max_new_tokens = max(1, min(max_new_tokens, 512))

    # 自動判斷網址是否已經包含 /analyze，避免重複附加
    api_url = INFERENCE_API_URL.rstrip("/")

    if not api_url.endswith("/analyze"):
        api_url += "/analyze"

    headers = {
        "Authorization": f"Bearer {INFERENCE_API_TOKEN}",
        "Content-Type": "application/json",
        "ngrok-skip-browser-warning": "true"
    }

    payload = {
        "prompt": prompt,
        "max_new_tokens": max_new_tokens
    }

    try:
        response = requests.post(
            api_url,
            json=payload,
            headers=headers,
            timeout=(15, 240)
        )

        response.raise_for_status()

        result = response.json()
        generated_text = None

        if isinstance(result, str):
            generated_text = result

        elif isinstance(result, dict):

            possible_keys = [
                "text",
                "generated_text",
                "response",
                "output",
                "answer",
                "content"
            ]

            for key in possible_keys:
                value = result.get(key)

                if isinstance(value, str) and value.strip():
                    generated_text = value
                    break

            if generated_text is None:
                nested = result.get("result")

                if isinstance(nested, dict):
                    for key in possible_keys:
                        value = nested.get(key)

                        if isinstance(value, str) and value.strip():
                            generated_text = value
                            break

                elif isinstance(nested, str):
                    generated_text = nested

        elif isinstance(result, list) and result:
            first = result[0]

            if isinstance(first, dict):
                generated_text = (
                    first.get("generated_text")
                    or first.get("text")
                )

        if not isinstance(generated_text, str):
            raise RuntimeError(
                f"API 找不到模型輸出文字：{repr(result)[:2000]}"
            )

        generated_text = generated_text.strip()

        if not generated_text:
            raise RuntimeError("Qwen 回傳空白內容。")

        return generated_text

    except requests.exceptions.Timeout:
        raise RuntimeError("模型回應逾時，請確認 Mac 推論服務是否正常。")

    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError(
            f"無法連接 Mac 推論服務，請確認 API 和 Tunnel：{exc}"
        )

    except requests.exceptions.HTTPError as exc:
        detail = ""

        if exc.response is not None:
            detail = exc.response.text[:2000]

        raise RuntimeError(
            f"模型 API HTTP 錯誤：{exc}\n{detail}"
        )

    except ValueError as exc:
        raise RuntimeError(
            f"模型 API 回傳的 JSON 格式錯誤：{exc}"
        )





import re

def generate_personal_feedback(
    user_text,
    emotion=None,
    reason=None,
    intensity=None,
    advice=None,
    **kwargs
):

    prompt = f"""
你是一位溫暖、細心、善於理解情緒的陪伴助手。

你的任務是根據使用者說的話，寫出自然、真誠、有同理心的繁體中文關懷文字。

【使用者的內容】
{user_text}

【回應要求】

1. 先理解使用者真正的情緒，而不是只重複他的句子。
2. 像一位真心關心朋友的人一樣說話。
3. 根據使用者的實際經歷給予具體的理解。
4. 如果使用者開心，陪伴他分享喜悅。
5. 如果使用者難過，先接納他的感受，不要急著說教。
6. 如果使用者生氣，理解他的委屈，不要批判他。
7. 如果使用者害怕或焦慮，給予安心、溫柔的支持。
8. 使用自然的繁體中文，不要使用客服語氣。
9. 不要出現「感謝您的支持」、「我們一起努力」等制式句型。
10. 不要編造使用者沒有提到的事情。
11. 不要透露或猜測使用者的身分資訊。
12. 回應約80至150個中文字。

【禁止事項】
- 不要輸出 Human: 或 Assistant:。
- 不要延續其他對話。
- 不要提供搜尋關鍵字或無關文章。
- 不要輸出分析過程。
- 不要重複使用者的整段輸入。

請直接輸出一段溫暖、自然的關懷文字。
"""

    try:
        response = generate_text(
            prompt,
            max_new_tokens=180
        )

        if not response:
            return "謝謝你願意分享自己的心情，希望你能好好照顧自己。"

        # 移除模型可能產生的對話標籤
        response = re.sub(
            r"(?i)\b(Human|Assistant|User|System)\s*:",
            "",
            str(response)
        )

        # 避免模型繼續生成其他無關對話
        stop_words = [
            "如何保持健康的生活方式",
            "我需要一个关于",
            "請提供一些關鍵詞",
            "搜尋相關信息"
        ]

        for word in stop_words:
            if word in response:
                response = response.split(word)[0]

        response = response.strip()

        return response or "謝謝你願意分享自己的心情，希望你能好好照顧自己。"

    except Exception as e:
        print("關懷文字生成失敗：", str(e))
        return "謝謝你願意分享自己的心情，無論今天發生什麼事，都希望你能好好照顧自己。"


# 9. JSON 解析
# =========================================================

def extract_json(text):

    if not isinstance(text, str) or not text.strip():
        return None

    cleaned = text.strip()

    cleaned = re.sub(
        r"```(?:json)?",
        "",
        cleaned,
        flags=re.IGNORECASE
    )

    cleaned = cleaned.replace("```", "").strip()

    cleaned = (
        cleaned
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
    )

    def parse_candidate(candidate):

        candidate = candidate.strip()

        try:

            result = json.loads(candidate)

            if isinstance(result, dict):
                return result

        except (json.JSONDecodeError, TypeError):
            pass

        repaired = re.sub(
            r",\s*([}\]])",
            r"\1",
            candidate
        )

        try:

            result = json.loads(repaired)

            if isinstance(result, dict):
                return result

        except (json.JSONDecodeError, TypeError):
            pass

        try:

            result = ast.literal_eval(candidate)

            if isinstance(result, dict):
                return result

        except (ValueError, SyntaxError, TypeError):
            pass

        return None

    result = parse_candidate(cleaned)

    if result is not None:
        return result

    decoder = json.JSONDecoder()

    for start, char in enumerate(cleaned):

        if char != "{":
            continue

        try:

            result, _ = decoder.raw_decode(cleaned[start:])

            if isinstance(result, dict):
                return result

        except json.JSONDecodeError:
            pass

    return None


# =========================================================
# 10. AI 情緒分析與文字回饋
# =========================================================



def analyze_emotion(user_text):

    # =====================================
    # 情緒名稱標準化
    # =====================================

    emotion_map = {
        "開心": "開心",
        "快樂": "開心",
        "高興": "開心",
        "愉快": "開心",
        "喜悅": "開心",

        "悲傷": "悲傷",
        "難過": "悲傷",
        "傷心": "悲傷",
        "失落": "悲傷",
        "沮喪": "悲傷",

        "憤怒": "憤怒",
        "生氣": "憤怒",
        "氣憤": "憤怒",
        "不滿": "憤怒",

        "恐懼": "恐懼",
        "害怕": "恐懼",
        "恐慌": "恐懼",
        "畏懼": "恐懼",

        "平靜": "平靜",
        "平和": "平靜",
        "平穩": "平靜",
        "冷靜": "平靜",

        "焦慮": "焦慮",
        "緊張": "焦慮",
        "擔心": "焦慮",
        "不安": "焦慮"
    }

    # =====================================
    # JSON 欄位名稱標準化
    # =====================================

    
    def normalize_result(data):

        if not isinstance(data, dict):
            return None

        normalized = {}

        key_map = {
            "emotion": "emotion",

            "texttype": "text_type",
            "text_type": "text_type",
            "text-type": "text_type",
            "text type": "text_type",

            "reason": "reason",

            "intense": "intensity",
            "intesity": "intensity",
            "intensity": "intensity",

            "advice": "advice",
            "adVICE": "advice",
            "advisory": "advice"
        }

        for key, value in data.items():

            clean_key = str(key).strip().lower()

            if clean_key in key_map:

                normalized[key_map[clean_key]] = value

        return normalized

    # =====================================
    # 第一次 AI 情緒分析
    # =====================================

    prompt = f"""
你是一個專業的繁體中文 AI 情緒分析助手。

請根據使用者文字的上下文、語意、語氣及事件進行情緒判斷。
不要只根據單一關鍵字分類。

emotion 只能選擇：
開心、悲傷、憤怒、恐懼、平靜、焦慮。

請分析：
1. emotion：主要情緒
2. text_type：文字類型
3. reason：情緒原因分析
4. intensity：情緒強度，1到5整數
5. advice：簡短且溫暖的關懷建議

要求：
- 不可猜測使用者未提及的背景。
- 使用尊重、不批判的語氣。
- 五個欄位不可缺少。
- 只輸出合法 JSON。
- emotion 不可空白，不可使用符號代替。
- 使用繁體中文。

輸出格式：
{{
    "emotion": "開心",
    "text_type": "日常生活",
    "reason": "情緒原因分析",
    "intensity": 3,
    "advice": "溫暖且具體的建議"
}}

使用者文字：
{user_text}

請直接輸出 JSON：
"""

    response = generate_text(
        prompt,
        max_new_tokens=600
    )

   
    data = normalize_result(extract_json(response))

    # =====================================
    # JSON 格式修復：最多重新生成兩次
    # =====================================

    if data is None:

        repair_response = ""

        for attempt in range(2):

            repair_prompt = f"""
你是一個專業的繁體中文情緒分析助手。

請根據使用者原始文字重新產生完整 JSON。

只能輸出以下五個欄位：
emotion、text_type、reason、intensity、advice。

emotion 只能選擇：
開心、悲傷、憤怒、恐懼、平靜、焦慮。

emotion 不可空白或使用符號。
intensity 必須是 1 到 5 的整數。
五個欄位都不可缺少。
只輸出合法 JSON，不要解釋。

使用者原始文字：
{user_text}

先前模型回答：
{response}

請輸出完整 JSON：
"""

            repair_response = generate_text(
                repair_prompt,
                max_new_tokens=400
            )

            data = normalize_result(
                extract_json(repair_response)
            )

            if isinstance(data, dict):
                break

        if not isinstance(data, dict):

            raise ValueError(
                "AI JSON 格式修復失敗。\n"
                "第一次輸出："
                + repr(response)[:800]
                + "\n修復輸出："
                + repr(repair_response)[:800]
            )



    # =====================================
    # 情緒名稱標準化
    # =====================================

    emotion = str(
        data.get("emotion", "")
    ).strip()

    emotion = re.sub(
        r"^(主要情緒|情緒分類|情緒)\s*[:：]\s*",
        "",
        emotion
    )

    emotion = re.sub(
        r"[。！!，,、\s\"'「」『』]",
        "",
        emotion
    )

    emotion = emotion_map.get(
        emotion,
        emotion
    )

    # =====================================
    # 情緒無效時重新判斷
    # =====================================

    if emotion not in EMOTIONS:

        fallback_prompt = f"""
請仔細判斷以下文字的主要情緒。

只能從以下六種選擇一種：
開心、悲傷、憤怒、恐懼、平靜、焦慮。

請依照上下文與整體語意判斷，
不可輸出 "-"、空白或其他文字。

使用者文字：
{user_text}

只輸出一個情緒名稱：
"""

        fallback_response = generate_text(
            fallback_prompt,
            max_new_tokens=30
        )

        fallback_emotion = re.sub(
            r"[。！!，,、\s\"'「」『』]",
            "",
            fallback_response.strip()
        )

        emotion = emotion_map.get(
            fallback_emotion,
            fallback_emotion
        )

    # =====================================
    # 最終情緒驗證
    # =====================================

    if emotion not in EMOTIONS:

        raise ValueError(
            "情緒分類錯誤："
            + repr(emotion)
            + "。第一次模型輸出："
            + repr(response)[:1000]
        )

    # =====================================
    # 情緒強度
    # =====================================

    try:

        raw_intensity = data.get(
            "intensity",
            3
        )

        if isinstance(raw_intensity, str):

            match = re.search(
                r"[1-5]",
                raw_intensity
            )

            intensity = (
                int(match.group())
                if match
                else 3
            )

        else:

            intensity = int(
                float(raw_intensity)
            )

    except (ValueError, TypeError, OverflowError):

        intensity = 3

    intensity = max(
        1,
        min(5, intensity)
    )

    # =====================================
    # 文字類型
    # =====================================

    text_type = str(
        data.get("text_type")
        or "日常對話"
    ).strip()

    # =====================================
    # 情緒原因
    # =====================================

    reason = str(
        data.get("reason")
        or "AI 正在理解你的文字內容。"
    ).strip()

    # =====================================
    # 關懷建議
    # =====================================

    advice = str(
        data.get("advice")
        or EMOTION_INFO[emotion]["advice"]
    ).strip()

    # =====================================
    # 個人化關懷文字
    # =====================================

    feedback = generate_personal_feedback(
        user_text=user_text,
        emotion=emotion,
        reason=reason,
        advice=advice
    )

    # =====================================
    # 回傳分析結果
    # =====================================

    return {
    "emotion": emotion,
    "text_type": text_type,
    "reason": reason,
    "intensity": intensity,
    "advice": advice,
    "feedback": feedback
}


# =========================================================
# 11. Q版動態角色
# =========================================================

def avatar_svg(emotion):

    info = EMOTION_INFO[emotion]

    return f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="UTF-8">
    <style>
    body {{
        margin: 0;
        padding: 10px;
        background: transparent;
        font-family: Arial;
    }}

    .avatar-container {{
        display: flex;
        justify-content: center;
        align-items: center;
        height: 220px;
    }}

    .avatar {{
        width: 150px;
        height: 150px;
        border-radius: 45%;
        background: {info["color"]};
        display: flex;
        justify-content: center;
        align-items: center;
        font-size: 85px;
        box-shadow: 0 8px 20px rgba(0,0,0,.12);
        animation: {info["animation"]} 1.5s ease-in-out infinite;
    }}

    @keyframes happy {{
        0%,100% {{transform:translateY(0)}}
        50% {{transform:translateY(-15px)}}
    }}

    @keyframes sad {{
        0%,100% {{transform:translateY(0)}}
        50% {{transform:translateY(8px)}}
    }}

    @keyframes angry {{
        0%,100% {{transform:translateX(0)}}
        50% {{transform:translateX(7px)}}
    }}

    @keyframes fear {{
        0%,100% {{transform:scale(1)}}
        50% {{transform:scale(.92)}}
    }}

    @keyframes calm {{
        0%,100% {{transform:translateY(0)}}
        50% {{transform:translateY(-8px)}}
    }}

    @keyframes anxious {{
        0%,100% {{transform:rotate(0)}}
        50% {{transform:rotate(5deg)}}
    }}
    </style>
    </head>
    <body>
    <div class="avatar-container">
        <div class="avatar">{info["emoji"]}</div>
    </div>
    <h3 style="text-align:center;color:{info["color"]}">
        {html.escape(emotion)}
    </h3>
    </body>
    </html>
    """


def show_avatar(emotion):

    custom_image = st.session_state.custom_avatars.get(emotion)

    if custom_image:

        st.image(custom_image, width=180)

        st.markdown(
            f"<h4 style='text-align:center'>{html.escape(emotion)}</h4>",
            unsafe_allow_html=True
        )

    else:

        components.html(
            avatar_svg(emotion),
            height=250,
            scrolling=False
        )


# =========================================================
# 12. 側邊欄
# =========================================================

with st.sidebar:

    st.header("⚙️ 系統設定")

    st.markdown("### 🤖 AI 模型")

    st.write("Qwen2.5-0.5B-Instruct")
    st.write("原本 LoRA 情緒辨識模型")
    st.write("Mac 本機推論 API")

    st.divider()

    st.markdown("### 🔌 服務連線狀態")

    st.write(
        "模型 API：",
        "✅ 已設定" if INFERENCE_API_URL else "❌ 未設定"
    )

    st.write(
        "API Token：",
        "✅ 已設定" if INFERENCE_API_TOKEN else "❌ 未設定"
    )

    st.write(
        "Supabase：",
        "✅ 已設定"
        if SUPABASE_URL and SUPABASE_KEY
        else "❌ 未設定"
    )

    st.write(
        "回饋管理金鑰：",
        "✅ 已設定"
        if SUPABASE_SERVICE_ROLE_KEY
        else "❌ 未設定"
    )

    st.divider()

    st.markdown("### 🎨 自訂情緒角色")

    for emotion in EMOTIONS:

        with st.expander(
            f"{EMOTION_INFO[emotion]['emoji']} {emotion}"
        ):

            uploaded = st.file_uploader(
                f"上傳{emotion}圖片",
                type=["png", "jpg", "jpeg"],
                key=f"avatar_{emotion}"
            )

            if uploaded:

                st.session_state.custom_avatars[emotion] = (
                    uploaded.getvalue()
                )

            if emotion in st.session_state.custom_avatars:

                st.image(
                    st.session_state.custom_avatars[emotion],
                    width=120
                )

                if st.button(
                    "恢復預設角色",
                    key=f"reset_{emotion}"
                ):

                    del st.session_state.custom_avatars[emotion]
                    st.rerun()

    st.divider()

    st.markdown("### 📊 本次連線紀錄")

    st.write(
        f"目前分析：{len(st.session_state.history)} 筆"
    )

    if st.button(
        "清除本次畫面紀錄",
        use_container_width=True
    ):

        st.session_state.history = []
        st.session_state.analysis_result = None
        st.session_state.submitted_feedback = []

        st.rerun()


# =========================================================
# 13. 主頁面
# =========================================================

st.title("💗 讓ai擁有人工智慧 💗")

st.markdown(
    "透過 Qwen2.5-0.5B 與原本 LoRA，"
    "理解文字中的情緒，並提供情緒原因分析與主動關懷。"
)

st.info(
    "隱私告知：為提供情緒紀錄與管理功能，"
    "您送出的文字及分析結果會儲存在資料庫。"
    "系統管理者可查看這些紀錄。"
    "請勿輸入密碼、身分證字號或其他不必要的敏感個資。"
)

tab1, tab2, tab3, tab4 = st.tabs([
    "💗 情緒主動分析",
    "📊 情緒趨勢分析",
    "📖 系統介紹",
    "🔐 管理者後台"
])


# =========================================================
# 14. 情緒主動分析
# =========================================================

with tab1:

    st.subheader("💬 輸入你的文字")

    user_text = st.text_area(
        "分享今天的心情、生活事件或想法：",
        height=150,
        placeholder="例如：今天報告終於完成了，真的覺得很開心！",
        key="main_user_text"
    )

    consent = st.checkbox(
        "我已閱讀隱私告知，並同意儲存文字及分析結果。",
        key="privacy_consent"
    )

    analyze_button = st.button(
        "✨ 開始主動分析",
        type="primary",
        use_container_width=True,
        disabled=not consent
    )

    if analyze_button:

        if not user_text.strip():

            st.warning("請先輸入文字。")

        else:

            try:

                with st.spinner(
                    "AI 正在理解你的文字與情緒..."
                ):

                    result = analyze_emotion(
                        user_text.strip()
                    )

                    result["input_text"] = user_text.strip()

                    result["time"] = (
                        datetime.now()
                        .astimezone()
                        .strftime("%Y-%m-%d %H:%M:%S")
                    )

                    result["analysis_id"] = str(uuid.uuid4())

                    st.session_state.analysis_result = result

                    st.session_state.history.append(result)

                    saved, message = save_record(result)

                    if saved:
                        st.success("分析完成，紀錄已儲存。")
                    else:
                        st.warning(
                            f"分析完成，但資料庫儲存失敗：{message}"
                        )

            except Exception as exc:

                st.error(f"AI 分析失敗：{exc}")

                with st.expander("查看完整除錯資訊"):
                    st.code(str(exc), language="text")

    # 顯示分析結果
    if st.session_state.analysis_result:

        result = st.session_state.analysis_result
        emotion = result["emotion"]
        info = EMOTION_INFO[emotion]

        st.divider()
        st.subheader("🌈 情緒分析結果")

        col1, col2 = st.columns([1, 1.5])

        with col1:
            show_avatar(emotion)

        with col2:

            st.markdown(
                f"### {info['emoji']} 主要情緒：{emotion}"
            )

            st.metric(
                "情緒強度",
                f"{result['intensity']} / 5"
            )

            st.markdown("**📝 文字類型**")
            st.write(result["text_type"])

            st.markdown("**🔍 AI 的理解原因**")
            st.write(result["reason"])

        st.divider()

        st.subheader("💌 AI 主動關懷建議")

        st.info(result["advice"])

        st.caption(
            "以上是 AI 根據文字推測的情緒，不代表專業心理診斷。"
        )

        st.divider()

        # AI 個人化文字回饋
        st.subheader("💗 AI 個人化關懷文字")

        st.markdown(
            """
            <div style="
                background: linear-gradient(135deg,#fff0f5,#f3e8ff);
                padding: 20px;
                border-radius: 16px;
                border-left: 5px solid #d98ab5;
            ">
                <h4 style="color:#b45b8a;">💗 AI 想對你說</h4>
            </div>
            """,
            unsafe_allow_html=True
        )

        # 不以 advice 代替 feedback，避免兩個區塊顯示相同內容。
        if result.get("feedback"):
            st.write(result["feedback"])
            st.caption(
                "這段文字由 Qwen LoRA 根據你的輸入內容獨立生成。"
            )
        else:
            st.warning(
                "這次 Qwen 暫時沒有產生合適的專屬回饋。"
                "情緒分析與改善建議仍可正常查看，請稍後重新分析。"
            )

        st.divider()

        # 使用者回饋
        st.subheader("📝 分享你對 AI 分析的看法")

        analysis_id = result["analysis_id"]

        if analysis_id in st.session_state.submitted_feedback:

            st.success("💗 你已經送出這次分析的回饋，感謝你的參與！")

        else:

            with st.form(
                key=f"feedback_form_{analysis_id}",
                clear_on_submit=True
            ):

                rating = st.slider(
                    "你覺得這次的情緒分析準確嗎？",
                    min_value=1,
                    max_value=5,
                    value=5
                )

                rating_labels = {
                    1: "非常不準確",
                    2: "不太準確",
                    3: "普通",
                    4: "很準確",
                    5: "非常準確"
                }

                st.write(
                    f"⭐ {rating} 分：{rating_labels[rating]}"
                )

                user_feedback = st.text_area(
                    "你的文字意見",
                    placeholder=(
                        "例如：這次分析很準確，"
                        "AI 有理解我的心情。"
                    ),
                    height=100
                )

                feedback_submit = st.form_submit_button(
                    "💌 送出我的回饋",
                    use_container_width=True
                )

            if feedback_submit:

                if not user_feedback.strip():

                    st.warning("請先輸入你的文字意見。")

                else:

                    saved, message = save_feedback(
                        result,
                        user_feedback.strip(),
                        rating
                    )

                    if saved:

                        st.session_state.submitted_feedback.append(
                            analysis_id
                        )

                        st.success(message)
                        st.rerun()

                    else:

                        st.error(message)

        with st.expander("查看本次分析的原始文字"):
            st.write(result["input_text"])


# =========================================================
# 15. 個人情緒趨勢
# =========================================================

with tab2:

    st.subheader("📊 我的情緒歷史與趨勢")

    try:
        db_rows = fetch_my_records()
    except Exception as exc:
        db_rows = []
        st.warning(f"資料庫讀取失敗：{exc}")

    if db_rows:

        df = pd.DataFrame(db_rows)

        df["time"] = pd.to_datetime(
            df["created_at"],
            errors="coerce"
        )

    elif st.session_state.history:

        df = pd.DataFrame(
            st.session_state.history
        )

        df["time"] = pd.to_datetime(
            df["time"],
            errors="coerce"
        )

    else:

        df = pd.DataFrame()

    if df.empty:

        st.info("目前還沒有情緒紀錄。")

    else:

        required_columns = [
            "time",
            "input_text",
            "emotion",
            "text_type",
            "intensity"
        ]

        for column in required_columns:

            if column not in df.columns:
                df[column] = None

        display_df = df[required_columns].copy()

        display_df.columns = [
            "分析時間",
            "輸入文字",
            "情緒",
            "文字類型",
            "情緒強度"
        ]

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

        st.divider()
        st.markdown("### 📈 情緒分布")

        emotion_counts = (
            df["emotion"]
            .value_counts()
            .reindex(EMOTIONS, fill_value=0)
        )

        st.bar_chart(emotion_counts)

        st.divider()
        st.markdown("### 📉 情緒強度變化")

        chart_df = (
            df.dropna(subset=["time"])
            [["time", "intensity"]]
            .copy()
        )

        chart_df["intensity"] = pd.to_numeric(
            chart_df["intensity"],
            errors="coerce"
        )

        chart_df = (
            chart_df.dropna()
            .set_index("time")
            .sort_index()
        )

        if not chart_df.empty:
            st.line_chart(chart_df)

        st.download_button(
            "⬇️ 下載我的情緒紀錄 CSV",
            data=df.to_csv(
                index=False,
                encoding="utf-8-sig"
            ),
            file_name="my_emotion_history.csv",
            mime="text/csv",
            use_container_width=True
        )


# =========================================================
# 16. 系統介紹
# =========================================================

with tab3:

    st.subheader("📖 系統功能介紹")

    st.markdown("""
### 💗 AI 情緒智慧分析系統

本系統結合小型語言模型與 LoRA 微調技術，
讓 AI 理解使用者輸入的文字，
分析可能的情緒狀態，並提供適當的關懷與建議。

### 🤖 使用技術

- **Qwen2.5-0.5B-Instruct**：基礎語言模型。
- **LoRA**：低秩適應微調技術。
- **PyTorch**：模型推論。
- **Streamlit**：互動式網頁介面。
- **Apple Silicon MPS / CPU**：Mac 本機模型推論。
- **Supabase**：情緒分析及使用者回饋紀錄。

### 🌈 六種情緒分類

| 情緒 | 說明 |
|---|---|
| 😊 開心 | 正向、愉快的情緒 |
| 🥺 悲傷 | 失落、難過的情緒 |
| 😠 憤怒 | 不滿、生氣的情緒 |
| 😨 恐懼 | 害怕、不安全感 |
| 😌 平靜 | 穩定、平和的情緒 |
| 😟 焦慮 | 緊張、擔心的情緒 |

### ✨ 系統特色

1. AI 語意情緒辨識。
2. 自動判斷文字類型。
3. 情緒原因分析。
4. 主動關懷與建議。
5. AI 個人化文字回饋。
6. 使用者文字意見回饋。
7. 分析準確度評分。
8. Q 版動態情緒角色。
9. 自訂角色圖片。
10. 情緒歷史與趨勢分析。
11. CSV 紀錄下載。
12. 管理者回饋統計。

本系統僅提供文字情緒推測，
不代表使用者真實心理狀態，也不是心理診斷工具。
""")


# =========================================================
# 17. 管理者後台
# =========================================================

with tab4:

    st.subheader("🔐 管理者登入")

    if not ADMIN_PASSWORD:

        st.error("尚未設定 ADMIN_PASSWORD。")

    elif not st.session_state.admin_authenticated:

        with st.form("admin_login_form"):

            entered_password = st.text_input(
                "管理者密碼",
                type="password"
            )

            login_clicked = st.form_submit_button(
                "登入管理者後台",
                use_container_width=True
            )

        if login_clicked:

            if hmac.compare_digest(
                entered_password,
                ADMIN_PASSWORD
            ):

                st.session_state.admin_authenticated = True
                st.rerun()

            else:

                st.error("密碼錯誤。")

    else:

        top_left, top_right = st.columns([4, 1])

        with top_left:
            st.success("管理者已登入")

        with top_right:

            if st.button("登出", use_container_width=True):

                st.session_state.admin_authenticated = False
                st.rerun()

        # 原本情緒紀錄管理
        try:

            all_rows = fetch_all_records()

            if not all_rows:

                st.info("目前沒有情緒紀錄。")

            else:

                admin_df = pd.DataFrame(all_rows)

                admin_df["created_at"] = pd.to_datetime(
                    admin_df["created_at"],
                    errors="coerce"
                )

                st.metric(
                    "全部分析紀錄",
                    f"{len(admin_df):,} 筆"
                )

                filter1, filter2 = st.columns(2)

                with filter1:

                    selected_emotions = st.multiselect(
                        "依情緒篩選",
                        EMOTIONS,
                        default=EMOTIONS
                    )

                with filter2:

                    today = date.today()

                    date_range = st.date_input(
                        "依日期篩選",
                        value=(
                            today.replace(day=1),
                            today
                        )
                    )

                filtered = admin_df[
                    admin_df["emotion"].isin(selected_emotions)
                ].copy()

                if (
                    isinstance(date_range, (tuple, list))
                    and len(date_range) == 2
                ):

                    start_date, end_date = date_range

                    filtered = filtered[
                        (filtered["created_at"].dt.date >= start_date)
                        &
                        (filtered["created_at"].dt.date <= end_date)
                    ]

                st.write(
                    f"符合條件：{len(filtered):,} 筆"
                )

                cols = [
                    "created_at",
                    "session_id",
                    "input_text",
                    "emotion",
                    "text_type",
                    "reason",
                    "intensity",
                    "advice"
                ]

                for column in cols:

                    if column not in filtered.columns:
                        filtered[column] = None

                view_df = filtered[cols].copy()

                view_df.columns = [
                    "分析時間",
                    "匿名連線代碼",
                    "使用者輸入",
                    "情緒",
                    "文字類型",
                    "情緒原因",
                    "強度",
                    "AI 建議"
                ]

                st.dataframe(
                    view_df,
                    use_container_width=True,
                    hide_index=True
                )

                st.download_button(
                    "⬇️ 下載全部紀錄 CSV",
                    data=filtered.to_csv(
                        index=False,
                        encoding="utf-8-sig"
                    ),
                    file_name=f"emotion_records_{date.today()}.csv",
                    mime="text/csv",
                    use_container_width=True
                )

        except Exception as exc:

            st.error(
                f"管理者資料讀取失敗：{exc}"
            )

        # =================================================
        # 使用者文字回饋管理
        # =================================================

        st.divider()

        st.subheader("💬 使用者文字回饋管理")

        try:

            feedback_rows = fetch_all_feedback()

            if not feedback_rows:

                st.info("目前還沒有使用者回饋。")

            else:

                feedback_df = pd.DataFrame(feedback_rows)

                feedback_df["created_at"] = pd.to_datetime(
                    feedback_df["created_at"],
                    errors="coerce"
                )

                feedback_df["rating"] = pd.to_numeric(
                    feedback_df["rating"],
                    errors="coerce"
                )

                col1, col2, col3 = st.columns(3)

                with col1:

                    st.metric(
                        "使用者回饋總數",
                        f"{len(feedback_df):,} 筆"
                    )

                with col2:

                    average_rating = feedback_df["rating"].mean()

                    st.metric(
                        "平均滿意度",
                        (
                            f"{average_rating:.2f} / 5"
                            if pd.notna(average_rating)
                            else "尚無評分"
                        )
                    )

                with col3:

                    positive_count = (
                        feedback_df["rating"] >= 4
                    ).sum()

                    satisfaction = (
                        positive_count / len(feedback_df) * 100
                    )

                    st.metric(
                        "正向評價比例",
                        f"{satisfaction:.1f}%"
                    )

                st.divider()

                st.markdown("### 📊 使用者評分分布")

                rating_counts = (
                    feedback_df["rating"]
                    .value_counts()
                    .reindex([1, 2, 3, 4, 5], fill_value=0)
                )

                st.bar_chart(rating_counts)

                st.divider()

                st.markdown("### 📋 回饋紀錄")

                feedback_columns = [
                    "created_at",
                    "emotion",
                    "rating",
                    "user_feedback",
                    "ai_feedback",
                    "input_text"
                ]

                for column in feedback_columns:

                    if column not in feedback_df.columns:
                        feedback_df[column] = None

                view_feedback = feedback_df[
                    feedback_columns
                ].copy()

                view_feedback.columns = [
                    "回饋時間",
                    "分析情緒",
                    "評分",
                    "使用者意見",
                    "AI 文字回饋",
                    "原始輸入"
                ]

                st.dataframe(
                    view_feedback,
                    use_container_width=True,
                    hide_index=True
                )

                st.download_button(
                    "⬇️ 下載使用者回饋 CSV",
                    data=feedback_df.to_csv(
                        index=False,
                        encoding="utf-8-sig"
                    ),
                    file_name="emotion_feedback.csv",
                    mime="text/csv",
                    use_container_width=True
                )

        except Exception as exc:

            st.error(
                f"讀取使用者回饋失敗：{exc}"
            )


# =========================================================
# 18. 頁尾
# =========================================================

st.divider()

st.markdown(
    """
    <div style='text-align:center;color:gray;'>
        AI 情緒智慧分析系統 |
        Qwen2.5 + LoRA Mac 本機推論 |
        AI 個人化文字回饋
    </div>
    """,
    unsafe_allow_html=True
)
