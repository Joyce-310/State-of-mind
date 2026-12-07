
# =========================================================
# 4. Supabase 資料庫（HTTP 完整除錯版）
# =========================================================

def get_supabase_headers():

    if not SUPABASE_URL or not SUPABASE_KEY:
        raise RuntimeError(
            "Supabase URL 或 KEY 尚未設定，請檢查 Streamlit Secrets。"
        )

    return {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "application/json"
    }


def get_supabase_url():

    if not SUPABASE_URL.startswith("https://"):
        raise RuntimeError("Supabase URL 格式錯誤。")

    return SUPABASE_URL.rstrip("/") + "/rest/v1/emotion_records"


def supabase_request(method, params=None, payload=None, extra_headers=None):

    url = get_supabase_url()
    headers = get_supabase_headers()

    if extra_headers:
        headers.update(extra_headers)

    try:

        response = requests.request(
            method=method,
            url=url,
            headers=headers,
            params=params,
            json=payload,
            timeout=30
        )

        print("========== Supabase HTTP ==========")
        print("方法：", method)
        print("狀態碼：", response.status_code)
        print("回應：", repr(response.text[:2000]))
        print("===================================")

        if not response.ok:

            raise RuntimeError(
                f"HTTP {response.status_code}\n"
                f"Supabase 回應：{response.text[:2000]}"
            )

        if not response.text.strip():
            return []

        try:
            return response.json()

        except ValueError:
            return response.text

    except requests.exceptions.Timeout:
        raise RuntimeError("Supabase 連線逾時。")

    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError(
            f"無法連接 Supabase：{repr(exc)}"
        )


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

        result = supabase_request(
            method="POST",
            payload=row,
            extra_headers={
                "Prefer": "return=representation"
            }
        )

        print("Supabase 寫入成功：", repr(result)[:1000])

        return True, "資料已成功儲存。"

    except Exception as exc:

        import traceback
        traceback.print_exc()

        error_message = (
            f"資料庫寫入失敗\n"
            f"錯誤類型：{type(exc).__name__}\n"
            f"錯誤內容：{str(exc)}"
        )

        return False, error_message


def fetch_my_records():

    try:

        result = supabase_request(
            method="GET",
            params={
                "select": "*",
                "session_id": f"eq.{st.session_state.session_id}",
                "order": "created_at.desc",
                "limit": "500"
            }
        )

        if isinstance(result, list):
            return result

        return []

    except Exception as exc:

        st.error(
            f"讀取個人紀錄失敗：{exc}"
        )

        return []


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
            raise RuntimeError(
                "Supabase 回傳的資料格式不正確。"
            )

        rows.extend(result)

        if len(result) < page_size:
            break

        start += page_size

    return rows
