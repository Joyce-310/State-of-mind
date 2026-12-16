193
194
195
196
197
198
199
200
201
202
203
204
205
206
207
208
209
210
211
212
213
214
215
216
217
218
219
220
221
222
223
224
225
226
227
228
229
230
231
232
233
234
235
236
237
238
239
240
241
242
243
244
245
246
247
248
249
250
251
252
253
254
255
256
257
258
259
260
261
262
263
264
265
266
267
268
269
270
271
272
273
274
275
276
277
278
279
280
281
282
283
284
285
286
287
288
289
290
291
292
293
294
295
296
297
298
299
300
301
302
303
304
305
306
307
308
309
310
311
312
313
314
315
316
317
318
319
320
321
322
323
324
325
326
327
328
329
330
331
332
333
334
335
336
337
338
339
340
341
342
343
344
345
346
347
348
349
350
351
352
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

        print("========== SUPABASE DEBUG ==========")
        print("Table:", table_name)
        print("Method:", method.upper())
        print("Status:", response.status_code)
        print("Response:", response.text[:1500])
        print("====================================")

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
            extra_headers={
                "Prefer": "return=representation"
            }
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

