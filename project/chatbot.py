"""
chatbot.py
==========
Version 1 of the dashboard assistant (rule-based, no LLM, no API key, works offline).
Answers in English or Arabic, depending on the language of the question.

It answers ONLY from the numbers the dashboard already has (the `context` dict
that dashboard.py passes to chat_reply()), so it cannot invent results.

Used from dashboard.py:
    from chatbot import answer_from_state
    def chat_reply(message, context):
        return answer_from_state(message, context)
"""
import re
import time

# ---------------------------------------------------------------- static texts
# Sensor descriptions taken from the MetroPT-3 data description (PDF that comes with the dataset)
SENSOR_INFO = {
    "TP2": "pressure on the compressor (bar)",
    "TP3": "pressure generated at the pneumatic panel (bar)",
    "H1": "pressure drop generated when the cyclonic separator filter discharges (bar)",
    "DV_pressure": "pressure drop when the towers discharge the air dryers (bar); a zero reading means the compressor is working under load",
    "Reservoirs": "downstream pressure of the reservoirs (bar); it should be close to TP3",
    "Oil_temperature": "oil temperature of the compressor (degrees C)",
    "Motor_current": "current of one phase of the motor (A): about 0 A when off, 4 A offloaded, 7 A under load, 9 A at start-up",
}

UNITS = {"TP2": "bar", "TP3": "bar", "H1": "bar", "DV_pressure": "bar", "Reservoirs": "bar",
         "Oil_temperature": "C", "Motor_current": "A"}
PRESSURE_SENSORS = [s for s, u in UNITS.items() if u == "bar"]

ANOMALY_MEANING = {
    "en": ("No. An anomaly only means the readings differ from the normal behaviour the model "
           "learned (February 2020). It may or may not be related to a real failure."),
    "ar": ("لا. القراءة الشاذة تعني فقط أن القراءات تختلف عن السلوك الطبيعي الذي تعلمه النموذج "
           "(فبراير 2020)، وقد تكون مرتبطة بعطل حقيقي وقد لا تكون."),
}

NOTE = ("Note: an anomaly means the readings differ from the normal behaviour seen in "
        "February 2020. It is not necessarily a failure.")
NOTE_AR = ("ملحوظة: القراءة الشاذة تعني أن القراءات تختلف عن السلوك الطبيعي "
           "الذي سجله النموذج في فبراير 2020، ولا تعني بالضرورة وجود عطل.")

HELP = ("I can tell you: the current status, the threshold, which features caused the latest "
        "anomaly, the most recent anomalies, the anomaly rate, the stream status, and what each "
        "sensor measures (for example: 'what is TP2?').")
HELP_AR = ("أقدر أساعدك في معرفة: حالة النظام الحالية، قيمة حد اكتشاف الشذوذ، "
           "الحساسات الأكثر مساهمة في آخر قراءة شاذة، الإنذارات الأخيرة، نسبة الشذوذ، "
           "حالة الاتصال، ووظيفة كل حساس.")

MESSAGES = {
    "ar": {
        "no_readings": "لسه مفيش قراءات وصلت. هل ناشر البيانات شغال؟",
        "no_scored": "لسه مفيش قراءة تم تحليلها، لذلك لا يوجد شيء لتفسيره.",
        "no_anomalies": "لم يتم اكتشاف أي قراءات شاذة حتى الآن.",
        "unknown": "مش فاهم سؤالك. " + HELP_AR,
        "warmup": "النظام في مرحلة التجهيز، ويحتاج إلى 6 قراءات بعد كل انقطاع في البيانات.",
    },
    "en": {
        "no_readings": "No readings have arrived yet. Is the sensor publisher running?",
        "no_scored": "No scored reading yet, so there is nothing to explain.",
        "no_anomalies": "No anomalies detected so far.",
        "unknown": "I did not understand that. " + HELP,
        "warmup": "The system is warming up (it needs 6 readings after every time gap).",
    },
}

# ------------------------------------------------------------------- keywords
# (English + Arabic ones)
FAIL_WORDS = {
    "predict", "prediction", "predicts", "forecast", "future",
    "fail", "fails", "failure", "failures", "breakdown",

    "توقع", "تتوقع", "توقعات",
    "تنبأ", "تتنبأ", "تنبؤ", "يتنبأ", "بيتنبأ",
    "يتوقع", "بيتوقع", "هيتوقع", "هيتنبأ",

    "عطل", "اعطال", "أعطال", "يعطل",
    "هيعطل", "تعطل", "الأعطال", "بالعطل",
}
HELP_WORDS = {"help", "hi", "hello", "مساعدة", "ساعدني", "مرحبا", "اهلا", "أهلا"}
THRESHOLD_WORDS = {"threshold", "limit", "حد", "عتبة"}
STREAM_WORDS = {"stream", "connected", "connection", "publisher", "متصل", "اتصال", "بث", "ناشر"}
COUNT_WORDS = {"rate", "count", "many", "number", "total", "نسبة", "عدد", "كام", "كم"}
# strict "why" words are checked BEFORE "recent anomalies"
WHY_WORDS = {"why", "cause", "caused", "reason", "سبب", "اسباب", "أسباب", "ليه", "لماذا"}
RECENT_WORDS = {
    "recent", "last", "latest", "alert", "alerts",
    "شاذ", "شاذة", "انذار", "إنذار", "انذارات", "إنذارات", "شذوذ",
    "اعرض", "عرض", "اخر", "آخر", "الاخيرة", "الأخيرة", "تنبيهات",
}
# broad "explain" words are checked AFTER "recent anomalies"
EXPLAIN_WORDS = {"feature", "features", "sensor", "sensors", "top", "abnormal", "unusual", "حساس"}
STATUS_WORDS = {"status", "state", "normal", "ok", "now", "current", "condition", "health",
                "حالة", "طبيعي"}


# -------------------------------------------------------------------- helpers
def describe_feature(name):
    """'TP2_rolling_mean_6' -> 'TP2 (recent average)'."""
    base = next((s for s in SENSOR_INFO if name.startswith(s)), name)
    if "rolling_mean" in name:
        kind = "recent average"
    elif "rolling_std" in name:
        kind = "recent variability"
    elif "rate_of_change" in name:
        kind = "rate of change"
    else:
        kind = "raw value"
    return f"{base} ({kind})"


def _words(text):
    """Lower-case words; Arabic words also get a version without the leading 'ال'."""
    out = set()
    for t in re.findall(r"\w+", text.lower()):
        out.add(t)
        if t.startswith("ال") and len(t) > 3:
            out.add(t[2:])
    return out


def _fmt(x, digits=3):
    """Format a number safely (never crashes if the value is missing)."""
    return f"{x:.{digits}f}" if isinstance(x, (int, float)) else "unknown"


def detect_language(message):
    return "ar" if re.search(r"[\u0600-\u06FF]", message) else "en"


def sensors_in(message):
    m_clean = message.lower().replace("_", " ")
    found = []

    for s in SENSOR_INFO:
        sensor_name = s.lower().replace("_", " ")
        pattern = r"(?<!\w)" + re.escape(sensor_name) + r"(?!\w)"

        if re.search(pattern, m_clean):
            found.append(s)

    return found
def detect_intent(message):
    """The ORDER of these checks matters; answer_from_state() uses this function."""
    m = message.lower()
    w = _words(message)

    meaning_phrases = ["always", "necessarily", "same as", "mean a failure", "mean failure",
                       "دايما", "دائما", "بالضرورة", "يعني عطل"]
    if ("anomal" in m or "شاذ" in m or "شذوذ" in m) and any(p in m for p in meaning_phrases):
        return "anomaly_meaning"
    if w & FAIL_WORDS or "will it" in m:
        return "prediction"
    system_status_phrases = [
        "current system status",
        "system status",
        "overall system status",
        "حالة النظام الحالية",
        "حالة النظام بشكل عام"
    ]

    if any(phrase in m for phrase in system_status_phrases):
        return "system_status"
    if w & HELP_WORDS or "what can you" in m:
        return "help"
    if w & THRESHOLD_WORDS:
        return "threshold"

    found_sensors = sensors_in(message)
    
    highest_pressure_words = [
        "highest pressure reading",
        "which pressure is highest",
        "maximum pressure reading"
    ]

    lowest_pressure_words = [
        "lowest pressure reading",
        "which pressure is lowest",
        "minimum pressure reading"
    ]

    if any(phrase in m for phrase in highest_pressure_words):
        return "highest_pressure"

    if any(phrase in m for phrase in lowest_pressure_words):
        return "lowest_pressure"

    highest_words = [
        "highest current reading",
        "highest reading",
        "which sensor is highest",
        "maximum sensor reading",
        "أعلى قراءة",
        "أعلى حساس"
    ]

    lowest_words = [
        "lowest current reading",
        "lowest reading",
        "which sensor is lowest",
        "minimum sensor reading",
        "أقل قراءة",
        "أقل حساس"
    ]

    if any(phrase in m for phrase in highest_words):
        return "highest_sensor"

    if any(phrase in m for phrase in lowest_words):
        return "lowest_sensor"

    comparison_words = {
        "compare", "difference", "between",
        "higher", "lower", "versus",
        "قارن", "مقارنة", "الفرق", "بين"
    }

    if len(found_sensors) >= 2 and w & comparison_words:
        return "sensor_comparison"
    all_sensors_phrases = [
        "all sensors",
        "every sensor",
        "all sensor readings",
        "readings of all sensors",
        "كل الحساسات",
        "جميع الحساسات",
        "قراءات الحساسات كلها",
        "قراءات كل الحساسات"
    ]

    if any(phrase in m for phrase in all_sensors_phrases) or (
        ("all" in w or "every" in w) and "sensor" in m and "reading" in m
    ):
        return "sensor_value"

    if found_sensors:
        value_words = {
            "reading", "measurement", "value",
            "قيمة", "القراءة", "الحالية",
            "حاليا", "دلوقتي", "كام", "كم", "قد", "ايه", "now"
        }

        if w & value_words or any(
            phrase in m for phrase in ["قد إيه", "قد ايه", "right now"]
        ):
            return "sensor_value"

        return "sensor_info"

    if w & STREAM_WORDS:
        return "stream"
    if w & COUNT_WORDS:
        return "statistics"
    stream_phrases = [
    "receiving new sensor readings",
    "receiving readings",
    "receiving data",
    "data still coming in",
    "new readings coming in",
    "still receiving",
    "system receiving",
    "بيستقبل قراءات",
    "بيستقبل بيانات",
    "استقبال القراءات",
    "البيانات لسه بتوصل",
    "القراءات لسه بتوصل",
    "البيانات بتوصل",
    "القراءات بتوصل",
    "وصول قراءات جديدة"
    ]

    if any(phrase in m for phrase in stream_phrases):
        return "stream"
    latest_status_phrases = [
        "latest reading status",
        "status of latest reading",
        "current reading status",
        "status of the latest reading",
        "حالة آخر قراءة",
        "حالة القراءة الأخيرة",
        "حالة القراءة الحالية"
    ]

    if any(phrase in m for phrase in latest_status_phrases):
        return "status"
    if w & WHY_WORDS:
        return "explanation"
    if "anomal" in m or w & RECENT_WORDS:
        return "recent"
    if w & EXPLAIN_WORDS:
        return "explanation"
    if w & STATUS_WORDS:
        return "status"

    return "unknown"

# ----------------------------------------------------------------------- main
def answer_from_state(message, state):
    lang = detect_language(message)
    ar = lang == "ar"
    msg = MESSAGES[lang]
    intent = detect_intent(message)
    

    cfg = state.get("config") or {}
    st = state.get("stats") or {}
    lat = state.get("latest")
    anoms = state.get("anomalies") or []
    thr = cfg.get("threshold")
    waiting = msg["no_readings"] if not st.get("received") else msg["warmup"]

    if intent == "anomaly_meaning":
        return ANOMALY_MEANING[lang]

    # ---- intents that do NOT need any readings --------------------------------
    if intent == "prediction":
        if ar:
            return ("النظام الحالي بيكتشف القراءات غير الطبيعية أثناء وصولها، لكنه لا يتنبأ "
                    "بالأعطال المستقبلية ولا يحدد سبب حدوثها. ما زالت قدرة النظام على الإنذار "
                    "المبكر قيد التقييم، ولدينا 4 أعطال معروفة فقط في مجموعة البيانات، لذلك "
                    "لا يمكن تقديم تأكيد موثوق بشأن التنبؤ بالأعطال.")
        return ("This dashboard detects anomalies in the readings as they arrive. It does not "
                "predict failures or tell what will cause one. Early-warning ability is still "
                "being evaluated, and the dataset has only 4 known failures, so no firm claim "
                "can be made.")

    if intent == "help":
        return HELP_AR if ar else HELP

    if intent == "threshold":
        if ar:
            return (f"قيمة حد اكتشاف الشذوذ (Threshold) هي {_fmt(thr)}. وهي تمثل النسبة المئوية 99 "
                    "من أخطاء إعادة البناء على بيانات التحقق من فبراير 2020.")
        return (f"The anomaly threshold is {_fmt(thr)}: the 99th percentile of the "
                "reconstruction error on validation data (February 2020).")

    if intent in ("highest_sensor", "lowest_sensor"):
        if not lat or not lat.get("sensors"):
            return waiting

        # compare only sensors with the same unit (bar), otherwise oil temperature always wins
        readings = {n: v for n, v in lat["sensors"].items()
                    if v is not None and n in PRESSURE_SENSORS}
        if not readings:
            return waiting

        if intent == "highest_sensor":
            name, value = max(readings.items(), key=lambda item: item[1])
            label, label_ar = "Highest", "أعلى"
        else:
            name, value = min(readings.items(), key=lambda item: item[1])
            label, label_ar = "Lowest", "أقل"

        if ar:
            return f"{label_ar} قراءة ضغط (bar): {name} = {_fmt(value)}"
        return f"{label} pressure reading (bar): {name} = {_fmt(value)}"


    if intent in ("highest_pressure", "lowest_pressure"):
        if not lat or not lat.get("sensors"):
            return msg["no_scored"]

        pressure_sensors = [
            "TP2",
            "TP3",
            "DV_pressure",
            "Reservoirs"
        ]

        readings = {
            name: lat["sensors"].get(name)
            for name in pressure_sensors
            if lat["sensors"].get(name) is not None
        }

        if not readings:
            return msg["no_scored"]

        if intent == "highest_pressure":
            name, value = max(readings.items(), key=lambda item: item[1])
            label = "Highest pressure reading"
        else:
            name, value = min(readings.items(), key=lambda item: item[1])
            label = "Lowest pressure reading"

        return f"{label} (bar): {name} = {_fmt(value)}"

    if intent == "sensor_comparison":
        if not lat or not lat.get("sensors"):
            return waiting

        readings = lat["sensors"]
        names = sensors_in(message)
        if len(names) < 2:
            return waiting

        s1, s2 = names[0], names[1]
        v1, v2 = readings.get(s1), readings.get(s2)
        if v1 is None or v2 is None:
            return waiting

        if UNITS.get(s1) != UNITS.get(s2):
            if ar:
                return (f"لا يمكن مقارنة {s1} ({UNITS.get(s1)}) و{s2} ({UNITS.get(s2)}) "
                        "مباشرة لأن وحدات القياس مختلفة.")
            return (f"{s1} ({UNITS.get(s1)}) and {s2} ({UNITS.get(s2)}) have different units, "
                    "so they cannot be compared directly.")

        difference = abs(v1 - v2)
        higher = s1 if v1 > v2 else s2 if v2 > v1 else None
        if ar:
            comparison = f"{higher} أعلى." if higher else "القراءتان متساويتان."
            return f"{s1}: {_fmt(v1)}\n{s2}: {_fmt(v2)}\nالفرق: {_fmt(difference)}\n{comparison}"
        comparison = f"{higher} is higher." if higher else "Both readings are equal."
        return f"{s1}: {_fmt(v1)}\n{s2}: {_fmt(v2)}\nDifference: {_fmt(difference)}\n{comparison}"

    if intent == "sensor_value":
        if not lat or not lat.get("sensors"):
            return waiting

        readings = lat["sensors"]

        all_sensors = any(
            phrase in message.lower()
            for phrase in [
                "all sensors",
                "every sensor",
                "all sensor readings",
                "readings of all sensors",
                "كل الحساسات",
                "جميع الحساسات",
                "قراءات الحساسات كلها",
                "قراءات كل الحساسات"
            ]
        )

        if all_sensors or not sensors_in(message):
            names = list(readings.keys())
        else:
            names = sensors_in(message)

        if not names:
            return waiting

        return "\n".join(
            f"{s}: {_fmt(readings.get(s))}"
            for s in names
        )

    if intent == "sensor_info":
        return "\n".join(f"{s}: {SENSOR_INFO[s]}." for s in sensors_in(message))
    
    if intent == "unknown":
        return msg["unknown"]

    # ---- intents that need readings ----------------------------------------
    if not st.get("received"):
        return msg["no_readings"]

    if intent == "stream":
        last_message = st.get("last_message_time")

        receiving = (
            last_message is not None
            and time.time() - last_message <= 10
        )

        if st.get("ended"):
            status = "الناشر انتهى من إرسال البيانات." if ar else "The publisher has finished sending the data."
        elif receiving:
            status = "النظام يستقبل قراءات جديدة حاليًا." if ar else "The system is currently receiving new sensor readings."
        elif st.get("connected"):
            status = "الاتصال قائم، لكن لم تصل قراءات جديدة خلال آخر 10 ثوانٍ." if ar else "Connected, but no new readings have arrived in the last 10 seconds."
        else:
            status = "الاتصال بالـ MQTT broker غير مؤكد." if ar else "The MQTT connection is not confirmed."

        if ar:
            return (f"عدد القراءات المستلمة حتى الآن: {st.get('received', 0)} "
                    f"(قراءات التجهيز: {st.get('warmup', 0)}، "
                    f"قراءات غير صالحة: {st.get('invalid', 0)}). {status}")

        return (f"{st.get('received', 0)} readings received so far "
                f"({st.get('warmup', 0)} warm-up, {st.get('invalid', 0)} invalid). {status}")
    if intent == "statistics":
        scored = st.get("scored", 0)
        anomalies = st.get("anomalies", 0)
        rate = 100 * anomalies / scored if scored else 0
        if ar:
            return (f"تم تحليل {scored} قراءة حتى الآن، وتم تصنيف {anomalies} منها "
                    f"كقراءات شاذة بنسبة {rate:.1f}%.")
        return f"{scored} readings scored so far, {anomalies} flagged as anomalies ({rate:.1f}%)."

    if intent == "explanation":
        if not lat or not lat.get("top_features"):
            return msg["no_scored"]
        top_features = lat["top_features"][:3]
        if ar:
            top = "، ".join(f"{describe_feature(n)} بنسبة {f * 100:.0f}%" for n, f in top_features)
            return (f"أكثر العوامل مساهمة في خطأ إعادة البناء في آخر قراءة هي: {top}.\n"
                    "هذه العوامل توضح أين وجد النموذج سلوكًا غير معتاد، "
                    "لكنها لا تثبت السبب الحقيقي للعطل.")
        top = ", ".join(f"{describe_feature(n)} {f * 100:.0f}%" for n, f in top_features)
        return ("For the latest reading, the features that contribute most to the reconstruction "
                f"error are: {top}. (This shows where the model finds the readings unusual; "
                "it does not prove the cause.)")

    if intent == "recent":
        if not anoms:
            return msg["no_anomalies"]
        if ar:
            lines = [f"- {a['t']}: الخطأ {_fmt(a['error'])}، "
                     f"أبرز عامل مساهم: {describe_feature(a['top_feature'])}" for a in anoms[:5]]
            return "أحدث القراءات الشاذة:\n" + "\n".join(lines) + "\n" + NOTE_AR
        lines = [f"- {a['t']}: error {_fmt(a['error'])}, top feature {describe_feature(a['top_feature'])}"
                 for a in anoms[:5]]
        return "Most recent anomalies:\n" + "\n".join(lines) + "\n" + NOTE
    if intent == "system_status":
        scored = st.get("scored", 0)
        anomalies = st.get("anomalies", 0)
        rate = 100 * anomalies / scored if scored else 0

        if st.get("ended"):
            stream_status = "الناشر انتهى من إرسال البيانات." if ar else "Publisher finished sending data."
        elif st.get("connected"):
            stream_status = "الاتصال بـ MQTT قائم." if ar else "MQTT connected."
        else:
            stream_status = "الاتصال بـ MQTT غير مؤكد." if ar else "MQTT connection not confirmed."

        if not lat:
            latest_status = "لا توجد قراءة محللة بعد." if ar else "No scored readings yet."
        elif ar:
            latest_status = "شاذة" if lat["is_anomaly"] else "طبيعية"
        else:
            latest_status = "ANOMALY" if lat["is_anomaly"] else "Normal"

        if ar:
            return (f"ملخص حالة النظام:\n"
                    f"- آخر قراءة: {latest_status}\n"
                    f"- عدد القراءات المحللة: {scored}\n"
                    f"- القراءات الشاذة: {anomalies} ({rate:.1f}%)\n"
                    f"- حد الاكتشاف (Threshold): {_fmt(thr)}\n"
                    f"- حالة البث: {stream_status}")
        return (f"System status summary:\n"
                f"- Latest reading: {latest_status}\n"
                f"- Total scored readings: {scored}\n"
                f"- Detected anomalies: {anomalies} ({rate:.1f}%)\n"
                f"- Threshold: {_fmt(thr)}\n"
                f"- Stream status: {stream_status}")
    if intent == "status":
        if not lat:
            return msg["warmup"]
        if ar:
            word = "شاذة" if lat["is_anomaly"] else "طبيعية"
            return (f"آخر قراءة ({lat['timestamp']}) {word}.\n"
                    f"خطأ إعادة البناء: {_fmt(lat['error'])}.\n"
                    f"حد اكتشاف الشذوذ (Threshold): {_fmt(thr)}.\n{NOTE_AR}")
        word = "an ANOMALY" if lat["is_anomaly"] else "normal"
        return (f"The latest reading ({lat['timestamp']}) is {word}: "
                f"error {_fmt(lat['error'])} vs threshold {_fmt(thr)}. {NOTE}")

    return msg["unknown"]



if __name__ == "__main__":
    fake = {
        "config": {"threshold": 1.065},
        "stats": {
            "received": 100,
            "scored": 95,
            "anomalies": 7,
            "warmup": 5,
            "invalid": 0,
            "ended": False,
            "connected": True,
            "last_message_time": time.time()
        },
        "latest": {
            "timestamp": "2020-06-05 10:15:00",
            "is_anomaly": True,
            "error": 2.4,
            "top_features": [
                ("DV_pressure_rolling_mean_6", 0.6),
                ("H1_rate_of_change", 0.2)
            ]
        },
        "anomalies": [
            {
                "t": "2020-06-05 10:15:00",
                "error": 2.4,
                "top_feature": "DV_pressure_rolling_mean_6"
            }
        ],
    }

    tests = [
        "status",
        "What is the current condition?",
        "هل النظام طبيعي؟",
        "إيه حالة الكمبروسر؟",
        "why",
        "Why is this reading abnormal?",
        "which sensor caused it?",
        "which features?",
        "كام عدد الإنذارات؟",
        "هل النظام متصل؟",
        "What is the threshold?",
        "Will it fail?",
        "اعرض آخر الإنذارات",
        "Show recent anomalies",
        "ليه القراءة دي شاذة؟",
        "what is TP2?",
        "What is the current system status?",
        "Is the system currently receiving new sensor readings?",
        "Is data still coming in?",
        "Is the publisher sending data?",
        "هل النظام بيستقبل قراءات جديدة؟",
        "هل البيانات لسه بتوصل؟",
        "هل البث شغال؟",
        "What is the latest reading status?",
        "What can you tell me about the current system status?",
        "Compare TP2 and TP3 readings",
        "What is the difference between TP2 and TP3?",
        "Which pressure is higher, TP2 or TP3?"
    ]

    for q in tests:
        print(f"{q!r:55} -> {detect_intent(q)}")

    print("\n--- STREAM RESPONSE TEST ---")

    q = "Is the system currently receiving new sensor readings?"
    print("Question:", q)
    print("Intent:", detect_intent(q))
    print("Answer:", answer_from_state(q, fake))