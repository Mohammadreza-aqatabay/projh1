
import os
import streamlit as st
import openai

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

load_dotenv()

st.set_page_config(
    page_title="مصاحبه‌گر هوشمند",
    page_icon="🎯",
    layout="wide"
)

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

MODEL = "openai/gpt-oss-120b"


class Report(BaseModel):
    score: int = Field(ge=0, le=100)
    strength: str
    improvement: str
    summary: str


defaults = {
    "history": [],
    "messages": [],
    "topic": "",
    "level": "",
    "language": "",
    "max_questions": 5,
    "answered": 0,
    "started": False,
    "finished": False,
    "report": None,
    "input_tokens": 0,
    "output_tokens": 0
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Vazirmatn', sans-serif;
}

.stApp {
    direction: rtl;
    text-align: right;
}

[data-testid="stSidebar"] {
    direction: rtl;
    text-align: right;
}

.stButton button {
    border-radius: 10px;
    min-height: 42px;
    font-weight: 600;
}

[data-testid="stChatMessage"] {
    direction: rtl;
    text-align: right;
}
</style>
""", unsafe_allow_html=True)

def update_tokens(response):
    if response.usage:
        st.session_state.input_tokens += response.usage.input_tokens
        st.session_state.output_tokens += response.usage.output_tokens


def get_instructions():

    language = st.session_state.language

    return f"""
    تو یک مصاحبه‌گر فنی حرفه‌ای هستی.

    زبان تمام مکالمات: {language}

    موضوع مصاحبه: {st.session_state.topic}

    سطح تجربه داوطلب: {st.session_state.level}

    تعداد کل سؤالات: {st.session_state.max_questions}

    قوانین:

    1. در هر مرحله فقط یک سؤال بپرس.
    2. سؤالات فقط مرتبط با موضوع مصاحبه باشند.
    3. دشواری سؤالات متناسب با سطح داوطلب باشد.
    4. از مفاهیم پایه، عملی و سناریوهای واقعی استفاده کن.
    5. قبل از پاسخ داوطلب جواب صحیح را نگو.
    6. پاسخ هر سؤال را بررسی و بازخورد کوتاه ارائه کن.
    7. در صورت عملکرد خوب، به‌تدریج دشواری را افزایش بده.
    8. از تکرار سؤالات خودداری کن.
    9. لحن حرفه‌ای و دوستانه داشته باش.
    10. پس از هر پاسخ، در صورت باقی‌ماندن سؤال،
        سؤال بعدی را مطرح کن.
    11. از پرسیدن سؤال خارج از سطح تجربه خودداری کن.
    """


def ask_question(history):

    response_box = st.empty()
    full_text = ""

    try:
        with client.responses.stream(
            model=MODEL,
            instructions=get_instructions(),
            input=history,
            max_output_tokens=500,
            temperature=0.7
        ) as stream:

            for event in stream:

                if event.type == "response.output_text.delta":
                    full_text += event.delta
                    response_box.markdown(full_text)

                elif event.type in (
                    "response.failed",
                    "response.incomplete",
                    "error"
                ):
                    raise RuntimeError("پاسخ کامل دریافت نشد.")

            response = stream.get_final_response()

        if response.status != "completed":
            raise RuntimeError("پاسخ کامل نشده است.")

        update_tokens(response)
        return response.output_text

    except Exception as e:
        st.error(f"خطا در ارتباط با مدل: {e}")
        return None


def generate_report():
    response = client.responses.parse(
        model=MODEL,
        input=[
            {
                "role": "system",
                "content": """
                تو یک ارزیاب فنی هستی.
                تاریخچه مصاحبه را بررسی کن و عملکرد داوطلب را ارزیابی کن.

                وظیفه تو فقط تولید گزارش نهایی است.
                سؤال جدید نپرس.
                مصاحبه را ادامه نده.
                پاسخ‌ها را بر اساس دقت فنی ارزیابی کن.
                امتیاز باید بین 0 تا 100 باشد.
                """
            },
            *st.session_state.history,
            {
                "role": "user",
                "content": """
                اکنون گزارش نهایی مصاحبه را تولید کن.
                نقاط قوت، نقاط قابل بهبود و جمع‌بندی را بنویس.
                """
            }
        ],
        text_format=Report
    )

    return response.output_parsed


def reset_interview():

    for key, value in defaults.items():
        st.session_state[key] = value

st.title("🎯 مصاحبه‌گر هوشمند")
st.caption("سامانه شبیه‌سازی و ارزیابی مصاحبه‌های فنی")

st.divider()

with st.sidebar:

    st.header("تنظیمات مصاحبه")

    if not st.session_state.started:

        topic = st.text_input(
            "موضوع مصاحبه",
            placeholder="مثلاً Python، هوش مصنوعی، React..."
        )

        level = st.selectbox(
            "سطح تجربه",
            [
                "کارآموز",
                "مبتدی",
                "متوسط",
                "پیشرفته",
                "متخصص"
            ]
        )

        language = st.selectbox(
            "زبان مصاحبه",
            ["فارسی", "English"]
        )

        question_count = st.number_input(
            "تعداد سؤالات",
            min_value=1,
            max_value=30,
            value=5,
            step=1
        )

        if st.button("شروع مصاحبه", use_container_width=True):

            if not topic.strip():
                st.warning("لطفاً موضوع مصاحبه را وارد کن.")

            else:
                st.session_state.topic = topic.strip()
                st.session_state.level = level
                st.session_state.language = language
                st.session_state.max_questions = int(question_count)

                st.session_state.history = [{
                    "role": "user",
                    "content": (
                        f"مصاحبه را شروع کن. "
                        f"موضوع: {topic}. "
                        f"سطح: {level}. "
                        f"تعداد سؤالات: {question_count}. "
                        "سؤال اول را بپرس."
                    )
                }]

                st.session_state.started = True
                st.rerun()

    else:

        st.write(f"موضوع: {st.session_state.topic}")
        st.write(f"سطح: {st.session_state.level}")
        st.write(f"زبان: {st.session_state.language}")

        st.write(
            f"سؤال {st.session_state.answered} "
            f"از {st.session_state.max_questions}"
        )

        if st.button("انصراف از مصاحبه", use_container_width=True):
            reset_interview()
            st.rerun()

if (
    st.session_state.started
    and not st.session_state.messages
    and not st.session_state.finished
):

    with st.spinner("در حال آماده‌سازی مصاحبه..."):

        question = ask_question(st.session_state.history)

    if question:

        st.session_state.history.append({
            "role": "assistant",
            "content": question
        })

        st.session_state.messages.append({
            "role": "assistant",
            "content": question
        })

        st.rerun()

    else:
        st.stop()


if st.session_state.started and not st.session_state.finished:

    st.subheader("مصاحبه")

    st.progress(
        st.session_state.answered / st.session_state.max_questions,
        text=f"پیشرفت: {st.session_state.answered} از {st.session_state.max_questions}"
    )

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    answer = st.chat_input("پاسخ خود را بنویسید...")

    if answer:

        st.session_state.history.append({
            "role": "user",
            "content": answer
        })

        st.session_state.messages.append({
            "role": "user",
            "content": answer
        })

        st.session_state.answered += 1

        if st.session_state.answered >= st.session_state.max_questions:

            st.session_state.finished = True

        else:

            with st.spinner("مصاحبه‌گر در حال بررسی پاسخ است..."):

                question = ask_question(st.session_state.history)

            if question:

                st.session_state.history.append({
                    "role": "assistant",
                    "content": question
                })

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": question
                })

            else:
                st.error("سؤال بعدی دریافت نشد.")

        st.rerun()
        
    st.divider()

    if st.button("پایان مصاحبه و دریافت گزارش", use_container_width=True):

        if st.session_state.answered == 0:
            st.warning("هنوز پاسخی ثبت نشده است.")
        else:
            st.session_state.finished = True
            st.rerun()

if st.session_state.finished:

    if st.session_state.report is None:

        with st.spinner("در حال ارزیابی عملکرد..."):

            try:
                st.session_state.report = generate_report()

            except (openai.APIError, ValueError) as e:
                st.error(f"خطا در تولید گزارش: {e}")
                st.stop()

            except Exception as e:
                st.error(f"خطا: {e}")
                st.stop()

    report = st.session_state.report

    st.divider()
    st.header("گزارش نهایی مصاحبه")

    col1, col2, col3 = st.columns(3)

    col1.metric("امتیاز", f"{report.score}/100")
    col2.metric("تعداد پاسخ‌ها", st.session_state.answered)
    col3.metric("سطح", st.session_state.level)

    st.progress(report.score / 100)

    st.subheader("نقاط قوت")
    st.success(report.strength)

    st.subheader("زمینه‌های بهبود")
    st.warning(report.improvement)

    st.subheader("جمع‌بندی")
    st.info(report.summary)

    st.divider()

    st.subheader("مصرف توکن")

    col1, col2, col3 = st.columns(3)

    total = (
        st.session_state.input_tokens
        + st.session_state.output_tokens
    )

    col1.metric("ورودی", st.session_state.input_tokens)
    col2.metric("خروجی", st.session_state.output_tokens)
    col3.metric("مجموع", total)

    report_text = f"""
گزارش مصاحبه

موضوع: {st.session_state.topic}
سطح: {st.session_state.level}
زبان: {st.session_state.language}

امتیاز: {report.score}/100

نقاط قوت:
{report.strength}

زمینه‌های بهبود:
{report.improvement}

جمع‌بندی:
{report.summary}

تعداد پاسخ‌ها: {st.session_state.answered}
توکن ورودی: {st.session_state.input_tokens}
توکن خروجی: {st.session_state.output_tokens}
مجموع توکن: {total}
"""

    st.download_button(
        "دانلود گزارش مصاحبه",
        data=report_text,
        file_name="interview_report.txt",
        mime="text/plain",
        use_container_width=True
    )

    if st.button("شروع مصاحبه جدید", use_container_width=True):
        reset_interview()
        st.rerun()
# نمونه با رابط کار بری streamlit