import json
import re
from datetime import datetime, timedelta
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="Intelligent Room Booking Assistant", layout="wide")
st.title("Intelligent Room Booking Assistant")
st.markdown("Live NLU intent classification, entity extraction (NER), and slot-filling state management powered by `skill-Room-Booking.json`.")

# 1. Load skill JSON & train Intent Classifier
@st.cache_resource
def load_skill_and_model():
    with open("skill-Room-Booking.json", "r", encoding="utf-8") as f:
        skill = json.load(f)

    texts, labels = [], []
    for item in skill["intents"]:
        for ex in item["examples"]:
            texts.append(ex["text"].lower())
            labels.append(item["intent"])

    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("clf", LogisticRegression(C=5.0, max_iter=500)),
    ])
    model.fit(texts, labels)

    entities = {}
    for ent in skill["entities"]:
        ent_name = ent["entity"]
        val_map = {}
        for v in ent.get("values", []):
            canonical = v["value"]
            val_map[canonical.lower()] = canonical
            for syn in v.get("synonyms", []):
                val_map[syn.lower()] = canonical
        entities[ent_name] = val_map

    return model, entities

model, entity_maps = load_skill_and_model()

# 2. Entity Extraction (NER)
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

def extract_entities(text):
    t = text.lower().strip()
    found = {}

    # Dictionary-based entities (holiday, landmark, reply)
    for ent_name in ["holiday", "landmark", "reply"]:
        for phrase, canonical in sorted(entity_maps.get(ent_name, {}).items(), key=lambda x: -len(x[0])):
            if re.search(rf"\b{re.escape(phrase)}\b", t):
                found[ent_name] = canonical
                break

    # Date extraction (today, tomorrow, weekdays, or YYYY-MM-DD / DD/MM/YYYY)
    today = datetime.now().date()
    if "today" in t or "tonight" in t:
        found["date"] = today
    elif "tomorrow" in t:
        found["date"] = today + timedelta(days=1)
    elif "yesterday" in t:
        found["date"] = today - timedelta(days=1)
    else:
        for idx, day in enumerate(WEEKDAYS):
            if day in t:
                days_ahead = (idx - today.weekday()) % 7
                days_ahead = 7 if days_ahead == 0 else days_ahead
                found["date"] = today + timedelta(days=days_ahead)
                break
        if "date" not in found:
            m = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", t)
            if m:
                try:
                    found["date"] = datetime.strptime(m.group(1), "%Y-%m-%d").date()
                except ValueError:
                    pass

    # Time extraction (e.g., 11am, 2:30 pm, 14:00)
    m_time = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", t)
    if m_time:
        hr = int(m_time.group(1))
        mn = int(m_time.group(2) or 0)
        mer = m_time.group(3)
        if mer == "pm" and hr != 12:
            hr += 12
        elif mer == "am" and hr == 12:
            hr = 0
        if 0 <= hr <= 23 and 0 <= mn <= 59:
            found["time"] = f"{hr:02d}:{mn:02d}"
    else:
        m_24 = re.search(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", t)
        if m_24:
            found["time"] = f"{int(m_24.group(1)):02d}:{int(m_24.group(2)):02d}"

    # Phone extraction (10+ digits)
    m_phone = re.search(r"(\+?\d[\d\s\-]{8,14}\d)", t)
    if m_phone:
        digits = re.sub(r"\D", "", m_phone.group(1))
        if len(digits) >= 10:
            found["phone"] = m_phone.group(1).strip()

    return found

def predict_intent(text):
    probs = model.predict_proba([text.lower()])[0]
    best_idx = probs.argmax()
    return model.classes_[best_idx], float(probs[best_idx])

# 3. Session State Initialization
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello, I’m an AI room booking virtual assistant. I can help with directions to our hotel, hours of operation, and booking a room.",
        }
    ]
if "booking_active" not in st.session_state:
    st.session_state.booking_active = False
if "slots" not in st.session_state:
    st.session_state.slots = {"date": None, "time": None, "confirm": None, "phone": None}
if "last_nlu" not in st.session_state:
    st.session_state.last_nlu = {"intent": None, "confidence": 0.0, "entities": {}}
if "bookings_log" not in st.session_state:
    st.session_state.bookings_log = []

def reset_slots():
    st.session_state.booking_active = False
    st.session_state.slots = {"date": None, "time": None, "confirm": None, "phone": None}

# 4. Dialog Engine (mirrors skill-Room-Booking.json)
def handle_message(user_text):
    intent, conf = predict_intent(user_text)
    ents = extract_entities(user_text)
    st.session_state.last_nlu = {
        "intent": intent,
        "confidence": round(conf, 3),
        "entities": {k: str(v) for k, v in ents.items()},
    }

    # Global Cancel during booking
    if st.session_state.booking_active and intent == "Cancel" and conf >= 0.45:
        reset_slots()
        return "OK. Canceling your request... Let me know how else I can help."

    # Active Slot-Filling Flow
    if st.session_state.booking_active or (intent == "Room_Bookings" and conf >= 0.35):
        st.session_state.booking_active = True
        slots = st.session_state.slots

        # Fill date
        if "date" in ents and slots["date"] is None:
            if ents["date"] < datetime.now().date():
                return "Looks like you're trying to book a room in the past. Please enter a valid future date."
            slots["date"] = ents["date"]

        # Fill time (must be 11:00 to 17:00)
        if "time" in ents and slots["time"] is None:
            hr = int(ents["time"].split(":")[0])
            if hr < 11 or hr > 17:
                return "We only accept bookings between 11am and 5pm. What time would you like to come in?"
            slots["time"] = ents["time"]

        # Prompt for missing date/time
        if slots["date"] is None:
            return "What day would you like to come in? (e.g., tomorrow, Friday, or 2026-12-25)"
        if slots["time"] is None:
            day_str = slots["date"].strftime("%A, %b %d")
            return f"What time on **{day_str}** do you want to come in? (11am – 5pm)"

        # Confirmation step
        if slots["confirm"] is None:
            if "reply" in ents:
                if ents["reply"] == "yes":
                    slots["confirm"] = "yes"
                else:
                    slots["date"] = None
                    slots["time"] = None
                    return "Sorry... let's try again. What day would you like to come in?"
            else:
                day_str = slots["date"].strftime("%A, %b %d")
                return f"Let me confirm: You want a room booking for **{day_str}** at **{slots['time']}**. Is this correct? (Yes/No)"

        # Phone number step
        if slots["phone"] is None:
            if "phone" in ents:
                slots["phone"] = ents["phone"]
            else:
                return "Perfect! I'll just need a phone number to hold your reservation."

        # Complete booking & log webhook payload
        payload = {
            "date": str(slots["date"]),
            "time": slots["time"],
            "phone": slots["phone"],
            "status": "Confirmed (Webhook Triggered)",
        }
        st.session_state.bookings_log.append(payload)
        reset_slots()
        return f"Thanks! Let me check availability... Your booking for **{payload['date']}** at **{payload['time']}** (Phone: `{payload['phone']}`) is confirmed. One of our staff will contact you shortly."

    # Standard Intents
    if conf < 0.25:
        return "I didn't understand that. Can you try again? (Ask about hours, directions, or booking a room.)"

    if intent == "General_Greetings":
        hr = datetime.now().hour
        if 4 <= hr < 12:
            return "Hello! Good morning. How can I help you today?"
        elif 12 <= hr < 17:
            return "Hello! Good afternoon. How can I help?"
        return "Hello! Good evening. How can I help this evening?"

    if intent == "Hotel_Hours":
        if ents.get("holiday") in ["christmas", "new years"]:
            return f"We are closed on **{ents['holiday'].title()}**."
        if "holiday" in ents:
            return f"We are open on **{ents['holiday'].title()}** during regular hours."
        if "date" in ents:
            day_name = ents["date"].strftime("%A")
            if day_name in ["Saturday", "Sunday"]:
                return f"Our hours on **{day_name}** are 11am to 6pm."
            return f"We are open on **{day_name}** from 10am until 8pm."
        return "Our hours are Monday to Friday 10am to 8pm, and Saturday & Sunday 11am to 6pm."

    if intent == "Hotel_Location":
        if ents.get("landmark") == "Mahatma Gandhi Statue":
            return "To reach our hotel from **Mahatma Gandhi Statue**, take the subway near the statue, turn right in the subway, and take the elevator—you'll find our hotel on your left."
        if ents.get("landmark") == "Chennai Lighthouse":
            return "To reach our hotel from **Chennai Lighthouse**, walk towards Anna Pillar and take a right—you'll find our hotel on your left."
        return "Our address is **No.12, Marina Chatbot Hotel, Marina Main Road, Chennai 60001**."

    if intent == "Help":
        return "I can tell you about our hotel location and opening hours, or help you set up a room reservation."

    if intent == "Thanks":
        return "You're welcome! Just let me know if you need anything else."

    if intent == "Goodbye":
        return "Goodbye! Have a great day."

    return "I didn't understand that. Can you try again?"

# 5. Sidebar: Live NLU & State Inspector
with st.sidebar:
    st.header("Live NLU & State Inspector")
    st.subheader("Last Message Analysis")
    st.json(st.session_state.last_nlu)

    st.subheader("Active Booking Slots")
    st.json({k: str(v) if v else None for k, v in st.session_state.slots.items()})

    if st.session_state.bookings_log:
        st.subheader("Completed Bookings (Webhook Log)")
        st.json(st.session_state.bookings_log)

    if st.button("Reset Conversation"):
        st.session_state.messages = [st.session_state.messages[0]]
        reset_slots()
        st.rerun()

# 6. Chat Interface
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Try: 'Book a room', 'Where are you located?', or 'What are your hours?'"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    reply = handle_message(prompt)
    st.session_state.messages.append({"role": "assistant", "content": reply})
    with st.chat_message("assistant"):
        st.markdown(reply)
    st.rerun()
