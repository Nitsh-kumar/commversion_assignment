"""Standalone Streamlit frontend talking strictly to the FastAPI backend over HTTP."""

from __future__ import annotations

from base64 import b64encode
from datetime import datetime
import os
from pathlib import Path
import re
import sys

from dotenv import load_dotenv
import httpx

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from frontend.client import ChatbotApiClient

DEFAULT_BACKEND_URL = "http://localhost:8000"
HISTORY_COOKIE = "ashcombe_chats"
HISTORY_LIMIT = 20
HISTORY_MAX_AGE_SECONDS = 30 * 24 * 60 * 60


def resolve_backend_url() -> str:
    """Resolve FastAPI backend URL from BACKEND_API_URL (or legacy CHATBOT_API_URL)."""
    return (
        os.getenv("BACKEND_API_URL", "").strip()
        or os.getenv("CHATBOT_API_URL", "").strip()
        or DEFAULT_BACKEND_URL
    )


def _mask_lead_state(state: dict[str, object]) -> dict[str, object]:
    """Mask phone and email fields before displaying lead state."""
    masked = dict(state)
    phone = masked.get("phone")
    if isinstance(phone, str) and len(phone) > 4:
        masked["phone"] = f"{'*' * (len(phone) - 4)}{phone[-4:]}"
    email = masked.get("email")
    if isinstance(email, str) and "@" in email:
        local, domain = email.split("@", 1)
        prefix = local[0] if local else ""
        masked["email"] = f"{prefix}***@{domain}"
    return masked


def _parse_history_cookie(value: str | None) -> list[str]:
    """Return the well-formed session ids in the history cookie, most recent first."""
    ids = [sid for sid in (value or "").split(".") if re.fullmatch(r"[0-9a-f]{32}", sid)]
    return list(dict.fromkeys(ids))[:HISTORY_LIMIT]


def _history_cookie_script(session_ids: list[str]) -> str:
    """Return a script that remembers these sessions in the visitor's browser."""
    value = ".".join(_parse_history_cookie(".".join(session_ids)))
    return (
        f"<script>document.cookie = '{HISTORY_COOKIE}={value}; path=/; "
        f"max-age={HISTORY_MAX_AGE_SECONDS}; SameSite=Lax'"
        " + (location.protocol === 'https:' ? '; Secure' : '');</script>"
    )


def _chat_title(chat: dict) -> str:
    state = chat["state"]
    if state.get("selected_property_id"):
        return f"Property {state['selected_property_id']}"
    subject = {"buy": "Buying a home", "sell": "Selling a property"}.get(state.get("intent"))
    if subject:
        return f"{subject} in {state['postcode']}" if state.get("postcode") else subject
    if state.get("visitor_name"):
        return f"Chat with {state['visitor_name']}"
    return "Property enquiry" if len(chat["messages"]) > 1 else "New conversation"


def render_app() -> None:
    import streamlit as st

    load_dotenv(_REPO_ROOT / ".env")
    assets = Path(__file__).parent
    st.set_page_config(page_title="Ashcombe & Rowe Estates", layout="wide")
    st.html(assets / "style.css")
    client = ChatbotApiClient(base_url=resolve_backend_url())
    session = st.session_state
    chats = session.setdefault("chats", {})

    def activate(sid):
        session.active = sid
        session.prompt = chats[sid].pop("draft", "")

    def new_chat():
        # Reuse an untouched greeting instead of filling history with empty chats.
        for sid, chat in chats.items():
            if len(chat["messages"]) == 1 and not chat.get("expired"):
                activate(sid)
                return
        try:
            payload = client.start_session()
        except httpx.HTTPError:
            session.notice = "We couldn’t start a chat. Please try again in a moment."
            return
        sid = payload["session_id"]
        chats[sid] = {
            "messages": [{"role": "assistant", "content": payload["greeting"]}],
            "state": payload["state"],
            "updated": datetime.now(),
        }
        activate(sid)

    def restore_chats():
        remembered = _parse_history_cookie(st.context.cookies.get(HISTORY_COOKIE))
        session.unloaded = []
        for index, sid in enumerate(remembered):
            try:
                saved = client.get_session(sid)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code != 404:  # 404: deleted by the retention policy
                    session.unloaded.append(sid)
                continue
            except httpx.HTTPError:
                # Backend unreachable: keep the ids so a later refresh can restore them.
                session.unloaded.extend(remembered[index:])
                break
            chats[sid] = {
                "messages": saved["messages"],
                "state": saved["state"],
                "updated": datetime.fromisoformat(saved["updated_at"]).astimezone().replace(tzinfo=None),
            }
        if chats:
            activate(max(chats, key=lambda k: chats[k]["updated"]))

    if not chats:
        restore_chats()
    if not chats:
        new_chat()

    with st.sidebar:
        st.html('<div class="history-title">Chat history</div>')
        st.button("New chat", icon=":material/add:", type="primary", width="stretch", on_click=new_chat)
        if chats:
            st.html('<div class="recent">Recent conversations</div>')
        for sid in sorted(chats, key=lambda k: chats[k]["updated"], reverse=True):
            chat = chats[sid]
            selected = sid == session.active
            with st.container(key=("current_" if selected else "past_") + sid):
                st.button(
                    _chat_title(chat), icon=":material/chat_bubble_outline:", key=sid,
                    help=chat["updated"].strftime("%d %b, %H:%M"), width="stretch",
                    on_click=activate, args=(sid,),
                )
        st.caption("Chats are kept in this browser for up to 30 days.")

    def artwork(name, alt=""):
        src = b64encode((assets / f"{name}.svg").read_bytes()).decode()
        st.html(f'<img class="{name}" alt="{alt}" src="data:image/svg+xml;base64,{src}">')

    artwork("brand", "Ashcombe &amp; Rowe Estates")
    if chats:
        recent = sorted(chats, key=lambda k: chats[k]["updated"], reverse=True)
        st.html(
            _history_cookie_script(recent + session.get("unloaded", [])),
            unsafe_allow_javascript=True,
        )
    if notice := session.pop("notice", None):
        st.warning(notice)
    if not chats:
        st.button("Try again")
        return

    chat = chats[session.active]
    messages = chat["messages"]
    if "draft" in chat:
        session.prompt = chat.pop("draft")
    step = chat["state"]["current_step"]
    welcome = len(messages) == 1 and not chat.get("expired")

    def fill(text):
        session.prompt = text

    def suggestions(options):
        with st.container(key="suggestions", horizontal=True, horizontal_alignment="center", gap="small"):
            for label, icon, text in options:
                if welcome:
                    st.button(label, icon=f":material/{icon}:", on_click=fill, args=(text,))
                elif st.button(label, icon=f":material/{icon}:"):
                    return text
        return None

    def message(role, content):
        avatar = ":material/home_work:" if role == "assistant" else ":material/person:"
        with st.chat_message(role, avatar=avatar):
            st.text(content)

    if welcome:
        with st.container(key="welcome"):
            artwork("terrace")
            st.html("<h1>How can I help you?</h1><p>Welcome to Ashcombe &amp; Rowe Estates. May I have your name?</p>")
            raw = st.chat_input("Type your name or ask a question…", key="prompt")
            suggestions([
                ("Buy a home", "home", "I want to buy a home. My name is "),
                ("Sell a property", "sell", "I want to sell a property. My name is "),
                ("Branch hours", "schedule", "What are your opening hours?"),
            ])
    else:
        with st.container(key="thread"):
            for item in messages:
                message(item["role"], item["content"])
            if chat.get("expired") or step == "ENDED":
                st.info("This chat has expired." if chat.get("expired") else "This conversation has ended.")
                st.button("Start a new chat", on_click=new_chat)
                return
            choices = {
                "BUY_OR_SELL": ("Buy", "Sell"),
                "SPECIFIC_PROPERTY": ("Yes", "No"),
                "NEW_OR_RESALE": ("New build", "Resale"),
                "E3_REASSIST": ("Yes", "No"),
            }
            choice = None
            if step in choices:
                choice = suggestions([(value, "arrow_outward", value) for value in choices[step]])
        raw = st.chat_input("Type a message…", key="prompt") or choice

    if raw and (prompt := raw.strip()):
        message("user", prompt)
        try:
            with st.spinner("Preparing your reply…"):
                data = client.send_message(session.active, prompt)
        except httpx.HTTPError as exc:
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 404:
                chat["expired"] = True
            else:
                chat["draft"] = prompt
                session.notice = "Your message couldn’t be sent. Please try again."
            st.rerun()
        messages.extend([
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": data["reply"]},
        ])
        chat.update(state=data["state"], updated=datetime.now())
        st.rerun()


if __name__ == "__main__":
    render_app()

