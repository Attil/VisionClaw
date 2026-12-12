"""Additional Gemini-powered and personal tools for VisionClaw (Polish assistive edition).

Includes:
1. Detailed photo analysis using Gemini Vision + optional Google Search grounding.
2. Calendar read/create supporting BOTH iCloud/iOS (CalDAV) and Google Calendar (REST + OAuth refresh token).
3. Email sending over SMTP (works with Gmail App Password, iCloud Mail App Password, or any SMTP server)
   with mandatory spoken confirmation and a simple alias address book (EMAIL_CONTACTS).
"""

from __future__ import annotations

import asyncio
import base64
import email
from email.header import decode_header
from email.utils import parsedate_to_datetime
import html
import imaplib
import json
import logging
import os
import re
import smtplib
import unicodedata
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from typing import Any
from zoneinfo import ZoneInfo

import aiohttp
from google import genai
from google.genai import types as genai_types

logger = logging.getLogger("visionclaw-tools")

_POLISH_DAYS = [
    "poniedziałek",
    "wtorek",
    "środa",
    "czwartek",
    "piątek",
    "sobota",
    "niedziela",
]

_VISION_PROMPT = """Jesteś asystentką wizualną osoby niewidomej. Odpowiadaj ZAWSZE po polsku, czysto i jasno, w formie gotowej do przeczytania na głos (bez markdownu, bez gwiazdek, bez wypunktowań z myślnikami).

Zasady:
- Jeśli pytanie dotyczy tekstu (etykieta, lek, ulotka, rachunek, data ważności, cena, skład): przeczytaj widoczny tekst DOSŁOWNIE, słowo po słowie. Jeśli jakiś fragment jest rozmazany, ucięty lub nieczytelny — powiedz wprost, czego nie widać, i podpowiedz jak obrócić lub przybliżyć obiekt. NIGDY nie zgaduj nazw leków, dawek, dat ani kwot.
- Jeśli pytanie dotyczy ubrania lub przedmiotu: podaj dokładnie kolor, odcień, wzór, materiał, stan (np. plamy) i charakterystyczne detale.
- Jeśli pytanie wymaga sprawdzenia informacji o widocznym produkcie lub leku (np. przeznaczenie, dawkowanie z ulotki, instrukcja), użyj wyszukiwania w Google i podaj zwięzłą, rzetelną odpowiedź."""


def get_user_profile() -> str:
    """Load optional personal user profile/preferences from Fly secrets
    (USER_PROFILE_B64 preferred for multiline UTF-8 text, or USER_PROFILE)."""
    b64_raw = os.environ.get("USER_PROFILE_B64", "").strip()
    if b64_raw:
        try:
            return base64.b64decode(b64_raw).decode("utf-8").strip()
        except Exception as exc:
            logger.warning("Failed to decode USER_PROFILE_B64: %s", exc)
    return os.environ.get("USER_PROFILE", "").strip()


def get_user_timezone() -> ZoneInfo:
    tz_name = os.environ.get("USER_TIMEZONE", "Europe/Warsaw").strip() or "Europe/Warsaw"
    try:
        return ZoneInfo(tz_name)
    except Exception:
        return ZoneInfo("UTC")


def format_polish_now() -> str:
    tz = get_user_timezone()
    now = datetime.now(tz)
    day_name = _POLISH_DAYS[now.weekday()]
    return f"Dzisiaj jest {day_name}, {now.strftime('%d.%m.%Y')}, godzina {now.strftime('%H:%M')} ({tz.key})."


async def _call_device_rpc(
    room: Any,
    participant_identity: str | None,
    method: str,
    payload: dict[str, Any],
    timeout: float = 12.0,
) -> dict[str, Any] | None:
    """Invoke a LiveKit RPC method registered on the user's phone (e.g. iOS EventKit / Contacts).
    Returns parsed JSON dict on response, or None if the connected client does not expose the method."""
    if room is None or not participant_identity:
        return None
    local_participant = getattr(room, "local_participant", None)
    perform_rpc = getattr(local_participant, "perform_rpc", None)
    if perform_rpc is None:
        return None
    try:
        raw = await perform_rpc(
            destination_identity=participant_identity,
            method=method,
            payload=json.dumps(payload, ensure_ascii=False),
            response_timeout=timeout,
        )
        parsed = json.loads(raw) if raw else {}
        return parsed if isinstance(parsed, dict) else None
    except Exception as exc:
        logger.info("Device RPC %s unavailable/failed (%s); falling back if configured", method, exc)
        return None


# ---------------------------------------------------------------------------
# 1. Detailed Photo Analysis (Gemini Vision + optional Google Search)
# ---------------------------------------------------------------------------

async def run_analyze_photo(
    client: genai.Client,
    image_b64: str,
    question: str,
    use_web_search: bool = False,
) -> str:
    """Analyze a high-res JPEG frame with Gemini Vision (+ optional Google Search).
    Falls back cleanly without Google Search if the API key has no search grounding quota (429)."""
    image_bytes = base64.b64decode(image_b64)
    model = os.environ.get("VISION_ANALYSIS_MODEL", "gemini-3.5-flash").strip() or "gemini-3.5-flash"

    profile = get_user_profile()
    vision_sys = _VISION_PROMPT + (f"\n\nProfil i preferencje użytkowniczki:\n{profile}" if profile else "")

    async def _call(with_search: bool) -> str:
        tools = [genai_types.Tool(google_search=genai_types.GoogleSearch())] if with_search else None
        config = genai_types.GenerateContentConfig(
            system_instruction=vision_sys,
            tools=tools,
            thinking_config=genai_types.ThinkingConfig(thinking_level="low"),
        )
        resp = await client.aio.models.generate_content(
            model=model,
            contents=[
                genai_types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                question or "Opisz dokładnie to zdjęcie i przeczytaj widoczne napisy.",
            ],
            config=config,
        )
        return (resp.text or "").strip()

    try:
        text = await _call(use_web_search)
    except Exception as exc:
        if use_web_search and ("429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc)):
            logger.warning("analyze_photo search grounding hit 429; retrying without Google Search")
            text = await _call(False)
        else:
            raise
    return text or "Nie udało się odczytać zdjęcia. Spróbuj przybliżyć obiekt lub lepiej go oświetlić."


# ---------------------------------------------------------------------------
# 2. Calendar (auto-detects iCloud/CalDAV or Google Calendar REST API)
# ---------------------------------------------------------------------------

def _detect_calendar_backend() -> str | None:
    if os.environ.get("CALDAV_USER") and os.environ.get("CALDAV_PASSWORD"):
        return "caldav"
    if (
        os.environ.get("GOOGLE_CALENDAR_CLIENT_ID")
        and os.environ.get("GOOGLE_CALENDAR_CLIENT_SECRET")
        and os.environ.get("GOOGLE_CALENDAR_REFRESH_TOKEN")
    ):
        return "google"
    return None


def _parse_iso_datetime(value: str, tz: ZoneInfo) -> datetime:
    cleaned = value.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=tz)
    return dt.astimezone(tz)


def _format_event_line(summary: str, start_dt: datetime, end_dt: datetime | None, location: str = "", all_day: bool = False) -> str:
    day_name = _POLISH_DAYS[start_dt.weekday()]
    date_part = f"{day_name} {start_dt.strftime('%d.%m.%Y')}"
    if all_day:
        when = f"{date_part} (cały dzień)"
    else:
        time_str = start_dt.strftime("%H:%M")
        if end_dt:
            time_str = f"{time_str}–{end_dt.strftime('%H:%M')}"
        when = f"{date_part}, godz. {time_str}"
    loc_part = f", miejsce: {location}" if location else ""
    return f"{when}: {summary}{loc_part}"


# --- 2a. iCloud / CalDAV backend ---

def _caldav_select_calendar(principal: Any, preferred_name: str):
    calendars = principal.calendars()
    if not calendars:
        raise RuntimeError("Nie znaleziono żadnego kalendarza na koncie CalDAV.")
    if preferred_name:
        target = preferred_name.strip().lower()
        for cal in calendars:
            if (cal.name or "").strip().lower() == target:
                return cal
    # Skip Reminders/Tasks-only collections if present on iCloud
    for cal in calendars:
        try:
            comps = cal.get_supported_components()
            if not comps or "VEVENT" in comps:
                return cal
        except Exception:
            return cal
    return calendars[0]


def _caldav_list_events_sync(start_dt: datetime, end_dt: datetime, tz: ZoneInfo) -> list[str]:
    import caldav

    url = os.environ.get("CALDAV_URL", "https://caldav.icloud.com").strip() or "https://caldav.icloud.com"
    user = os.environ["CALDAV_USER"].strip()
    password = os.environ["CALDAV_PASSWORD"].strip()
    preferred_name = os.environ.get("CALDAV_CALENDAR_NAME", "").strip()

    with caldav.DAVClient(url=url, username=user, password=password) as client:
        principal = client.principal()
        calendars = principal.calendars()
        if preferred_name:
            calendars = [c for c in calendars if (c.name or "").strip().lower() == preferred_name.lower()] or calendars

        items: list[tuple[datetime, str]] = []
        for cal in calendars:
            try:
                comps = cal.get_supported_components()
                if comps and "VEVENT" not in comps:
                    continue
                events = cal.search(start=start_dt, end=end_dt, event=True, expand=True)
            except Exception as exc:
                logger.debug("Skipping CalDAV calendar %s: %s", getattr(cal, "name", "?"), exc)
                continue

            for ev in events:
                try:
                    ical = ev.icalendar_instance
                    for comp in ical.walk("VEVENT"):
                        summary = str(comp.get("summary", "Wydarzenie bez nazwy"))
                        location = str(comp.get("location", "")).strip()
                        dtstart_prop = comp.get("dtstart")
                        dtend_prop = comp.get("dtend")
                        if not dtstart_prop:
                            continue
                        raw_start = dtstart_prop.dt
                        all_day = not isinstance(raw_start, datetime)
                        if all_day:
                            ev_start = datetime(raw_start.year, raw_start.month, raw_start.day, tzinfo=tz)
                            ev_end = None
                        else:
                            ev_start = raw_start.replace(tzinfo=tz) if raw_start.tzinfo is None else raw_start.astimezone(tz)
                            ev_end = None
                            if dtend_prop and isinstance(dtend_prop.dt, datetime):
                                raw_end = dtend_prop.dt
                                ev_end = raw_end.replace(tzinfo=tz) if raw_end.tzinfo is None else raw_end.astimezone(tz)
                        items.append((ev_start, _format_event_line(summary, ev_start, ev_end, location, all_day)))
                except Exception as exc:
                    logger.debug("Failed to parse CalDAV VEVENT: %s", exc)

        items.sort(key=lambda pair: pair[0])
        return [line for _, line in items]


def _caldav_create_event_sync(
    title: str,
    start_dt: datetime,
    end_dt: datetime,
    location: str,
    notes: str,
) -> str:
    import caldav

    url = os.environ.get("CALDAV_URL", "https://caldav.icloud.com").strip() or "https://caldav.icloud.com"
    user = os.environ["CALDAV_USER"].strip()
    password = os.environ["CALDAV_PASSWORD"].strip()
    preferred_name = os.environ.get("CALDAV_CALENDAR_NAME", "").strip()

    with caldav.DAVClient(url=url, username=user, password=password) as client:
        principal = client.principal()
        cal = _caldav_select_calendar(principal, preferred_name)
        kwargs: dict[str, Any] = {
            "dtstart": start_dt,
            "dtend": end_dt,
            "summary": title,
        }
        if location:
            kwargs["location"] = location
        if notes:
            kwargs["description"] = notes
        cal.save_event(**kwargs)
    return _format_event_line(title, start_dt, end_dt, location)


# --- 2b. Google Calendar REST API v3 backend ---

async def _google_calendar_access_token(http: aiohttp.ClientSession) -> str:
    payload = {
        "client_id": os.environ["GOOGLE_CALENDAR_CLIENT_ID"].strip(),
        "client_secret": os.environ["GOOGLE_CALENDAR_CLIENT_SECRET"].strip(),
        "refresh_token": os.environ["GOOGLE_CALENDAR_REFRESH_TOKEN"].strip(),
        "grant_type": "refresh_token",
    }
    async with http.post("https://oauth2.googleapis.com/token", data=payload, timeout=aiohttp.ClientTimeout(total=15)) as resp:
        body = await resp.json()
        if resp.status != 200 or "access_token" not in body:
            raise RuntimeError(f"Google OAuth refresh failed ({resp.status}): {body.get('error_description') or body.get('error') or 'unknown'}")
        return body["access_token"]


async def _google_list_events(start_dt: datetime, end_dt: datetime, tz: ZoneInfo) -> list[str]:
    cal_id = os.environ.get("GOOGLE_CALENDAR_ID", "primary").strip() or "primary"
    async with aiohttp.ClientSession() as http:
        token = await _google_calendar_access_token(http)
        params = {
            "timeMin": start_dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
            "timeMax": end_dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
            "singleEvents": "true",
            "orderBy": "startTime",
            "maxResults": "25",
        }
        headers = {"Authorization": f"Bearer {token}"}
        url = f"https://www.googleapis.com/calendar/v3/calendars/{cal_id}/events"
        async with http.get(url, headers=headers, params=params, timeout=aiohttp.ClientTimeout(total=15)) as resp:
            data = await resp.json()
            if resp.status != 200:
                raise RuntimeError(f"Google Calendar error ({resp.status}): {data.get('error', {}).get('message', 'unknown')}")

        lines: list[str] = []
        for item in data.get("items", []):
            summary = item.get("summary") or "Wydarzenie bez nazwy"
            location = (item.get("location") or "").strip()
            start_obj = item.get("start", {})
            end_obj = item.get("end", {})
            if "dateTime" in start_obj:
                ev_start = _parse_iso_datetime(start_obj["dateTime"], tz)
                ev_end = _parse_iso_datetime(end_obj["dateTime"], tz) if "dateTime" in end_obj else None
                lines.append(_format_event_line(summary, ev_start, ev_end, location, all_day=False))
            elif "date" in start_obj:
                d = datetime.fromisoformat(start_obj["date"]).replace(tzinfo=tz)
                lines.append(_format_event_line(summary, d, None, location, all_day=True))
        return lines


async def _google_create_event(
    title: str,
    start_dt: datetime,
    end_dt: datetime,
    location: str,
    notes: str,
    tz: ZoneInfo,
) -> str:
    cal_id = os.environ.get("GOOGLE_CALENDAR_ID", "primary").strip() or "primary"
    async with aiohttp.ClientSession() as http:
        token = await _google_calendar_access_token(http)
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        body: dict[str, Any] = {
            "summary": title,
            "start": {"dateTime": start_dt.isoformat(), "timeZone": tz.key},
            "end": {"dateTime": end_dt.isoformat(), "timeZone": tz.key},
        }
        if location:
            body["location"] = location
        if notes:
            body["description"] = notes
        url = f"https://www.googleapis.com/calendar/v3/calendars/{cal_id}/events"
        async with http.post(url, headers=headers, json=body, timeout=aiohttp.ClientTimeout(total=15)) as resp:
            data = await resp.json()
            if resp.status not in (200, 201):
                raise RuntimeError(f"Google Calendar create failed ({resp.status}): {data.get('error', {}).get('message', 'unknown')}")
    return _format_event_line(title, start_dt, end_dt, location)


async def run_list_calendar_events(
    days_ahead: int = 7,
    start_date: str | None = None,
    room: Any = None,
    participant_identity: str | None = None,
) -> str:
    tz = get_user_timezone()
    days_clamped = max(1, min(int(days_ahead), 31))

    # 1. Prefer native phone Calendar (iOS EventKit via LiveKit RPC: sees iCloud + Google + Exchange)
    rpc_res = await _call_device_rpc(
        room,
        participant_identity,
        "calendar.list",
        {"days_ahead": days_clamped, "start_date": start_date or ""},
    )
    if rpc_res is not None:
        if not rpc_res.get("ok"):
            return str(rpc_res.get("error") or "Nie udało się odczytać kalendarza z iPhone'a.")
        raw_events = rpc_res.get("events") or []
        if not raw_events:
            return f"Brak zaplanowanych wydarzeń w kalendarzu na najbliższe {days_clamped} dni."
        lines: list[str] = []
        for ev in raw_events:
            title = str(ev.get("title") or "Wydarzenie bez nazwy")
            location = str(ev.get("location") or "").strip()
            all_day = bool(ev.get("all_day"))
            start_raw = str(ev.get("start") or "")
            end_raw = str(ev.get("end") or "")
            if start_raw:
                ev_start = _parse_iso_datetime(start_raw, tz)
                ev_end = _parse_iso_datetime(end_raw, tz) if (end_raw and not all_day) else None
                lines.append(_format_event_line(title, ev_start, ev_end, location, all_day=all_day))
            else:
                lines.append(title)
        return "Wydarzenia w kalendarzu:\n" + "\n".join(f"- {line}" for line in lines)

    # 2. Fallback to server-side CalDAV (iCloud) or Google Calendar REST API
    backend = _detect_calendar_backend()
    if backend is None:
        return (
            "Kalendarz nie jest jeszcze podłączony. "
            "Na iPhonie aplikacja odczyta kalendarz bezpośrednio z telefonu (po przyznaniu uprawnień), "
            "a dla innych urządzeń możesz skonfigurować iCloud CalDAV lub Google Calendar w ustawieniach agenta."
        )
    if start_date:
        start_dt = _parse_iso_datetime(start_date, tz)
        if len(start_date.strip()) == 10:
            start_dt = start_dt.replace(hour=0, minute=0, second=0, microsecond=0)
    else:
        start_dt = datetime.now(tz).replace(hour=0, minute=0, second=0, microsecond=0)
    end_dt = start_dt + timedelta(days=days_clamped)

    if backend == "caldav":
        lines = await asyncio.to_thread(_caldav_list_events_sync, start_dt, end_dt, tz)
    else:
        lines = await _google_list_events(start_dt, end_dt, tz)

    if not lines:
        return f"Brak zaplanowanych wydarzeń w kalendarzu od {start_dt.strftime('%d.%m.%Y')} do {end_dt.strftime('%d.%m.%Y')}."
    return "Wydarzenia w kalendarzu:\n" + "\n".join(f"- {line}" for line in lines)


async def run_create_calendar_event(
    title: str,
    start_iso: str,
    duration_minutes: int = 60,
    location: str = "",
    notes: str = "",
    room: Any = None,
    participant_identity: str | None = None,
) -> str:
    tz = get_user_timezone()
    start_dt = _parse_iso_datetime(start_iso, tz)
    duration = max(5, min(int(duration_minutes), 1440))
    end_dt = start_dt + timedelta(minutes=duration)

    # 1. Prefer native phone Calendar (iOS EventKit via LiveKit RPC)
    rpc_res = await _call_device_rpc(
        room,
        participant_identity,
        "calendar.create",
        {
            "title": title.strip(),
            "start_iso": start_dt.isoformat(),
            "duration_minutes": duration,
            "location": location.strip(),
            "notes": notes.strip(),
        },
    )
    if rpc_res is not None:
        if not rpc_res.get("ok"):
            return str(rpc_res.get("error") or "Nie udało się zapisać wydarzenia w kalendarzu iPhone'a.")
        cal_name = str(rpc_res.get("calendar") or "").strip()
        cal_note = f" (kalendarz: {cal_name})" if cal_name else ""
        desc = _format_event_line(title.strip(), start_dt, end_dt, location.strip())
        return f"Dodano wydarzenie do kalendarza na iPhonie{cal_note}: {desc}."

    # 2. Fallback to server-side CalDAV or Google Calendar
    backend = _detect_calendar_backend()
    if backend is None:
        return (
            "Kalendarz nie jest jeszcze podłączony. "
            "Na iPhonie aplikacja zapisuje wydarzenia bezpośrednio do lokalnego Kalendarza, "
            "a dla innych urządzeń skonfiguruj iCloud CalDAV lub Google Calendar."
        )

    if backend == "caldav":
        desc = await asyncio.to_thread(_caldav_create_event_sync, title.strip(), start_dt, end_dt, location.strip(), notes.strip())
    else:
        desc = await _google_create_event(title.strip(), start_dt, end_dt, location.strip(), notes.strip(), tz)

    return f"Dodano wydarzenie do kalendarza: {desc}."


# ---------------------------------------------------------------------------
# 3. Email sending via SMTP (with alias book + mandatory spoken confirmation)
# ---------------------------------------------------------------------------

def _normalize_alias(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text.strip().lower())
    return "".join(ch for ch in norm if not unicodedata.combining(ch))


def parse_email_contacts(raw: str | None = None) -> dict[str, str]:
    """Parse EMAIL_CONTACTS='Damian:attil2@gmail.com,syn:attil2@gmail.com'."""
    source = os.environ.get("EMAIL_CONTACTS", "") if raw is None else raw
    contacts: dict[str, str] = {}
    for entry in source.split(","):
        entry = entry.strip()
        if not entry or ":" not in entry:
            continue
        name, addr = entry.split(":", 1)
        name_clean = _normalize_alias(name)
        addr_clean = addr.strip()
        if name_clean and "@" in addr_clean:
            contacts[name_clean] = addr_clean
    return contacts


def resolve_recipient(to: str, contacts: dict[str, str] | None = None) -> tuple[str | None, str | None]:
    """Resolve an email address or Polish contact alias (exact or stem match)."""
    cleaned = to.strip()
    if "@" in cleaned and " " not in cleaned:
        return cleaned, None

    book = parse_email_contacts() if contacts is None else contacts
    if not book:
        return None, (
            f"Nie znam adresu e-mail dla „{to}”. "
            "Poproś użytkowniczkę o podyktowanie pełnego adresu e-mail albo dopisz kontakt w EMAIL_CONTACTS."
        )

    needle = _normalize_alias(cleaned)
    if needle in book:
        return book[needle], None

    # Handle Polish inflections and multi-word phrases like "Damiana", "Damianowi", "mojego syna Damiana"
    tokens = [t for t in re.split(r"[^a-z0-9]+", needle) if t]
    for alias, addr in book.items():
        if len(alias) >= 3 and (
            needle.startswith(alias)
            or alias.startswith(needle)
            or any(tok.startswith(alias) or alias.startswith(tok) for tok in tokens if len(tok) >= 3)
        ):
            return addr, None

    available = ", ".join(sorted(book.keys()))
    return None, (
        f"Nie znaleziono kontaktu „{to}” w książce adresowej (dostępne kontakty: {available}). "
        "Poproś o podyktowanie pełnego adresu e-mail."
    )


def _send_smtp_sync(to_addr: str, subject: str, body: str) -> None:
    host = os.environ.get("SMTP_HOST", "").strip()
    port = int(os.environ.get("SMTP_PORT", "465").strip() or "465")
    user = os.environ.get("SMTP_USER", "").strip()
    password = os.environ.get("SMTP_PASSWORD", "").strip()
    from_addr = os.environ.get("SMTP_FROM", "").strip() or user

    if not host or not user or not password:
        raise RuntimeError("SMTP_NOT_CONFIGURED")

    msg = EmailMessage()
    msg["From"] = from_addr
    msg["To"] = to_addr
    msg["Subject"] = subject
    msg.set_content(body, subtype="plain", charset="utf-8")

    if port == 465:
        with smtplib.SMTP_SSL(host, port, timeout=20) as server:
            server.login(user, password)
            server.send_message(msg)
    else:
        with smtplib.SMTP(host, port, timeout=20) as server:
            server.ehlo()
            server.starttls()
            server.ehlo()
            server.login(user, password)
            server.send_message(msg)


async def run_send_email(
    to: str,
    subject: str,
    body: str,
    confirmed: bool = False,
    room: Any = None,
    participant_identity: str | None = None,
) -> str:
    if not (os.environ.get("SMTP_HOST") and os.environ.get("SMTP_USER") and os.environ.get("SMTP_PASSWORD")):
        return (
            "Wysyłanie maili nie jest jeszcze skonfigurowane. "
            "Ustaw SMTP_HOST, SMTP_USER i SMTP_PASSWORD (np. hasło aplikacji Gmail lub iCloud) w konfiguracji agenta."
        )

    to_addr, err = resolve_recipient(to)
    if not to_addr:
        # Try native iOS Contacts lookup over LiveKit RPC before asking user to spell the email
        rpc_res = await _call_device_rpc(
            room,
            participant_identity,
            "contacts.lookup",
            {"query": to.strip()},
        )
        if rpc_res is not None:
            if not rpc_res.get("ok"):
                return str(rpc_res.get("error") or err or "Nie udało się odczytać kontaktów z iPhone'a.")
            matches = rpc_res.get("matches") or []
            unique_emails = list(dict.fromkeys(m.get("email", "") for m in matches if m.get("email")))
            if len(unique_emails) == 1:
                to_addr = unique_emails[0]
                err = None
            elif len(unique_emails) > 1:
                options = "; ".join(f"{m.get('name')} ({m.get('email')})" for m in matches[:5])
                return (
                    f"Znaleziono kilka kontaktów pasujących do „{to}”: {options}. "
                    "Zapytaj użytkowniczkę, na który dokładnie adres wysłać wiadomość."
                )

    if err or not to_addr:
        return err or "Nieprawidłowy odbiorca wiadomości."

    subj = subject.strip() or "(bez tematu)"
    content = body.strip()
    if not content:
        return "Treść wiadomości jest pusta. Zapytaj użytkowniczkę, co ma być napisane w mailu."

    if not confirmed:
        return (
            "WYMAGANE POTWIERDZENIE PRZED WYSŁANIEM: "
            f"Odbiorca: {to_addr}. Temat: {subj}. Treść: {content}. "
            "Przeczytaj to dokładnie użytkowniczce na głos i zapytaj, czy wysłać. "
            "Dopiero gdy wyraźnie potwierdzi, wywołaj send_email ponownie z confirmed=true."
        )

    await asyncio.to_thread(_send_smtp_sync, to_addr, subj, content)
    return f"Wiadomość e-mail do {to_addr} o temacie „{subj}” została wysłana."


# ---------------------------------------------------------------------------
# 4. Read-only Email Inbox via IMAP (reuses SMTP_USER / SMTP_PASSWORD)
# ---------------------------------------------------------------------------

def _resolve_imap_host() -> str:
    explicit = os.environ.get("IMAP_HOST", "").strip()
    if explicit:
        return explicit
    smtp_host = os.environ.get("SMTP_HOST", "").strip().lower()
    if smtp_host == "smtp.gmail.com":
        return "imap.gmail.com"
    if smtp_host == "smtp.mail.me.com":
        return "imap.mail.me.com"
    if smtp_host.startswith("smtp."):
        return "imap." + smtp_host[5:]
    return ""


def _decode_mime_header(raw: str | None) -> str:
    if not raw:
        return ""
    parts: list[str] = []
    for chunk, charset in decode_header(raw):
        if isinstance(chunk, bytes):
            enc = charset or "utf-8"
            try:
                parts.append(chunk.decode(enc, errors="replace"))
            except LookupError:
                parts.append(chunk.decode("utf-8", errors="replace"))
        else:
            parts.append(str(chunk))
    return " ".join("".join(parts).split())


def _html_to_plain(raw_html: str) -> str:
    # Drop style/script blocks first, then strip tags and unescape entities.
    cleaned = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", raw_html)
    cleaned = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</li>|</tr>", "\n", cleaned)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = re.sub(r"[ \t\r\f\v]+", " ", cleaned)
    cleaned = re.sub(r"\n\s*\n+", "\n", cleaned)
    return cleaned.strip()


def _extract_email_body(msg: email.message.Message, max_chars: int = 3000) -> str:
    plain_parts: list[str] = []
    html_parts: list[str] = []
    if msg.is_multipart():
        for part in msg.walk():
            ctype = (part.get_content_type() or "").lower()
            disp = (part.get("Content-Disposition") or "").lower()
            if "attachment" in disp:
                continue
            payload = part.get_payload(decode=True)
            if not payload:
                continue
            charset = part.get_content_charset() or "utf-8"
            try:
                text = payload.decode(charset, errors="replace")
            except LookupError:
                text = payload.decode("utf-8", errors="replace")
            if ctype == "text/plain":
                plain_parts.append(text)
            elif ctype == "text/html":
                html_parts.append(text)
    else:
        payload = msg.get_payload(decode=True)
        if payload:
            charset = msg.get_content_charset() or "utf-8"
            try:
                text = payload.decode(charset, errors="replace")
            except LookupError:
                text = payload.decode("utf-8", errors="replace")
            if (msg.get_content_type() or "").lower() == "text/html":
                html_parts.append(text)
            else:
                plain_parts.append(text)

    if plain_parts:
        body = "\n".join(p.strip() for p in plain_parts if p.strip())
        body = re.sub(r"\r\n?", "\n", body)
        body = re.sub(r"\n{3,}", "\n\n", body).strip()
    elif html_parts:
        body = _html_to_plain("\n".join(html_parts))
    else:
        body = ""

    # Shorten long raw URLs so TTS does not spell out 200-character tracking links.
    body = re.sub(r"https?://\S{45,}", "[link]", body)
    if len(body) > max_chars:
        body = body[:max_chars].rstrip() + "… [treść skrócona]"
    return body or "(wiadomość nie zawiera tekstu do odczytania)"


def _format_email_date(raw_date: str | None, tz: ZoneInfo) -> str:
    if not raw_date:
        return ""
    try:
        dt = parsedate_to_datetime(raw_date)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=tz)
        dt = dt.astimezone(tz)
        day = _POLISH_DAYS[dt.weekday()]
        return f"{day} {dt.strftime('%d.%m.%Y, %H:%M')}"
    except Exception:
        return raw_date.strip()


def _imap_connect() -> imaplib.IMAP4_SSL:
    host = _resolve_imap_host()
    port = int(os.environ.get("IMAP_PORT", "993").strip() or "993")
    user = (os.environ.get("IMAP_USER") or os.environ.get("SMTP_USER") or "").strip()
    password = (os.environ.get("IMAP_PASSWORD") or os.environ.get("SMTP_PASSWORD") or "").strip()
    if not host or not user or not password:
        raise RuntimeError("IMAP_NOT_CONFIGURED")
    conn = imaplib.IMAP4_SSL(host, port, timeout=20)
    conn.login(user, password)
    conn.select("INBOX", readonly=True)
    return conn


def _imap_list_emails_sync(limit: int, unread_only: bool, query: str, tz: ZoneInfo) -> str:
    conn = _imap_connect()
    try:
        criteria = "UNSEEN" if unread_only else "ALL"
        status, data = conn.uid("search", None, criteria)
        if status != "OK" or not data or not data[0]:
            return "Brak nieprzeczytanych wiadomości w skrzynce." if unread_only else "Skrzynka odbiorcza jest pusta."
        all_uids = data[0].split()
        # Inspect newest messages first (scan more if filtering by query).
        scan_count = 40 if query.strip() else limit
        candidate_uids = list(reversed(all_uids[-scan_count:]))
        needle = _normalize_alias(query) if query.strip() else ""

        results: list[str] = []
        for uid_bytes in candidate_uids:
            uid_str = uid_bytes.decode("ascii", errors="ignore")
            st, msg_data = conn.uid("fetch", uid_str, "(FLAGS BODY.PEEK[HEADER.FIELDS (FROM SUBJECT DATE)])")
            if st != "OK" or not msg_data:
                continue
            raw_headers = b""
            flags_str = ""
            for item in msg_data:
                if isinstance(item, tuple) and len(item) >= 2:
                    flags_str = item[0].decode("utf-8", errors="ignore")
                    raw_headers = item[1]
                    break
            if not raw_headers:
                continue
            hdr = email.message_from_bytes(raw_headers)
            sender = _decode_mime_header(hdr.get("From")) or "Nieznany nadawca"
            subject = _decode_mime_header(hdr.get("Subject")) or "(bez tematu)"
            date_str = _format_email_date(hdr.get("Date"), tz)
            is_unread = "\\Seen" not in flags_str

            if needle:
                haystack = _normalize_alias(f"{sender} {subject}")
                if needle not in haystack:
                    continue

            status_tag = "[nieprzeczytana] " if is_unread else ""
            results.append(f"- [ID {uid_str}] {status_tag}Od: {sender} | Data: {date_str} | Temat: {subject}")
            if len(results) >= limit:
                break

        if not results:
            if query.strip():
                return f"Nie znaleziono w ostatnich wiadomościach maila pasującego do „{query}”."
            return "Brak nieprzeczytanych wiadomości w skrzynce." if unread_only else "Skrzynka odbiorcza jest pusta."

        header = "Najnowsze nieprzeczytane wiadomości:" if unread_only else "Najnowsze wiadomości w skrzynce:"
        return header + "\n" + "\n".join(results)
    finally:
        try:
            conn.logout()
        except Exception:
            pass


def _imap_read_email_sync(uid: str, tz: ZoneInfo) -> str:
    conn = _imap_connect()
    try:
        target_uid = uid.strip()
        if not target_uid:
            status, data = conn.uid("search", None, "ALL")
            if status != "OK" or not data or not data[0]:
                return "Skrzynka odbiorcza jest pusta."
            uids = data[0].split()
            if not uids:
                return "Skrzynka odbiorcza jest pusta."
            target_uid = uids[-1].decode("ascii", errors="ignore")

        st, msg_data = conn.uid("fetch", target_uid, "(BODY.PEEK[])")
        if st != "OK" or not msg_data:
            return f"Nie udało się pobrać wiadomości o ID {target_uid}."
        raw_msg = b""
        for item in msg_data:
            if isinstance(item, tuple) and len(item) >= 2:
                raw_msg = item[1]
                break
        if not raw_msg:
            return f"Nie znaleziono wiadomości o ID {target_uid}."

        msg = email.message_from_bytes(raw_msg)
        sender = _decode_mime_header(msg.get("From")) or "Nieznany nadawca"
        subject = _decode_mime_header(msg.get("Subject")) or "(bez tematu)"
        date_str = _format_email_date(msg.get("Date"), tz)
        body = _extract_email_body(msg)
        return f"Wiadomość od: {sender}\nData: {date_str}\nTemat: {subject}\n\nTreść:\n{body}"
    finally:
        try:
            conn.logout()
        except Exception:
            pass


async def run_list_emails(limit: int = 5, unread_only: bool = False, query: str = "") -> str:
    if not _resolve_imap_host() or not (os.environ.get("IMAP_USER") or os.environ.get("SMTP_USER")) or not (os.environ.get("IMAP_PASSWORD") or os.environ.get("SMTP_PASSWORD")):
        return "Odczyt skrzynki pocztowej nie jest jeszcze skonfigurowany."
    limit_clamped = max(1, min(int(limit), 10))
    return await asyncio.to_thread(_imap_list_emails_sync, limit_clamped, bool(unread_only), query or "", get_user_timezone())


async def run_read_email(uid: str = "") -> str:
    if not _resolve_imap_host() or not (os.environ.get("IMAP_USER") or os.environ.get("SMTP_USER")) or not (os.environ.get("IMAP_PASSWORD") or os.environ.get("SMTP_PASSWORD")):
        return "Odczyt skrzynki pocztowej nie jest jeszcze skonfigurowany."
    return await asyncio.to_thread(_imap_read_email_sync, uid or "", get_user_timezone())
