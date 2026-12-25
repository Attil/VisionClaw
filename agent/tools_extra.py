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
import csv
import email
from email.header import decode_header
from email.utils import parsedate_to_datetime
import html
import imaplib
import io
import json
import logging
import math
import os
import pickle
import re
import smtplib
import tempfile
import threading
import time
import unicodedata
import urllib.request
import zipfile
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from typing import Any
from zoneinfo import ZoneInfo

import aiohttp
from PIL import Image, ImageOps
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
    cleaned = text.strip().lower().replace("ł", "l")
    norm = unicodedata.normalize("NFKD", cleaned)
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


# ---------------------------------------------------------------------------
# 5. Barcode / QR Scanner (pyzbar + Open Food Facts + Gemini Search fallback)
# ---------------------------------------------------------------------------

def _decode_barcodes_sync(image_b64: str) -> list[tuple[str, str]]:
    """Decode barcodes and QR codes from a base64 JPEG frame.
    Returns deduplicated list of (code_type, decoded_text)."""
    try:
        from pyzbar.pyzbar import decode as zbar_decode
    except Exception as exc:
        logger.warning("pyzbar unavailable: %s", exc)
        return []

    raw = base64.b64decode(image_b64)
    img = Image.open(io.BytesIO(raw))
    variants = [
        img,
        ImageOps.autocontrast(img.convert("L")),
        img.rotate(90, expand=True),
    ]
    seen: set[tuple[str, str]] = set()
    found: list[tuple[str, str]] = []
    for variant in variants:
        try:
            items = zbar_decode(variant)
        except Exception:
            continue
        for item in items:
            code_type = (item.type or "UNKNOWN").upper()
            text = (item.data or b"").decode("utf-8", errors="replace").strip()
            if text and (code_type, text) not in seen:
                seen.add((code_type, text))
                found.append((code_type, text))
        if found:
            break
    return found


async def _lookup_open_food_facts(ean: str) -> str | None:
    url = f"https://world.openfoodfacts.org/api/v2/product/{ean}.json"
    headers = {"User-Agent": "VisionClaw-Assistive/1.0"}
    try:
        async with aiohttp.ClientSession() as http:
            async with http.get(url, headers=headers, timeout=aiohttp.ClientTimeout(total=8)) as resp:
                if resp.status != 200:
                    return None
                data = await resp.json()
    except Exception as exc:
        logger.debug("Open Food Facts lookup failed for %s: %s", ean, exc)
        return None

    if data.get("status") != 1:
        return None
    p = data.get("product") or {}
    name = (p.get("product_name_pl") or p.get("product_name") or "").strip()
    brand = (p.get("brands") or "").strip()
    qty = (p.get("quantity") or "").strip()
    ingredients = (p.get("ingredients_text_pl") or p.get("ingredients_text") or "").strip()
    allergens = [
        a.split(":", 1)[-1].replace("-", " ")
        for a in (p.get("allergens_tags") or [])
        if isinstance(a, str)
    ]
    nutr = p.get("nutriments") or {}
    kcal = nutr.get("energy-kcal_100g")
    nutriscore = (p.get("nutriscore_grade") or "").strip().upper()

    if not name and not brand:
        return None
    parts = [f"Produkt (kod {ean}): {name or 'bez nazwy'}"]
    if brand:
        parts.append(f"Marka: {brand}")
    if qty:
        parts.append(f"Waga/pojemność: {qty}")
    if kcal is not None:
        parts.append(f"Kaloryczność: ok. {round(float(kcal))} kcal na 100 g")
    if nutriscore and nutriscore in ("A", "B", "C", "D", "E"):
        parts.append(f"Nutri-Score: {nutriscore}")
    if allergens:
        parts.append("Alergeny: " + ", ".join(dict.fromkeys(allergens)))
    if ingredients:
        parts.append(f"Skład: {ingredients[:500]}")
    return ". ".join(parts) + "."


async def _vision_call_with_search_fallback(
    client: genai.Client,
    image_b64: str,
    system_instruction: str,
    prompt: str,
    use_web_search: bool = True,
) -> str:
    image_bytes = base64.b64decode(image_b64)
    model = os.environ.get("VISION_ANALYSIS_MODEL", "gemini-3.5-flash").strip() or "gemini-3.5-flash"

    async def _call(with_search: bool) -> str:
        tools = [genai_types.Tool(google_search=genai_types.GoogleSearch())] if with_search else None
        config = genai_types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=tools,
            thinking_config=genai_types.ThinkingConfig(thinking_level="low"),
        )
        resp = await client.aio.models.generate_content(
            model=model,
            contents=[
                genai_types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                prompt,
            ],
            config=config,
        )
        return (resp.text or "").strip()

    try:
        return await _call(use_web_search)
    except Exception as exc:
        if use_web_search and ("429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc)):
            logger.warning("vision search grounding hit 429; retrying without search")
            return await _call(False)
        raise


async def run_scan_barcode(client: genai.Client, image_b64: str) -> str:
    """Scan barcode or QR code from full-res frame and return Polish product/QR details."""
    codes = await asyncio.to_thread(_decode_barcodes_sync, image_b64)
    if codes:
        code_type, code_value = codes[0]
        logger.info("barcode decoded: type=%s value=%s", code_type, code_value[:80])
        if code_type == "QRCODE":
            if code_value.startswith(("http://", "https://")):
                try:
                    resp = await client.aio.models.generate_content(
                        model=os.environ.get("VISION_ANALYSIS_MODEL", "gemini-3.5-flash").strip() or "gemini-3.5-flash",
                        contents=(
                            f"Użytkowniczka zeskanowała kod QR z adresem: {code_value}. "
                            "Wyjaśnij krótko po polsku (bez markdownu), co to za strona lub produkt."
                        ),
                        config=genai_types.GenerateContentConfig(
                            tools=[genai_types.Tool(google_search=genai_types.GoogleSearch())],
                            thinking_config=genai_types.ThinkingConfig(thinking_level="low"),
                        ),
                    )
                    summary = (resp.text or "").strip()
                    if summary:
                        return f"Zeskanowano kod QR: {code_value}. {summary}"
                except Exception:
                    pass
            return f"Zeskanowano kod QR. Zawartość: {code_value}"

        # Numeric retail barcode (EAN-13, EAN-8, UPC-A, etc.)
        if code_value.isdigit() and 8 <= len(code_value) <= 14:
            off_info = await _lookup_open_food_facts(code_value)
            if off_info:
                return off_info

        # Fallback: Google Search grounding for cosmetics, cat food, electronics, medicines, etc.
        prompt = (
            f"Odczytano kod kreskowy ({code_type}): {code_value}. "
            "Wyszukaj ten kod w internecie i podaj po polsku (gotowe do przeczytania na głos, bez markdownu): "
            "dokładną nazwę produktu, markę, gramaturę/pojemność oraz najważniejsze informacje o składzie lub zastosowaniu. "
            "Jeśli na zdjęciu widać dodatkowe szczegóły (np. smak, wariant, datę ważności), uwzględnij je."
        )
        text = await _vision_call_with_search_fallback(
            client, image_b64, _VISION_PROMPT, prompt, use_web_search=True
        )
        return text or f"Zeskanowano kod kreskowy {code_value}, ale nie znaleziono go w bazie produktów."

    # Fallback when zbar couldn't lock onto bars: try Vision OCR for printed barcode digits / product info
    fallback_prompt = (
        "Nie udało się automatycznie odczytać pasków kodu kreskowego ani kodu QR. "
        "Jeśli na zdjęciu wyraźnie widać cyfry pod kodem kreskowym (np. 13 cyfr EAN), przeczytaj je i wyszukaj produkt. "
        "Jeśli kodu nie widać lub jest rozmazany/ucięty, powiedz wprost jak przybliżyć, wyprostować lub obrócić opakowanie, "
        "żeby kod kreskowy znalazł się na środku kadru w dobrym świetle."
    )
    text = await _vision_call_with_search_fallback(
        client, image_b64, _VISION_PROMPT, fallback_prompt, use_web_search=True
    )
    return text or "Nie widzę wyraźnego kodu kreskowego ani QR. Przybliż opakowanie na około 20 centymetrów i skieruj kod na środek kadru."


# ---------------------------------------------------------------------------
# 6. Medicine & Expiry Date Checker
# ---------------------------------------------------------------------------

_MEDICINE_PROMPT = """Jesteś bardzo ostrożną asystentką medyczno-wizualną osoby niewidomej. Odpowiadaj ZAWSZE po polsku, w czystej formie gotowej do przeczytania na głos (bez markdownu, bez gwiazdek).

KRYTYCZNE ZASADY BEZPIECZEŃSTWA:
1. NIGDY nie zgaduj nazwy leku, dawki (mg/ml), substancji czynnej ani daty ważności! Jeśli jakakolwiek cyfra lub litera jest rozmazana, ucięta albo zasłonięta — powiedz to WPROST i wskaż jak obrócić lub przybliżyć opakowanie/blister.
2. Podaj najpierw to, co dokładnie widać na opakowaniu:
   - pełną nazwę leku lub suplementu,
   - substancję czynną i dawkę (np. 400 mg),
   - postać (tabletki, kapsułki, syrop, maść),
   - datę ważności (EXP / Termin ważności) jeśli jest widoczna — i wyraźnie porównaj ją z dzisiejszą datą, ostrzegając jeśli lek jest przeterminowany!
3. Jeśli nazwa leku jest pewna i poproszono o ulotkę/dawkowanie, użyj wyszukiwania w Google, aby podać zwięźle z oficjalnej polskiej ulotki: na co jest ten lek, typowe dawkowanie dla dorosłych oraz najważniejsze ostrzeżenia. Zawsze krótko przypomnij, by w razie wątpliwości skonsultować dawkowanie z lekarzem lub farmaceutą."""


async def run_check_medicine(
    client: genai.Client,
    image_b64: str,
    question: str = "",
    check_leaflet: bool = True,
) -> str:
    now_str = format_polish_now()
    prompt = (
        f"Dzisiejsza data: {now_str}\n"
        f"Pytanie użytkowniczki: {question or 'Sprawdź dokładnie co to za lek, jaka dawka, data ważności i jak go stosować według ulotki.'}"
    )
    text = await _vision_call_with_search_fallback(
        client, image_b64, _MEDICINE_PROMPT, prompt, use_web_search=check_leaflet
    )
    return text or "Nie udało się wyraźnie odczytać opakowania leku. Przybliż je w dobrym świetle i spróbuj jeszcze raz."


# ---------------------------------------------------------------------------
# 7. Outfit / Stains / Lights Check Before Leaving
# ---------------------------------------------------------------------------

async def run_check_outfit_or_room(
    client: genai.Client,
    image_b64: str,
    focus: str = "outfit",
) -> str:
    profile = get_user_profile()
    sys_prompt = _VISION_PROMPT + (f"\n\nProfil i preferencje użytkowniczki:\n{profile}" if profile else "")
    mode = (focus or "outfit").strip().lower()
    if mode in ("room", "lights", "mieszkanie", "swiatla", "światła"):
        prompt = (
            "Użytkowniczka sprawdza mieszkanie przed wyjściem. Oceń dokładnie to, co widać w kadrze: "
            "1) czy świecą się jakieś światła lub lampy, "
            "2) czy widać włączone urządzenia (np. diody na pralko-suszarce, pralce, telewizor, kuchenka, żelazko), "
            "3) czy widać otwarte okno lub przeszkody na podłodze, "
            "4) czy w kadrze widać zwierzęta domowe lub inne ważne szczegóły. Odpowiedz zwięźle i konkretnie po polsku."
        )
    else:
        prompt = (
            "Użytkowniczka sprawdza swój strój przed wyjściem (nie widzi lustra). Oceń rzeczowo, życzliwie i dokładnie: "
            "1) czy na ubraniu widać jakieś plamy, zabrudzenia, nitki, zagniecenia lub kocią sierść (podaj dokładnie gdzie), "
            "2) jakie są dokładne kolory i odcienie oraz czy dobrze ze sobą współgrają, "
            "3) jak układają się fason, kołnierz, zapięcia, rękawy i proporcje sylwetki (z uwzględnieniem profilu użytkowniczki). "
            "Jeśli czegoś nie widać w kadrze (np. butów lub dołu), powiedz krótko o tym."
        )
    text = await _vision_call_with_search_fallback(
        client, image_b64, sys_prompt, prompt, use_web_search=False
    )
    return text or "Nie widzę wyraźnie kadru. Stań trochę dalej od lustra lub popraw oświetlenie i spróbuj ponownie."


# ---------------------------------------------------------------------------
# 8. Live Shopping Price & Quality Comparator
# ---------------------------------------------------------------------------

async def run_compare_product_price(
    client: genai.Client,
    image_b64: str,
    question: str = "",
) -> str:
    # Opportunistically decode any visible barcode first for exact product matching.
    codes = await asyncio.to_thread(_decode_barcodes_sync, image_b64)
    barcode_hint = ""
    if codes:
        barcode_hint = f"\nWykryty kod z opakowania/metki ({codes[0][0]}): {codes[0][1]}"

    profile = get_user_profile()
    sys_prompt = (
        _VISION_PROMPT
        + "\n\nJesteś rzeczową doradczynią zakupową. Zawsze wyszukuj aktualne ceny w polskich sklepach "
        "(Allegro, Zalando, Lounge by Zalando, eobuwie, Ceneo, IKEA, RTV Euro AGD) i dawaj uczciwą, "
        "konkretną ocenę jakości wykonania (materiał, faktura, szwy, zapięcia) i opłacalności."
        + (f"\n\nProfil i preferencje użytkowniczki:\n{profile}" if profile else "")
    )
    prompt = (
        f"Użytkowniczka ogląda produkt i chce ocenić jego wygląd, jakość oraz porównać cenę w internecie.{barcode_hint}\n"
        f"Dodatkowe pytanie / cena w sklepie: {question or 'Rozpoznaj dokładnie ten produkt, opisz detale wizualne i materiały, sprawdź aktualne ceny online w Polsce i oceń opłacalność.'}"
    )
    text = await _vision_call_with_search_fallback(
        client, image_b64, sys_prompt, prompt, use_web_search=True
    )
    return text or "Nie udało się rozpoznać produktu. Zbliż metkę, logo lub kod kreskowy i spróbuj ponownie."


# ---------------------------------------------------------------------------
# 9. Location / Reverse Geocoding ("Gdzie jestem?") via iOS CoreLocation RPC
# ---------------------------------------------------------------------------

async def fetch_device_coordinates(
    room: Any,
    participant_identity: str | None,
    timeout: float = 15.0,
) -> tuple[dict[str, Any] | None, str | None]:
    """Request GPS coordinates from iPhone via LiveKit RPC `location.current`.
    Returns (coords_dict, error_message)."""
    rpc_res = await _call_device_rpc(
        room,
        participant_identity,
        "location.current",
        {},
        timeout=timeout,
    )
    if rpc_res is None:
        return None, (
            "Telefon nie udostępnił jeszcze funkcji lokalizacji GPS. "
            "Aby sprawdzać dokładny adres, wgraj najnowszą wersję aplikacji VisionClaw na iPhone'a i zezwól na dostęp do lokalizacji."
        )
    if not rpc_res.get("ok"):
        return None, str(rpc_res.get("error") or "Nie udało się pobrać lokalizacji z iPhone'a.")
    lat = rpc_res.get("lat")
    lon = rpc_res.get("lon")
    if lat is None or lon is None:
        return None, "iPhone nie zwrócił współrzędnych GPS."
    return rpc_res, None


async def _reverse_geocode_nominatim(lat: float, lon: float) -> dict[str, Any]:
    url = "https://nominatim.openstreetmap.org/reverse"
    params = {
        "format": "jsonv2",
        "lat": f"{lat:.6f}",
        "lon": f"{lon:.6f}",
        "zoom": "18",
        "addressdetails": "1",
        "accept-language": "pl",
    }
    headers = {"User-Agent": "VisionClaw-Assistive/1.0 (personal-assistive-app)"}
    async with aiohttp.ClientSession() as http:
        async with http.get(url, params=params, headers=headers, timeout=aiohttp.ClientTimeout(total=10)) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Nominatim HTTP {resp.status}")
            return await resp.json()


async def run_get_current_location(room: Any, participant_identity: str | None) -> str:
    coords, err = await fetch_device_coordinates(room, participant_identity)
    if err or not coords:
        return err or "Nie udało się ustalić lokalizacji."

    lat = float(coords["lat"])
    lon = float(coords["lon"])
    acc = coords.get("accuracy_m")
    try:
        geo = await _reverse_geocode_nominatim(lat, lon)
    except Exception as exc:
        logger.warning("Reverse geocoding failed: %s", exc)
        return f"Mam Twoje współrzędne GPS ({lat:.5f}, {lon:.5f}), ale nie udało się pobrać nazwy ulicy."

    addr = geo.get("address") or {}
    road = (addr.get("road") or addr.get("pedestrian") or addr.get("footway") or "").strip()
    house = (addr.get("house_number") or "").strip()
    suburb = (addr.get("quarter") or addr.get("suburb") or addr.get("neighbourhood") or "").strip()
    city = (addr.get("city") or addr.get("town") or addr.get("village") or "").strip()
    poi = (geo.get("name") or "").strip()

    street_part = f"{road} {house}".strip() if road else ""
    parts = [p for p in [street_part, suburb, city] if p]
    location_line = ", ".join(parts) if parts else (geo.get("display_name") or f"{lat:.5f}, {lon:.5f}")

    extra = []
    if poi and poi.lower() not in location_line.lower():
        extra.append(f"w pobliżu obiektu: {poi}")
    if acc is not None:
        try:
            extra.append(f"dokładność GPS około {round(float(acc))} metrów")
        except Exception:
            pass
    suffix = f" ({'; '.join(extra)})" if extra else ""
    return f"Jesteś w okolicy: {location_line}{suffix}."


# ---------------------------------------------------------------------------
# 10. Warsaw Public Transit (Official ZTM GTFS gtfs.ztm.waw.pl/last + Search fallback)
# ---------------------------------------------------------------------------

_GTFS_URL = "https://gtfs.ztm.waw.pl/last"
_GTFS_CACHE_DIR = tempfile.gettempdir()
_GTFS_MEM: dict[str, Any] | None = None
_GTFS_BUILD_LOCK = threading.Lock()
_GTFS_BUILDING = False

_STOP_ABBREVS: dict[str, tuple[str, ...]] = {
    "dw": ("dworzec", "dworca"),
    "pl": ("plac", "placu"),
    "al": ("aleja", "aleje", "alei"),
    "os": ("osiedle", "osiedla"),
    "cm": ("cmentarz", "cmentarza"),
    "r": ("rondo", "ronda"),
    "sw": ("swiety", "swietego", "swieta"),
    "gen": ("general", "generala"),
    "ks": ("ksiadz", "ksiedza"),
    "zach": ("zachodni", "zachodnia"),
    "wsch": ("wschodni", "wschodnia"),
    "pln": ("polnocny", "polnocna"),
    "pld": ("poludniowy", "poludniowa"),
    "gl": ("glowny", "glowna"),
}

_WEEKDAY_COLS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _gtfs_cache_path(today_str: str) -> str:
    return os.path.join(_GTFS_CACHE_DIR, f"wtp_gtfs_{today_str}.pkl")


def _build_gtfs_index_sync(today_str: str, weekday_idx: int) -> dict[str, Any]:
    """Download official ZTM Warsaw GTFS zip and index ONLY today's active schedule."""
    t0 = time.monotonic()
    req = urllib.request.Request(_GTFS_URL, headers={"User-Agent": "VisionClaw-Assistive/1.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        raw_zip = resp.read()
    t_dl = time.monotonic() - t0

    zf = zipfile.ZipFile(io.BytesIO(raw_zip))
    weekday_col = _WEEKDAY_COLS[weekday_idx]
    active_svcs: set[str] = set()
    if "calendar.txt" in zf.namelist():
        with zf.open("calendar.txt") as f:
            for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
                sd = (row.get("start_date") or "").strip()
                ed = (row.get("end_date") or "").strip()
                if sd <= today_str <= ed and (row.get(weekday_col) or "").strip() == "1":
                    sid = (row.get("service_id") or "").strip()
                    if sid:
                        active_svcs.add(sid)
    if "calendar_dates.txt" in zf.namelist():
        with zf.open("calendar_dates.txt") as f:
            for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
                if (row.get("date") or "").strip() != today_str:
                    continue
                sid = (row.get("service_id") or "").strip()
                ex = (row.get("exception_type") or "").strip()
                if ex == "1" and sid:
                    active_svcs.add(sid)
                elif ex == "2":
                    active_svcs.discard(sid)

    routes_by_id: dict[str, str] = {}
    route_descs: dict[str, str] = {}
    with zf.open("routes.txt") as f:
        for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
            rid = (row.get("route_id") or "").strip()
            short = (row.get("route_short_name") or "").strip()
            desc = (row.get("route_desc") or "").strip()
            if rid and short:
                routes_by_id[rid] = short
                short_u = short.upper()
                if desc and short_u not in route_descs:
                    route_descs[short_u] = desc

    trips: dict[str, tuple[str, str]] = {}
    with zf.open("trips.txt") as f:
        for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
            svc = (row.get("service_id") or "").strip()
            if active_svcs and svc not in active_svcs:
                continue
            tid = (row.get("trip_id") or "").strip()
            rid = (row.get("route_id") or "").strip()
            ln = routes_by_id.get(rid, rid)
            hs = (row.get("trip_headsign") or "").strip()
            prefix = f"{ln} -> "
            if hs.startswith(prefix):
                hs = hs[len(prefix):].strip()
            if tid:
                trips[tid] = (ln, hs)

    stops: dict[str, dict[str, Any]] = {}
    with zf.open("stops.txt") as f:
        for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
            sid = (row.get("stop_id") or "").strip()
            name = (row.get("stop_name") or "").strip()
            if not sid or not name:
                continue
            try:
                lat = float(row.get("stop_lat") or 0)
                lon = float(row.get("stop_lon") or 0)
            except ValueError:
                lat, lon = 0.0, 0.0
            stops[sid] = {
                "id": sid,
                "code": (row.get("stop_code") or "").strip(),
                "name": name,
                "norm_name": _normalize_alias(name),
                "lat": lat,
                "lon": lon,
            }

    departures: dict[str, list[tuple[int, str, str]]] = {}
    stops_by_line: dict[str, set[str]] = {}
    prefixes = tuple((s + "_").encode("ascii") for s in active_svcs) if active_svcs else ()
    # Check if trip_ids actually share the service_id_ prefix (ZTM Warsaw does) for 10x faster scanning.
    use_prefix = bool(prefixes) and any(tid.startswith(tuple(s + "_" for s in active_svcs)) for tid in list(trips)[:10])

    with zf.open("stop_times.txt") as f:
        next(f, None)  # skip header
        for raw in f:
            if use_prefix and not raw.startswith(prefixes):
                continue
            parts = raw.split(b",", 4)
            if len(parts) < 4:
                continue
            tid = parts[0].decode("ascii", errors="ignore")
            trip_info = trips.get(tid)
            if trip_info is None:
                continue
            dep_b = parts[2]
            if len(dep_b) < 5:
                continue
            try:
                dep_min = int(dep_b[0:2]) * 60 + int(dep_b[3:5])
            except ValueError:
                continue
            sid = parts[3].decode("ascii", errors="ignore")
            ln, hs = trip_info
            departures.setdefault(sid, []).append((dep_min, ln, hs))
            stops_by_line.setdefault(ln.upper(), set()).add(sid)

    for deps in departures.values():
        deps.sort(key=lambda item: item[0])

    index = {
        "date": today_str,
        "stops": stops,
        "departures": departures,
        "stops_by_line": stops_by_line,
        "route_descs": route_descs,
    }

    # Persist atomically in /tmp so spawned LiveKit job processes load it in ~0.15s.
    try:
        cache_path = _gtfs_cache_path(today_str)
        tmp_path = f"{cache_path}.tmp.{os.getpid()}"
        with open(tmp_path, "wb") as out:
            pickle.dump(index, out, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, cache_path)
        for fname in os.listdir(_GTFS_CACHE_DIR):
            if fname.startswith("wtp_gtfs_") and fname.endswith(".pkl") and fname != os.path.basename(cache_path):
                try:
                    os.remove(os.path.join(_GTFS_CACHE_DIR, fname))
                except OSError:
                    pass
    except Exception:
        logger.debug("could not write GTFS cache to /tmp", exc_info=True)

    logger.info(
        "WTP GTFS indexed for %s: dl=%.2fs total=%.2fs stops=%d lines=%d",
        today_str, t_dl, time.monotonic() - t0, len(stops), len(stops_by_line),
    )
    return index


def _load_gtfs_from_disk_or_mem(today_str: str) -> dict[str, Any] | None:
    global _GTFS_MEM
    if _GTFS_MEM is not None and _GTFS_MEM.get("date") == today_str:
        return _GTFS_MEM
    path = _gtfs_cache_path(today_str)
    if os.path.exists(path):
        try:
            with open(path, "rb") as f:
                loaded = pickle.load(f)
            if isinstance(loaded, dict) and loaded.get("date") == today_str:
                _GTFS_MEM = loaded
                return _GTFS_MEM
        except Exception:
            logger.debug("failed reading cached GTFS pickle", exc_info=True)
    return None


def start_gtfs_warmup_thread() -> None:
    """Kick off background download+index of today's official ZTM Warsaw GTFS feed."""
    global _GTFS_BUILDING
    now_dt = datetime.now(get_user_timezone())
    today_str = now_dt.strftime("%Y%m%d")
    if _load_gtfs_from_disk_or_mem(today_str) is not None:
        return
    with _GTFS_BUILD_LOCK:
        if _GTFS_BUILDING:
            return
        _GTFS_BUILDING = True

    def _worker() -> None:
        global _GTFS_MEM, _GTFS_BUILDING
        try:
            idx = _build_gtfs_index_sync(today_str, now_dt.weekday())
            _GTFS_MEM = idx
        except Exception as exc:
            logger.warning("WTP GTFS warmup failed: %s", exc)
        finally:
            with _GTFS_BUILD_LOCK:
                _GTFS_BUILDING = False

    threading.Thread(target=_worker, name="wtp-gtfs-warmup", daemon=True).start()


async def _get_gtfs_index(now_dt: datetime, max_wait_s: float = 4.0) -> dict[str, Any] | None:
    today_str = now_dt.strftime("%Y%m%d")
    cached = _load_gtfs_from_disk_or_mem(today_str)
    if cached is not None:
        return cached
    start_gtfs_warmup_thread()
    deadline = time.monotonic() + max_wait_s
    while time.monotonic() < deadline:
        await asyncio.sleep(0.25)
        cached = _load_gtfs_from_disk_or_mem(today_str)
        if cached is not None:
            return cached
        if not _GTFS_BUILDING:
            break
    return _load_gtfs_from_disk_or_mem(today_str)


def _match_stop_name(norm_query: str, stop_norm_name: str) -> bool:
    if not norm_query:
        return False
    if norm_query in stop_norm_name:
        return True
    q_words = re.findall(r"[a-z0-9]+", norm_query)
    if not q_words:
        return False
    s_words = re.findall(r"[a-z0-9]+", stop_norm_name)
    expanded: list[str] = []
    for w in s_words:
        expanded.append(w)
        expanded.extend(_STOP_ABBREVS.get(w, ()))
    return all(any(sw.startswith(qw) or qw.startswith(sw) for sw in expanded if len(sw) >= 2) for qw in q_words)


def _query_gtfs_departures(
    index: dict[str, Any],
    stop_name: str,
    line: str,
    direction: str,
    lat: float | None,
    lon: float | None,
    now_dt: datetime,
) -> str | None:
    stops: dict[str, dict[str, Any]] = index["stops"]
    departures: dict[str, list[tuple[int, str, str]]] = index["departures"]
    stops_by_line: dict[str, set[str]] = index["stops_by_line"]
    route_descs: dict[str, str] = index["route_descs"]

    want_line = line.strip().upper()
    want_dir = _normalize_alias(direction) if direction.strip() else ""
    now_min = now_dt.hour * 60 + now_dt.minute

    # Restrict candidate stop IDs if a specific line was requested
    line_stop_ids: set[str] | None = None
    if want_line:
        line_stop_ids = stops_by_line.get(want_line)
        if not line_stop_ids:
            return f"Linia {want_line} nie kursuje dzisiaj według oficjalnego rozkładu WTP Warszawa."

    matched_stops: list[tuple[float | None, dict[str, Any]]] = []
    if stop_name.strip():
        raw_q = stop_name.strip()
        post_match = re.search(r"\b(\d{2})\b$", raw_q)
        wanted_post = post_match.group(1) if post_match else ""
        base_name = _normalize_alias(raw_q[:post_match.start()].strip() if post_match else raw_q)

        pool = [stops[sid] for sid in line_stop_ids if sid in stops] if line_stop_ids is not None else list(stops.values())
        exact = [s for s in pool if s["norm_name"] == base_name]
        candidates = exact or [s for s in pool if _match_stop_name(base_name, s["norm_name"])]
        if wanted_post:
            candidates = [s for s in candidates if s["code"] == wanted_post] or candidates
        if not candidates and line_stop_ids is not None:
            return f"Linia {want_line} nie zatrzymuje się dziś na przystanku „{stop_name}”."
        matched_stops = [(None, s) for s in candidates[:6]]
    elif lat is not None and lon is not None:
        pool = [stops[sid] for sid in line_stop_ids if sid in stops] if line_stop_ids is not None else list(stops.values())
        with_dist = [
            (_haversine_m(lat, lon, s["lat"], s["lon"]), s)
            for s in pool
            if s["lat"] and s["lon"]
        ]
        with_dist.sort(key=lambda pair: pair[0])
        max_dist = 2000.0 if want_line else 800.0
        close = [(d, s) for d, s in with_dist[:6] if d <= max_dist]
        if not close and with_dist and want_line:
            close = with_dist[:2]  # show nearest stop of that line even if further away
        matched_stops = close
    elif want_line:
        desc = route_descs.get(want_line, "")
        short_desc = desc.split("|")[0].strip() if desc else ""
        if short_desc:
            return (
                f"Linia {want_line} kursuje dziś na trasie: {short_desc}. "
                "Podaj nazwę przystanku albo włącz lokalizację GPS, to podam dokładne najbliższe odjazdy."
            )
        return f"Linia {want_line} kursuje dzisiaj. Podaj nazwę przystanku, a sprawdzę dokładne odjazdy."
    else:
        return "Podaj proszę nazwę przystanku lub numer linii WTP w Warszawie, a sprawdzę najbliższe odjazdy."

    if not matched_stops:
        return f"Nie znalazłam w oficjalnym rozkładzie WTP przystanku pasującego do „{stop_name}”."

    out_blocks: list[str] = []
    for dist_m, st in matched_stops:
        raw_deps = departures.get(st["id"]) or []
        upcoming: list[tuple[int, str, str, str]] = []
        for dep_min, ln, hs in raw_deps:
            if want_line and ln.upper() != want_line:
                continue
            diff = dep_min - now_min
            if 0 <= diff <= 90:
                if want_dir and want_dir not in _normalize_alias(hs):
                    continue
                hh = (dep_min // 60) % 24
                mm = dep_min % 60
                upcoming.append((diff, ln, f"{hh:02d}:{mm:02d}", hs))
                if len(upcoming) >= 4:
                    break
        if not upcoming and want_dir:
            # Retry without direction filter if user used a slightly different phrasing
            for dep_min, ln, hs in raw_deps:
                if want_line and ln.upper() != want_line:
                    continue
                diff = dep_min - now_min
                if 0 <= diff <= 90:
                    hh = (dep_min // 60) % 24
                    mm = dep_min % 60
                    upcoming.append((diff, ln, f"{hh:02d}:{mm:02d}", hs))
                    if len(upcoming) >= 4:
                        break
        if not upcoming:
            continue
        dist_note = f" (ok. {round(dist_m)} m stąd)" if dist_m is not None else ""
        post_code = f" {st['code']}" if st["code"] else ""
        dep_strs = [
            f"linia {ln} za {mins} min ({hhmm}, kier. {hs})"
            if mins > 0
            else f"linia {ln} teraz ({hhmm}, kier. {hs})"
            for mins, ln, hhmm, hs in upcoming[:4]
        ]
        out_blocks.append(f"Przystanek {st['name']}{post_code}{dist_note}: " + "; ".join(dep_strs))
        if len(out_blocks) >= 4:
            break

    if out_blocks:
        return f"Najbliższe odjazdy WTP (stan na {now_dt.strftime('%H:%M')}):\n" + "\n".join(out_blocks)
    first_stop = matched_stops[0][1]["name"]
    ln_label = f" linii {want_line}" if want_line else ""
    return f"W najbliższych 90 minutach nie ma zaplanowanych odjazdów{ln_label} z przystanku {first_stop}."


async def run_warsaw_transit(
    stop_name: str = "",
    line: str = "",
    direction: str = "",
    room: Any = None,
    participant_identity: str | None = None,
    client: genai.Client | None = None,
) -> str:
    """Look up official scheduled Warsaw WTP departures via gtfs.ztm.waw.pl/last (with fast Search fallback)."""
    tz = get_user_timezone()
    now_dt = datetime.now(tz)

    # If user didn't name a stop, try iPhone GPS with a brisk 6s timeout so we never hang.
    lat: float | None = None
    lon: float | None = None
    if not stop_name.strip() and room is not None and participant_identity:
        coords, _ = await fetch_device_coordinates(room, participant_identity, timeout=6.0)
        if coords:
            lat = float(coords["lat"])
            lon = float(coords["lon"])

    try:
        gtfs_idx = await _get_gtfs_index(now_dt, max_wait_s=4.0)
        if gtfs_idx is not None:
            result = _query_gtfs_departures(gtfs_idx, stop_name, line, direction, lat, lon, now_dt)
            if result:
                return result
    except Exception as exc:
        logger.warning("WTP GTFS lookup failed (%r); falling back to web search", exc)

    # Fast fallback while GTFS is warming up on cold boot (or if ZTM feed is temporarily down)
    if not stop_name.strip() and lat is not None and lon is not None:
        try:
            geo = await _reverse_geocode_nominatim(lat, lon)
            addr = geo.get("address") or {}
            stop_name = addr.get("road") or addr.get("suburb") or "Warszawa"
        except Exception:
            stop_name = "Warszawa"
    if not stop_name.strip() and not line.strip():
        return "Podaj proszę nazwę przystanku lub numer linii WTP w Warszawie, a sprawdzę odjazdy."
    if client is None:
        return "Trwa ładowanie rozkładu WTP Warszawa, spróbuj proszę zapytać ponownie za kilka sekund."

    q_stop = f" przystanek {stop_name}" if stop_name.strip() else " Warszawa"
    q_line = f" linia {line}" if line.strip() else ""
    q_dir = f" w kierunku {direction}" if direction.strip() else ""
    query = (
        f"Aktualny rozkład jazdy WTP Warszawa na {format_polish_now()}:{q_stop}{q_line}{q_dir}. "
        "Podaj zwięźle po polsku (bez markdownu), jaką ma trasę lub najbliższe odjazdy."
    )
    resp = await client.aio.models.generate_content(
        model=os.environ.get("QUICK_SEARCH_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite",
        contents=query,
        config=genai_types.GenerateContentConfig(
            tools=[genai_types.Tool(google_search=genai_types.GoogleSearch())],
            thinking_config=genai_types.ThinkingConfig(thinking_level="low"),
        ),
    )
    text = (resp.text or "").strip()
    return text or f"Nie udało się znaleźć aktualnego rozkładu dla{q_stop}{q_line}."


# ---------------------------------------------------------------------------
# 11. Built-in Capabilities & Voice Commands Guide ("Jakie masz funkcje?")
# ---------------------------------------------------------------------------

_CAPABILITIES_OVERVIEW = (
    "Mogę Ci pomóc w dziewięciu głównych obszarach. "
    "Po pierwsze: opis otoczenia i czytanie na żywo z okularów albo kamery, w tym dokładna analiza zdjęć i drobnego druku. "
    "Po drugie: skaner kodów kreskowych i kodów QR — powiem co to za produkt, jaki ma skład, wagę i alergeny. "
    "Po trzecie: sprawdzanie leków, dawek, dat ważności i oficjalnych ulotek. "
    "Po czwarte: kontrola stroju przed wyjściem — plamy, kocia sierść, kolory — albo sprawdzenie, czy światła w pokoju są zgaszone. "
    "Po piąte: porównywarka cen i jakości podczas zakupów na Allegro, Zalando, eobuwie i w innych sklepach. "
    "Po szóste: trwała pamięć i pamięć wizualna — możesz poprosić, żebym zapamiętała fakt, notatkę, listę zakupów albo miejsce, gdzie odłożyłaś przedmiot. "
    "Po siódme: poczta Gmail i Kalendarz — czytam najnowsze maile, wysyłam maile po potwierdzeniu oraz sprawdzam i dopisuję wydarzenia w Kalendarzu. "
    "Po ósme: rozkład jazdy WTP Warszawa na żywo oraz sprawdzanie dokładnego adresu GPS, gdzie jesteś. "
    "Po dziewiąte: szybkie wyszukiwanie aktualnych informacji w internecie, na przykład pogody czy godzin otwarcia. "
    "Gdy chcesz zakończyć rozmowę i wyłączyć kamery, wystarczy powiedzieć na przykład: Kończymy rozmowę albo Rozłącz się. "
    "Powiedz, o której z tych funkcji chcesz usłyszeć dokładniej z przykładami komend."
)

_CAPABILITIES_TOPICS: dict[str, str] = {
    "skaner": "Skaner kodów kreskowych i QR: skieruj kod z opakowania na środek kadru w odległości około 20 centymetrów i powiedz na przykład: Zeskanuj kod kreskowy, albo Sprawdź ten kod QR. Odczytam nazwę produktu, markę, gramaturę, skład i alergeny.",
    "lek": "Sprawdzanie leków i ulotek: pokaż opakowanie albo blister z datą ważności i powiedz: Sprawdź ten lek, albo Przeczytaj datę ważności i ulotkę tego leku. Podam nazwę, dawkę, termin ważności i zwięzłe informacje z polskiej ulotki.",
    "stroj": "Kontrola stroju i mieszkania przed wyjściem: stań przed lustrem i powiedz: Sprawdź mój strój przed wyjściem, albo Czy mam plamy lub sierść na ubraniu. Przed wyjściem z pokoju możesz też powiedzieć: Sprawdź, czy zgasiłam światła w pokoju.",
    "zakupy": "Porównywarka cen i jakości: pokaż metkę, pudełko albo produkt w sklepie i powiedz: Ile to kosztuje w internecie, albo Oceń jakość i sprawdź cenę na Allegro i Zalando. Podam materiały, detale oraz aktualne ceny online.",
    "pamiec": "Trwała pamięć i pamięć wizualna: powiedz Zapamiętaj, że... a zapiszę to na stałe między rozmowami, na przykład ulubiony przystanek albo ważną datę. Gdy coś odkładasz, spójrz na to i powiedz: Zapamiętaj, gdzie położyłam klucze. Później zapytaj: Gdzie położyłam klucze. Działają też listy, na przykład: Dodaj mleko do listy zakupów.",
    "poczta": "Poczta Gmail i Kalendarz: powiedz Jaki mam najnowszy mail, Przeczytaj nieprzeczytane maile, albo Wyślij maila do wybranej osoby — przed wysyłką zawsze przeczytam odbiorcę, temat i treść i poproszę o potwierdzenie. Do Kalendarza powiedz: Co mam jutro w kalendarzu, albo Dopisz wizytę u dentysty we wtorek o 14.",
    "kalendarz": "Kalendarz iPhone'a: powiedz Co mam dzisiaj w kalendarzu, Co mam w tym tygodniu, albo Dodaj do kalendarza basen w piątek o 18.",
    "rozklad": "Rozkład jazdy WTP Warszawa: powiedz Za ile mam tramwaj z wybranego przystanku, albo Jakie autobusy odjeżdżają z mojego przystanku. Jeśli masz zapisany ulubiony przystanek w pamięci, wystarczy powiedzieć z mojego przystanku.",
    "lokalizacja": "Sprawdzanie gdzie jesteś: powiedz Gdzie dokładnie jestem, albo Pod jakim adresem się znajduję. Podam ulicę, numer budynku i dzielnicę na podstawie GPS z iPhone'a.",
    "koniec": "Kończenie rozmowy głosem: powiedz Kończymy rozmowę, Do widzenia, rozłącz się albo Wyłącz VisionClaw. Pożegnam się i wyłączę połączenie oraz kamerę okularów, a później możesz mnie znów włączyć szybkim uruchomieniem.",
}


def get_capabilities_guide(topic: str = "") -> str:
    raw = _normalize_alias(topic or "")
    if not raw or raw in ("wszystko", "all", "ogolnie", "lista", "pomoc", "funkcje"):
        return _CAPABILITIES_OVERVIEW
    keyword_map = [
        (("kod", "skan", "qr", "ean", "kresk"), "skaner"),
        (("lek", "ulotk", "dawk", "wazn", "tablet"), "lek"),
        (("stroj", "ubran", "plam", "swiatl", "wyjsc", "pokoj", "lustr"), "stroj"),
        (("cen", "porown", "sklep", "zakup", "allegro", "zalando", "produkt"), "zakupy"),
        (("pami", "gdzie poloz", "odloz", "notat", "list", "zapamiet"), "pamiec"),
        (("mail", "poczt", "skrzynk", "wiadom"), "poczta"),
        (("kalendar", "wydarzen", "spotkan", "termin"), "kalendarz"),
        (("rozklad", "tramwaj", "autobus", "metro", "przystan", "wtp", "dojazd"), "rozklad"),
        (("gdzie jestem", "lokaliz", "gps", "adres", "ulic"), "lokalizacja"),
        (("koniec", "koncz", "rozlacz", "wylacz", "zamknij", "do widzenia"), "koniec"),
    ]
    for keys, target in keyword_map:
        if any(k in raw for k in keys):
            return _CAPABILITIES_TOPICS[target]
    return _CAPABILITIES_OVERVIEW
