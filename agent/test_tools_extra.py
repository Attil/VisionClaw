"""Tests for tools_extra.py:
1. Unit & integration tests for Polish datetime, contact alias resolution, email confirmation gate,
   local SMTP server delivery, mocked iCloud CalDAV and Google Calendar REST backends.
2. Live Gemini Vision API test of run_analyze_photo() using a synthesized Polish medicine label JPEG.
"""

from __future__ import annotations

import asyncio
import base64
import io
import os
import sys
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from PIL import Image, ImageDraw, ImageFont

AGENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(AGENT_DIR))

import tools_extra  # noqa: E402


def _load_dotenv_into_os() -> None:
    env_file = AGENT_DIR / ".env"
    if not env_file.exists():
        return
    for raw in env_file.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _make_polish_label_jpeg_b64() -> str:
    img = Image.new("RGB", (900, 420), color=(250, 250, 245))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 880, 400], outline=(30, 80, 160), width=6)
    try:
        font_big = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 44)
        font_med = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 30)
    except Exception:
        font_big = ImageFont.load_default()
        font_med = ImageFont.load_default()

    draw.text((50, 55), "IBUPROM MAX 400 mg", fill=(20, 50, 140), font=font_big)
    draw.text((50, 130), "Tabletki powlekane - 24 sztuki", fill=(30, 30, 30), font=font_med)
    draw.text((50, 195), "Dawkowanie: 1 tabletka co 4-6 godzin", fill=(30, 30, 30), font=font_med)
    draw.text((50, 255), "Data waznosci: 08/2027", fill=(180, 20, 20), font=font_med)
    draw.text((50, 315), "Cena: 19,99 zl", fill=(20, 110, 40), font=font_med)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class ToolsExtraUnitTests(unittest.TestCase):
    def test_polish_now_format(self) -> None:
        now_str = tools_extra.format_polish_now()
        self.assertIn("Dzisiaj jest", now_str)
        self.assertIn("godzina", now_str)
        self.assertIn("Europe/Warsaw", now_str)

    def test_recipient_resolution_aliases_and_inflections(self) -> None:
        contacts = tools_extra.parse_email_contacts("Damian:attil2@gmail.com,syn:attil2@gmail.com,Kasia:kasia@example.com")
        self.assertEqual(tools_extra.resolve_recipient("damian", contacts), ("attil2@gmail.com", None))
        self.assertEqual(tools_extra.resolve_recipient("Damiana", contacts), ("attil2@gmail.com", None))
        self.assertEqual(tools_extra.resolve_recipient("syna", contacts), ("attil2@gmail.com", None))
        self.assertEqual(tools_extra.resolve_recipient("direct@example.com", contacts), ("direct@example.com", None))
        addr, err = tools_extra.resolve_recipient("Nieznany", contacts)
        self.assertIsNone(addr)
        self.assertIn("Nie znaleziono", err or "")

    def test_send_email_requires_confirmation_then_sends(self) -> None:
        env = {
            "SMTP_HOST": "smtp.example.com",
            "SMTP_PORT": "465",
            "SMTP_USER": "mama@example.com",
            "SMTP_PASSWORD": "app-password",
            "EMAIL_CONTACTS": "Damian:attil2@gmail.com",
        }
        with patch.dict(os.environ, env, clear=False):
            with patch("tools_extra._send_smtp_sync") as mock_smtp:
                res_unconfirmed = asyncio.run(
                    tools_extra.run_send_email("Damiana", "Obiad", "Przyjedź o 15:00.", confirmed=False)
                )
                self.assertIn("WYMAGANE POTWIERDZENIE", res_unconfirmed)
                self.assertIn("attil2@gmail.com", res_unconfirmed)
                mock_smtp.assert_not_called()

                res_confirmed = asyncio.run(
                    tools_extra.run_send_email("Damiana", "Obiad", "Przyjedź o 15:00.", confirmed=True)
                )
                self.assertIn("została wysłana", res_confirmed)
                mock_smtp.assert_called_once_with("attil2@gmail.com", "Obiad", "Przyjedź o 15:00.")

    def test_calendar_unconfigured_graceful_message(self) -> None:
        clean_env = {
            "CALDAV_USER": "",
            "CALDAV_PASSWORD": "",
            "GOOGLE_CALENDAR_CLIENT_ID": "",
            "GOOGLE_CALENDAR_CLIENT_SECRET": "",
            "GOOGLE_CALENDAR_REFRESH_TOKEN": "",
        }
        with patch.dict(os.environ, clean_env, clear=False):
            res_list = asyncio.run(tools_extra.run_list_calendar_events(days_ahead=3))
            res_create = asyncio.run(tools_extra.run_create_calendar_event("Lekarz", "2026-12-15T14:30:00"))
            self.assertIn("nie jest jeszcze podłączony", res_list)
            self.assertIn("nie jest jeszcze podłączony", res_create)

    def test_calendar_caldav_backend_dispatch(self) -> None:
        env = {"CALDAV_USER": "mama@icloud.com", "CALDAV_PASSWORD": "xxxx-xxxx-xxxx-xxxx"}
        with patch.dict(os.environ, env, clear=False):
            with patch(
                "tools_extra._caldav_list_events_sync",
                return_value=["poniedziałek 14.12.2026, godz. 10:00–11:00: Wizyta u okulisty"],
            ) as mock_list:
                res = asyncio.run(tools_extra.run_list_calendar_events(days_ahead=5))
                self.assertIn("Wizyta u okulisty", res)
                mock_list.assert_called_once()

            with patch(
                "tools_extra._caldav_create_event_sync",
                return_value="wtorek 15.12.2026, godz. 14:30–15:30: Dentysta",
            ) as mock_create:
                res = asyncio.run(
                    tools_extra.run_create_calendar_event("Dentysta", "2026-12-15T14:30:00", 60)
                )
                self.assertIn("Dodano wydarzenie", res)
                self.assertIn("Dentysta", res)
                mock_create.assert_called_once()

    def test_calendar_google_backend_dispatch(self) -> None:
        env = {
            "CALDAV_USER": "",
            "CALDAV_PASSWORD": "",
            "GOOGLE_CALENDAR_CLIENT_ID": "cid",
            "GOOGLE_CALENDAR_CLIENT_SECRET": "csec",
            "GOOGLE_CALENDAR_REFRESH_TOKEN": "rtok",
        }
        with patch.dict(os.environ, env, clear=False):
            with patch(
                "tools_extra._google_list_events",
                new=AsyncMock(return_value=["środa 16.12.2026, godz. 12:00–13:00: Obiad z rodziną"]),
            ):
                res = asyncio.run(tools_extra.run_list_calendar_events(days_ahead=7))
                self.assertIn("Obiad z rodziną", res)

            with patch(
                "tools_extra._google_create_event",
                new=AsyncMock(return_value="czwartek 17.12.2026, godz. 09:00–10:00: Rehabilitacja"),
            ):
                res = asyncio.run(
                    tools_extra.run_create_calendar_event("Rehabilitacja", "2026-12-17T09:00:00", 60)
                )
                self.assertIn("Dodano wydarzenie", res)
                self.assertIn("Rehabilitacja", res)

    def test_calendar_and_contacts_livekit_rpc_priority(self) -> None:
        import json

        class FakeLocalParticipant:
            async def perform_rpc(self, *, destination_identity, method, payload, response_timeout=None):
                data = json.loads(payload)
                if method == "calendar.list":
                    return json.dumps({
                        "ok": True,
                        "events": [
                            {
                                "title": "Wizyta u kardiologa",
                                "start": "2026-12-15T10:30:00+01:00",
                                "end": "2026-12-15T11:15:00+01:00",
                                "all_day": False,
                                "location": "Przychodnia Centrum",
                                "calendar": "iCloud",
                            }
                        ],
                    })
                if method == "calendar.create":
                    return json.dumps({
                        "ok": True,
                        "title": data["title"],
                        "calendar": "Domowy",
                    })
                if method == "contacts.lookup":
                    if "damian" in data["query"].lower():
                        return json.dumps({
                            "ok": True,
                            "matches": [{"name": "Damian Rakowski", "email": "attil2@gmail.com"}],
                        })
                    return json.dumps({
                        "ok": True,
                        "matches": [
                            {"name": "Ania Kowalska", "email": "ania.k@example.com"},
                            {"name": "Ania Nowak", "email": "ania.n@example.com"},
                        ],
                    })
                raise RuntimeError("unsupported")

        fake_room = MagicMock()
        fake_room.local_participant = FakeLocalParticipant()

        res_list = asyncio.run(
            tools_extra.run_list_calendar_events(days_ahead=7, room=fake_room, participant_identity="mama")
        )
        self.assertIn("Wizyta u kardiologa", res_list)
        self.assertIn("Przychodnia Centrum", res_list)

        res_create = asyncio.run(
            tools_extra.run_create_calendar_event(
                "Fryzjer", "2026-12-16T15:00:00", 45, room=fake_room, participant_identity="mama"
            )
        )
        self.assertIn("Dodano wydarzenie do kalendarza na iPhonie", res_create)
        self.assertIn("Domowy", res_create)

        smtp_env = {
            "SMTP_HOST": "smtp.example.com",
            "SMTP_PORT": "465",
            "SMTP_USER": "mama@example.com",
            "SMTP_PASSWORD": "app-password",
            "EMAIL_CONTACTS": "",
        }
        with patch.dict(os.environ, smtp_env, clear=False):
            res_one = asyncio.run(
                tools_extra.run_send_email(
                    "Damiana", "Cześć", "Zadzwoń proszę.", confirmed=False, room=fake_room, participant_identity="mama"
                )
            )
            self.assertIn("attil2@gmail.com", res_one)
            self.assertIn("WYMAGANE POTWIERDZENIE", res_one)

            res_multi = asyncio.run(
                tools_extra.run_send_email(
                    "Ani", "Cześć", "Hej!", confirmed=False, room=fake_room, participant_identity="mama"
                )
            )
            self.assertIn("kilka kontaktów", res_multi)
            self.assertIn("ania.k@example.com", res_multi)

    def test_main_imports_cleanly(self) -> None:
        import main  # noqa: E402
        self.assertTrue(hasattr(main, "analyze_photo"))
        self.assertTrue(hasattr(main, "list_calendar_events"))
        self.assertTrue(hasattr(main, "create_calendar_event"))
        self.assertTrue(hasattr(main, "send_email"))
        self.assertTrue(hasattr(main, "get_current_datetime"))

    def test_live_analyze_photo_with_gemini_api(self) -> None:
        _load_dotenv_into_os()
        api_key = os.environ.get("GOOGLE_API_KEY", "").strip()
        if not api_key or "WKLEJ_TUTAJ" in api_key:
            self.skipTest("GOOGLE_API_KEY not configured")
        from google import genai

        client = genai.Client(api_key=api_key)
        b64 = _make_polish_label_jpeg_b64()
        result = asyncio.run(
            tools_extra.run_analyze_photo(
                client,
                image_b64=b64,
                question="Przeczytaj dokładnie nazwę leku, dawkę, datę ważności i cenę z tego opakowania.",
                use_web_search=False,
            )
        )
        print("\n[LIVE GEMINI VISION RESPONSE]:\n", result)
        low = result.lower()
        self.assertIn("ibuprom", low)
        self.assertIn("400", low)
        self.assertIn("2027", low)
        self.assertIn("19,99", low)


if __name__ == "__main__":
    unittest.main(verbosity=2)
