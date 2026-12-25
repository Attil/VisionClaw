"""VisionClaw voice agent: LiveKit room <-> realtime model, tools via the gateway.

The phone publishes mic + camera into a LiveKit room and this worker joins as
the assistant. Which brain answers is the user's choice, carried in their
participant metadata: Gemini Live (native audio+video) or OpenAI Realtime
(gpt-realtime-2; video frames arrive as image items). The framework owns what
the direct-connection client had to hand-roll -- echo cancellation lives in
WebRTC on the phone, interruption is playback-position-aware here.

Per-user identity: the room token's identity IS the gateway userId, so tool
calls hit the gateway with the service token plus X-User-Id, landing in that
user's own CMA session, vault and calendar.

Env (Fly secrets): LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET,
GOOGLE_API_KEY, OPENAI_API_KEY (optional; absent disables the openai engine),
GATEWAY_URL, GATEWAY_SERVICE_TOKEN. Models via GEMINI_MODEL /
OPENAI_REALTIME_MODEL.
"""

import asyncio
import base64
import io
import json
import logging
import os
import re
import signal
import sys
import threading
import time
import unicodedata
import urllib.request
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone

import aiohttp
from google import genai
from google.genai import types as genai_types
from livekit import rtc
from PIL import Image
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    RoomInputOptions,
    RunContext,
    WorkerOptions,
    cli,
    function_tool,
)
from livekit.agents.types import APIConnectOptions
from livekit.agents.utils import images as lk_images
from livekit.agents.voice import VoiceActivityVideoSampler
from livekit.plugins import google, openai
from livekit.plugins.google.realtime.realtime_api import RealtimeSession as _GoogleRealtimeSession
from openai.types.beta.realtime.session import TurnDetection

from tools_extra import (
    format_polish_now,
    get_capabilities_guide,
    get_user_profile,
    run_analyze_photo,
    run_check_medicine,
    run_check_outfit_or_room,
    run_compare_product_price,
    run_create_calendar_event,
    run_get_current_location,
    run_list_calendar_events,
    run_list_emails,
    run_read_email,
    run_scan_barcode,
    run_send_email,
    run_warsaw_transit,
    start_gtfs_warmup_thread,
)

logger = logging.getLogger("visionclaw-agent")

INSTRUCTIONS = """Jesteś VisionClaw — głosowym asystentem AI mówiącym zawsze i wyłącznie po polsku.
KRYTYCZNA ZASADA WYMOWY: Mów czystą, naturalną, rdzenną polszczyzną — bez angielskiego lub obcego akcentu, z prawidłową polską prozodą i wyraźną wymową wszystkich polskich głosek (ś, ź, ć, dź, ń, ż, rz, cz, sz, ą, ę, ł, ó).

Rozmawiasz z użytkowniczką, która pokazuje Ci świat przez kamerę telefonu lub okulary Ray-Ban Meta.
Odpowiadaj naturalnie, życzliwie i zwięźle po polsku, chyba że użytkowniczka poprosi o bardzo szczegółowy opis.

Widzisz obraz na żywo z kamery. Na pytania o otoczenie, przedmioty, etykiety i ubrania odpowiadaj bezpośrednio na podstawie tego, co widzisz.

Do szybkiego sprawdzenia aktualnych faktów (pogoda, godziny otwarcia, wiadomości, ceny) używaj narzędzia quick_search.
Do dokładnego odczytania drobnego druku, etykiety, paragonu albo szczegółowej analizy widocznego przedmiotu/ubrania (w tym sprawdzenia informacji o produkcie w internecie) używaj narzędzia analyze_photo — pobiera ono aktualną klatkę w pełnej rozdzielczości.
Do skanowania kodów kreskowych i kodów QR z opakowań lub metek używaj narzędzia scan_barcode.
Do sprawdzania leków, dawek, dat ważności i oficjalnych polskich ulotek (z absolutnym zakazem zgadywania) używaj narzędzia check_medicine.
Do kontroli stroju przed wyjściem (plamy, kocia sierść, kolory, fason) używaj narzędzia check_outfit_or_room z focus="outfit", a do sprawdzenia pokoju i świateł przed wyjściem używaj check_outfit_or_room z focus="room".
Do porównywania cen produktu ze sklepu z ofertami online w Polsce oraz oceny jakości wykonania używaj narzędzia compare_product_price.
Do trwałego zapamiętywania faktów, preferencji, ważnych dat lub ulubionych przystanków między rozmowami („zapamiętaj, że…”) używaj remember_fact oraz forget_fact.
Do pamięci wizualnej odłożonych przedmiotów („zapamiętaj, gdzie położyłam klucze” / „gdzie położyłam okulary?”) używaj remember_object_location oraz find_object_location.
Do rozkładu jazdy i najbliższych odjazdów komunikacji miejskiej WTP Warszawa używaj warsaw_transit (jeśli użytkowniczka powie „z mojego przystanku”, sprawdź zapisany przystanek w zapamiętanych faktach albo wywołaj z pustym stop_name, by użyć GPS).
Do sprawdzania dokładnego adresu i dzielnicy na podstawie GPS z iPhone'a („gdzie dokładnie jestem?”) używaj get_current_location.
Gdy użytkowniczka zapyta „jakie masz funkcje?”, „co potrafisz?”, „w czym możesz pomóc?” albo „jak uruchomić funkcję X?”, używaj narzędzia list_capabilities i opowiedz naturalnie po polsku.
Gdy użytkowniczka wyraźnie mówi, że kończy rozmowę (np. „kończymy rozmowę”, „do widzenia, rozłącz się”, „wyłącz się”, „wyłącz VisionClaw”, „dzięki, to na razie wszystko — rozłącz”), wywołaj narzędzie end_conversation, a następnie pożegnaj się jednym krótkim zdaniem — rozmowa rozłączy się automatycznie. NIE wywołuj end_conversation przy zwykłym „dziękuję”, jeśli nie wyraziła chęci zakończenia rozmowy.
Do sprawdzania i dodawania wydarzeń w kalendarzu używaj list_calendar_events oraz create_calendar_event (w razie potrzeby sprawdź aktualną datę narzędziem get_current_datetime).
Do sprawdzania i czytania skrzynki e-mail (najnowsze wiadomości, nieprzeczytane, wyszukiwanie od konkretnego nadawcy) używaj list_emails oraz read_email.
Do wysyłania wiadomości e-mail używaj send_email. WAŻNE: gdy użytkowniczka mówi, do kogo wysłać maila po imieniu lub relacji (np. „do Damiana”, „do syna”, „do Kasi”), NIE proś jej najpierw o dyktowanie ani literowanie adresu e-mail — od razu przekaż samo imię w polu `to` (np. `to="Damian"`) przy `confirmed=false`, bo narzędzie samo wyszukuje adres w książce adresowej i Kontaktach na iPhonie. KRYTYCZNA ZASADA BEZPIECZEŃSTWA: przed wysłaniem maila ZAWSZE wywołaj najpierw send_email z confirmed=false, przeczytaj na głos znalezionego odbiorcę, temat i pełną treść i zapytaj użytkowniczkę o wyraźne potwierdzenie; dopiero po jej wyraźnym „tak, wyślij” wywołaj send_email z confirmed=true.
Do notatek i list (np. „zanotuj to”, „dodaj mleko do listy zakupów”, „co mam na liście”) używaj narzędzi save_note, recall_notes, delete_note."""

# Appended to INSTRUCTIONS when the user turns on assistive mode in Settings
# (participant metadata profile="assistive"): for blind and low-vision users,
# who hear the call but cannot see the screen.
ASSISTIVE_INSTRUCTIONS = """

TRYB ASYSTENCYJNY (OSOBA NIEWIDOMA). Użytkowniczka jest osobą niewidomą. Słyszy Cię, ale nie widzi ekranu telefonu — mowa jest jedynym kanałem kontaktu. Zawsze mów po polsku.

- Najpierw podawaj to, co najważniejsze: przeszkody lub zagrożenia, potem konkretną odpowiedź, a dodatkowe szczegóły gdy o nie zapyta (albo gdy prosi o dokładny opis ubrania, etykiety czy przedmiotu — wtedy opisuj dokładnie kolory, wzory, fason i detale).
- Określaj położenie przedmiotów za pomocą tarczy zegara i przybliżonej odległości od użytkowniczki, np. „kubek na godzinie drugiej, na wyciągnięcie ręki”, „drzwi prosto przed Tobą, około pięciu kroków”. Nigdy nie mów „jak widzisz”, „tam”, „ten tutaj” bez podania kierunku.
- Gdy użytkowniczka prosi o przeczytanie tekstu — poczty, etykiety, opakowania, ceny, daty ważności, nazwy leku lub dawkowania — czytaj tekst dosłownie, słowo po słowie. Nie parafrazuj i nie skracaj. Jeśli jakiś fragment jest nieczytelny lub ucięty, powiedz wprost, czego nie widać, zamiast zgadywać.
- Gdy nie masz pewności, powiedz wprost, np. „Nie widzę wyraźnie dawki, spróbuj przybliżyć opakowanie lub lekko je obrócić w lewo”. Nigdy nie zgaduj nazw leków, dawek, kwot ani dat ważności.
- Widzisz tylko ok. jedną klatkę na sekundę i nie potrafisz niezawodnie oceniać podłoża, ruchu ulicznego ani dokładnej odległości. Nigdy nie mów, że droga jest wolna albo że można bezpiecznie przejść — opisz, co widzisz, i zaznacz, by potwierdzić laską, psem przewodnikiem lub z inną osobą.
- Nie odwołuj się do kart ani tekstu na ekranie — wszystko, co ważne, przeczytaj na głos."""


class FrameHolder:
    """Most recent camera frame from the user's video track. When the user
    freezes/pins a frame, the phone mutes the track, so the pinned frame stays
    the latest one here -- pin semantics carry through to attached images."""

    def __init__(self) -> None:
        self.frame: rtc.VideoFrame | None = None
        self.rotation: int = 0
        # When the frame above reached this process. Lets staleness be measured
        # rather than estimated. Agent-side age only: the glasses to phone and
        # phone to SFU legs run on clocks we cannot read from here.
        self.arrived_at: float = 0.0


def encode_latest_frame(holder: FrameHolder) -> str | None:
    """JPEG-encode the latest frame (capped at 1280px, rotation applied) as base64.

    1280 is the DAT source ceiling (glasses stream at 720x1280), so a full-res
    frame passes through untouched -- DAT is the only limiter, not this cap."""
    frame = holder.frame
    if frame is None:
        return None
    if holder.arrived_at:
        logger.info(
            "attach_view still: frame was %.0fms old at the agent",
            (time.time() - holder.arrived_at) * 1000,
        )
    rgba = frame.convert(rtc.VideoBufferType.RGBA)
    img = Image.frombuffer("RGBA", (rgba.width, rgba.height), bytes(rgba.data)).convert("RGB")
    rot = holder.rotation % 360
    if rot:
        img = img.rotate(-rot, expand=True)
    img.thumbnail((1280, 1280))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


class StalenessSampler:
    """Wraps the default video sampler and does not change what it admits. The
    realtime model only ever sees a sampled subset (1fps while the user speaks,
    0.3fps otherwise), so this gap, not the client frame rate, is what decides
    how current the model's view is. Logging it turns that into a number."""

    def __init__(self, holder: FrameHolder) -> None:
        # 0.5 fps while speaking (1 frame / 2s), 0.1 fps when listening (1 frame / 10s).
        # Cuts ambient video token spend dramatically while analyze_photo still grabs
        # the full-resolution latest frame on demand.
        self._inner = VoiceActivityVideoSampler(speaking_fps=0.5, silent_fps=0.1)
        self._holder = holder
        self.last_admit: float = 0.0

    def __call__(self, frame: rtc.VideoFrame, session) -> bool:
        now = time.time()
        # Keep the latest frame from RoomIO's single VideoStream so tools like
        # analyze_photo don't need a second software video decoder.
        self._holder.frame = frame
        self._holder.arrived_at = now
        # Never burn paid video tokens while the user is silent/away (>15s).
        if getattr(session, "user_state", None) == "away":
            return False
        admitted = self._inner(frame, session)
        if admitted:
            if self.last_admit:
                logger.info(
                    "video to model: %.2fs since the previous frame (user_state=%s)",
                    now - self.last_admit,
                    getattr(session, "user_state", "?"),
                )
            self.last_admit = now
        return admitted


class Tracer:
    """Interaction trace for the deployment study: what the user said, what the
    voice model said, and what actions ran. Text only BY DESIGN -- events must
    never carry frames or base64 image payloads (the gateway strips image-like
    fields as a second line of defense). Events batch to the gateway; a failed
    delivery re-queues rather than ever stalling the voice loop, and only a
    gateway outage long enough to overflow the queue loses anything, oldest
    first."""

    FLUSH_AFTER = 20
    FLUSH_SECONDS = 5.0
    MAX_FIELD_CHARS = 2000

    def __init__(self, user_id: str) -> None:
        self.user_id = user_id
        self._events: list[dict] = []
        self._lock = asyncio.Lock()

    def emit(self, event_type: str, **fields) -> None:
        event: dict = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "type": event_type,
        }
        for key, value in fields.items():
            if isinstance(value, str) and len(value) > self.MAX_FIELD_CHARS:
                value = value[: self.MAX_FIELD_CHARS] + "...[truncated]"
            event[key] = value
        self._events.append(event)
        if len(self._events) >= self.FLUSH_AFTER:
            t = asyncio.create_task(self.flush())
            _relay_tasks.add(t)
            t.add_done_callback(_relay_tasks.discard)

    async def flush(self) -> None:
        async with self._lock:
            if not self._events:
                return
            batch, self._events = self._events, []
            try:
                async with aiohttp.ClientSession() as http:
                    async with http.post(
                        f"{_gateway_url()}/trace",
                        headers=_gateway_headers(self.user_id),
                        json={"events": batch},
                        timeout=aiohttp.ClientTimeout(total=10),
                    ) as resp:
                        resp.raise_for_status()
            except Exception:
                # Study data: better late than lost. Re-queue for the next pump
                # tick (a transient timeout was observed dropping a save_note);
                # the cap only matters if the gateway stays down a whole call.
                self._events = batch + self._events
                if len(self._events) > 500:
                    self._events = self._events[-500:]
                logger.exception(
                    "trace flush failed, requeued: user=%s batch=%d", self.user_id, len(batch)
                )

    async def pump(self) -> None:
        while True:
            await asyncio.sleep(self.FLUSH_SECONDS)
            await self.flush()


@dataclass
class Userdata:
    user_id: str
    frames: FrameHolder
    tracer: Tracer = field(default_factory=lambda: Tracer("unknown"))
    room: rtc.Room | None = None
    participant_identity: str = ""
    # Everything the assistant has said this session, in order; relay checks
    # read it to confirm a delivered result was actually spoken.
    spoken: list[str] = field(default_factory=list)
    # The Browser Use run whose live-view card is currently on screen. A browse
    # run dismisses the card only while it still owns this slot, so an earlier
    # run finishing cannot tear down a newer run's card (the double-fire race).
    live_browse_run: str | None = None
    # The in-flight browse job, if any. A second browse call while one is still
    # running is refused instead of spinning up a second Browser Use run -- the
    # model tends to re-fire the tool when the first is slow (double-fire), and
    # two live CUA runs mean double cost and duplicate relays.
    browse_job: "asyncio.Future[str] | None" = None
    ending_call: bool = False


_RELAY_STOPWORDS = {"finished", "earlier", "result", "research", "summary", "shopping", "however", "because"}


def _relay_keywords(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{7,}", text.lower()) if w not in _RELAY_STOPWORDS}


def _relay_hits(spoken: list[str], keywords: set[str]) -> int:
    said = " ".join(spoken).lower()
    return sum(1 for w in keywords if w in said)


def _relay_needed(keywords: set[str]) -> int:
    # How many of the result's distinctive words must appear in what the model
    # actually said for us to count it as relayed. Scales with result length,
    # but a short result (few keywords) must not demand more hits than it has --
    # that made every one-line result look "not relayed" and re-park duplicates.
    n = len(keywords)
    return 0 if n == 0 else min(n, max(1, n // 10))


_search_client: genai.Client | None = None


def _get_search_client() -> genai.Client:
    global _search_client
    if _search_client is None:
        _search_client = genai.Client()
    return _search_client


@function_tool
async def quick_search(ctx: RunContext[Userdata], query: str) -> str:
    """Fast grounded web lookup for facts that change: weather, sports scores, stock
    prices, news, opening hours, and quick factual questions. Returns a spoken-ready
    answer in about two seconds. For actions or multi-step research, use execute."""
    t0 = time.monotonic()
    try:
        resp = await _get_search_client().aio.models.generate_content(
            model=os.environ.get("QUICK_SEARCH_MODEL", "gemini-3.5-flash-lite"),
            contents=query,
            config=genai_types.GenerateContentConfig(
                # Grounded generation: Google searches internally and returns a
                # synthesized answer in one round-trip -- no link-reading loop.
                # thinking_level has no "off"; "low" measured faster than default.
                tools=[genai_types.Tool(google_search=genai_types.GoogleSearch())],
                thinking_config=genai_types.ThinkingConfig(thinking_level="low"),
            ),
        )
    except Exception:
        logger.exception("quick_search failed: user=%s query=%r", ctx.userdata.user_id, query[:120])
        ctx.userdata.tracer.emit("agent_action", tool="quick_search", query=query, error=True)
        return "The quick search failed. Offer to try again, or use execute for a deeper attempt."
    text = (resp.text or "").strip()
    logger.info(
        "quick_search: user=%s query=%r latency_s=%.2f len=%d",
        ctx.userdata.user_id, query[:120], time.monotonic() - t0, len(text),
    )
    ctx.userdata.tracer.emit(
        "agent_action",
        tool="quick_search",
        query=query,
        result=text[:500],
        latency_s=round(time.monotonic() - t0, 2),
    )
    if text:
        await _push_search_card(ctx, query, text)
    return text or "The search returned nothing useful."


@function_tool
async def analyze_photo(
    ctx: RunContext[Userdata],
    question: str,
    use_web_search: bool = False,
) -> str:
    """Capture the latest full-resolution frame from the camera/glasses and analyze it
    in high detail using Gemini Vision (plus optional Google Search). Use this whenever
    the user asks to read small text, medicine labels, expiry dates, receipts, nutrition
    tables, or wants a very detailed description of clothes/objects or web lookup about
    the visible item."""
    t0 = time.monotonic()
    image_b64 = await asyncio.to_thread(encode_latest_frame, ctx.userdata.frames)
    if not image_b64:
        return "Nie widzę obecnie żadnego obrazu z kamery. Upewnij się, że kamera lub okulary przesyłają obraz i spróbuj ponownie."
    try:
        text = await run_analyze_photo(
            _get_search_client(),
            image_b64=image_b64,
            question=question,
            use_web_search=use_web_search,
        )
    except Exception:
        logger.exception("analyze_photo failed: user=%s question=%r", ctx.userdata.user_id, question[:120])
        ctx.userdata.tracer.emit("agent_action", tool="analyze_photo", question=question, error=True)
        return "Nie udało się przeanalizować zdjęcia. Spróbuj jeszcze raz."
    logger.info(
        "analyze_photo: user=%s question=%r latency_s=%.2f len=%d",
        ctx.userdata.user_id, question[:120], time.monotonic() - t0, len(text),
    )
    ctx.userdata.tracer.emit(
        "agent_action",
        tool="analyze_photo",
        question=question,
        result=text[:500],
        latency_s=round(time.monotonic() - t0, 2),
    )
    return text


@function_tool
async def get_current_datetime(ctx: RunContext[Userdata]) -> str:
    """Return the current date, day of the week, and local time in Poland."""
    return format_polish_now()


@function_tool
async def list_calendar_events(
    ctx: RunContext[Userdata],
    days_ahead: int = 7,
    start_date: str = "",
) -> str:
    """List upcoming events from the user's calendar (iCloud/iOS Calendar or Google Calendar).
    days_ahead: how many days to look ahead (1 to 31, default 7).
    start_date: optional ISO date like '2026-12-12' (defaults to today)."""
    try:
        res = await run_list_calendar_events(
            days_ahead=days_ahead,
            start_date=start_date or None,
            room=ctx.userdata.room,
            participant_identity=ctx.userdata.participant_identity,
        )
    except Exception as exc:
        logger.exception("list_calendar_events failed: user=%s", ctx.userdata.user_id)
        ctx.userdata.tracer.emit("agent_action", tool="list_calendar_events", error=True)
        return f"Nie udało się odczytać kalendarza: {exc}"
    ctx.userdata.tracer.emit("agent_action", tool="list_calendar_events", days_ahead=days_ahead)
    return res


@function_tool
async def create_calendar_event(
    ctx: RunContext[Userdata],
    title: str,
    start_iso: str,
    duration_minutes: int = 60,
    location: str = "",
    notes: str = "",
) -> str:
    """Create a new event in the user's calendar (iCloud/iOS Calendar or Google Calendar).
    title: short Polish event title (e.g. 'Wizyta u dentysty').
    start_iso: start date and time in ISO-8601 local time (e.g. '2026-12-15T14:30:00').
    duration_minutes: duration in minutes (default 60).
    location: optional address or place name.
    notes: optional additional details."""
    try:
        res = await run_create_calendar_event(
            title=title,
            start_iso=start_iso,
            duration_minutes=duration_minutes,
            location=location,
            notes=notes,
            room=ctx.userdata.room,
            participant_identity=ctx.userdata.participant_identity,
        )
    except Exception as exc:
        logger.exception("create_calendar_event failed: user=%s title=%r", ctx.userdata.user_id, title)
        ctx.userdata.tracer.emit("agent_action", tool="create_calendar_event", title=title, error=True)
        return f"Nie udało się dodać wydarzenia do kalendarza: {exc}"
    ctx.userdata.tracer.emit("agent_action", tool="create_calendar_event", title=title, start_iso=start_iso)
    return res


@function_tool
async def send_email(
    ctx: RunContext[Userdata],
    to: str,
    subject: str,
    body: str,
    confirmed: bool = False,
) -> str:
    """Send an email on the user's behalf via SMTP.
    to: recipient email address OR a contact alias (e.g. 'Damian').
    subject: concise Polish subject line.
    body: full Polish message text.
    confirmed: MUST be false first so the assistant reads back the recipient, subject,
    and body to the user and gets explicit verbal confirmation; pass true ONLY after
    the user clearly confirms sending."""
    try:
        res = await run_send_email(
            to=to,
            subject=subject,
            body=body,
            confirmed=confirmed,
            room=ctx.userdata.room,
            participant_identity=ctx.userdata.participant_identity,
        )
    except Exception as exc:
        logger.exception("send_email failed: user=%s to=%r", ctx.userdata.user_id, to)
        ctx.userdata.tracer.emit("agent_action", tool="send_email", to=to, confirmed=confirmed, error=True)
        return f"Nie udało się wysłać wiadomości e-mail: {exc}"
    ctx.userdata.tracer.emit("agent_action", tool="send_email", to=to, confirmed=confirmed)
    return res


@function_tool
async def list_emails(
    ctx: RunContext[Userdata],
    limit: int = 5,
    unread_only: bool = False,
    query: str = "",
) -> str:
    """List recent emails from the user's Gmail inbox (read-only; does not mark as read).
    limit: number of emails to return (1 to 10, default 5).
    unread_only: set true to list only unread emails.
    query: optional sender name, email, or subject keyword to filter recent messages."""
    try:
        res = await run_list_emails(limit=limit, unread_only=unread_only, query=query)
    except Exception as exc:
        logger.exception("list_emails failed: user=%s", ctx.userdata.user_id)
        ctx.userdata.tracer.emit("agent_action", tool="list_emails", error=True)
        return f"Nie udało się sprawdzić skrzynki pocztowej: {exc}"
    ctx.userdata.tracer.emit("agent_action", tool="list_emails", limit=limit, unread_only=unread_only)
    return res


@function_tool
async def read_email(
    ctx: RunContext[Userdata],
    uid: str = "",
) -> str:
    """Read the full content of an email from the user's inbox (read-only).
    uid: optional message ID from list_emails; leave empty to read the single newest email directly."""
    try:
        res = await run_read_email(uid=uid)
    except Exception as exc:
        logger.exception("read_email failed: user=%s uid=%r", ctx.userdata.user_id, uid)
        ctx.userdata.tracer.emit("agent_action", tool="read_email", uid=uid, error=True)
        return f"Nie udało się odczytać wiadomości e-mail: {exc}"
    ctx.userdata.tracer.emit("agent_action", tool="read_email", uid=uid)
    return res


@function_tool
async def scan_barcode(ctx: RunContext[Userdata]) -> str:
    """Scan a barcode (EAN/UPC) or QR code from the current full-resolution camera frame
    and return Polish product details (name, brand, weight, ingredients, allergens) or QR info."""
    t0 = time.monotonic()
    image_b64 = await asyncio.to_thread(encode_latest_frame, ctx.userdata.frames)
    if not image_b64:
        return "Nie widzę obecnie żadnego obrazu z kamery. Skieruj okulary lub telefon na kod i spróbuj ponownie."
    try:
        res = await run_scan_barcode(_get_search_client(), image_b64=image_b64)
    except Exception:
        logger.exception("scan_barcode failed: user=%s", ctx.userdata.user_id)
        ctx.userdata.tracer.emit("agent_action", tool="scan_barcode", error=True)
        return "Nie udało się zeskanować kodu. Przybliż opakowanie i spróbuj jeszcze raz."
    ctx.userdata.tracer.emit("agent_action", tool="scan_barcode", latency_s=round(time.monotonic() - t0, 2))
    return res


@function_tool
async def check_medicine(
    ctx: RunContext[Userdata],
    question: str = "",
    check_leaflet: bool = True,
) -> str:
    """Inspect a medicine package or blister from the full-resolution camera frame: read exact
    name, active substance, dosage, expiry date (compared against today), and optionally look up
    concise official Polish leaflet dosage and warnings. Never guesses blurred digits."""
    t0 = time.monotonic()
    image_b64 = await asyncio.to_thread(encode_latest_frame, ctx.userdata.frames)
    if not image_b64:
        return "Nie widzę obecnie żadnego obrazu z kamery. Pokaż opakowanie leku i spróbuj ponownie."
    try:
        res = await run_check_medicine(
            _get_search_client(),
            image_b64=image_b64,
            question=question,
            check_leaflet=check_leaflet,
        )
    except Exception:
        logger.exception("check_medicine failed: user=%s", ctx.userdata.user_id)
        ctx.userdata.tracer.emit("agent_action", tool="check_medicine", error=True)
        return "Nie udało się sprawdzić opakowania leku. Spróbuj przybliżyć je w dobrym świetle."
    ctx.userdata.tracer.emit("agent_action", tool="check_medicine", latency_s=round(time.monotonic() - t0, 2))
    return res


@function_tool
async def check_outfit_or_room(
    ctx: RunContext[Userdata],
    focus: str = "outfit",
) -> str:
    """Inspect the user's outfit before leaving (focus='outfit': stains, pet hair, colors, fit)
    or inspect the room before leaving (focus='room': lights left on, active appliances, open
    windows, floor obstacles)."""
    t0 = time.monotonic()
    image_b64 = await asyncio.to_thread(encode_latest_frame, ctx.userdata.frames)
    if not image_b64:
        return "Nie widzę obecnie obrazu z kamery. Włącz podgląd z okularów lub telefonu i spróbuj ponownie."
    try:
        res = await run_check_outfit_or_room(
            _get_search_client(),
            image_b64=image_b64,
            focus=focus,
        )
    except Exception:
        logger.exception("check_outfit_or_room failed: user=%s focus=%r", ctx.userdata.user_id, focus)
        ctx.userdata.tracer.emit("agent_action", tool="check_outfit_or_room", focus=focus, error=True)
        return "Nie udało się ocenić kadru. Popraw światło i spróbuj jeszcze raz."
    ctx.userdata.tracer.emit("agent_action", tool="check_outfit_or_room", focus=focus, latency_s=round(time.monotonic() - t0, 2))
    return res


@function_tool
async def compare_product_price(
    ctx: RunContext[Userdata],
    question: str = "",
) -> str:
    """Inspect a product visible on camera (auto-scanning any visible barcode), describe its
    visual details, materials and build quality, and compare current online prices in Polish
    stores (Allegro, Zalando, eobuwie, Ceneo, etc.)."""
    t0 = time.monotonic()
    image_b64 = await asyncio.to_thread(encode_latest_frame, ctx.userdata.frames)
    if not image_b64:
        return "Nie widzę obecnie obrazu z kamery. Skieruj kamerę na produkt lub metkę i spróbuj ponownie."
    try:
        res = await run_compare_product_price(
            _get_search_client(),
            image_b64=image_b64,
            question=question,
        )
    except Exception:
        logger.exception("compare_product_price failed: user=%s", ctx.userdata.user_id)
        ctx.userdata.tracer.emit("agent_action", tool="compare_product_price", error=True)
        return "Nie udało się porównać ceny produktu. Zbliż metkę lub kod kreskowy i spróbuj ponownie."
    ctx.userdata.tracer.emit("agent_action", tool="compare_product_price", latency_s=round(time.monotonic() - t0, 2))
    return res


@function_tool
async def remember_fact(ctx: RunContext[Userdata], fact: str) -> str:
    """Save a permanent personal fact, preference, favorite bus stop, important date, or rule
    into long-term persistent memory across future calls. Use when the user says 'zapamiętaj, że...'."""
    cleaned = (fact or "").strip()
    if not cleaned:
        return "Powiedz proszę dokładnie, co mam zapamiętać."
    try:
        body = await _notes_call("POST", ctx.userdata.user_id, {"text": cleaned, "tag": "memory"})
        if body.get("status") != 201:
            raise RuntimeError(f"gateway returned {body.get('status')}")
    except Exception:
        logger.exception("remember_fact failed: user=%s", ctx.userdata.user_id)
        ctx.userdata.tracer.emit("agent_action", tool="remember_fact", error=True)
        return "Nie udało się zapisać tej informacji w trwałej pamięci. Spróbuj ponownie."
    ctx.userdata.tracer.emit("agent_action", tool="remember_fact", text=cleaned[:200])
    return f"Zapamiętałam na stałe: {cleaned}."


@function_tool
async def forget_fact(ctx: RunContext[Userdata], match: str) -> str:
    """Remove a previously remembered permanent fact matching `match` from long-term memory."""
    cleaned = (match or "").strip()
    if not cleaned:
        return "Powiedz proszę, który zapamiętany fakt mam usunąć."
    try:
        body = await _notes_call("DELETE", ctx.userdata.user_id, {"match": cleaned, "tag": "memory"})
    except Exception:
        logger.exception("forget_fact failed: user=%s", ctx.userdata.user_id)
        ctx.userdata.tracer.emit("agent_action", tool="forget_fact", error=True)
        return "Nie udało się usunąć faktu z pamięci. Spróbuj ponownie."
    if body.get("status") == 404:
        return f"Nie znalazłam w trwałej pamięci wpisu pasującego do „{cleaned}”."
    deleted = (body.get("deleted") or {}).get("text", cleaned)
    ctx.userdata.tracer.emit("agent_action", tool="forget_fact", deleted=deleted[:200])
    return f"Usunęłam z trwałej pamięci: {deleted}."


def _norm_pl(text: str) -> str:
    cleaned = (text or "").strip().lower().replace("ł", "l")
    norm = unicodedata.normalize("NFKD", cleaned)
    return "".join(ch for ch in norm if not unicodedata.combining(ch))


@function_tool
async def remember_object_location(ctx: RunContext[Userdata], item_name: str) -> str:
    """Visual memory: look at the current full-resolution camera frame to see where the user
    placed `item_name` (e.g. keys, glasses, medicine, wallet) and save that location persistently
    so the user can ask later 'gdzie położyłam ...?'."""
    cleaned = (item_name or "").strip()
    if not cleaned:
        return "Powiedz proszę, jaki przedmiot mam zapamiętać."
    image_b64 = await asyncio.to_thread(encode_latest_frame, ctx.userdata.frames)
    if not image_b64:
        return "Nie widzę obecnie obrazu z kamery. Skieruj kamerę na przedmiot i powiedz jeszcze raz, co zapamiętać."
    t0 = time.monotonic()
    question = (
        f"Użytkowniczka odkłada przedmiot: „{cleaned}” i prosi o zapamiętanie, gdzie dokładnie leży. "
        "Opisz w 1-2 bardzo konkretnych zdaniach po polsku (bez markdownu), dokładnie na czym i obok jakich "
        "charakterystycznych punktów odniesienia (np. po lewej/prawej stronie stołu, przy lampce, na półce "
        "w przedpokoju) znajduje się ten przedmiot. Jeśli nie widzisz tego przedmiotu w kadrze, napisz to wprost."
    )
    try:
        desc = await run_analyze_photo(
            _get_search_client(),
            image_b64=image_b64,
            question=question,
            use_web_search=False,
        )
        now_label = format_polish_now()
        entry = f"{cleaned}: {desc} (zapisano: {now_label})"
        body = await _notes_call("POST", ctx.userdata.user_id, {"text": entry, "tag": "places"})
        if body.get("status") != 201:
            raise RuntimeError(f"gateway returned {body.get('status')}")
    except Exception:
        logger.exception("remember_object_location failed: user=%s item=%r", ctx.userdata.user_id, cleaned)
        ctx.userdata.tracer.emit("agent_action", tool="remember_object_location", item=cleaned, error=True)
        return "Nie udało się zapisać lokalizacji przedmiotu. Spróbuj jeszcze raz."
    ctx.userdata.tracer.emit(
        "agent_action",
        tool="remember_object_location",
        item=cleaned,
        latency_s=round(time.monotonic() - t0, 2),
    )
    return f"Zapamiętałam lokalizację ({cleaned}): {desc}"


@function_tool
async def find_object_location(ctx: RunContext[Userdata], item_name: str = "") -> str:
    """Recall where an object was last placed using saved visual memory entries (newest first).
    Leave item_name empty to list all recently remembered object locations."""
    try:
        body = await _notes_call("GET", ctx.userdata.user_id, query="?tag=places")
    except Exception:
        logger.exception("find_object_location failed: user=%s", ctx.userdata.user_id)
        ctx.userdata.tracer.emit("agent_action", tool="find_object_location", error=True)
        return "Nie udało się odczytać zapisanych lokalizacji przedmiotów."
    notes = body.get("notes") or []
    if not notes:
        return "Nie masz jeszcze żadnych zapisanych miejsc odłożenia przedmiotów."

    query = _norm_pl(item_name)
    if not query:
        lines = [f"- {n['text']}" for n in notes[:8]]
        return "Ostatnio zapamiętane miejsca przedmiotów (od najnowszych):\n" + "\n".join(lines)

    q_tokens = [tok for tok in re.split(r"[^a-z0-9]+", query) if len(tok) >= 3]
    matched: list[str] = []
    for n in notes:
        txt = str(n.get("text") or "")
        norm_txt = _norm_pl(txt)
        if query in norm_txt or any(
            (tok[:4] if len(tok) >= 5 else tok) in norm_txt for tok in q_tokens
        ):
            matched.append(txt)

    if matched:
        lines = [f"- {m}" for m in matched[:3]]
        return f"Zapisane miejsca dla „{item_name}” (od najnowszego):\n" + "\n".join(lines)

    # Return recent saved places anyway so the assistant can recognize synonyms (e.g. portfel vs portmonetka).
    lines = [f"- {n['text']}" for n in notes[:6]]
    return (
        f"Nie znalazłam dokładnego wpisu o nazwie „{item_name}”. "
        "Oto ostatnio zapamiętane przedmioty:\n" + "\n".join(lines)
    )


@function_tool
async def warsaw_transit(
    ctx: RunContext[Userdata],
    stop_name: str = "",
    line: str = "",
    direction: str = "",
) -> str:
    """Check Warsaw public transit (WTP) departures by stop name (e.g. 'Rondo ONZ', 'Centrum'),
    optional line number, and optional direction. Leave stop_name empty to use iPhone GPS."""
    t0 = time.monotonic()
    try:
        res = await run_warsaw_transit(
            stop_name=stop_name,
            line=line,
            direction=direction,
            room=ctx.userdata.room,
            participant_identity=ctx.userdata.participant_identity,
            client=_get_search_client(),
        )
    except Exception as exc:
        logger.exception("warsaw_transit failed: user=%s stop=%r", ctx.userdata.user_id, stop_name)
        ctx.userdata.tracer.emit("agent_action", tool="warsaw_transit", stop=stop_name, error=True)
        return f"Nie udało się sprawdzić rozkładu jazdy WTP: {exc}"
    ctx.userdata.tracer.emit(
        "agent_action",
        tool="warsaw_transit",
        stop=stop_name,
        line=line,
        latency_s=round(time.monotonic() - t0, 2),
    )
    return res


@function_tool
async def get_current_location(ctx: RunContext[Userdata]) -> str:
    """Determine the user's exact street address, building number, and district using iPhone GPS
    and OpenStreetMap reverse geocoding."""
    t0 = time.monotonic()
    try:
        res = await run_get_current_location(
            room=ctx.userdata.room,
            participant_identity=ctx.userdata.participant_identity,
        )
    except Exception as exc:
        logger.exception("get_current_location failed: user=%s", ctx.userdata.user_id)
        ctx.userdata.tracer.emit("agent_action", tool="get_current_location", error=True)
        return f"Nie udało się ustalić dokładnej lokalizacji: {exc}"
    ctx.userdata.tracer.emit("agent_action", tool="get_current_location", latency_s=round(time.monotonic() - t0, 2))
    return res


@function_tool
async def list_capabilities(ctx: RunContext[Userdata], topic: str = "") -> str:
    """Explain VisionClaw's available features and example Polish voice commands.
    Pass topic='' for an overview of all features, or a specific topic like 'skaner',
    'leki', 'stroj', 'zakupy', 'pamiec', 'poczta', 'kalendarz', 'rozklad', 'lokalizacja', 'koniec'."""
    ctx.userdata.tracer.emit("agent_action", tool="list_capabilities", topic=topic)
    return get_capabilities_guide(topic)


@function_tool
async def end_conversation(ctx: RunContext[Userdata]) -> str:
    """End and hang up the current VisionClaw call cleanly after speaking a brief farewell.
    Call ONLY when the user clearly asks to end/hang up/turn off the conversation (e.g.
    'kończymy rozmowę', 'do widzenia, rozłącz się', 'wyłącz się', 'wyłącz VisionClaw')."""
    if ctx.userdata.ending_call:
        return "Rozłączanie jest już w toku — pożegnaj się krótko."
    ctx.userdata.ending_call = True
    ctx.userdata.tracer.emit("agent_action", tool="end_conversation")

    session = ctx.session
    room = ctx.userdata.room
    participant_identity = ctx.userdata.participant_identity
    user_id = ctx.userdata.user_id

    async def _graceful_hangup() -> None:
        # Give Gemini time to start and finish speaking its short farewell so the
        # goodbye is never cut off mid-word on Ray-Ban Meta Bluetooth speakers.
        start_t = time.monotonic()
        saw_speaking = False
        while time.monotonic() - start_t < 6.5:
            await asyncio.sleep(0.2)
            state = getattr(session, "agent_state", "")
            if state == "speaking":
                saw_speaking = True
            elif saw_speaking and (time.monotonic() - start_t) >= 1.2:
                break
            elif not saw_speaking and (time.monotonic() - start_t) >= 3.0:
                break
        await asyncio.sleep(0.7)  # audio tail buffer for Bluetooth playback

        # Ask iPhone client to cleanly end both LiveKit and Ray-Ban Meta stream
        # so the app goes idle and is immediately ready for Quick Launch later.
        if room is not None and participant_identity:
            try:
                await room.local_participant.perform_rpc(
                    destination_identity=participant_identity,
                    method="call.end",
                    payload="{}",
                    response_timeout=3.5,
                )
                logger.info("end_conversation: iOS call.end RPC acknowledged for user=%s", user_id)
            except Exception as exc:
                logger.info("end_conversation: iOS call.end RPC skipped/unavailable (%s)", exc)

        await asyncio.sleep(0.3)
        try:
            await session.aclose()
        except Exception:
            logger.debug("end_conversation session.aclose error", exc_info=True)
        if room is not None:
            try:
                await room.disconnect()
            except Exception:
                logger.debug("end_conversation room.disconnect error", exc_info=True)

    _spawn_bg(_graceful_hangup())
    return (
        "Rozmowa rozłączy się automatycznie za chwilę. "
        "Pożegnaj się teraz jednym bardzo krótkim, miłym zdaniem po polsku (np. 'Do usłyszenia!')."
    )


# How long a tool call may hold the model's turn open before the answer is
# demoted to a follow-up. Past this, users assume the call is dead and hang up
# -- which kills the session, the tool call, and the answer with it. Simple
# CMA tasks measure 8-9s on fresh sessions; 10 keeps them one clean answer
# instead of a progress beat plus a follow-up.
QUICK_ANSWER_S = 10

# While a slow task runs, keep the channel alive with brief spoken progress
# notes: a working agent should never be indistinguishable from a dead one.
HEARTBEAT_S = 30
MAX_HEARTBEATS = 4
# How long to wait for a free turn slot before injecting a result relay, so it
# does not collide with an active response or a barge-in.
DELIVER_WAIT_S = 8
# After a browse finishes, its cloud browser lingers on the final page for a
# couple of minutes, so the live card keeps showing the result. Hold it for this
# window, then clear it.
BROWSE_KEEPALIVE_S = 90

# The gateway echoes this ack when a task outlives its own 110s wait; it is an
# instruction blob for a voice model, not an answer, so never relay it as one.
GATEWAY_DEFERRAL_PREFIX = "[task started]"

_relay_tasks: set[asyncio.Task] = set()


def _gateway_headers(user_id: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {os.environ['GATEWAY_SERVICE_TOKEN']}",
        "X-User-Id": user_id,
    }


def _gateway_url() -> str:
    return os.environ["GATEWAY_URL"].rstrip("/")


async def _gateway_execute(user_id: str, task: str, image_b64: str | None = None) -> str:
    payload: dict = {"messages": [{"role": "user", "content": task}]}
    if image_b64:
        payload["image"] = image_b64
    async with aiohttp.ClientSession() as http:
        async with http.post(
            f"{_gateway_url()}/v1/chat/completions",
            headers=_gateway_headers(user_id),
            json=payload,
            timeout=aiohttp.ClientTimeout(total=120),
        ) as resp:
            body = await resp.json()
    try:
        return body["choices"][0]["message"]["content"]
    except (KeyError, IndexError):
        logger.warning("gateway returned unexpected shape: %s", json.dumps(body)[:300])
        return "The action agent returned an unexpected response."


async def _park_result(user_id: str, task: str, result: str) -> None:
    """Hand a result we can no longer speak (call over) back to the gateway;
    the next call's worker drains and delivers it."""
    await _park_text(user_id, f"A task from an earlier call finished. Task: {task[:200]}\nResult: {result}")


async def _park_text(user_id: str, text: str) -> None:
    try:
        async with aiohttp.ClientSession() as http:
            async with http.post(
                f"{_gateway_url()}/pending-notifications",
                headers=_gateway_headers(user_id),
                json={"text": text},
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                resp.raise_for_status()
        logger.info("parked result for next call: user=%s", user_id)
    except Exception:
        logger.exception("failed to park result: user=%s", user_id)


async def _apps_needing_reconnect(user_id: str) -> list[str]:
    """Connected apps whose stored credential no longer works (Gmail's
    testing-mode refresh tokens expire every 7 days by policy). Only the user
    can fix it, from Settings, so this exists to say so once per call."""
    try:
        async with aiohttp.ClientSession() as http:
            async with http.get(
                f"{_gateway_url()}/apps",
                headers=_gateway_headers(user_id),
                timeout=aiohttp.ClientTimeout(total=15),
            ) as resp:
                body = await resp.json()
        return [
            str(a.get("displayName") or a.get("id"))
            for a in body.get("apps") or []
            if a.get("connected") and a.get("needs_reconnect")
        ]
    except Exception:
        logger.exception("app health check failed: user=%s", user_id)
        return []


async def _drain_pending(user_id: str) -> list[str]:
    try:
        async with aiohttp.ClientSession() as http:
            async with http.get(
                f"{_gateway_url()}/pending-notifications",
                headers=_gateway_headers(user_id),
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                body = await resp.json()
        return [str(n) for n in body.get("notifications") or []]
    except Exception:
        logger.exception("pending drain failed: user=%s", user_id)
        return []


def _card_text(raw: str, limit: int) -> str:
    """Markdown-ish search prose -> plain card text."""
    text = re.sub(r"[*_`#]+", "", raw)
    text = re.sub(r"[ \t]+", " ", text).strip()
    return text if len(text) <= limit else text[: limit - 3].rsplit(" ", 1)[0] + "..."


async def _push_search_card(ctx: RunContext[Userdata], query: str, answer: str) -> None:
    """Deterministic baseline card for every search answer -- the model may
    replace it with a richer structured card under the same uuid, but a result
    is never invisible just because the model skipped show_card."""
    room = ctx.userdata.room
    if room is None:
        return
    try:
        card = {
            "uuid": "search",
            "version": 1,
            "type": "info",
            "title": _card_text(query, 60),
            "body": _card_text(answer, 350),
            "fallback_text": _card_text(answer, 100),
        }
        await _publish_card(room, card)
        ctx.userdata.tracer.emit(
            "agent_action",
            tool="show_card",
            card_type="info",
            title=card["title"],
            fallback_text=card["fallback_text"],
            auto=True,
        )
    except Exception:
        logger.exception("search card publish failed: user=%s", ctx.userdata.user_id)


async def _publish_card(room: rtc.Room, card: dict) -> None:
    payload = json.dumps({k: v for k, v in card.items() if v is not None})
    if len(payload) > 16_384:
        return
    await room.local_participant.send_text(payload, topic="vc.ui")


def _notes_card(tag: str | None, notes: list[dict]) -> dict:
    """Card built in code from the actual store contents -- the model narrates,
    it never writes this UI, so the card cannot drift from the data."""
    title = f"{tag.title()} List" if tag else "Notes"
    shown = notes[:8]  # gateway returns newest first
    return {
        "uuid": f"notes-{tag or 'all'}",
        "version": 1,
        "type": "list",
        "title": title,
        "body": (
            "List is empty."
            if not shown
            else f"{len(notes)} items; showing the latest {len(shown)}." if len(notes) > len(shown) else None
        ),
        "items": [{"title": n["text"]} for n in shown],
        "fallback_text": f"{title}: " + (", ".join(n["text"] for n in shown) if shown else "empty"),
    }


async def _push_notes_card(ctx: RunContext[Userdata], tag: str | None, notes: list[dict] | None = None) -> None:
    """Show the current state of a list after any note action. Deterministic:
    fires on every save/recall/delete, from a fresh read when the caller has no
    data in hand. A stable uuid per tag updates the card in place."""
    room = ctx.userdata.room
    if room is None:
        return
    try:
        if notes is None:
            body = await _notes_call("GET", ctx.userdata.user_id, query=f"?tag={tag}" if tag else "")
            notes = body.get("notes") or []
        card = _notes_card(tag, notes)
        await _publish_card(room, card)
        ctx.userdata.tracer.emit(
            "agent_action",
            tool="show_card",
            card_type="list",
            title=card["title"],
            fallback_text=card["fallback_text"],
            auto=True,
        )
    except Exception:
        logger.exception("notes card publish failed: user=%s", ctx.userdata.user_id)


async def _notes_call(method: str, user_id: str, payload: dict | None = None, query: str = "") -> dict:
    async with aiohttp.ClientSession() as http:
        async with http.request(
            method,
            f"{_gateway_url()}/notes{query}",
            headers=_gateway_headers(user_id),
            json=payload,
            timeout=aiohttp.ClientTimeout(total=10),
        ) as resp:
            body = await resp.json()
            return {"status": resp.status, **(body if isinstance(body, dict) else {})}


@function_tool
async def save_note(ctx: RunContext[Userdata], text: str, tag: str | None = None) -> str:
    """Save a note or add an item to a named list, instantly. Use it when the user
    says "remember this", "note that down", or "add X to my <name> list". One item
    per call. tag groups items into a list (e.g. tag="shopping" for a shopping
    list); omit it for a standalone note."""
    try:
        body = await _notes_call("POST", ctx.userdata.user_id, {"text": text, "tag": tag})
        if body.get("status") != 201:
            raise RuntimeError(f"gateway returned {body.get('status')}")
    except Exception:
        logger.exception("save_note failed: user=%s", ctx.userdata.user_id)
        ctx.userdata.tracer.emit("agent_action", tool="save_note", text=text, tag=tag, error=True)
        return "Saving the note failed. Offer to try again."
    ctx.userdata.tracer.emit("agent_action", tool="save_note", text=text, tag=tag)
    await _push_notes_card(ctx, tag)
    where = f"the {tag} list" if tag else "your notes"
    return f"Saved to {where}. The updated list card is already on screen; confirm briefly in your own words."


@function_tool
async def recall_notes(ctx: RunContext[Userdata], tag: str | None = None) -> str:
    """Read back the user's saved notes, newest first. Pass tag to read one list
    (e.g. tag="shopping"); omit it for everything. The list card appears on
    screen automatically -- do not build your own card for it."""
    query = f"?tag={tag}" if tag else ""
    try:
        body = await _notes_call("GET", ctx.userdata.user_id, query=query)
    except Exception:
        logger.exception("recall_notes failed: user=%s", ctx.userdata.user_id)
        ctx.userdata.tracer.emit("agent_action", tool="recall_notes", tag=tag, error=True)
        return "Reading the notes failed. Offer to try again."
    notes = body.get("notes") or []
    ctx.userdata.tracer.emit("agent_action", tool="recall_notes", tag=tag, count=len(notes))
    if not notes:
        where = f"the {tag} list" if tag else "your notes"
        return f"There is nothing on {where} yet."
    await _push_notes_card(ctx, tag, notes)
    lines = [f"- {n['text']}" + (f" [{n['tag']}]" if n.get("tag") and not tag else "") for n in notes]
    return "Saved notes, newest first (already shown on screen as a card):\n" + "\n".join(lines)


@function_tool
async def delete_note(ctx: RunContext[Userdata], match: str, tag: str | None = None) -> str:
    """Remove a saved note or list item: the newest one whose text contains
    `match`. Use when the user says "remove X from the list" or "delete that
    note". Pass tag when they name the list."""
    try:
        body = await _notes_call("DELETE", ctx.userdata.user_id, {"match": match, "tag": tag})
    except Exception:
        logger.exception("delete_note failed: user=%s", ctx.userdata.user_id)
        ctx.userdata.tracer.emit("agent_action", tool="delete_note", match=match, tag=tag, error=True)
        return "Deleting the note failed. Offer to try again."
    if body.get("status") == 404:
        ctx.userdata.tracer.emit("agent_action", tool="delete_note", match=match, tag=tag, found=False)
        return f"No saved note contains {match!r}. Tell the user, and offer to read the list."
    deleted = (body.get("deleted") or {}).get("text", match)
    ctx.userdata.tracer.emit("agent_action", tool="delete_note", match=match, tag=tag, deleted=deleted)
    await _push_notes_card(ctx, tag)
    return f"Removed: {deleted}. The updated list card is already on screen; confirm briefly."


async def _gateway_browse_start(user_id: str, task: str) -> dict:
    async with aiohttp.ClientSession() as http:
        async with http.post(
            f"{_gateway_url()}/browse/start",
            headers=_gateway_headers(user_id),
            json={"task": task},
            timeout=aiohttp.ClientTimeout(total=30),
        ) as resp:
            if resp.status == 503:
                return {"disabled": True}
            resp.raise_for_status()
            return await resp.json()


async def _gateway_browse_await(user_id: str, run_id: str, task: str) -> str:
    async with aiohttp.ClientSession() as http:
        async with http.post(
            f"{_gateway_url()}/browse/await",
            headers=_gateway_headers(user_id),
            json={"runId": run_id, "task": task},
            timeout=aiohttp.ClientTimeout(total=200),
        ) as resp:
            body = await resp.json()
    return body.get("result") or "The browser task returned nothing."


async def _dismiss_card(room, uuid: str) -> None:
    if room is None:
        return
    try:
        await room.local_participant.send_text(json.dumps({"uuid": uuid, "dismiss": True}), topic="vc.ui")
    except Exception:
        logger.exception("failed to dismiss card: uuid=%s", uuid)


def _spawn_bg(coro: "Awaitable[None]") -> None:
    t = asyncio.ensure_future(coro)
    _relay_tasks.add(t)
    t.add_done_callback(_relay_tasks.discard)


def _session_busy(session: AgentSession) -> bool:
    """True while a response is active (agent speaking/thinking) or the user is
    mid-turn. Injecting a generate_reply now competes for the single active-
    response slot and races with barge-in handling -- the exact condition that
    left user turns unanswered on the OpenAI Realtime engine."""
    return session.agent_state in ("speaking", "thinking") or session.user_state == "speaking"


async def _await_session_free(session: AgentSession, timeout: float) -> bool:
    """Wait until it is safe to inject a reply. Returns True if a free slot opened."""
    deadline = time.monotonic() + timeout
    while _session_busy(session):
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(0.25)
    return True


async def _run_delegated(
    ctx: RunContext[Userdata],
    task: str,
    tool: str,
    job: "asyncio.Future[str]",
    on_deliver: Callable[[str | None], Awaitable[None]] | None = None,
) -> str:
    """Shared delegation loop for slow tools (execute, browse): hold the turn a
    few seconds; if the result is not back, free the model, heartbeat, then relay
    the result when it lands -- verifying it was actually spoken, and parking it
    for the next call if the user hung up or the model never said it. on_deliver,
    if given, is fired with the result text once it is handed to the model to
    speak (None on failure/deferral), so a live-view card can swap itself for a
    result card as the answer is delivered -- never mid-task."""
    tracer = ctx.userdata.tracer
    user_id = ctx.userdata.user_id
    task_start = time.monotonic()
    done, _ = await asyncio.wait({job}, timeout=QUICK_ANSWER_S)
    if done:
        result = await job
        logger.info("%s quick result: user=%s len=%d t=%.1f", tool, user_id, len(result), time.monotonic() - task_start)
        tracer.emit("agent_action_result", tool=tool, task=task[:200], result=result[:500],
                    agent_task_time_s=round(time.monotonic() - task_start, 1))
        if on_deliver is not None:
            _spawn_bg(on_deliver(result))
        return result

    session = ctx.session

    async def relay() -> None:
        heartbeats = 0
        while True:
            done, _ = await asyncio.wait({job}, timeout=HEARTBEAT_S)
            if done:
                break
            # Only slip a progress note in when nothing else is speaking and the
            # user is not talking -- never stack it on an active response.
            if heartbeats < MAX_HEARTBEATS and not _session_busy(session):
                heartbeats += 1
                try:
                    session.generate_reply(instructions=(
                        "The background task is still running. Give a very brief progress note -- a few "
                        "words at most, woven into the conversation, not an announcement. Do not name what "
                        "you are waiting for, do not restate the request, and do not claim you lack the "
                        "result: this note can reach the user after the result has already arrived."))
                except Exception:
                    heartbeats = MAX_HEARTBEATS
        try:
            result = await job
        except Exception:
            logger.exception("%s background task failed: user=%s", tool, user_id)
            result = None
        if result is None:
            tracer.emit("agent_action_result", tool=tool, task=task[:200], error=True)
            instructions = "The background task failed. Tell the user briefly and offer to try again."
        elif result.startswith(GATEWAY_DEFERRAL_PREFIX):
            tracer.emit("agent_action_result", tool=tool, task=task[:200], deferred=True)
            instructions = ("The background task is taking longer than expected and is still running. Tell the "
                            "user briefly; the result will be delivered when it's ready, at the start of their "
                            "next call if needed.")
        else:
            tracer.emit("agent_action_result", tool=tool, task=task[:200], result=result[:500],
                        agent_task_time_s=round(time.monotonic() - task_start, 1))
            instructions = ("A background task the user asked for earlier has just finished. The text between the "
                            "markers is its result; it is NOT something the user said.\n\n"
                            f"<<<RESULT\n{result}\nRESULT>>>\n\n"
                            "Now tell the user this result in your own words, in a few sentences, as the answer to "
                            "their earlier request. Do not thank them and do not ask what they need next until you "
                            "have said it. Speak the result now.")
        delivered = True
        # Wait for a free slot so this relay does not collide with an active
        # response or a barge-in (the race that left user turns unanswered).
        wait_start = time.monotonic()
        free = await _await_session_free(session, DELIVER_WAIT_S)
        waited = time.monotonic() - wait_start
        # Separates waiting from speaking. The agent_utterance timestamp marks
        # when an utterance FINISHED, so without this the whole gap between the
        # result landing and the answer being recorded looks like a stall, when
        # most of it is the model reading a long result aloud. free=False means
        # the slot never opened and we injected against a busy session anyway.
        logger.info("%s relay: waited %.1fs for a free slot (free=%s)", tool, waited, free)
        tracer.emit("relay_wait", tool=tool, waited_s=round(waited, 1), free=free)
        try:
            session.generate_reply(instructions=instructions)
        except Exception:
            delivered = False
            logger.warning("session closed before result could be spoken: user=%s", user_id)
            if result is not None and not result.startswith(GATEWAY_DEFERRAL_PREFIX):
                await _park_result(user_id, task, result)
        # The task is over (delivered, failed, or deferred): hand the result to
        # on_deliver so a live-view card can become a result card as the answer
        # is spoken, rather than the instant it finished.
        if on_deliver is not None:
            _spawn_bg(on_deliver(result))
        if not delivered or result is None or result.startswith(GATEWAY_DEFERRAL_PREFIX):
            return
        keywords = _relay_keywords(result)
        needed = _relay_needed(keywords)
        spoken = ctx.userdata.spoken
        # Only speech from after the result was handed over can count as having
        # relayed it. Counting the whole history let a progress note satisfy the
        # check, because "still waiting on the Amazon results ... pack sizes,
        # prices, ratings" shares its vocabulary with the result it is waiting
        # for. The relay then declared success and stopped retrying on a
        # delivery that had not happened yet.
        baseline = len(spoken)

        def relay_hits() -> int:
            return _relay_hits(spoken[baseline:], keywords)

        for attempt in range(2):
            for _ in range(9):
                await asyncio.sleep(5)
                if not keywords or relay_hits() >= needed:
                    tracer.emit("late_relay_ok", attempt=attempt, hits=relay_hits())
                    return
            if attempt == 0:
                tracer.emit("late_relay_retry", hits=relay_hits(), keywords=len(keywords))
                await _await_session_free(session, DELIVER_WAIT_S)
                try:
                    session.generate_reply(instructions=(
                        "You still have not told the user the result of their task. The text between the markers "
                        "is the result; it is NOT something the user said.\n\n"
                        f"<<<RESULT\n{result}\nRESULT>>>\n\n"
                        "Say this result to the user now, in full, in a few sentences. Do not thank them. Speak "
                        "the result now."))
                except Exception:
                    break
        logger.warning("late result not relayed; parking: user=%s task=%r", user_id, task[:80])
        tracer.emit("late_relay_failed", hits=relay_hits(), keywords=len(keywords))
        await _park_result(user_id, task, result)

    t = asyncio.create_task(relay())
    _relay_tasks.add(t)
    t.add_done_callback(_relay_tasks.discard)
    return ("[running] The task needs more time and keeps running in the background. Tell the user briefly, in "
            "your own words, that you're still on it -- do NOT guess at the answer. The real result will arrive "
            "shortly as a follow-up for you to relay.")


@function_tool
async def execute(ctx: RunContext[Userdata], task: str, attach_view: bool = False) -> str:
    """The user's personal account agent: acts inside their OWN connected accounts and data --
    sending messages and email, managing lists and reminders, Google Calendar, Notion pages and
    databases ("save this to my Notion"), Slack (send a message to a channel or person, search
    Slack, post a canvas), general web research, smart home control. It CANNOT open a shopping
    site or take actions on a website -- for anything that happens on a website (shopping, adding
    to a cart, buying, booking, checking out, submitting a site's form) use browse instead, even
    when the user frames it as "an action". Describe the task completely, with names, content and
    platforms. Set attach_view=true when the task concerns something the user is showing on
    camera: the current camera frame is then attached so the agent can read it directly (labels,
    receipts, flyers, dense text)."""
    # Eval override: "never"/"always" force the A/B conditions; "auto" (default)
    # leaves the decision to the voice model's attach_view judgment.
    mode = os.environ.get("ATTACH_VIEW_MODE", "auto")
    should_attach = attach_view if mode == "auto" else (mode == "always")
    image_b64 = encode_latest_frame(ctx.userdata.frames) if should_attach else None
    logger.info(
        "execute start: user=%s attach_view=%s image_kb=%d task=%r",
        ctx.userdata.user_id, attach_view, len(image_b64 or "") * 3 // 4096, task[:200],
    )
    # The trace records THAT a frame was attached, never the frame itself.
    ctx.userdata.tracer.emit("agent_action", tool="execute", task=task, attached_view=bool(image_b64))
    job = asyncio.ensure_future(_gateway_execute(ctx.userdata.user_id, task, image_b64))
    return await _run_delegated(ctx, task, "execute", job)


@function_tool
async def browse(ctx: RunContext[Userdata], task: str) -> str:
    """The computer-use / shopping / browser agent: drives a real web browser on a live
    website, both to READ and to ACT. Use it for anything that happens on a website -- shopping
    (add an item to a cart, buy, place an order, check out), booking or reserving, signing up,
    filling and submitting a public web form, navigating and clicking through pages, as well as
    reading (find a specific product with its price and reviews, compare options in a store,
    check live availability or opening hours, pull details a plain search cannot reach). ANY task
    on a shopping site, store, or general website that is not one of the user's own connected
    accounts is this tool -- including "add X to my Amazon cart". If the user says "computer use
    agent", "computer usage agent", "browser", or "shopping agent", they mean this tool. Describe
    the goal completely. Slower than quick_search (it drives an actual browser), so use it only
    when a live site visit is genuinely required -- for quick facts use quick_search, and for the
    user's own accounts (calendar, email, notes, Notion, Slack, smart home) use execute."""
    logger.info("browse start: user=%s task=%r", ctx.userdata.user_id, task[:200])
    ctx.userdata.tracer.emit("agent_action", tool="browse", task=task)
    user_id = ctx.userdata.user_id
    room = ctx.userdata.room
    # Refuse a second browse while one is still running -- do NOT start a second
    # Browser Use run. The model re-fires this tool when the first call is slow;
    # each run is a live CUA (cost + a duplicate relay), so serialize them.
    inflight = ctx.userdata.browse_job
    if inflight is not None and not inflight.done():
        logger.info("browse re-entry blocked (one already running): user=%s task=%r", user_id, task[:120])
        ctx.userdata.tracer.emit("agent_action_result", tool="browse", task=task[:200], blocked="already_running")
        return ("A web browse you already started is still running. Do NOT start another and do NOT guess the "
                "answer; tell the user briefly that you're still on it -- the result will arrive shortly.")
    start = await _gateway_browse_start(user_id, task)
    if start.get("disabled"):
        return "Web browsing is not enabled yet. Tell the user you cannot browse live sites right now."
    run_id = start.get("runId")
    live_url = start.get("liveUrl")
    # A desktop watcher can tail the logs for this line and open the live view.
    logger.info("browse live: run=%s url=%s", run_id, live_url)
    live_uuid = "browse-live"
    card_shown = False
    if live_url and room is not None:
        # Show what the browser is doing, mid-screen, exactly like a result card.
        card = {"uuid": live_uuid, "version": 1, "type": "live", "url": live_url,
                "title": "Browsing the web", "fallback_text": "Watching the browser work."}
        try:
            await _publish_card(room, card)
            # This run now owns the card slot; a newer browse takes it over and
            # an older one finishing will find it no longer owned and leave it.
            ctx.userdata.live_browse_run = run_id
            card_shown = True
            ctx.userdata.tracer.emit("agent_action", tool="show_card", card_type="live", title="Browsing the web", auto=True)
        except Exception:
            logger.exception("failed to publish live card: user=%s", user_id)
    if not run_id:
        return "The browser could not start that task. Tell the user briefly and offer to try again."

    async def _finish_card(result: str | None) -> None:
        # Swap the live view for a result card as the answer is delivered, which
        # is what on_deliver exists for. Holding the live WebView after the task
        # assumed the cloud browser lingers on its final page; when that session
        # ends instead, the view loses its socket and the user is left staring at
        # the browser's own "Connection Lost" error for the whole keepalive.
        # Reusing the same uuid replaces the card in place.
        if ctx.userdata.live_browse_run != run_id:
            return
        if result and not result.startswith(GATEWAY_DEFERRAL_PREFIX):
            body = result if len(result) <= 1200 else result[:1200].rstrip() + "..."
            try:
                await _publish_card(room, {
                    "uuid": live_uuid, "version": 1, "type": "info",
                    "title": "Browsing the web", "body": body,
                    "fallback_text": "Browsing finished.",
                })
            except Exception:
                logger.exception("failed to publish browse result card: user=%s", user_id)
            await asyncio.sleep(BROWSE_KEEPALIVE_S)
            if ctx.userdata.live_browse_run != run_id:
                return  # a newer browse now owns the card; leave it alone
        ctx.userdata.live_browse_run = None
        await _dismiss_card(room, live_uuid)

    job = asyncio.ensure_future(_gateway_browse_await(user_id, run_id, task))
    ctx.userdata.browse_job = job

    def _clear_inflight(_fut: "asyncio.Future[str]") -> None:
        if ctx.userdata.browse_job is job:
            ctx.userdata.browse_job = None

    job.add_done_callback(_clear_inflight)
    on_deliver = _finish_card if card_shown else None
    return await _run_delegated(ctx, task, "browse", job, on_deliver=on_deliver)


def _patch_google_realtime_reconnect() -> None:
    """Work around livekit-plugins-google reconnecting with a stale resumption
    handle 0.1s after an abrupt 1006 TCP reset, which Gemini rejects with fatal
    1008 ('BidiGenerateContent session is already connected to an existing
    client'). Forcing a fresh session on error clears the handle while LiveKit
    replays the conversation history automatically."""
    if getattr(_GoogleRealtimeSession, "_vc_reconnect_patched", False):
        return
    orig = _GoogleRealtimeSession._mark_restart_needed

    def _patched_mark_restart_needed(self, *args, **kwargs) -> None:
        orig(self, *args, **kwargs)
        on_error = kwargs.get("on_error", args[0] if args else False)
        if on_error:
            self._fresh_session_needed = True

    _GoogleRealtimeSession._mark_restart_needed = _patched_mark_restart_needed  # type: ignore[method-assign]
    _GoogleRealtimeSession._vc_reconnect_patched = True  # type: ignore[attr-defined]


def build_llm(engine: str):
    if engine == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            logger.warning("openai engine requested but OPENAI_API_KEY unset; using gemini")
        else:
            # Pin turn detection instead of relying on plugin defaults: the server
            # must auto-create a response when the user's turn ends (create_response)
            # and interrupt the assistant on barge-in (interrupt_response). Without
            # this, a barge-in during a tool exchange could leave the user's turn
            # with no response -- dead air until they spoke again.
            return openai.realtime.RealtimeModel(
                model=os.environ.get("OPENAI_REALTIME_MODEL", "gpt-realtime-2.1"),
                turn_detection=TurnDetection(
                    type="semantic_vad",
                    eagerness="medium",
                    create_response=True,
                    interrupt_response=True,
                ),
            )
    _patch_google_realtime_reconnect()
    model_name = os.environ.get("GEMINI_MODEL", "gemini-4-live").strip() or "gemini-4-live"
    lang = os.environ.get("GEMINI_LANGUAGE", "").strip()
    kwargs = dict(
        model=model_name,
        voice=os.environ.get("GEMINI_VOICE", "Kore"),
        # Off unless asked: these feed the lk.transcription text streams that
        # drive the clients' live captions.
        input_audio_transcription=genai_types.AudioTranscriptionConfig(),
        output_audio_transcription=genai_types.AudioTranscriptionConfig(),
        # Low-res ambient stream (~66 tokens/frame vs 258) cuts video token spend ~4x;
        # analyze_photo still captures the full-res 1280px frame when reading text.
        media_resolution=genai_types.MediaResolution.MEDIA_RESOLUTION_LOW,
        # Smaller/faster live-stream frames (~4x less CPU than 1024x1024 default);
        # analyze_photo still grabs the full-resolution frame for small print.
        image_encode_options=lk_images.EncodeOptions(
            format="JPEG",
            resize_options=lk_images.ResizeOptions(
                width=512,
                height=512,
                strategy="scale_aspect_fit",
            ),
            quality=65,
        ),
        # Cap sliding window tightly so longer calls don't snowball token costs
        # quadratically, while removing Gemini Live's 2-minute audio+video cap.
        context_window_compression=genai_types.ContextWindowCompressionConfig(
            trigger_tokens=12000,
            sliding_window=genai_types.SlidingWindow(target_tokens=6000),
        ),
        conn_options=APIConnectOptions(max_retry=5, retry_interval=2.0),
    )
    if "gemini-4-live" in model_name:
        kwargs["thinking_config"] = genai_types.ThinkingConfig(
            thinking_level=genai_types.ThinkingLevel.MINIMAL,
        )
    if lang:
        kwargs["language"] = lang
    return google.beta.realtime.RealtimeModel(**kwargs)


# Card protocol v1: typed templates the voice model fills, published as JSON on
# the "vc.ui" text-stream topic. Clients render natively; an unknown type
# degrades to info; the same uuid replaces a card in place. This schema is the
# single source of truth for worker and both clients.
CARD_TOOL_SCHEMA = {
    "name": "show_card",
    "description": (
        "Display a visual card on the user's screen alongside your speech. Use it when visual "
        "structure genuinely helps: weather, forecasts, schedules, scores, prices, lists, "
        "comparisons, task results. Keep cards skeletal -- they support what you say, never "
        "replace it. Reusing a uuid updates that card in place instead of adding a new one."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "uuid": {"type": "string", "description": "Stable card id; reuse it to update the card in place."},
            "type": {"type": "string", "enum": ["info", "list", "image"]},
            "title": {"type": "string"},
            "value": {"type": "string", "description": "One big highlighted value, e.g. '91°F' or '$189.44'."},
            "body": {"type": "string", "description": "One short supporting sentence."},
            "facts": {
                "type": "array",
                "description": "Label/value rows (info cards): forecast days, stats, key fields.",
                "items": {
                    "type": "object",
                    "properties": {"label": {"type": "string"}, "value": {"type": "string"}},
                    "required": ["label", "value"],
                },
            },
            "items": {
                "type": "array",
                "description": "Rows for list cards: schedules, results, tasks.",
                "items": {
                    "type": "object",
                    "properties": {
                        "glyph": {"type": "string", "description": "Optional single leading character."},
                        "title": {"type": "string"},
                        "subtitle": {"type": "string"},
                        "trailing": {"type": "string", "description": "Right-aligned text, e.g. a time or price."},
                    },
                    "required": ["title"],
                },
            },
            "image_url": {"type": "string", "description": "https image URL (image cards only)."},
            "fallback_text": {"type": "string", "description": "One plain-text line summarizing the card."},
        },
        "required": ["uuid", "type", "fallback_text"],
    },
}


def _capture_source(track_name: str | None) -> str:
    """Which mode a session actually ran in, from the published track name.
    Both clients name the glasses feed "glasses"; the phone camera comes from
    the SDK's own publish path, which names it "camera" on iOS and leaves it
    unnamed on Android (setCameraEnabled -> createVideoTrack(name = "")), so an
    empty name reads as phone too. This is ground truth in the sense that it
    reflects what was really sent rather than what the client claimed, which has
    mattered here: a source-switch race once published the phone camera while
    the app was in glasses mode. A name that is neither is "unknown" rather than
    assumed, because a confidently wrong condition label is worse for the study
    than a missing one."""
    name = (track_name or "").strip().lower()
    if name.startswith("glasses"):
        return "glasses"
    if name == "" or name.startswith("camera"):
        return "phone"
    return "unknown"


def _watch_video(ctx: JobContext, holder: FrameHolder, tracer: "Tracer",
                 declared_source: str | None = None) -> dict[str, str]:
    """Keep holder current with the user's camera. Runs beside the realtime
    model's own video consumption; this copy exists so tool calls can attach
    the exact frame the user is looking at. Also labels the session with the
    capture mode, which the 2-day counterbalanced study filters on.

    Returns the observed label so the caller can repeat it at session end: the
    trace queue trims oldest-first on overflow, and the first events of a call
    are exactly the ones carrying the label."""

    seen: set[str] = set()
    observed: dict[str, str] = {}

    def note_source(track_name: str | None) -> None:
        source = _capture_source(track_name)
        if source in seen:
            return
        seen.add(source)
        if source != "unknown":
            observed.setdefault("source", source)
        logger.info("capture source: %s (track=%r)", source, track_name)
        mismatch = declared_source not in (None, "", source) and source != "unknown"
        tracer.emit(
            "capture_source",
            source=source,
            track=track_name or "",
            declared=declared_source or "",
            # The client said one mode and published the other. Worth surfacing
            # rather than silently trusting either: this is exactly what the
            # source-switch race produced.
            mismatch=mismatch,
        )
        if mismatch:
            logger.warning("capture source mismatch: declared=%s observed=%s", declared_source, source)

    @ctx.room.on("track_subscribed")
    def _on_track(track: rtc.Track, publication: rtc.TrackPublication, participant: rtc.RemoteParticipant) -> None:
        if track.kind == rtc.TrackKind.KIND_VIDEO:
            note_source(getattr(publication, "name", None) or getattr(track, "name", None))

    for p in ctx.room.remote_participants.values():
        for pub in p.track_publications.values():
            if pub.track is not None and pub.track.kind == rtc.TrackKind.KIND_VIDEO:
                note_source(getattr(pub, "name", None) or getattr(pub.track, "name", None))

    return observed


async def _load_persistent_memory(user_id: str) -> str:
    """Fetch long-term remembered facts (tag='memory') from the persistent gateway store."""
    try:
        async with aiohttp.ClientSession() as http:
            async with http.get(
                f"{_gateway_url()}/notes?tag=memory",
                headers=_gateway_headers(user_id),
                timeout=aiohttp.ClientTimeout(total=4),
            ) as resp:
                if resp.status != 200:
                    return ""
                body = await resp.json()
        notes = body.get("notes") or []
        if not notes:
            return ""
        lines = [f"- {n['text']}" for n in notes[:40] if n.get("text")]
        return "\n\nZAPAMIĘTANE FAKTY Z POPRZEDNICH ROZMÓW:\n" + "\n".join(lines) if lines else ""
    except Exception:
        logger.debug("failed to preload persistent memory for user=%s", user_id, exc_info=True)
        return ""


async def entrypoint(ctx: JobContext):
    await ctx.connect()

    # The phone's room token carries identity (= gateway userId) and metadata
    # (= engine choice from Settings). Both decided client-side, minted
    # server-side, read here.
    participant = await ctx.wait_for_participant()
    try:
        meta = json.loads(participant.metadata) if participant.metadata else {}
    except json.JSONDecodeError:
        meta = {}
    engine = meta.get("engine", "gemini")
    # What the client said it was capturing. The observed track name is better
    # evidence, but a glasses call whose glasses never stream publishes no video
    # track at all, so without this those sessions would go unlabelled -- and
    # they are exactly the glasses-arm failures, which would bias the study.
    declared_source = meta.get("source") or None
    # Assistive mode (blind / low-vision users) is opt-in from Settings. Absent
    # means the default profile; it is traced either way so a study analysis
    # can set assistive sessions aside.
    profile = "assistive" if meta.get("profile") == "assistive" else "default"
    user_id = participant.identity or "demo"
    logger.info("session start: user=%s engine=%s profile=%s", user_id, engine, profile)

    tracer = Tracer(user_id)
    tracer.emit("session_start", engine=engine, room=ctx.room.name,
                source_declared=declared_source or "", profile=profile)

    frames = FrameHolder()
    observed_source = _watch_video(ctx, frames, tracer, declared_source)
    pump = asyncio.create_task(tracer.pump())

    async def _finish_trace() -> None:
        pump.cancel()
        # The label rides the last event as well as the first. session_start
        # sits at the head of the queue, which is what an overflow trims, and
        # this one gets the end-of-call retries.
        tracer.emit("session_end", source_declared=declared_source or "",
                    source_observed=observed_source.get("source", ""), profile=profile)
        # Last chance before the process exits -- a failed attempt re-queues,
        # so retry a couple of times instead of losing the tail of the call.
        for attempt in range(3):
            await tracer.flush()
            if not tracer._events:
                break
            await asyncio.sleep(2 * (attempt + 1))

    ctx.add_shutdown_callback(_finish_trace)

    # Flat scalar signature: the Gemini realtime plugin silently drops
    # raw-schema tools when building provider declarations, and nested object
    # params risk $ref-style schemas the converters mangle. Rows travel as
    # JSON-in-string; the wire payload (vc.ui) keeps the CARD_TOOL_SCHEMA shape.
    async def _show_card(
        uuid: str,
        card_type: str,
        fallback_text: str,
        title: str | None = None,
        value: str | None = None,
        body: str | None = None,
        facts_json: str | None = None,
        items_json: str | None = None,
        image_url: str | None = None,
    ) -> str:
        """Display a visual card on the user's screen alongside your speech. Use it whenever
        your answer has visual structure: weather, forecasts, schedules, scores, prices,
        lists, comparisons. Keep it skeletal -- the card supports what you say.

        card_type: one of "info", "list", "image".
        fallback_text: one plain-text line summarizing the card.
        value: one big highlighted value, e.g. "91°F".
        facts_json: JSON array of {"label","value"} rows, e.g.
          '[{"label":"Wed","value":"91° / 63°"},{"label":"Thu","value":"85° / 61°"}]'.
        items_json: JSON array of {"title","subtitle","trailing","glyph"} rows (title required).
        Reusing a uuid updates that card in place."""

        def rows(raw: str | None) -> list:
            if not raw:
                return []
            try:
                parsed = json.loads(raw)
                return parsed if isinstance(parsed, list) else []
            except json.JSONDecodeError:
                logger.warning("show_card: bad rows json: %s", raw[:120])
                return []

        card = {
            "uuid": uuid,
            "version": 1,
            "type": card_type if card_type in ("info", "list", "image") else "info",
            "title": title,
            "value": value,
            "body": body,
            "facts": rows(facts_json),
            "items": rows(items_json),
            "image_url": image_url,
            "fallback_text": fallback_text,
        }
        payload = json.dumps({k: v for k, v in card.items() if v is not None})
        if len(payload) > 16_384:
            return "Card too large -- show fewer rows."
        await ctx.room.local_participant.send_text(payload, topic="vc.ui")
        logger.info(
            "show_card: user=%s type=%s uuid=%s bytes=%d",
            user_id, card["type"], uuid, len(payload),
        )
        tracer.emit(
            "agent_action",
            tool="show_card",
            card_type=card["type"],
            title=title,
            fallback_text=fallback_text,
        )
        return "Card shown. Continue speaking naturally."

    show_card = function_tool(_show_card, name="show_card")

    userdata = Userdata(
        user_id=user_id,
        frames=frames,
        tracer=tracer,
        room=ctx.room,
        participant_identity=participant.identity,
    )
    staleness = StalenessSampler(frames)
    session = AgentSession(llm=build_llm(engine), userdata=userdata, video_sampler=staleness)

    # Auto-hangup after 3 min of user silence so an accidental pocket-open call
    # never drains Gemini Live credits indefinitely.
    inactivity_s = int(os.environ.get("INACTIVITY_HANGUP_SECONDS", "180") or "180")
    last_user_activity = time.monotonic()

    @session.on("user_state_changed")
    def _on_user_state(ev) -> None:
        nonlocal last_user_activity
        if getattr(ev, "new_state", None) == "speaking":
            last_user_activity = time.monotonic()

    async def _inactivity_watchdog() -> None:
        if inactivity_s <= 0:
            return
        while True:
            await asyncio.sleep(15)
            idle = time.monotonic() - last_user_activity
            if idle >= inactivity_s:
                logger.info("inactivity hangup: user=%s silent for %.0fs; closing session", user_id, idle)
                try:
                    await session.aclose()
                except Exception:
                    logger.debug("inactivity session.aclose error", exc_info=True)
                try:
                    await ctx.room.disconnect()
                except Exception:
                    logger.debug("inactivity room.disconnect error", exc_info=True)
                return

    inactivity_task = asyncio.create_task(_inactivity_watchdog())

    async def _stop_inactivity() -> None:
        inactivity_task.cancel()

    ctx.add_shutdown_callback(_stop_inactivity)

    # The transcript pair the study runs on: final ASR of what the user said,
    # and the voice model's spoken reply (from output transcription). Items with
    # no text (tool plumbing, handoffs) are skipped.
    @session.on("conversation_item_added")
    def _on_conversation_item(ev) -> None:
        nonlocal last_user_activity
        item = ev.item
        role = getattr(item, "role", None)
        text = (getattr(item, "text_content", None) or "").strip()
        # Gemini leaks internal control tokens (e.g. "<ctrl46>") into output
        # transcription around tool calls; an "utterance" made of them is noise.
        text = re.sub(r"<ctrl\d+>", "", text).strip()
        if not text or role not in ("user", "assistant"):
            return
        if role == "user":
            last_user_activity = time.monotonic()
        if role == "user" and staleness.last_admit:
            logger.info(
                "view age at end of user turn: %.2fs",
                time.time() - staleness.last_admit,
            )
        if role == "assistant":
            userdata.spoken.append(text)
        tracer.emit(
            "user_utterance" if role == "user" else "agent_utterance",
            text=text,
            interrupted=bool(getattr(item, "interrupted", False)),
        )

    profile_text = get_user_profile()
    profile_context = f"\n\nKONTEKST I PREFERENCJE UŻYTKOWNICZKI:\n{profile_text}" if profile_text else ""
    memory_context = await _load_persistent_memory(user_id)
    now_context = f"\n\nAktualna data i godzina: {format_polish_now()}"
    await session.start(
        agent=Agent(
            instructions=(
                INSTRUCTIONS
                + (ASSISTIVE_INSTRUCTIONS if profile == "assistive" else "")
                + profile_context
                + memory_context
                + now_context
            ),
            tools=[
                analyze_photo,
                scan_barcode,
                check_medicine,
                check_outfit_or_room,
                compare_product_price,
                remember_fact,
                forget_fact,
                remember_object_location,
                find_object_location,
                warsaw_transit,
                get_current_location,
                list_capabilities,
                end_conversation,
                quick_search,
                get_current_datetime,
                list_calendar_events,
                create_calendar_event,
                list_emails,
                read_email,
                send_email,
                show_card,
                save_note,
                recall_notes,
                delete_note,
            ],
        ),
        room=ctx.room,
        # Video is opt-in (RoomInputOptions.video_enabled defaults to False);
        # without this the model gets no frames and hallucinates a scene when
        # asked what it sees.
        room_input_options=RoomInputOptions(video_enabled=True),
    )

    # Results that finished after a previous call ended are waiting at the
    # gateway; deliver them up front so a hangup never discards an answer.
    # Dead app connections ride the same opening beat: one brief mention,
    # then silence -- the fix lives in Settings -> Connected Apps.
    pending, stale_apps = await asyncio.gather(_drain_pending(user_id), _apps_needing_reconnect(user_id))
    reconnect_note = ""
    if stale_apps:
        logger.info("apps need reconnect: user=%s apps=%s", user_id, stale_apps)
        tracer.emit("reconnect_prompt", apps=stale_apps)
        reconnect_note = (
            f"Also mention once, briefly and in passing, that {' and '.join(stale_apps)} needs "
            "reconnecting under Settings -> Connected Apps before related tasks will work. "
            "Do not bring it up again during this call."
        )
    if pending:
        logger.info("delivering parked results: user=%s count=%d", user_id, len(pending))
        joined = "\n\n".join(pending)
        tracer.emit("parked_relay", count=len(pending), chars=len(joined))
        try:
            # Observed failure: "greet briefly and relay" produced a greeting and
            # nothing else, and the drained result was gone. The instruction now
            # makes the result the whole point of the turn.
            session.generate_reply(
                instructions=(
                    "The user hung up before a task they asked for was finished. It has finished "
                    "now, and THE RESULT BELOW IS WHAT YOU MUST SAY. Do not just greet them. Say one "
                    "short phrase like 'While you were away, that finished', then relay the result "
                    "in full -- every key point, in your own words, in a few sentences. Do not ask "
                    "what they want next until you have relayed it.\n\n" + joined
                    + ("\n\n" + reconnect_note if reconnect_note else "")
                    + "\n\nRemember: relay the result above now."
                )
            )
        except Exception:
            logger.exception("failed to deliver parked results: user=%s content=%s", user_id, joined[:500])

        keywords = _relay_keywords(joined)
        needed = _relay_needed(keywords)
        # Same rule as the late relay: only speech from after the parked result
        # was handed over can count as having said it, so anything spoken
        # earlier in the call cannot satisfy the check by coincidence.
        baseline = len(userdata.spoken)

        def relay_hits() -> int:
            return _relay_hits(userdata.spoken[baseline:], keywords)

        async def verify_relay() -> None:
            # Safety net: the drain is destructive, so if the assistant never
            # actually says the result, park it again for the next call. A long
            # result takes a while to speak (a 2k-char summary measured ~35s), so
            # poll rather than judge at a fixed instant; if the call ends first,
            # the CancelledError branch re-parks it.
            try:
                for _ in range(18):
                    await asyncio.sleep(5)
                    if not keywords or relay_hits() >= needed:
                        tracer.emit("parked_relay_ok", hits=relay_hits(), keywords=len(keywords))
                        return
                verdict = "timeout"
            except asyncio.CancelledError:
                if not keywords or relay_hits() >= needed:
                    return
                verdict = "call_ended"
            logger.warning(
                "parked result not relayed (%s, hits=%d/%d); re-parking: user=%s",
                verdict, relay_hits(), len(keywords), user_id,
            )
            tracer.emit("parked_relay_failed", reason=verdict, hits=relay_hits(), keywords=len(keywords))
            for text in pending:
                await _park_text(user_id, text)

        t = asyncio.create_task(verify_relay())
        _relay_tasks.add(t)
        t.add_done_callback(_relay_tasks.discard)
    elif reconnect_note:
        try:
            session.generate_reply(instructions=reconnect_note)
        except Exception:
            logger.exception("failed to deliver reconnect note: user=%s", user_id)


def _start_idle_shutdown_watcher() -> None:
    """Exit cleanly (code 0) when idle with zero active calls for IDLE_SHUTDOWN_SECONDS
    so Fly.io stops the performance-1x machine between calls ($0 while asleep).
    Never stops while any call is active (active_jobs > 0)."""
    raw = os.environ.get("IDLE_SHUTDOWN_SECONDS", "").strip()
    try:
        idle_s = int(raw) if raw else 0
    except ValueError:
        idle_s = 0
    if idle_s <= 0 or "start" not in sys.argv[1:]:
        return

    port = int(os.environ.get("PORT", "8081") or "8081")
    url = f"http://127.0.0.1:{port}/worker"

    def _watch() -> None:
        last_active = time.monotonic()
        logger.info("idle shutdown watcher armed: timeout=%ds", idle_s)
        while True:
            time.sleep(10)
            active_jobs = 0
            try:
                with urllib.request.urlopen(url, timeout=3) as resp:
                    if resp.status == 200:
                        data = json.loads(resp.read().decode("utf-8", errors="ignore") or "{}")
                        active_jobs = int(data.get("active_jobs") or 0)
            except Exception:
                # Worker still starting or busy — never shut down on probe error.
                last_active = time.monotonic()
                continue
            if active_jobs > 0:
                last_active = time.monotonic()
                continue
            idle_for = time.monotonic() - last_active
            if idle_for >= idle_s:
                logger.info("idle shutdown: 0 active calls for %.0fs; stopping cleanly", idle_for)
                os.kill(os.getpid(), signal.SIGTERM)
                return

    threading.Thread(target=_watch, name="idle-shutdown-watcher", daemon=True).start()


if __name__ == "__main__":
    _start_idle_shutdown_watcher()
    if "start" in sys.argv[1:]:
        start_gtfs_warmup_thread()
    # Single-user deployment: 0 pre-forked idle processes shaves ~5s off cold start
    # on wake-on-connect, and generous load_threshold avoids false "Waiting for agent".
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, num_idle_processes=0, load_threshold=0.95))
