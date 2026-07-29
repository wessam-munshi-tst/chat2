"""
Gemini Live Audio Backend Server.

A FastAPI-based WebSocket server that proxies audio between clients and
Google's Gemini Live API for real-time voice interactions.
"""

from __future__ import annotations

import asyncio
import uuid
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, AsyncGenerator

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings

if TYPE_CHECKING:
    from collections.abc import MutableMapping


# =============================================================================
# CONFIGURATION
# =============================================================================

class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    google_api_key: str = Field(..., description="Google API key for Gemini access")
    gemini_model: str = Field(
        default="gemini-2.5-flash-native-audio-preview-12-2025",
        description="Gemini model identifier"
    )
    sample_rate: int = Field(default=24000, ge=8000, le=48000)
    silence_duration_ms: int = Field(default=50, ge=50, le=2000)
    generation_temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    instruction_file: Path = Field(default=Path("instructions.txt"))
    static_dir: Path = Field(default=Path("static"))

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
    }


settings = Settings()


# =============================================================================
# LOGGING
# =============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("GeminiLiveBackend")


# =============================================================================
# APPLICATION STATE
# =============================================================================

class ApplicationState:
    """Centralized application state container."""
    
    def __init__(self) -> None:
        self._system_instructions: str = ""
        self._genai_client: genai.Client | None = None
        self._is_muted: bool = False
    
    @property
    def system_instructions(self) -> str:
        return self._system_instructions
    
    @system_instructions.setter
    def system_instructions(self, value: str) -> None:
        self._system_instructions = value
    
    @property
    def is_muted(self) -> bool:
        return self._is_muted

    @is_muted.setter
    def is_muted(self, value: bool) -> None:
        self._is_muted = value
        logger.info("System mute state changed to: %s", value)
    
    @property
    def genai_client(self) -> genai.Client:
        """Lazy-initialized singleton Gemini client."""
        if self._genai_client is None:
            self._genai_client = genai.Client(api_key=settings.google_api_key)
            logger.info("Initialized Gemini client")
        return self._genai_client
    
    def load_instructions_from_file(self, path: Path) -> None:
        """Load system instructions from file. Raises error if file not found."""
        if not path.exists():
            raise FileNotFoundError(f"Required instruction file not found: {path}")
        
        content = path.read_text(encoding="utf-8").strip()
        if not content:
            raise ValueError(f"Instruction file is empty: {path}")
        
        self._system_instructions = content
        logger.info("Loaded system instructions from %s (%d chars)", path, len(content))


app_state = ApplicationState()


# =============================================================================
# CONNECTION MANAGEMENT
# =============================================================================

class ConnectionManager:
    """Manages active WebSocket connections and their command queues."""
    
    def __init__(self) -> None:
        self._connections: MutableMapping[WebSocket, asyncio.Queue[dict]] = {}
    
    @property
    def connection_count(self) -> int:
        return len(self._connections)
    
    def register(self, websocket: WebSocket) -> asyncio.Queue[dict]:
        queue: asyncio.Queue[dict] = asyncio.Queue()
        self._connections[websocket] = queue
        logger.info("Connection registered. Active: %d", self.connection_count)
        return queue
    
    def unregister(self, websocket: WebSocket) -> None:
        if websocket in self._connections:
            del self._connections[websocket]
            logger.info("Connection unregistered. Active: %d", self.connection_count)
    
    async def broadcast(self, command: dict) -> None:
        for queue in self._connections.values():
            await queue.put(command)


connection_manager = ConnectionManager()


# =============================================================================
# GEMINI AUDIO SESSION
# =============================================================================

class GeminiAudioSession:
    """Encapsulates a single user's audio session with Gemini Live API."""
    
    def __init__(self, websocket: WebSocket, command_queue: asyncio.Queue[dict], session_id: str) -> None:
        self.websocket = websocket
        self.command_queue = command_queue
        self.session_id = session_id
        self._client = app_state.genai_client
        self._restart_event = asyncio.Event()
        self._client_disconnected = False
        self._tasks: list[asyncio.Task] = []
    
    def _log(self, level: int, msg: str, *args) -> None:
        """Log with session correlation ID prefix."""
        logger.log(level, f"[{self.session_id[:8]}] {msg}", *args)
    
    async def run(self) -> None:
        """Main session loop with automatic reconnection on Gemini errors only."""
        while not self._client_disconnected:
            try:
                self._restart_event.clear()
                await self._run_session()
            except WebSocketDisconnect:
                self._log(logging.INFO, "Client disconnected normally")
                self._client_disconnected = True
                break
            except ExceptionGroup as eg:
                if self._is_client_disconnect(eg):
                    self._log(logging.INFO, "Client disconnected")
                    self._client_disconnected = True
                    break
                
                for exc in eg.exceptions:
                    if not isinstance(exc, (WebSocketDisconnect, asyncio.CancelledError)):
                        self._log(logging.ERROR, "Task error: %s: %s", type(exc).__name__, exc)
                
                if not self._client_disconnected:
                    self._log(logging.INFO, "Reconnecting to Gemini in 1 second...")
                    await asyncio.sleep(1)
            except Exception as e:
                if self._client_disconnected:
                    break
                self._log(logging.ERROR, "Session error: %s: %s", type(e).__name__, e)
                self._log(logging.INFO, "Reconnecting to Gemini in 1 second...")
                await asyncio.sleep(1)
    
    def _is_client_disconnect(self, eg: ExceptionGroup) -> bool:
        """Check if any exception in the group indicates client disconnect."""
        for exc in eg.exceptions:
            if isinstance(exc, WebSocketDisconnect):
                return True
            if isinstance(exc, RuntimeError) and "disconnect" in str(exc).lower():
                return True
        return False
    
    async def _run_session(self) -> None:
        """Execute a single Gemini session."""
        if self._client_disconnected:
            return
            
        config = self._build_config()
        self._tasks.clear()
        
        async with self._client.aio.live.connect(
            model=settings.gemini_model, 
            config=config
        ) as session:
            self._log(logging.INFO, "Connected to Gemini Live API")
            
            # Send current mute state to client on connect
            if app_state.is_muted:
                try:
                    await self.websocket.send_json({"type": "mute", "muted": True})
                except Exception:
                    pass
            
            async with asyncio.TaskGroup() as tg:
                self._tasks.append(tg.create_task(self._receive_audio(session)))
                self._tasks.append(tg.create_task(self._send_audio(session)))
                self._tasks.append(tg.create_task(self._handle_commands(session)))
    
    def _build_config(self) -> types.LiveConnectConfig:
        """Build the Gemini Live connection configuration."""
        return types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            generation_config=types.GenerationConfig(
                temperature=settings.generation_temperature,
                thinking_config=types.ThinkingConfig(include_thoughts=False)
            ),
            system_instruction=types.Content(
                parts=[types.Part(text=app_state.system_instructions)]
            ),
            realtime_input_config=types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(
                    silence_duration_ms=settings.silence_duration_ms
                )
            )
        )
    
    async def _receive_audio(self, session) -> None:
        """Receive and forward audio from Gemini to the client."""
        try:
            while not self._restart_event.is_set() and not self._client_disconnected:
                turn = session.receive()
                async for response in turn:
                    if self._client_disconnected:
                        return
                    await self._process_response(response)
        except asyncio.CancelledError:
            pass
    
    async def _process_response(self, response) -> None:
        """Process a single response from Gemini."""
        if self._client_disconnected:
            return
            
        if not (response.server_content and response.server_content.model_turn):
            return
            
        if app_state.is_muted:
            return
        
        for part in response.server_content.model_turn.parts:
            if part.inline_data:
                try:
                    await self.websocket.send_bytes(part.inline_data.data)
                except Exception:
                    self._client_disconnected = True
                    return
    
    async def _send_audio(self, session) -> None:
        """Forward audio from the client to Gemini."""
        try:
            while not self._restart_event.is_set() and not self._client_disconnected:
                data = await self.websocket.receive_bytes()
                await session.send_realtime_input(
                    media=types.Blob(
                        data=data, 
                        mime_type=f"audio/pcm;rate={settings.sample_rate}"
                    )
                )
        except WebSocketDisconnect:
            self._client_disconnected = True
            raise
        except asyncio.CancelledError:
            pass
    
    async def _handle_commands(self, session) -> None:
        """Process admin commands from the command queue."""
        try:
            while not self._restart_event.is_set() and not self._client_disconnected:
                command = await self._wait_for_command()
                if command is None:
                    return
                await self._execute_command(command, session)
        except asyncio.CancelledError:
            pass
    
    async def _wait_for_command(self) -> dict | None:
        """Wait for either a command or restart signal."""
        cmd_task = asyncio.create_task(self.command_queue.get())
        restart_task = asyncio.create_task(self._restart_event.wait())
        tasks = [cmd_task, restart_task]
        
        try:
            done, _ = await asyncio.wait(
                tasks,
                return_when=asyncio.FIRST_COMPLETED
            )
            
            if restart_task in done:
                return None
            
            return cmd_task.result()
        finally:
            # Always clean up tasks, even if we're cancelled by TaskGroup
            for task in tasks:
                if not task.done():
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
    
    async def _execute_command(self, command: dict, session) -> None:
        """Execute a single admin command."""
        cmd_type = command.get("type")
        
        if cmd_type == "kill":
            await self._handle_kill_command()
        elif cmd_type == "speak":
            await self._handle_speak_command(command.get("text", ""), session)
        elif cmd_type == "mute":
            await self._handle_mute_command(command.get("muted", False))
        
        self.command_queue.task_done()
    
    async def _handle_mute_command(self, muted: bool) -> None:
        """Forward mute state to the client."""
        self._log(logging.INFO, "Admin: Mute state changed to %s", muted)
        try:
            await self.websocket.send_json({"type": "mute", "muted": muted})
        except Exception:
            self._client_disconnected = True
    
    async def _handle_kill_command(self) -> None:
        """Handle the kill command - interrupt current session immediately."""
        self._log(logging.INFO, "Admin: Kill command received")
        try:
            await self.websocket.send_json({"type": "interrupt"})
        except Exception:
            self._client_disconnected = True
        self._restart_event.set()
        # Cancel all running tasks immediately for instant termination
        for task in self._tasks:
            if not task.done():
                task.cancel()
    
    async def _handle_speak_command(self, text: str, session) -> None:
        """Handle the speak command."""
        self._log(logging.INFO, "Admin: Speak command - '%s'", text[:50])
        try:
            await self.websocket.send_json({"type": "listen"})
        except Exception:
            self._client_disconnected = True
            return
        
        prompt = f"Please repeat exactly: {text}"
        await session.send_client_content(
            turns=[types.Content(role="user", parts=[types.Part(text=prompt)])]
        )


# =============================================================================
# APPLICATION LIFECYCLE
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan context manager."""
    # Fail fast if instructions file is missing
    app_state.load_instructions_from_file(settings.instruction_file)
    logger.info("Application started")
    yield
    logger.info("Application shutting down")


# =============================================================================
# FASTAPI APPLICATION
# =============================================================================

app = FastAPI(
    title="Gemini Live Audio Backend",
    description="WebSocket proxy for Gemini Live Audio API",
    version="2.0.0",
    lifespan=lifespan
)

app.mount("/static", StaticFiles(directory=str(settings.static_dir)), name="static")


# =============================================================================
# API MODELS
# =============================================================================

class SpeakRequest(BaseModel):
    """Request model for the speak endpoint."""
    text: str = Field(..., min_length=1, max_length=1000)


class AdminResponse(BaseModel):
    """Standard response for admin endpoints."""
    status: str = "ok"
    message: str | None = None


class AdminStatusResponse(BaseModel):
    """Response model for system status."""
    status: str = "ok"
    muted: bool
    active_connections: int


# =============================================================================
# WEBSOCKET ENDPOINTS
# =============================================================================

@app.websocket("/ws/audio")
async def audio_websocket(websocket: WebSocket) -> None:
    """WebSocket endpoint for bidirectional audio streaming."""
    await websocket.accept()
    session_id = str(uuid.uuid4())
    logger.info("[%s] New connection", session_id[:8])
    
    command_queue = connection_manager.register(websocket)
    session = GeminiAudioSession(websocket, command_queue, session_id)
    
    try:
        await session.run()
    finally:
        connection_manager.unregister(websocket)
        logger.info("[%s] Session ended", session_id[:8])


# =============================================================================
# ADMIN ENDPOINTS
# =============================================================================

# Authentication removed - admin endpoints are now public
# A proper security layer will be added later


@app.post("/admin/kill", response_model=AdminResponse)
async def admin_kill() -> AdminResponse:
    """Interrupt all active sessions."""
    await connection_manager.broadcast({"type": "kill"})
    return AdminResponse(message=f"Kill sent to {connection_manager.connection_count} clients")


@app.post("/admin/speak", response_model=AdminResponse)
async def admin_speak(request: SpeakRequest) -> AdminResponse:
    """Make all connected robots speak the specified text."""
    await connection_manager.broadcast({"type": "speak", "text": request.text})
    return AdminResponse(message=f"Speak command sent to {connection_manager.connection_count} clients")


@app.post("/admin/mute", response_model=AdminStatusResponse)
async def admin_toggle_mute() -> AdminStatusResponse:
    """Toggle the global mute state."""
    app_state.is_muted = not app_state.is_muted
    # Broadcast mute state to all connected clients
    await connection_manager.broadcast({"type": "mute", "muted": app_state.is_muted})
    return AdminStatusResponse(
        muted=app_state.is_muted,
        active_connections=connection_manager.connection_count
    )


@app.get("/admin/status", response_model=AdminStatusResponse)
async def admin_status() -> AdminStatusResponse:
    """Get current system status (public endpoint, no secret required for basic status)."""
    return AdminStatusResponse(
        muted=app_state.is_muted,
        active_connections=connection_manager.connection_count
    )


# =============================================================================
# STATIC FILE ENDPOINTS
# =============================================================================

@app.get("/")
async def serve_index() -> FileResponse:
    """Serve the main application page."""
    return FileResponse("index.html")


@app.get("/admin")
async def serve_admin() -> FileResponse:
    """Serve the admin control panel."""
    return FileResponse("admin.html")


@app.get("/manifest.json")
async def serve_manifest() -> FileResponse:
    """Serve the PWA manifest file."""
    return FileResponse("manifest.json")


@app.get("/favicon.ico")
async def serve_favicon() -> FileResponse:
    """Serve the favicon using the logo image."""
    return FileResponse("static/sm.png", media_type="image/png")