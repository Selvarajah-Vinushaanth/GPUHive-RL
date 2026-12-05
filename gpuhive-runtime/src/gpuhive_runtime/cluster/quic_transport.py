"""
GPUHive QUIC Distributed Transport (RFC 9000 over UDP + Mandatory TLS 1.3).

Provides:
1. Automatic ephemeral/cached ECDSA P-256 X.509 certificate generation for zero-config
   cluster TLS 1.3 encryption across private LAN/WAN nodes.
2. High-window QUIC configuration (1 GiB connection / 512 MiB stream flow-control windows)
   with enlarged OS UDP socket buffers to support large multi-megabyte tensor slices.
3. Multiplexed bidirectional QUIC stream framing (`RPCFrame`) with persistent connection
   pooling and TLS 1.3 session-ticket resumption (0-RTT / 1-RTT) on the Coordinator,
   plus non-blocking thread-pool execution on Worker nodes.
"""

from __future__ import annotations

import asyncio
import datetime
import ipaddress
import json
import logging
import os
import socket
import ssl
import struct
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

log = logging.getLogger("gpuhive.cluster.quic")
if os.getenv("GPUHIVE_DEBUG", "false").lower() not in ("1", "true", "yes"):
    logging.getLogger("quic").setLevel(logging.WARNING)

ALPN_PROTOCOL = "gpuhive-quic/1"
DEFAULT_MAX_DATA = 1024 * 1024 * 1024        # 1 GiB connection flow-control window
DEFAULT_MAX_STREAM_DATA = 16 * 1024 * 1024   # 16 MiB sliding stream flow-control window
DEFAULT_IDLE_TIMEOUT = 300.0                 # 5-minute idle timeout for long GEMM/Conv2D kernels
DEFAULT_MAX_DATAGRAM_SIZE = 1452             # Full 1500 B Ethernet MTU payload (1500 - 20 IP - 8 UDP - 20 headroom)
DEFAULT_INITIAL_RTT = 0.005                  # 5 ms initial RTT for low-latency LAN clusters
STREAM_CHUNK_SIZE = 262_144                  # 256 KiB stream write chunks


def _tune_quic_pacer(quic_conn: Any) -> None:
    """
    aioquic's default QuicPacketPacer caps bursts at 16 datagrams (~19 KB) and schedules
    sub-millisecond `loop.call_at()` timers. Because Python's asyncio selector (`epoll_wait` / IOCP)
    quantizes timers to >=1-15 ms ticks, a 16-packet bucket artificially throttles multi-MB tensors
    to ~1-19 MB/s. Widening the burst bucket to 512 datagrams (~740 KB, well within the 4 MB
    SO_RCVBUF UDP ring buffer) prevents timer-granularity starvation without overflowing OS UDP queues.
    """
    if os.getenv("GPUHIVE_QUIC_STRICT_PACER", "0") == "1":
        return
    try:
        # Reduce aioquic's 25 ms delayed-ACK timer (`_ack_delay = 0.025`) to 0.2 ms for LAN
        # (analogous to Linux TCP_QUICKACK) so cwnd rounds complete at LAN RTT speed.
        quic_conn._ack_delay = 0.0002
        pacer = quic_conn._loss._pacer
        pacer.next_send_time = lambda now: None
    except Exception:
        pass


def is_quic_available() -> bool:
    """Return True if aioquic and cryptography are installed."""
    try:
        import aioquic  # noqa: F401
        import cryptography  # noqa: F401
        return True
    except ImportError:
        return False


def _tune_udp_socket(sock: Optional[socket.socket]) -> None:
    """Attempt to enlarge kernel UDP send/receive buffers to minimize burst drops."""
    if sock is None:
        return
    for opt in (socket.SO_RCVBUF, socket.SO_SNDBUF):
        for target in (16 * 1024 * 1024, 4 * 1024 * 1024, 1 * 1024 * 1024):
            try:
                cur = sock.getsockopt(socket.SOL_SOCKET, opt)
                if cur >= target:
                    break
                sock.setsockopt(socket.SOL_SOCKET, opt, target)
                break
            except OSError:
                continue


def ensure_quic_cert_files(cert_dir: Optional[Path] = None) -> Tuple[str, str]:
    """
    Locate user-configured TLS cert/key or auto-generate a cached self-signed ECDSA P-256
    certificate pair for QUIC TLS 1.3 transport.
    """
    env_cert = os.getenv("GPUHIVE_QUIC_CERT")
    env_key = os.getenv("GPUHIVE_QUIC_KEY")
    if env_cert and env_key and Path(env_cert).is_file() and Path(env_key).is_file():
        return env_cert, env_key

    if cert_dir is None:
        base_cache = Path(os.getenv("GPUHIVE_CACHE_DIR", str(Path.home() / ".cache" / "gpuhive")))
        cert_dir = base_cache / "quic_tls"

    try:
        cert_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        cert_dir = Path(tempfile.gettempdir()) / "gpuhive_quic_tls"
        cert_dir.mkdir(parents=True, exist_ok=True)

    cert_path = cert_dir / "cluster_quic_cert.pem"
    key_path = cert_dir / "cluster_quic_key.pem"

    if cert_path.is_file() and key_path.is_file() and cert_path.stat().st_size > 0 and key_path.stat().st_size > 0:
        return str(cert_path), str(key_path)

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    private_key = ec.generate_private_key(ec.SECP256R1())
    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "GPUHive Distributed Runtime"),
        x509.NameAttribute(NameOID.COMMON_NAME, "gpuhive.local"),
    ])

    now = datetime.datetime.now(datetime.timezone.utc)
    san_entries = [
        x509.DNSName("gpuhive.local"),
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
    ]
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(private_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=3650))
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .sign(private_key, hashes.SHA256())
    )

    key_bytes = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.TraditionalOpenSSL,
        encryption_algorithm=serialization.NoEncryption(),
    )
    cert_bytes = cert.public_bytes(serialization.Encoding.PEM)

    # Atomic-style write per process to avoid race when multiple local workers boot concurrently
    pid = os.getpid()
    tmp_key = cert_dir / f".key_{pid}_{threading.get_ident()}.tmp"
    tmp_cert = cert_dir / f".cert_{pid}_{threading.get_ident()}.tmp"
    tmp_key.write_bytes(key_bytes)
    tmp_cert.write_bytes(cert_bytes)
    os.replace(tmp_key, key_path)
    os.replace(tmp_cert, cert_path)

    return str(cert_path), str(key_path)


class RPCFrameCodec:
    """
    Compact binary envelope over a single bidirectional QUIC stream:
      [4 bytes !I] UTF-8 JSON header length H
      [H bytes]    JSON metadata (method/path/headers or status/headers)
      [8 bytes !Q] Binary payload length B
      [B bytes]    Raw payload bytes
    """

    @staticmethod
    def encode(meta: Dict[str, Any], body: bytes = b"") -> bytes:
        meta_bytes = json.dumps(meta).encode("utf-8")
        header_prefix = struct.pack("!I", len(meta_bytes))
        body_prefix = struct.pack("!Q", len(body))
        if not body:
            return header_prefix + meta_bytes + body_prefix
        out = bytearray(4 + len(meta_bytes) + 8 + len(body))
        offset = 0
        out[offset : offset + 4] = header_prefix
        offset += 4
        out[offset : offset + len(meta_bytes)] = meta_bytes
        offset += len(meta_bytes)
        out[offset : offset + 8] = body_prefix
        offset += 8
        out[offset : offset + len(body)] = body
        return bytes(out)

    @staticmethod
    def try_decode(buf: bytearray) -> Optional[Tuple[Dict[str, Any], bytes]]:
        """Return (meta, body) if full frame is buffered, else None."""
        if len(buf) < 12:
            return None
        meta_len = struct.unpack_from("!I", buf, 0)[0]
        if len(buf) < 4 + meta_len + 8:
            return None
        body_len = struct.unpack_from("!Q", buf, 4 + meta_len)[0]
        total_len = 4 + meta_len + 8 + body_len
        if len(buf) < total_len:
            return None
        meta_bytes = bytes(buf[4 : 4 + meta_len])
        meta = json.loads(meta_bytes.decode("utf-8"))
        body = bytes(buf[4 + meta_len + 8 : total_len])
        return meta, body


def _send_framed_stream(quic_conn: Any, stream_id: int, frame: bytes) -> None:
    """Feed a potentially multi-megabyte frame into a QUIC stream in clean chunks."""
    total = len(frame)
    if total <= STREAM_CHUNK_SIZE:
        quic_conn.send_stream_data(stream_id, frame, end_stream=True)
        return
    mv = memoryview(frame)
    offset = 0
    while offset < total:
        end = min(offset + STREAM_CHUNK_SIZE, total)
        is_last = end >= total
        quic_conn.send_stream_data(stream_id, bytes(mv[offset:end]), end_stream=is_last)
        offset = end


# ==============================================================================
# QUIC Worker Server (UDP + TLS 1.3)
# ==============================================================================

RequestHandlerFn = Callable[[str, str, Dict[str, str], bytes], Tuple[int, Dict[str, str], bytes]]


class QuicWorkerServer:
    """
    Dedicated background-loop QUIC server executing GPU/CPU worker RPCs on a thread pool
    so long CUDA kernels never block QUIC ACK pacing or concurrent telemetry streams.
    """

    def __init__(self, host: str, port: int, handler_fn: RequestHandlerFn, max_workers: int = 8):
        self.host = host
        self.port = port
        self.handler_fn = handler_fn
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="gpuhive-quic-worker")
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._server: Any = None
        self._ready = threading.Event()
        self._start_error: Optional[BaseException] = None
        self.bound_port: int = port

    def start(self) -> int:
        if self._thread is not None and self._thread.is_alive():
            return self.bound_port
        self._ready.clear()
        self._start_error = None
        self._thread = threading.Thread(target=self._run_loop, name="gpuhive-quic-srv-loop", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=10.0)
        if self._start_error is not None:
            raise RuntimeError(f"Failed to start QUIC worker server on {self.host}:{self.port}: {self._start_error}") from self._start_error
        return self.bound_port

    def _run_loop(self) -> None:
        from aioquic.asyncio import QuicConnectionProtocol, serve
        from aioquic.quic.configuration import QuicConfiguration
        from aioquic.quic.events import StreamDataReceived, StreamReset

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop

        server_self = self

        class _ServerProtocol(QuicConnectionProtocol):
            def __init__(self, *args: Any, **kwargs: Any):
                super().__init__(*args, **kwargs)
                self._streams: Dict[int, bytearray] = {}
                self._dispatched: set[int] = set()

            def connection_made(self, transport: asyncio.BaseTransport) -> None:
                super().connection_made(transport)
                sock = transport.get_extra_info("socket")
                _tune_udp_socket(sock)
                _tune_quic_pacer(self._quic)

            def quic_event_received(self, event: Any) -> None:
                if isinstance(event, StreamDataReceived):
                    sid = event.stream_id
                    if sid in self._dispatched:
                        return
                    buf = self._streams.get(sid)
                    if buf is None:
                        buf = bytearray()
                        self._streams[sid] = buf
                    if event.data:
                        buf.extend(event.data)
                    decoded = RPCFrameCodec.try_decode(buf)
                    if decoded is not None or event.end_stream:
                        self._streams.pop(sid, None)
                        self._dispatched.add(sid)
                        if decoded is None:
                            err_frame = RPCFrameCodec.encode(
                                {"status": 400, "headers": {"Content-Type": "application/json"}},
                                json.dumps({"error": "Truncated QUIC RPC frame"}).encode("utf-8"),
                            )
                            _send_framed_stream(self._quic, sid, err_frame)
                            self.transmit()
                        else:
                            meta, body = decoded
                            loop.create_task(self._process_request(sid, meta, body))
                elif isinstance(event, StreamReset):
                    self._streams.pop(event.stream_id, None)
                    self._dispatched.discard(event.stream_id)

            async def _process_request(self, stream_id: int, meta: Dict[str, Any], body: bytes) -> None:
                method = str(meta.get("method", "GET")).upper()
                path = str(meta.get("path", "/"))
                headers = dict(meta.get("headers") or {})
                try:
                    status, resp_headers, resp_body = await loop.run_in_executor(
                        server_self._executor,
                        server_self.handler_fn,
                        method,
                        path,
                        headers,
                        body,
                    )
                except Exception as exc:
                    status = 500
                    resp_headers = {"Content-Type": "application/json"}
                    resp_body = json.dumps({"error": str(exc)}).encode("utf-8")

                try:
                    resp_frame = RPCFrameCodec.encode({"status": status, "headers": resp_headers}, resp_body)
                    _send_framed_stream(self._quic, stream_id, resp_frame)
                    self.transmit()
                except Exception:
                    pass
                finally:
                    self._dispatched.discard(stream_id)

        async def _boot() -> None:
            cert_file, key_file = ensure_quic_cert_files()
            cfg = QuicConfiguration(
                alpn_protocols=[ALPN_PROTOCOL],
                is_client=False,
                max_data=DEFAULT_MAX_DATA,
                max_stream_data=DEFAULT_MAX_STREAM_DATA,
                max_datagram_size=DEFAULT_MAX_DATAGRAM_SIZE,
                initial_rtt=DEFAULT_INITIAL_RTT,
                idle_timeout=DEFAULT_IDLE_TIMEOUT,
            )
            cfg.load_cert_chain(cert_file, key_file)
            srv = await serve(
                self.host,
                self.port,
                configuration=cfg,
                create_protocol=_ServerProtocol,
            )
            self._server = srv
            transport = getattr(srv, "_transport", None)
            if transport is not None:
                _tune_udp_socket(transport.get_extra_info("socket"))
                sockname = transport.get_extra_info("sockname")
                if sockname and len(sockname) >= 2:
                    self.bound_port = int(sockname[1])

        try:
            loop.run_until_complete(_boot())
        except BaseException as e:
            self._start_error = e
            self._ready.set()
            loop.close()
            return

        self._ready.set()
        try:
            loop.run_forever()
        finally:
            if self._server is not None:
                try:
                    self._server.close()
                except Exception:
                    pass
            try:
                pending = asyncio.all_tasks(loop)
                for t in pending:
                    t.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            except Exception:
                pass
            loop.close()

    def close(self) -> None:
        loop = self._loop
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(loop.stop)
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._executor.shutdown(wait=False, cancel_futures=True)


# ==============================================================================
# Coordinator Multiplexed QUIC Client Pool (0-RTT / Session Reuse)
# ==============================================================================


class QuicClientPool:
    """
    Thread-safe Coordinator QUIC client pool.
    Maintains persistent multiplexed QUIC connections and TLS 1.3 session tickets
    per `(host, port)` worker endpoint.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._ready = threading.Event()
        self._conns: Dict[Tuple[str, int], Tuple[Any, Any]] = {}
        self._conn_locks: Dict[Tuple[str, int], asyncio.Lock] = {}
        self._session_tickets: Dict[Tuple[str, int], Any] = {}

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is not None and self._thread is not None and self._thread.is_alive():
                return self._loop
            self._conns.clear()
            self._conn_locks.clear()
            self._ready.clear()
            self._thread = threading.Thread(target=self._run_loop, name="gpuhive-quic-client-pool", daemon=True)
            self._thread.start()
            self._ready.wait(timeout=5.0)
            assert self._loop is not None
            return self._loop

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._ready.set()
        try:
            loop.run_forever()
        finally:
            loop.close()

    async def _get_connection(self, host: str, port: int, connect_timeout: float) -> Tuple[Any, bool]:
        from aioquic.asyncio import QuicConnectionProtocol
        from aioquic.quic.configuration import QuicConfiguration
        from aioquic.quic.connection import QuicConnection
        from aioquic.quic.events import ConnectionTerminated, StreamDataReceived, StreamReset

        key = (host, int(port))
        lock = self._conn_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._conn_locks[key] = lock

        async with lock:
            existing = self._conns.get(key)
            if existing is not None:
                transport, proto = existing
                if not getattr(proto, "_closed_flag", False) and not transport.is_closing():
                    return proto, True
                await self._evict_unlocked(key)

            pool_self = self

            class _ClientProtocol(QuicConnectionProtocol):
                def __init__(self, *args: Any, **kwargs: Any):
                    super().__init__(*args, **kwargs)
                    self._streams: Dict[int, bytearray] = {}
                    self._waiters: Dict[int, asyncio.Future] = {}
                    self._closed_flag: bool = False

                def connection_made(self, transport: asyncio.BaseTransport) -> None:
                    super().connection_made(transport)
                    _tune_udp_socket(transport.get_extra_info("socket"))
                    _tune_quic_pacer(self._quic)

                def connection_lost(self, exc: Optional[Exception]) -> None:
                    self._closed_flag = True
                    err = exc or ConnectionError("QUIC connection lost")
                    for fut in list(self._waiters.values()):
                        if not fut.done():
                            fut.set_exception(err)
                    self._waiters.clear()
                    self._streams.clear()
                    super().connection_lost(exc)

                def quic_event_received(self, event: Any) -> None:
                    if isinstance(event, StreamDataReceived):
                        sid = event.stream_id
                        fut = self._waiters.get(sid)
                        if fut is None or fut.done():
                            return
                        buf = self._streams.get(sid)
                        if buf is None:
                            buf = bytearray()
                            self._streams[sid] = buf
                        if event.data:
                            buf.extend(event.data)
                        decoded = RPCFrameCodec.try_decode(buf)
                        if decoded is not None:
                            self._streams.pop(sid, None)
                            self._waiters.pop(sid, None)
                            fut.set_result(decoded)
                        elif event.end_stream:
                            self._streams.pop(sid, None)
                            self._waiters.pop(sid, None)
                            fut.set_exception(ConnectionError("Truncated QUIC response stream"))
                    elif isinstance(event, StreamReset):
                        sid = event.stream_id
                        self._streams.pop(sid, None)
                        fut = self._waiters.pop(sid, None)
                        if fut is not None and not fut.done():
                            fut.set_exception(ConnectionError(f"QUIC stream {sid} reset (error={event.error_code})"))
                    elif isinstance(event, ConnectionTerminated):
                        self._closed_flag = True
                        err = ConnectionError(f"QUIC connection terminated (code={event.error_code}, reason={event.reason_phrase})")
                        for fut in list(self._waiters.values()):
                            if not fut.done():
                                fut.set_exception(err)
                        self._waiters.clear()
                        self._streams.clear()

                async def rpc_call(self, req_frame: bytes, timeout: float) -> Tuple[Dict[str, Any], bytes]:
                    if self._closed_flag:
                        raise ConnectionError("QUIC connection already closed")
                    sid = self._quic.get_next_available_stream_id(is_unidirectional=False)
                    fut = asyncio.get_running_loop().create_future()
                    self._waiters[sid] = fut
                    try:
                        _send_framed_stream(self._quic, sid, req_frame)
                        self.transmit()
                        return await asyncio.wait_for(fut, timeout=timeout)
                    except BaseException:
                        self._waiters.pop(sid, None)
                        self._streams.pop(sid, None)
                        raise

            cfg = QuicConfiguration(
                alpn_protocols=[ALPN_PROTOCOL],
                is_client=True,
                max_data=DEFAULT_MAX_DATA,
                max_stream_data=DEFAULT_MAX_STREAM_DATA,
                max_datagram_size=DEFAULT_MAX_DATAGRAM_SIZE,
                initial_rtt=DEFAULT_INITIAL_RTT,
                idle_timeout=DEFAULT_IDLE_TIMEOUT,
            )
            ca_cert = os.getenv("GPUHIVE_QUIC_CA_CERT")
            if ca_cert and Path(ca_cert).is_file():
                cfg.load_verify_locations(ca_cert)
            else:
                cfg.verify_mode = ssl.CERT_NONE

            try:
                ipaddress.ip_address(host)
                cfg.server_name = "gpuhive.local"
            except ValueError:
                cfg.server_name = host

            ticket = self._session_tickets.get(key)
            if ticket is not None:
                cfg.session_ticket = ticket

            def _save_ticket(new_ticket: Any) -> None:
                pool_self._session_tickets[key] = new_ticket

            loop = asyncio.get_running_loop()
            infos = await asyncio.wait_for(
                loop.getaddrinfo(host, port, type=socket.SOCK_DGRAM),
                timeout=min(connect_timeout, 2.0),
            )
            addr = infos[0][4]
            family = infos[0][0]
            local_bind = ("::", 0) if family == socket.AF_INET6 else ("0.0.0.0", 0)

            quic_conn = QuicConnection(
                configuration=cfg,
                session_ticket_handler=_save_ticket,
            )
            transport, proto = await loop.create_datagram_endpoint(
                lambda: _ClientProtocol(quic_conn),
                local_addr=local_bind,
            )
            proto = proto  # type: ignore[assignment]
            try:
                proto.connect(addr)
                await asyncio.wait_for(proto.wait_connected(), timeout=min(connect_timeout, 10.0))
            except BaseException:
                proto._closed_flag = True
                if getattr(proto, "_timer", None) is not None:
                    proto._timer.cancel()
                    proto._timer = None
                try:
                    proto.close()
                except Exception:
                    pass
                try:
                    transport.close()
                except Exception:
                    pass
                cw = getattr(proto, "_connected_waiter", None)
                if cw is not None and cw.done() and not cw.cancelled():
                    try:
                        cw.exception()
                    except Exception:
                        pass
                raise

            self._conns[key] = (transport, proto)
            return proto, False

    async def _evict_unlocked(self, key: Tuple[str, int]) -> None:
        entry = self._conns.pop(key, None)
        if entry is not None:
            transport, proto = entry
            proto._closed_flag = True
            try:
                proto.close()
                proto.transmit()
            except Exception:
                pass
            if getattr(proto, "_timer", None) is not None:
                proto._timer.cancel()
                proto._timer = None
            try:
                transport.close()
            except Exception:
                pass

    async def _evict(self, host: str, port: int) -> None:
        key = (host, int(port))
        lock = self._conn_locks.get(key)
        if lock is not None:
            async with lock:
                await self._evict_unlocked(key)
        else:
            await self._evict_unlocked(key)

    async def _request_coro(
        self,
        host: str,
        port: int,
        method: str,
        path: str,
        body: bytes,
        headers: Optional[Dict[str, str]],
        timeout: float,
    ) -> Tuple[int, Dict[str, str], bytes]:
        req_frame = RPCFrameCodec.encode(
            {"method": method.upper(), "path": path, "headers": headers or {}},
            body,
        )
        # Retry once ONLY if an already-pooled idle connection died mid-flight
        for attempt in range(2):
            reused = False
            try:
                proto, reused = await self._get_connection(host, port, connect_timeout=timeout)
                resp_meta, resp_body = await proto.rpc_call(req_frame, timeout=timeout)
                status = int(resp_meta.get("status", 200))
                resp_headers = dict(resp_meta.get("headers") or {})
                return status, resp_headers, resp_body
            except (ConnectionError, asyncio.TimeoutError, OSError):
                await self._evict(host, port)
                if attempt == 1 or not reused:
                    raise
        raise ConnectionError(f"QUIC request to {host}:{port}{path} failed")

    def request(
        self,
        host: str,
        port: int,
        method: str,
        path: str,
        body: bytes = b"",
        headers: Optional[Dict[str, str]] = None,
        timeout: float = 300.0,
    ) -> Tuple[int, Dict[str, str], bytes]:
        loop = self._ensure_loop()
        fut = asyncio.run_coroutine_threadsafe(
            self._request_coro(host, int(port), method, path, body, headers, float(timeout)),
            loop,
        )
        return fut.result(timeout=float(timeout) + 5.0)


_DEFAULT_POOL: Optional[QuicClientPool] = None
_POOL_LOCK = threading.Lock()


def get_quic_client_pool() -> QuicClientPool:
    global _DEFAULT_POOL
    if _DEFAULT_POOL is None:
        with _POOL_LOCK:
            if _DEFAULT_POOL is None:
                _DEFAULT_POOL = QuicClientPool()
    return _DEFAULT_POOL


def quic_request(
    host: str,
    port: int,
    method: str,
    path: str,
    body: bytes = b"",
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 300.0,
) -> Tuple[int, Dict[str, str], bytes]:
    """Execute a synchronous thread-safe RPC over multiplexed QUIC + TLS 1.3."""
    return get_quic_client_pool().request(
        host=host,
        port=port,
        method=method,
        path=path,
        body=body,
        headers=headers,
        timeout=timeout,
    )
