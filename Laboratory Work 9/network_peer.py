import json
import socket
import threading
import time
import uuid
from pathlib import Path

class NetworkPeer:
    """Клас локального мережевого вузла: UDP-бродкаст сесій та пряма P2P TCP-передача файлу"""

    TTL_SEC = 25.0

    def __init__(self, node_name: str, folder: Path, udp_port: int, tcp_port: int) -> None:
        """Ініціалізація UDP-сокета виявлення та фонового TCP-сервера роздачі файлу"""
        self.node_id = uuid.uuid4().hex[:8]
        self.node_name = node_name
        self.folder = folder
        self.udp_port = udp_port
        self.tcp_port = tcp_port

        self._lock = threading.Lock()
        self._stop = False
        self._out_offer: dict | None = None
        self._out_file_path: Path | None = None
        self._out_expires: float = 0.0
        self._last_heartbeat: float = 0.0

        self.incoming_offer: dict | None = None
        self.incoming_expires: float = 0.0
        self.last_status_msg: str = ""

        # Блок створення неблокуючого UDP-сокета з SO_REUSEADDR для кількох вікон на одному ПК
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        self.udp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if hasattr(socket, "SO_REUSEPORT"):
            try:
                self.udp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
            except OSError:
                pass
        self.udp.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        self.udp.bind(("", udp_port))
        self.udp.setblocking(False)

        # Блок запуску фонового TCP-сервера для прямої відправки активного файлу
        self.tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.tcp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.tcp.bind(("0.0.0.0", tcp_port))
        self.tcp.listen(4)
        self.tcp.settimeout(0.5)
        threading.Thread(target=self._tcp_serve_loop, daemon=True).start()

    def _tcp_serve_loop(self) -> None:
        """Фоновий цикл обробки вхідних TCP-запитів на завантаження файлу"""
        while not self._stop:
            try:
                conn, _ = self.tcp.accept()
            except socket.timeout:
                continue
            except OSError:
                break

            with conn:
                try:
                    req_sid = conn.recv(64).decode("utf-8").strip()
                    with self._lock:
                        is_valid = (
                            self._out_offer is not None
                            and self._out_offer["session_id"] == req_sid
                            and self._out_file_path is not None
                            and self._out_file_path.is_file()
                        )
                        target_file = self._out_file_path

                    if is_valid and target_file is not None:
                        with target_file.open("rb") as file_obj:
                            while chunk := file_obj.read(65536):
                                conn.sendall(chunk)
                except OSError:
                    pass

    def _broadcast(self, payload: dict) -> None:
        """Широкомовна відправка JSON-повідомлення в підмережу та на localhost"""
        data = json.dumps(payload).encode("utf-8")
        for target in (("255.255.255.255", self.udp_port), ("127.0.0.1", self.udp_port)):
            try:
                self.udp.sendto(data, target)
            except OSError:
                pass

    def start_offer(
        self,
        file_path: Path,
        face_embedding: list[float] | None,
        auth_required: bool
    ) -> None:
        """Активація вихідної сесії передачі файлу та відправка UDP OFFER"""
        session_id = uuid.uuid4().hex[:10]
        payload = {
            "type": "OFFER",
            "session_id": session_id,
            "node_id": self.node_id,
            "node_name": self.node_name,
            "tcp_port": self.tcp_port,
            "filename": file_path.name,
            "face_embedding": face_embedding,
            "auth_required": auth_required,
        }

        now = time.monotonic()
        with self._lock:
            self._out_offer = payload
            self._out_file_path = file_path
            self._out_expires = now + self.TTL_SEC
            self._last_heartbeat = now

        self._broadcast(payload)

    def refresh_offer_ttl(self) -> None:
        """Подовження часу життя сесії на 25 секунд при перенесенні руки за межі кадру"""
        with self._lock:
            if self._out_offer is None:
                return
            self._out_expires = time.monotonic() + self.TTL_SEC
            payload = dict(self._out_offer)

        self._broadcast(payload)

    def cancel_offer(self) -> None:
        """Скасування активної сесії та розсилка UDP CANCEL"""
        with self._lock:
            sid = self._out_offer["session_id"] if self._out_offer else None
            self._out_offer = None
            self._out_file_path = None

        if sid:
            self._broadcast({
                "type": "CANCEL",
                "session_id": sid,
                "node_id": self.node_id,
            })

    def has_outgoing(self) -> bool:
        """Перевірка наявності активної вихідної сесії"""
        with self._lock:
            return self._out_offer is not None

    def poll(self) -> None:
        """Метод опитування UDP-сокета та контролю таймерів (викликається щокадру)"""
        now = time.monotonic()

        # 1. Контроль TTL вихідної сесії та повторна розсилка щосекунди
        with self._lock:
            if self._out_offer is not None:
                if now >= self._out_expires:
                    sid = self._out_offer["session_id"]
                    self._out_offer = None
                    self._out_file_path = None
                    self.last_status_msg = "Transfer expired (25s)"
                    self._broadcast({
                        "type": "CANCEL",
                        "session_id": sid,
                        "node_id": self.node_id,
                    })
                elif now - self._last_heartbeat >= 1.0:
                    self._last_heartbeat = now
                    self._broadcast(self._out_offer)

        # 2. Очищення простроченої вхідної пропозиції
        if self.incoming_offer is not None and now >= self.incoming_expires:
            self.incoming_offer = None

        # 3. Читання всіх доступних UDP-пакетів із буфера
        while True:
            try:
                raw_data, addr = self.udp.recvfrom(65535)
            except (BlockingIOError, ConnectionResetError, OSError):
                break

            try:
                msg = json.loads(raw_data.decode("utf-8"))
            except Exception:
                continue

            # Ігноруємо власні широкомовні пакети
            if msg.get("node_id") == self.node_id:
                continue

            msg_type = msg.get("type")
            if msg_type == "OFFER":
                msg["sender_ip"] = addr[0]
                self.incoming_offer = msg
                self.incoming_expires = now + self.TTL_SEC
            elif msg_type == "CANCEL":
                if self.incoming_offer and self.incoming_offer["session_id"] == msg.get("session_id"):
                    self.incoming_offer = None
            elif msg_type == "CLAIMED":
                with self._lock:
                    if self._out_offer and self._out_offer["session_id"] == msg.get("session_id"):
                        self._out_offer = None
                        self._out_file_path = None
                        peer_name = msg.get("receiver_name", "peer")
                        self.last_status_msg = f"Delivered to {peer_name}!"

    def download_incoming_file(self, offer: dict) -> Path:
        """Пряме завантаження файлу від відправника по TCP у робочу папку вузла"""
        self.folder.mkdir(parents=True, exist_ok=True)
        safe_name = Path(offer["filename"]).name
        dest_path = self.folder / safe_name

        # Блок підбору унікального імені, якщо файл уже існує
        idx = 1
        while dest_path.exists():
            dest_path = self.folder / f"{Path(safe_name).stem}_{idx}{Path(safe_name).suffix}"
            idx += 1

        # Блок скачування вмісту файлу через TCP-сокет
        with socket.create_connection((offer["sender_ip"], int(offer["tcp_port"])), timeout=10.0) as sock:
            sock.sendall((offer["session_id"] + "\n").encode("utf-8"))
            with dest_path.open("wb") as file_obj:
                while chunk := sock.recv(65536):
                    file_obj.write(chunk)

        # Повідомляємо відправника про успішне отримання
        self._broadcast({
            "type": "CLAIMED",
            "session_id": offer["session_id"],
            "node_id": self.node_id,
            "receiver_name": self.node_name,
        })
        self.incoming_offer = None
        return dest_path

    def close(self) -> None:
        """Коректне завершення роботи сокетів"""
        self.cancel_offer()
        self._stop = True
        self.udp.close()
        self.tcp.close()