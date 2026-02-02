import os
import socket
import struct
import threading
import pickle
import logging
from typing import Any, Dict, Optional, Tuple
from multiprocessing import AuthenticationError, Process, util


logger = logging.getLogger(__name__)


def get_peer_credentials(sock: socket.socket) -> Tuple[int, int, int]:
    SO_PEERCRED = 17
    creds = sock.getsockopt(socket.SOL_SOCKET, SO_PEERCRED, 12)
    pid, uid, gid = struct.unpack('III', creds)
    return pid, uid, gid


class PeercredListener:
    def __init__(self, address: str, allowed_uids: Optional[set] = None):
        self.address = address
        self.allowed_uids = allowed_uids
        self._socket = None
        self._closed = False

    def start(self):
        self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            os.unlink(self.address)
        except FileNotFoundError:
            pass
        self._socket.bind(self.address)
        self._socket.listen(5)
        logger.info(f"PeercredListener started on {self.address}")

    def accept(self):
        conn, addr = self._socket.accept()
        try:
            pid, uid, gid = get_peer_credentials(conn)
            logger.debug(f"Connection from PID={pid}, UID={uid}, GID={gid}")
            if self.allowed_uids is not None and uid not in self.allowed_uids:
                logger.warning(f"Rejecting connection from UID {uid}")
                conn.close()
                raise AuthenticationError(f"UID {uid} not authorized")
            return PeercredConnection(conn), (pid, uid, gid)
        except Exception as e:
            conn.close()
            raise

    def close(self):
        if not self._closed:
            self._closed = True
            if self._socket:
                self._socket.close()
            try:
                os.unlink(self.address)
            except FileNotFoundError:
                pass


class PeercredConnection:
    def __init__(self, sock: socket.socket):
        self._socket = sock
        self._lock = threading.Lock()

    def send(self, obj):
        data = pickle.dumps(obj)
        size = len(data)
        size_bytes = struct.pack('!I', size)
        self._socket.sendall(size_bytes + data)

    def recv(self):
        size_bytes = self._recvall(4)
        if not size_bytes:
            raise EOFError()
        size = struct.unpack('!I', size_bytes)[0]
        data = self._recvall(size)
        return pickle.loads(data)

    def _recvall(self, n: int) -> bytes:
        data = b''
        while len(data) < n:
            chunk = self._socket.recv(n - len(data))
            if not chunk:
                raise EOFError()
            data += chunk
        return data

    def close(self):
        self._socket.close()


class PeercredSharedDict:
    def __init__(self, *args, **kwargs):
        self._dict = dict(*args, **kwargs)
        self._lock = threading.Lock()

    def __getitem__(self, key):
        with self._lock:
            return self._dict[key]

    def __setitem__(self, key, value):
        with self._lock:
            self._dict[key] = value

    def __delitem__(self, key):
        with self._lock:
            del self._dict[key]

    def __contains__(self, key):
        with self._lock:
            return key in self._dict

    def __len__(self):
        with self._lock:
            return len(self._dict)

    def get(self, key, default=None):
        with self._lock:
            return self._dict.get(key, default)

    def keys(self):
        with self._lock:
            return list(self._dict.keys())

    def values(self):
        with self._lock:
            return list(self._dict.values())

    def items(self):
        with self._lock:
            return list(self._dict.items())

    def update(self, *args, **kwargs):
        with self._lock:
            self._dict.update(*args, **kwargs)

    def pop(self, key, *args):
        with self._lock:
            return self._dict.pop(key, *args)

    def clear(self):
        with self._lock:
            self._dict.clear()

    def __repr__(self):
        with self._lock:
            return repr(self._dict)


class PeercredDictProxy:
    def __init__(self, address: str, dict_id: str):
        self.address = address
        self.dict_id = dict_id

    def _send_request(self, method: str, *args, **kwargs):
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.connect(self.address)
        conn = PeercredConnection(sock)
        try:
            request = {
                'dict_id': self.dict_id,
                'method': method,
                'args': args,
                'kwargs': kwargs
            }
            conn.send(request)
            return conn.recv()
        finally:
            conn.close()

    def __getitem__(self, key):
        result = self._send_request('__getitem__', key)
        if isinstance(result, Exception):
            raise result
        return result

    def __setitem__(self, key, value):
        result = self._send_request('__setitem__', key, value)
        if isinstance(result, Exception):
            raise result

    def __delitem__(self, key):
        result = self._send_request('__delitem__', key)
        if isinstance(result, Exception):
            raise result

    def __contains__(self, key):
        return self._send_request('__contains__', key)

    def __len__(self):
        return self._send_request('__len__')

    def get(self, key, default=None):
        return self._send_request('get', key, default)

    def keys(self):
        return self._send_request('keys')

    def values(self):
        return self._send_request('values')

    def items(self):
        return self._send_request('items')

    def update(self, *args, **kwargs):
        self._send_request('update', *args, **kwargs)

    def pop(self, key, *args):
        result = self._send_request('pop', key, *args)
        if isinstance(result, Exception):
            raise result
        return result

    def clear(self):
        self._send_request('clear')

    def __repr__(self):
        return f"PeercredDictProxy({self._send_request('__repr__')})"


class PeercredServer:
    def __init__(self, address: str, allowed_uids: Optional[set]):
        self.address = address
        self.allowed_uids = allowed_uids
        self.registry: Dict[str, PeercredSharedDict] = {}
        self._listener = None
        self._running = False
        self._lock = threading.Lock()

    def serve_forever(self):
        self._listener = PeercredListener(self.address, self.allowed_uids)
        self._listener.start()
        self._running = True
        logger.info(f"PeercredServer serving at {self.address}")

        while self._running:
            try:
                conn, (pid, uid, gid) = self._listener.accept()
                handler = threading.Thread(
                    target=self._handle_client,
                    args=(conn, pid, uid, gid)
                )
                handler.daemon = True
                handler.start()
            except Exception as e:
                if self._running:
                    logger.error(f"Error accepting connection: {e}")

    def _handle_client(self, conn: PeercredConnection, pid: int, uid: int, gid: int):
        logger.debug(f"Handling client PID={pid}, UID={uid}")

        while True:
            try:
                request = conn.recv()
                if request is None:
                    break

                action = request.get('action')
                if action == 'create_dict':
                    dict_id = request.get('dict_id')
                    args = request.get('args', ())
                    kwargs = request.get('kwargs', {})
                    with self._lock:
                        self.registry[dict_id] = PeercredSharedDict(*args, **kwargs)
                    conn.send(None)
                    continue

                dict_id = request.get('dict_id')
                method = request.get('method')
                args = request.get('args', ())
                kwargs = request.get('kwargs', {})

                with self._lock:
                    shared_dict = self.registry.get(dict_id)

                if shared_dict is None:
                    conn.send(KeyError(f"Dictionary {dict_id} not found"))
                    continue

                try:
                    if method == '__getitem__':
                        result = shared_dict[args[0]]
                    elif method == '__setitem__':
                        shared_dict[args[0]] = args[1]
                        result = None
                    elif method == '__delitem__':
                        del shared_dict[args[0]]
                        result = None
                    elif method == '__contains__':
                        result = args[0] in shared_dict
                    elif method == '__len__':
                        result = len(shared_dict)
                    elif method == '__repr__':
                        result = repr(shared_dict)
                    else:
                        func = getattr(shared_dict, method)
                        result = func(*args, **kwargs)

                    conn.send(result)

                except Exception as e:
                    conn.send(e)

            except EOFError:
                break
            except Exception as e:
                logger.error(f"Error handling client request: {e}")
                break

        conn.close()
        logger.debug(f"Client PID={pid} disconnected")

    def shutdown(self):
        self._running = False
        if self._listener:
            self._listener.close()


def _run_server_process(address: str, allowed_uids: Optional[set]):
    server = PeercredServer(address, allowed_uids)
    server.serve_forever()


class PeercredManager:
    def __init__(self, address: Optional[str] = None,
                 allowed_uids: Optional[list] = None):
        if address is None:
            import tempfile
            address = os.path.join(tempfile.gettempdir(),
                                   f"peercred_manager_{os.getpid()}.sock")
            self._is_client = False
        else:
            self._is_client = self._check_server_exists(address)

        self.address = address
        self.allowed_uids = set(allowed_uids) if allowed_uids else None
        self._process = None
        self._dict_counter = 0
        self._lock = threading.Lock()

    def _check_server_exists(self, address: str) -> bool:
        if not os.path.exists(address):
            return False
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(0.1)
            sock.connect(address)
            sock.close()
            return True
        except (socket.error, OSError):
            return False

    def start(self):
        if self._is_client:
            raise RuntimeError("Client mode manager cannot be started")
        self._process = Process(
            target=_run_server_process,
            args=(self.address, self.allowed_uids)
        )
        self._process.start()
        import time
        time.sleep(0.2)
        logger.info(f"PeercredManager started at {self.address}")

        self.shutdown = util.Finalize(
            self, PeercredManager._finalize_manager,
            args=(self._process, self.address),
            exitpriority=0
        )

    @staticmethod
    def _finalize_manager(process, address):
        if process.is_alive():
            logger.info('Sending shutdown to manager')
            try:
                process.terminate()
                process.join(timeout=5)
                if process.is_alive():
                    process.kill()
                    process.join()
            except Exception:
                pass
        if os.path.exists(address):
            try:
                os.unlink(address)
            except FileNotFoundError:
                pass

    def shutdown(self):
        if self._is_client:
            return
        if self._process:
            self._process.terminate()
            self._process.join(timeout=5)
            if self._process.is_alive():
                self._process.kill()
            self._process = None
        if os.path.exists(self.address):
            try:
                os.unlink(self.address)
            except FileNotFoundError:
                pass

    def __enter__(self):
        if not self._is_client:
            self.start()
        return self

    def __exit__(self, *args):
        self.shutdown()

    def dict(self, *args, **kwargs) -> PeercredDictProxy:
        import uuid
        dict_id = f"dict_{os.getpid()}_{uuid.uuid4().hex[:8]}"

        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.connect(self.address)
        conn = PeercredConnection(sock)
        conn.send({'action': 'create_dict', 'dict_id': dict_id, 'args': args, 'kwargs': kwargs})
        response = conn.recv()
        conn.close()

        if isinstance(response, Exception):
            raise response

        return PeercredDictProxy(self.address, dict_id)


def Manager(address: Optional[str] = None, allowed_uids: Optional[list] = None) -> PeercredManager:
    m = PeercredManager(address=address, allowed_uids=allowed_uids)
    m.start()
    return m
