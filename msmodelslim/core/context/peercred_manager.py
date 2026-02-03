import os
import socket
import struct
import tempfile
import threading
import time
import uuid
import pickle
import logging
from typing import Any, Dict, Optional, Set, Tuple
from multiprocessing import AuthenticationError, Process, util


logger = logging.getLogger(__name__)

# Global registry for container types: name -> class
_container_registry: Dict[str, type] = {}


def _ensure_factory_methods():
    if 'PeercredManager' not in globals():
        return
    PeercredManager = globals()['PeercredManager']
    for name in _container_registry:
        if not hasattr(PeercredManager, name):
            def make_factory(n):
                def factory(self, *args, **kwargs):
                    return self._create_object(n, *args, **kwargs)
                factory.__name__ = n
                return factory
            setattr(PeercredManager, name, make_factory(name))


def register_container(name: str):
    def decorator(cls: type) -> type:
        _container_registry[name] = cls
        _ensure_factory_methods()
        return cls
    return decorator


# Protocol constants
MAX_MESSAGE_SIZE = 4 * 1024 * 1024 * 1024  # 4GB max to prevent DoS
PEERCRED_STRUCT_SIZE = 12  # sizeof(struct ucred) on Linux: pid_t + uid_t + gid_t
SIZE_HEADER_BYTES = 4  # uint32 for message size prefix
SOCKET_BACKLOG = 5  # Unix socket listen backlog
SERVER_STARTUP_DELAY = 0.2  # Seconds to wait for server process startup
SERVER_SOCKET_WAIT_TIMEOUT = 10.0  # Max seconds to wait for socket file to appear
CONNECTION_TIMEOUT = 30.0  # Socket timeout for blocking operations


def get_peer_credentials(sock: socket.socket) -> Tuple[int, int, int]:
    """Extract peer process credentials from Unix socket using SO_PEERCRED.
    
    Requires Linux and appropriate permissions. Returns (pid, uid, gid).
    """
    creds = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, PEERCRED_STRUCT_SIZE)
    pid, uid, gid = struct.unpack('III', creds)
    return pid, uid, gid


class PeercredListener:
    """Unix socket listener that authenticates clients via SO_PEERCRED."""
    
    def __init__(self, address: str, allowed_uids: Optional[Set] = None):
        self.address = address
        self.allowed_uids = allowed_uids if allowed_uids is not None else {os.getuid()}
        self._socket = None
        self._closed = False

    def start(self):
        self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            os.unlink(self.address)
        except FileNotFoundError:
            pass
        old_umask = os.umask(0o177)
        try:
            self._socket.bind(self.address)
        finally:
            os.umask(old_umask)
        self._socket.listen(SOCKET_BACKLOG)
        logger.info(f"PeercredListener started on {self.address}")

    def accept(self):
        """Accept connection and authenticate via peer credentials.
        
        Raises:
            AuthenticationError: If connecting UID is not in allowed_uids
        """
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
    """Thread-safe socket wrapper with framing protocol."""
    
    def __init__(self, sock: socket.socket, timeout: Optional[float] = CONNECTION_TIMEOUT):
        self._socket = sock
        self._socket.settimeout(timeout)
        self._lock = threading.Lock()

    def send(self, obj):
        """Send object using length-prefixed framing. Format: [4-byte size][data]"""
        data = pickle.dumps(obj)
        size = len(data)
        if size > MAX_MESSAGE_SIZE:
            raise ValueError(f"Message size {size} exceeds maximum allowed {MAX_MESSAGE_SIZE}")
        size_bytes = struct.pack('!I', size)
        self._socket.sendall(size_bytes + data)

    def recv(self):
        size_bytes = self._recvall(SIZE_HEADER_BYTES)
        if not size_bytes:
            raise EOFError()
        size = struct.unpack('!I', size_bytes)[0]
        if size > MAX_MESSAGE_SIZE:
            raise ValueError(f"Message size {size} exceeds maximum allowed {MAX_MESSAGE_SIZE}")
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


@register_container('dict')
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


class PeercredProxy:
    """Client-side proxy for remote shared objects.
    
    Uses dynamic method dispatch via __getattr__ to forward any method
    call to the server. Magic methods (__getitem__, etc.) are explicitly
    defined as they cannot be intercepted by __getattr__.
    """
    
    def __init__(self, address: str, obj_id: str, obj_type: str = 'dict'):
        self.address = address
        self.obj_id = obj_id
        self.obj_type = obj_type

    def _call(self, method: str, *args, **kwargs):
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.connect(self.address)
        conn = PeercredConnection(sock)
        try:
            request = {
                'obj_id': self.obj_id,
                'obj_type': self.obj_type,
                'method': method,
                'args': args,
                'kwargs': kwargs
            }
            conn.send(request)
            result = conn.recv()
            if isinstance(result, Exception):
                raise result
            return result
        finally:
            conn.close()

    def __getattr__(self, name: str):
        """Intercept any method call and forward to remote object.
        
        This enables the proxy to support all methods of the wrapped
        object without explicitly defining them.
        """
        if name.startswith('_'):
            raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")
        
        def method(*args, **kwargs):
            return self._call(name, *args, **kwargs)
        method.__name__ = name
        return method

    def __getitem__(self, key):
        return self._call('__getitem__', key)

    def __setitem__(self, key, value):
        self._call('__setitem__', key, value)

    def __delitem__(self, key):
        self._call('__delitem__', key)

    def __contains__(self, key):
        return self._call('__contains__', key)

    def __len__(self):
        return self._call('__len__')

    def __repr__(self):
        return f"{self.__class__.__name__}({self._call('__repr__')})"


class PeercredServer:
    """Multi-threaded server managing shared objects and dispatching RPC calls.
    
    Uses a registry pattern where objects are identified by (type, id) tuples,
    enabling support for multiple container types through a unified dispatch
    mechanism.
    """
    
    def __init__(self, address: str, allowed_uids: Optional[Set]):
        self.address = address
        self.allowed_uids = allowed_uids
        # Registry maps (obj_type, obj_id) -> shared object instance
        self.registry: Dict[Tuple[str, str], Any] = {}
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
                running = self._running
                if running:
                    logger.error(f"Error accepting connection: {e}")

    def _handle_client(self, conn: PeercredConnection, pid: int, uid: int, gid: int):
        logger.debug(f"Handling client PID={pid}, UID={uid}")

        while True:
            try:
                request = conn.recv()
                if request is None:
                    break

                self._dispatch_request(conn, request)

            except EOFError:
                break
            except Exception as e:
                logger.error(f"Error handling client request: {e}")
                break

        conn.close()
        logger.debug(f"Client PID={pid} disconnected")

    def _dispatch_request(self, conn: PeercredConnection, request: Dict):
        action = request.get('action')
        if action == 'create':
            self._handle_create_dict(conn, request)
        else:
            self._handle_method_call(conn, request)

    def _handle_create_dict(self, conn: PeercredConnection, request: Dict):
        """Create new shared object in registry."""
        obj_id = request.get('obj_id')
        obj_type = request.get('obj_type', 'dict')
        args = request.get('args', ())
        kwargs = request.get('kwargs', {})
        
        constructor = _container_registry.get(obj_type)
        if constructor is None:
            conn.send(ValueError(f"Unknown object type: {obj_type}"))
            return
            
        with self._lock:
            self.registry[(obj_type, obj_id)] = constructor(*args, **kwargs)
        conn.send(None)

    def _handle_method_call(self, conn: PeercredConnection, request: Dict):
        """Dispatch method call to shared object via generic getattr.
        
        This eliminates the need for hardcoded method handlers and enables
        automatic support for all methods of wrapped objects.
        """
        obj_id = request.get('obj_id')
        obj_type = request.get('obj_type', 'dict')
        method = request.get('method')
        args = request.get('args', ())
        kwargs = request.get('kwargs', {})

        with self._lock:
            obj = self.registry.get((obj_type, obj_id))

        if obj is None:
            conn.send(KeyError(f"Object {obj_type}:{obj_id} not found"))
            return

        try:
            result = getattr(obj, method)(*args, **kwargs)
            conn.send(result)
        except Exception as e:
            self._send_error(conn, e)

    def _send_error(self, conn: PeercredConnection, error: Exception):
        try:
            conn.send(error)
        except Exception:
            logger.warning(f"Failed to send error to client: {error}")

    def shutdown(self):
        self._running = False
        if self._listener:
            self._listener.close()


def _run_server_process(address: str, allowed_uids: Optional[Set]):
    server = PeercredServer(address, allowed_uids)
    server.serve_forever()


class PeercredManager:
    """High-level manager that spawns a server process and provides shared objects.
    
    Can operate in server mode (spawns child process) or client mode (connects to existing).
    """
    
    def __init__(self, address: Optional[str] = None,
                 allowed_uids: Optional[Set] = None):
        if address is None:
            address = os.path.join(tempfile.gettempdir(),
                                   f"peercred_manager_{os.getpid()}.sock")
            self._is_client = False
        else:
            self._is_client = self._check_server_exists(address)

        self.address = address
        self.allowed_uids = set(allowed_uids) if allowed_uids else {os.getuid()}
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
        time.sleep(SERVER_STARTUP_DELAY)
        # 等待 socket 文件就绪（spawn 子进程或 CI 下可能较慢）
        deadline = time.monotonic() + SERVER_SOCKET_WAIT_TIMEOUT
        while time.monotonic() < deadline:
            if os.path.exists(self.address):
                try:
                    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    sock.settimeout(1.0)
                    sock.connect(self.address)
                    sock.close()
                    break
                except (socket.error, OSError):
                    time.sleep(0.05)
                    continue
            time.sleep(0.05)
        else:
            self._finalize_manager(self._process, self.address)
            raise RuntimeError(
                f"Server socket did not appear at {self.address} within {SERVER_SOCKET_WAIT_TIMEOUT}s"
            )
        logger.info(f"PeercredManager started at {self.address}")

        # 注册 GC/atexit 时清理；不覆盖 self.shutdown，保留显式 shutdown() 供 __exit__ 调用
        util.Finalize(
            self, PeercredManager._finalize_manager,
            args=(self._process, self.address),
            exitpriority=0
        )

    def shutdown(self):
        """显式关闭 manager：终止服务进程并删除 socket 文件。"""
        PeercredManager._finalize_manager(self._process, self.address)

    @staticmethod
    def _finalize_manager(process, address):
        if process is not None and process.is_alive():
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

    def __enter__(self):
        if not self._is_client:
            self.start()
        return self

    def __exit__(self, *args):
        self.shutdown()

    def _create_object(self, obj_type: str, *args, **kwargs) -> PeercredProxy:
        obj_id = f"{obj_type}_{os.getpid()}_{uuid.uuid4().hex[:8]}"

        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.connect(self.address)
        conn = PeercredConnection(sock)
        try:
            conn.send({
                'action': 'create',
                'obj_id': obj_id,
                'obj_type': obj_type,
                'args': args,
                'kwargs': kwargs
            })
            response = conn.recv()

            if isinstance(response, Exception):
                raise response

            return PeercredProxy(self.address, obj_id, obj_type)
        finally:
            conn.close()

    def dict(self, *args, **kwargs) -> PeercredProxy:
        return self._create_object('dict', *args, **kwargs)





def Manager(address: Optional[str] = None, allowed_uids: Optional[Set] = None) -> PeercredManager:
    """Factory function to create and start a PeercredManager."""
    m = PeercredManager(address=address, allowed_uids=allowed_uids)
    m.start()
    return m
