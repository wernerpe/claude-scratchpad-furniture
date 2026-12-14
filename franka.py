"""The two-arm station, over Eko's Unix socket: Franka().state() etc. Returns the server's JSON."""

import argparse
import http.client
import json
import os
import socket
from urllib.parse import urlencode, urlsplit

SOCKET = os.environ.get("EKO_FRANKA", "/run/eko/franka.sock")


class _UnixHTTPConnection(http.client.HTTPConnection):
    """HTTP/1.1 over the forwarded Unix socket; the host label is never resolved."""

    def __init__(self, socket_path, timeout):
        super().__init__("franka", timeout=timeout)
        self.socket_path = str(socket_path)

    def connect(self):
        connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            connection.settimeout(self.timeout)
            connection.connect(self.socket_path)
        except BaseException:
            connection.close()
            raise
        self.sock = connection


def _plain(value):
    """numpy arrays, tuples and integer arm keys, as JSON sends them."""
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _body(**fields):
    return {name: value for name, value in fields.items() if value is not None}


class Franka:
    def __init__(self, socket_path=SOCKET, server=None, timeout_s=600):
        self.socket_path = socket_path
        self.server = server
        self.timeout_s = timeout_s

    def _connect(self):
        if self.server is None:
            return _UnixHTTPConnection(self.socket_path, self.timeout_s)
        url = urlsplit(self.server)
        return http.client.HTTPConnection(url.hostname, url.port or 80, timeout=self.timeout_s)

    def _call(self, method, path, body=None):
        connection = self._connect()
        try:
            payload = None if body is None else json.dumps(_plain(body)).encode()
            connection.request(method, path, payload,
                               {"Content-Type": "application/json"} if payload else {})
            response = connection.getresponse()
            data = response.read()
        finally:
            connection.close()
        try:
            return json.loads(data)
        except ValueError:
            raise RuntimeError(f"{method} {path}: HTTP {response.status}: {data[:400]!r}") from None

    def state(self):
        """GET /state"""
        return self._call("GET", "/state")

    def look(self, cam=None):
        """GET /look?cam="""
        return self._call("GET", "/look" + (f"?{urlencode({'cam': cam})}" if cam else ""))

    def fk(self, q14=None, q14s=None):
        """POST /fk"""
        return self._call("POST", "/fk", _body(q14=q14, q14s=q14s))

    def ik(self, targets, q14, n_theta=61):
        """POST /ik"""
        return self._call("POST", "/ik", {"targets": targets, "q14": q14, "n_theta": n_theta})

    def check(self, q14=None, q14s=None, path=None):
        """POST /check"""
        return self._call("POST", "/check", _body(q14=q14, q14s=q14s, path=path))

    def move(self, path=None, bundle=None, pose=None, speed=None, stop_force=None, confirm=None):
        """POST /move"""
        return self._call("POST", "/move", _body(path=path, bundle=bundle, pose=pose, speed=speed,
                                                 stop_force=stop_force, confirm=confirm))

    def grip(self, hands):
        """POST /grip"""
        return self._call("POST", "/grip", hands)

    def recover(self):
        """POST /recover"""
        return self._call("POST", "/recover", {})

    def health(self):
        """GET /health"""
        return self._call("GET", "/health")


def main():
    parser = argparse.ArgumentParser(description="Print the station's state; move nothing.")
    parser.add_argument("--socket", default=SOCKET, help="forwarded Unix socket")
    parser.add_argument("--server", help="direct http://host:port, for checks outside Eko")
    arguments = parser.parse_args()
    print(json.dumps(Franka(socket_path=arguments.socket, server=arguments.server).state(), indent=2))


if __name__ == "__main__":
    main()
