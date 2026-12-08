"""A single short-lived model stream that only a matching final turn can use."""
from concurrent.futures import CancelledError, ThreadPoolExecutor
from http.client import HTTPConnection, HTTPException
import os
import socket
from threading import Lock, Timer
import time
from urllib.parse import urlsplit


class PreparedReply:
    def __init__(self, identifier, prompt, submit, begin, lifetime):
        self.id = identifier
        self.prompt = prompt
        self.started = time.monotonic()
        self.used = False
        self.lock = Lock()
        self.closed = False
        self.claimed = False
        self.transport = None
        self.reading = False
        self.cleanup_queued = False
        self.future = submit(begin, prompt, self)
        self.expiry = Timer(lifetime, self.close, kwargs={"unclaimed_only": True})
        self.expiry.daemon = True
        self.expiry.start()

    def request(self, url, body):
        address = urlsplit(url)
        if address.scheme != "http":
            raise ValueError("The private tutor preparation needs an HTTP model server.")
        client = HTTPConnection(address.hostname,address.port,timeout=90)
        try:
            client.connect()
            with self.lock:
                if self.closed:
                    raise CancelledError()
                # Keep a handle for shutdown after HTTPConnection transfers the response.
                # Windows needs the actual reader handle so it can cancel a pending receive.
                self.transport=client.sock if os.name=="nt" else client.sock.dup()
            client.request("POST",address.path,body,headers={
                "Content-Type":"application/json", "Connection":"close",
            })
            response=client.getresponse()
            if response.status!=200:
                response.close()
                raise RuntimeError(f"Tutor preparation returned HTTP {response.status}.")
            return client,response
        except BaseException:
            client.close()
            raise

    def response(self):
        try:
            reply=self.future.result(timeout=8)
        except (OSError,RuntimeError,ValueError,HTTPException,CancelledError):
            self.close()
            return None
        with self.lock:
            if self.closed or self.reading:
                return None
            self.reading=True
        return reply

    def finish_reading(self):
        with self.lock:
            self.reading=False
        self.close()

    def claim(self):
        with self.lock:
            if self.closed:
                return False
            self.claimed = True
            self.expiry.cancel()
            return True

    def close(self, *, unclaimed_only=False):
        with self.lock:
            if unclaimed_only and self.claimed:
                return
            self.closed=True
            transport,self.transport=self.transport,None
            cleanup=not self.reading and not self.cleanup_queued
            if cleanup:
                self.cleanup_queued=True
        self.expiry.cancel()
        if transport is not None:
            try:
                transport.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            if os.name=="nt":
                # Winsock shutdown may leave an already pending receive blocked.
                # Detach before closing so the response cannot close the handle twice.
                try:
                    handle=transport.detach()
                    if handle!=-1:
                        socket.close(handle)
                except OSError:
                    pass
            else:
                transport.close()
        self.future.cancel()
        # Shutting down the socket wakes a pending read. Its owner closes
        # the response when the iterator has released the file.
        if cleanup:
            self.future.add_done_callback(self.close_response)

    @staticmethod
    def close_response(future):
        if not future.cancelled() and future.exception() is None:
            _,(client,response) = future.result()
            response.close()
            client.close()


class TutorPreview:
    """The instructor queue lock serializes offers, discards and claims."""
    def __init__(self, prepare, lifetime=2.5):
        self.prepare=prepare
        self.lifetime=lifetime
        self.worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix="tutor-preview")
        self.pending=None

    def offer(self, identifier, prompt):
        if self.pending and self.pending.id==identifier:
            return self.pending.prompt==prompt and not self.pending.closed
        self.discard()
        self.pending=PreparedReply(identifier,prompt,self.worker.submit,self.prepare,self.lifetime)
        return True

    def discard(self, identifier=None):
        if self.pending and (identifier is None or self.pending.id==identifier):
            self.pending.close()
            self.pending=None

    def take(self, identifier, prompt):
        pending,self.pending=self.pending,None
        if pending is not None:
            if pending.id==identifier and pending.prompt==prompt and pending.claim():
                return pending
            pending.close()
        return None
