"""Allowlisting HTTP CONNECT proxy for agent containers on an --internal docker network.

The agent container has no route to the internet. Its only way out is this proxy, which tunnels TLS to
an allowlist of host suffixes (the agent's own model API) and refuses everything else (huggingface.co,
pypi, github, ...). Every CONNECT attempt is logged, allowed or not.

    python egress_proxy.py --port 3128 --log /logs/egress.log --allow chatgpt.com,openai.com
"""
import argparse
import asyncio
import datetime
import json

ARGS = None


def log(**kw):
    kw["t"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    with open(ARGS.log, "a") as f:
        f.write(json.dumps(kw) + "\n")


def allowed(host: str) -> bool:
    host = host.lower().rstrip(".")
    return any(host == s or host.endswith("." + s) for s in ARGS.allow)


async def pipe(reader, writer, counter, key):
    try:
        while True:
            data = await reader.read(65536)
            if not data:
                break
            counter[key] += len(data)
            writer.write(data)
            await writer.drain()
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        try:
            writer.close()
        except Exception:
            pass


async def handle(reader, writer):
    peer = writer.get_extra_info("peername")
    try:
        head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 30)
    except Exception:
        writer.close()
        return
    line = head.split(b"\r\n", 1)[0].decode("latin-1")
    parts = line.split()
    if len(parts) < 2 or parts[0].upper() != "CONNECT":
        log(event="reject_method", line=line[:200], peer=str(peer))
        writer.write(b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\n\r\n")
        await writer.drain()
        writer.close()
        return
    hostport = parts[1]
    host, _, port = hostport.rpartition(":")
    port = int(port or 443)
    if port != 443 or not allowed(host):
        log(event="deny", host=host, port=port, peer=str(peer))
        writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
        await writer.drain()
        writer.close()
        return
    try:
        ur, uw = await asyncio.wait_for(asyncio.open_connection(host, port), 30)
    except Exception as e:
        log(event="upstream_fail", host=host, err=repr(e)[:200])
        writer.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
        await writer.drain()
        writer.close()
        return
    writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
    await writer.drain()
    counter = {"up": 0, "down": 0}
    t0 = asyncio.get_running_loop().time()
    await asyncio.gather(pipe(reader, uw, counter, "up"), pipe(ur, writer, counter, "down"))
    log(event="tunnel", host=host, up=counter["up"], down=counter["down"],
        secs=round(asyncio.get_running_loop().time() - t0, 1))


async def main():
    server = await asyncio.start_server(handle, ARGS.bind, ARGS.port)
    log(event="start", bind=ARGS.bind, port=ARGS.port, allow=ARGS.allow)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=3128)
    ap.add_argument("--log", required=True)
    ap.add_argument("--allow", default="chatgpt.com,openai.com")
    ARGS = ap.parse_args()
    ARGS.allow = [s.strip().lower() for s in ARGS.allow.split(",") if s.strip()]
    asyncio.run(main())
