#!/usr/bin/python3
"""Forward one TCP port to another host:port, e.g. machine A's LAN :8090 to machine B's Thunderbolt :8090.

Usage: tcpfwd.py LISTEN_HOST LISTEN_PORT DEST_HOST DEST_PORT
Run it with Apple's /usr/bin/python3: macOS Local Network privacy can block
other binaries (e.g. Homebrew socat) from reaching a link-local peer."""
import asyncio, sys

LISTEN_HOST, LISTEN_PORT, DEST_HOST, DEST_PORT = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])

async def pipe(reader, writer):
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except (ConnectionError, OSError):
        pass
    finally:
        writer.close()

async def handle(client_r, client_w):
    try:
        dest_r, dest_w = await asyncio.open_connection(DEST_HOST, DEST_PORT)
    except OSError as e:
        print(f"connect {DEST_HOST}:{DEST_PORT} failed: {e}", flush=True)
        client_w.close()
        return
    await asyncio.gather(pipe(client_r, dest_w), pipe(dest_r, client_w))

async def main():
    server = await asyncio.start_server(handle, LISTEN_HOST, LISTEN_PORT, reuse_address=True)
    print(f"forwarding {LISTEN_HOST}:{LISTEN_PORT} -> {DEST_HOST}:{DEST_PORT}", flush=True)
    async with server:
        await server.serve_forever()

asyncio.run(main())
