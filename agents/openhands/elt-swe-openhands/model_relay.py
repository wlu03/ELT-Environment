"""Forward the private solver's model connection to its host-side bridge."""

import asyncio
import sys


async def transfer(reader, writer):
    while data := await reader.read(64 * 1024):
        writer.write(data)
        await writer.drain()
    writer.write_eof()


async def relay(client_reader, client_writer):
    try:
        host_reader, host_writer = await asyncio.open_connection("host.docker.internal", int(sys.argv[1]))
        try:
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(transfer(client_reader, host_writer))
                tasks.create_task(transfer(host_reader, client_writer))
        finally:
            host_writer.close()
    except (OSError, ExceptionGroup):
        pass
    finally:
        client_writer.close()


async def main():
    async with await asyncio.start_server(relay, "0.0.0.0", 7802) as server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
