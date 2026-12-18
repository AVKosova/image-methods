import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


@asynccontextmanager
async def openalex_session():
    server_path = Path(__file__).with_name("openalex_mcp.py")
    api_key = os.getenv("OPENALEX_API_KEY")

    params = StdioServerParameters(
        command=sys.executable,
        args=[str(server_path)],
        env={"OPENALEX_API_KEY": api_key} if api_key else None
    )
    #запустили сервер
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            yield session


async def call_openalex(session, name, **arguments):
    reply = await session.call_tool(name, arguments)

    if reply.isError:
        detail = next((item.text for item in reply.content if item.type == "text"), "сервер не вернул описание ошибки")
        raise RuntimeError(f"{name}: {detail}")

    if reply.structuredContent is not None:
        return reply.structuredContent

    return json.loads(reply.content[0].text)


async def main():
    # проверка без вызова модели
    async with openalex_session() as session:
        catalog = await session.list_tools()
        #['search_works', 'check_reference']
        print("Инструменты MCP:", [tool.name for tool in catalog.tools])

        found = await call_openalex(
            session, "search_works",
            query="FFT convolution image filtering",
            limit=3
        )
        print("Получено работ:", found["returned"])

        # Для проверки обмена берём первую работу, у которой есть DOI.
        candidate = next((work for work in found["works"] if work["doi"]), None)
        if candidate is None:
            print("В выдаче нет работы с DOI для проверки.")
            return

        print("Проверяем:", candidate["title"])
        checked = await call_openalex(
            session, "check_reference",
            doi=candidate["doi"],
            title=candidate["title"]
        )
        print(json.dumps(checked, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())