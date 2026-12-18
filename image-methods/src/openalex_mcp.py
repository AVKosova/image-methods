import json
import os
import sys
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode, quote
from urllib.request import urlopen
import re
from mcp.server.fastmcp import FastMCP
import unicodedata

mcp = FastMCP("image-methods-openalex")

def openalex_get(path, params, *, allow_missing=False):
    params = params.copy()
    api_key = os.getenv("OPENALEX_API_KEY")
    if api_key:
        params["api_key"] = api_key

    url = f"https://api.openalex.org/{path}?{urlencode(params)}"

    try:
        with urlopen(url, timeout=15) as response:
            return json.load(response)
    except HTTPError as error:
        if error.code == 404 and allow_missing:
            return None
        if error.code == 429:
            raise RuntimeError("OpenAlex ограничил запросы. Попробуй позже.") from None
        raise RuntimeError(f"OpenAlex вернул HTTP {error.code}.") from None

@mcp.tool()
def search_works(query: str, limit: int = 5) -> dict[str, Any]:
    """Ищет публикации в OpenAlex по ключевым словам, желательно на английском."""
    query = query.strip()

    if not query:
        raise ValueError("Поисковый запрос пуст.")
    if not 1 <= limit <= 5:
        raise ValueError("limit должен быть от 1 до 5.")

    params = {
        "search": query,
        "per-page": limit,
        "select": "id,doi,display_name,publication_year",
    }

    data = openalex_get("works", params)

    works = [
        {
            "id": work["id"],
            "title": work["display_name"],
            "year": work["publication_year"],
            "doi": work["doi"],
            "url": work["doi"] or work["id"]
        }
        for work in data["results"][:limit]
    ]

    return {
        "source": "OpenAlex",
        "query": query,
        "total": data["meta"]["count"],
        "returned": len(works),
        "works": works
    }

def normalize_title(title: str) -> str:
    title = unicodedata.normalize("NFKC", title).casefold()
    return " ".join(re.findall(r"[^\W_]+", title))


@mcp.tool()
def check_reference(doi: str, title: str) -> dict[str, Any]:
    """Проверяет, что OpenAlex знает этот DOI и что название работы совпадает."""
    doi = re.sub(
        r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)",
        "",
        doi.strip(),
        flags=re.IGNORECASE,
    ).casefold()

    if not re.fullmatch(r"10\.\d{4,9}/\S+", doi):
        return {"status": "invalid_doi"}
    if not normalize_title(title):
        return {"status": "invalid_title"}

    work = openalex_get(
        "works/doi:" + quote(doi, safe="/"),
        {"select": "id,doi,display_name,publication_year"},
        allow_missing=True,
    )

    if work is None:
        return {"status": "not_found", "source": "OpenAlex"}

    catalog_title = work["display_name"] or ""
    catalog_doi = (work["doi"] or "").casefold().removeprefix("https://doi.org/")

    if catalog_doi != doi:
        status = "doi_mismatch"
    elif normalize_title(catalog_title) != normalize_title(title):
        status = "title_mismatch"
    else:
        status = "verified"

    return {
        "status": status,
        "source": "OpenAlex",
        "id": work["id"],
        "catalog_title": catalog_title,
        "doi": work["doi"],
        "year": work["publication_year"],
    }


if __name__ == "__main__":
    if "--test-search" in sys.argv:
        result = search_works("FFT convolution image filtering", limit=3)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif "--test-reference" in sys.argv:
        doi = "https://doi.org/10.1109/iv.2006.53"
        for title in [
            "FFT and Convolution Performance in Image Filtering on GPU",
            "Image Segmentation with Neural Networks",
        ]:
            result = check_reference(doi, title)
            print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        mcp.run(transport="stdio")