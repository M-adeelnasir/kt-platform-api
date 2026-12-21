"""Fixed-scope, GET-only async client shared by MCP and bounded investigations."""

from __future__ import annotations

import asyncio
import uuid
from typing import Protocol, TypeVar

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from ai.code_search_types import CodeSearchRequest, CodeSearchResult
from ai.developer_search_types import DeveloperSearchPage, DeveloperSearchRequest
from ai.reference_types import ReferenceSearchResult, ReferenceTarget
from ai.telemetry import async_traced
from ai.types import SourceExcerpt, SymbolSearchResult

T = TypeVar("T", bound=BaseModel)


class ToolBinding(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    base_url: str = "http://localhost:8000"
    knowledge_base_id: uuid.UUID

    @model_validator(mode="after")
    def check_url(self) -> ToolBinding:
        url = httpx.URL(self.base_url)
        if (
            url.scheme not in {"http", "https"}
            or not url.host
            or url.userinfo
            or url.query
            or url.fragment
        ):
            raise ValueError("use an HTTP(S) API base URL without credentials/query/fragment")
        return self


class ToolFailure(RuntimeError):
    def __init__(self, code: str, *, retryable: bool = False) -> None:
        super().__init__(code)
        self.code, self.retryable = code, retryable


class CodeTools(Protocol):
    @property
    def binding(self) -> ToolBinding: ...

    async def find_symbol(
        self, name: str, path: str | None = None, source_id: uuid.UUID | None = None
    ) -> SymbolSearchResult: ...

    async def get_source(self, chunk_id: uuid.UUID) -> SourceExcerpt: ...


class ReferenceTools(Protocol):
    async def find_references(self, target: ReferenceTarget) -> ReferenceSearchResult: ...


class DiscoveryTools(CodeTools, ReferenceTools, Protocol):
    async def search_code(self, search: CodeSearchRequest) -> CodeSearchResult: ...


class ReadOnlyCodeTools:
    def __init__(
        self,
        binding: ToolBinding,
        *,
        client: httpx.AsyncClient | None = None,
        timeout_seconds: float = 10,
    ) -> None:
        if not 0 < timeout_seconds <= 30:
            raise ValueError("invalid code tool timeout")
        self.binding, self.client, self.timeout_seconds = binding, client, timeout_seconds

    async def _read(
        self,
        route: str,
        model: type[T],
        params: dict[str, str] | None = None,
    ) -> T:
        try:
            async with asyncio.timeout(self.timeout_seconds):
                if self.client is not None:
                    return await self._request(self.client, route, model, params)
                async with httpx.AsyncClient(
                    timeout=self.timeout_seconds, follow_redirects=False
                ) as client:
                    return await self._request(client, route, model, params)
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise ToolFailure("timeout", retryable=True) from exc
        except httpx.HTTPError as exc:
            raise ToolFailure("connection", retryable=True) from exc
        except (ValidationError, ValueError) as exc:
            raise ToolFailure("invalid_response") from exc

    async def _request(
        self,
        client: httpx.AsyncClient,
        route: str,
        model: type[T],
        params: dict[str, str] | None,
    ) -> T:
        async with client.stream(
            "GET",
            self.binding.base_url.rstrip("/") + route,
            params=params,
            follow_redirects=False,
            timeout=self.timeout_seconds,
        ) as response:
            if not 200 <= response.status_code < 300:
                code = {
                    401: "unauthorized",
                    403: "forbidden",
                    404: "not_found",
                    422: "invalid_request",
                }.get(response.status_code, "unavailable")
                raise ToolFailure(code, retryable=response.status_code in {429, 500, 502, 503, 504})
            body = bytearray()
            async for block in response.aiter_bytes(8192):
                body.extend(block)
                if len(body) > 131072:
                    raise ToolFailure("response_budget")
        return model.model_validate_json(bytes(body))

    @async_traced("tool_find_symbol")
    async def find_symbol(
        self,
        name: str,
        path: str | None = None,
        source_id: uuid.UUID | None = None,
    ) -> SymbolSearchResult:
        params = {"name": name}
        if path is not None:
            params["path"] = path
        if source_id is not None:
            params["source_id"] = str(source_id)
        result = await self._read(
            f"/knowledge-bases/{self.binding.knowledge_base_id}/symbols", SymbolSearchResult, params
        )
        if result.name != name or any(
            f.symbol != name or f.operation != "python_definition" for f in result.matches
        ):
            raise ToolFailure("invalid_response")
        try:
            for fact in result.matches:
                uuid.UUID(fact.chunk_id)
        except ValueError as exc:
            raise ToolFailure("invalid_response") from exc
        return result

    @async_traced("tool_get_source")
    async def get_source(self, chunk_id: uuid.UUID) -> SourceExcerpt:
        result = await self._read(
            f"/knowledge-bases/{self.binding.knowledge_base_id}/sources/chunks/{chunk_id}",
            SourceExcerpt,
        )
        if result.chunk_id != str(chunk_id):
            raise ToolFailure("invalid_response")
        return result

    @async_traced("tool_find_references")
    async def find_references(self, target: ReferenceTarget) -> ReferenceSearchResult:
        result = await self._read(
            f"/knowledge-bases/{self.binding.knowledge_base_id}/references",
            ReferenceSearchResult,
            {
                "name": target.name,
                "path": target.path,
                "source_id": str(target.source_id),
                "module_root": target.module_root,
                "follow_reexports": str(target.follow_reexports).lower(),
                "max_hops": str(target.max_hops),
            },
        )
        if result.target != target or (
            result.definition is not None
            and (
                result.definition.symbol != target.name
                or result.definition.source.path != target.path
                or result.definition.operation != "python_definition"
                or any(
                    m.source.commit != result.definition.source.commit
                    or m.source.repository_key != result.definition.source.repository_key
                    for m in result.matches
                )
            )
        ):
            raise ToolFailure("invalid_response")
        return result

    @async_traced("tool_search_code")
    async def search_code(self, search: CodeSearchRequest) -> CodeSearchResult:
        params = {"query": search.query, "top_k": str(search.top_k)}
        for key in ("source_id", "path", "path_prefix"):
            value = getattr(search, key)
            if value is not None:
                params[key] = str(value)
        result = await self._read(
            f"/knowledge-bases/{self.binding.knowledge_base_id}/code-search",
            CodeSearchResult,
            params,
        )
        if result.request != search:
            raise ToolFailure("invalid_response")
        return result

    @async_traced("tool_search_developer_index")
    async def search_developer_index(self, search: DeveloperSearchRequest) -> DeveloperSearchPage:
        params = {
            key: str(value) for key, value in search.model_dump().items() if value is not None
        }
        result = await self._read(
            f"/knowledge-bases/{self.binding.knowledge_base_id}/developer-search",
            DeveloperSearchPage,
            params,
        )
        if result.request != search:
            raise ToolFailure("invalid_response")
        return result
