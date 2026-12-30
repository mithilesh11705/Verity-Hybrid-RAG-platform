from __future__ import annotations

from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ingest.parsers import ParsedElement


@dataclass(frozen=True)
class ChunkDraft:
    """Chunk ready for embedding and database insertion."""

    ordinal: int
    text: str
    page: int
    section: str | None
    chunk_type: str
    strategy: str
    token_count: int


class TokenCounter:
    """Counts tokens using tiktoken cl100k_base with a deterministic fallback."""

    def __init__(self) -> None:
        self._enc = None
        try:
            import tiktoken

            self._enc = tiktoken.get_encoding("cl100k_base")
        except Exception:
            self._enc = None

    def count(self, text: str) -> int:
        if self._enc is not None:
            return len(self._enc.encode(text, disallowed_special=()))
        return max(1, len(text.split()))


def chunk_elements(
    elements: list[ParsedElement],
    chunk_size_tokens: int = 384,
    chunk_overlap_tokens: int = 48,
    max_table_tokens: int = 496,
) -> list[ChunkDraft]:
    """Split parsed elements into token-bounded chunks while keeping tables intact."""
    counter = TokenCounter()
    strategy_name = f"recursive_{chunk_size_tokens}_{chunk_overlap_tokens}"
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size_tokens,
        chunk_overlap=chunk_overlap_tokens,
        length_function=counter.count,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    drafts: list[ChunkDraft] = []
    ordinal = 0

    for element in elements:
        content = element.text.strip()
        if not content:
            continue

        tok_count = counter.count(content)
        if element.chunk_type == "table" and tok_count <= max_table_tokens:
            header_prefix = f"[{element.section}]\n" if element.section else ""
            full_text = f"{header_prefix}{content}"
            drafts.append(
                ChunkDraft(
                    ordinal=ordinal,
                    text=full_text,
                    page=element.page,
                    section=element.section,
                    chunk_type="table",
                    strategy=strategy_name,
                    token_count=counter.count(full_text),
                )
            )
            ordinal += 1
            continue

        pieces = splitter.split_text(content)
        for piece in pieces:
            cleaned = piece.strip()
            if not cleaned:
                continue
            drafts.append(
                ChunkDraft(
                    ordinal=ordinal,
                    text=cleaned,
                    page=element.page,
                    section=element.section,
                    chunk_type=element.chunk_type,
                    strategy=strategy_name,
                    token_count=counter.count(cleaned),
                )
            )
            ordinal += 1

    return drafts
