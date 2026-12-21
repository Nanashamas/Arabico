"""
ArabicDoc Intelligence - Search & Retrieval CLI
================================================
Command-line search interface for Arabic document retrieval:
Supports Exact Keyword Match, Dense Semantic Vector Search (Cosine Similarity),
and Hybrid Fusion Search (alpha * Semantic + (1 - alpha) * Lexical).

Usage examples:
  python -m pipeline.search_cli "التعلم العميق" --mode exact
  python -m pipeline.search_cli "الشبكات العصبية" --mode semantic --threshold 0.1
  python -m pipeline.search_cli "الذكاء الاصطناعي" --mode hybrid --alpha 0.60
"""

import sys
import argparse
import re
from typing import List

from database.db_manager import DatabaseManager
from backend.embedding_engine import EmbeddingEngine
from backend.search_engine import SearchEngine, SearchResult
from config.settings import DEFAULT_HYBRID_ALPHA, DEFAULT_SIMILARITY_THRESHOLD


def strip_html_tags(text: str) -> str:
    """Remove HTML tags like <mark> for terminal display."""
    return re.sub(r"<[^>]+>", "", text)


def highlight_terminal_matches(text: str, query: str) -> str:
    """Emphasize matching words with ANSI styling or brackets."""
    words = [w.strip() for w in query.split() if len(w.strip()) > 1]
    highlighted = text
    for w in words:
        pattern = re.compile(re.escape(w), re.IGNORECASE)
        # Wrap matching words in brackets for clear terminal visibility
        highlighted = pattern.sub(f"[{w}]", highlighted)
    return highlighted


def format_cli_results(search_data: dict, limit: int = 10) -> None:
    """Print professionally formatted CLI search results."""
    query = search_data["query"]
    mode = search_data["mode"].upper()
    total = search_data["total_documents_matched"]
    elapsed = search_data["execution_time_ms"]
    results: List[SearchResult] = search_data["results"][:limit]

    print("=" * 72)
    print("ArabicDoc Intelligence — Search & Retrieval Results")
    print("=" * 72)
    print(f"Query:              \"{query}\"")
    print(f"Retrieval Mode:     {mode}")
    print(f"Matched Documents:  {total}")
    print(f"Execution Latency:  {elapsed:.1f} ms")
    print("-" * 72)

    if not results:
        print("\n  [!] No documents matched your query with the specified threshold.")
        print("      Suggestions: Try a lower --threshold (e.g. 0.05) or use --mode hybrid.\n")
        print("=" * 72)
        return

    for idx, r in enumerate(results, 1):
        print(f"\nResult #{idx:02d} | Score: {r.similarity_display:>6} | Method: {r.extraction_method.upper()}")
        print(f"Title:         {r.title}")
        print(f"Stored File:   {r.final_filename}")
        print(f"Location:      Page {r.best_page_number} of {r.page_count} (Chunk Index #{r.chunk_index})")
        print(f"Match Type:    {r.match_type}")
        print(f"Breakdown:     Semantic Score: {r.semantic_score:.1%} | Lexical Score: {r.lexical_score:.1%}")

        clean_snippet = strip_html_tags(r.best_passage).strip()
        if len(clean_snippet) > 220:
            clean_snippet = clean_snippet[:220] + "..."
        emphasized_snippet = highlight_terminal_matches(clean_snippet, query)
        print(f"Best Passage:  \"{emphasized_snippet}\"")

        extra_chunks = len(r.all_matching_chunks) - 1
        if extra_chunks > 0:
            print(f"Additional:    + {extra_chunks} other matching passage(s) found in this document.")

        print("-" * 72)

    print(f"End of Results ({len(results)} of {total} shown)")
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(
        description="ArabicDoc Intelligence - Terminal Search & Information Retrieval CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m pipeline.search_cli "التعلم العميق" --mode exact
  python -m pipeline.search_cli "الشبكات العصبية الاصطناعية" --mode semantic --threshold 0.1
  python -m pipeline.search_cli "تطبيقات الذكاء الاصطناعي" --mode hybrid --alpha 0.60
        """
    )
    parser.add_argument(
        "query",
        type=str,
        help="Arabic search query or sentence"
    )
    parser.add_argument(
        "--mode", "-m",
        type=str,
        default="hybrid",
        choices=["exact", "semantic", "hybrid"],
        help="Search mode: exact (lexical), semantic (dense neural), hybrid (fusion) (default: hybrid)"
    )
    parser.add_argument(
        "--threshold", "-t",
        type=float,
        default=0.10,
        help=f"Minimum score threshold (default: 0.10)"
    )
    parser.add_argument(
        "--alpha", "-a",
        type=float,
        default=DEFAULT_HYBRID_ALPHA,
        help=f"Semantic weighting factor in hybrid mode (default: {DEFAULT_HYBRID_ALPHA})"
    )
    parser.add_argument(
        "--filter", "-f",
        type=str,
        default="all",
        choices=["all", "direct", "ocr", "mixed"],
        help="Filter results by document extraction method (default: all)"
    )
    parser.add_argument(
        "--sort", "-s",
        type=str,
        default="similarity",
        choices=["similarity", "title", "date"],
        help="Sort results by: similarity, title, date (default: similarity)"
    )
    parser.add_argument(
        "--limit", "-n",
        type=int,
        default=10,
        help="Maximum number of documents to display (default: 10)"
    )

    args = parser.parse_args()

    clean_query = args.query.strip()
    if not clean_query:
        print("Error: Search query cannot be empty.", file=sys.stderr)
        sys.exit(1)

    # Initialize services
    db = DatabaseManager()
    embedder = EmbeddingEngine()
    searcher = SearchEngine(db_manager=db, embedding_engine=embedder)

    # Execute search
    search_res = searcher.search(
        query=clean_query,
        mode=args.mode.capitalize(),
        similarity_threshold=args.threshold,
        extraction_method_filter=args.filter if args.filter != "all" else None,
        hybrid_alpha=args.alpha,
        sort_by=args.sort
    )

    format_cli_results(search_res, limit=args.limit)


if __name__ == "__main__":
    main()
