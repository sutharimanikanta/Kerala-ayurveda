# # # D:\Download1\kerala_ayurveda_content_pack_v1\rag_pipeline.py
"""
Enhanced RAG Pipeline with Persistent Corpus & Intent-Aware Retrieval
"""

import re
import json
import copy
import hashlib
import logging
import pickle
from typing import List, Dict, Optional
from pathlib import Path
import numpy as np
import chromadb
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from groq import Groq
from groq import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

from .pdf_processor import PDFProcessor
from .product_knowledge import get_all_product_chunks
from .policies import resolve_policy
from . import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGPipeline:
    """Enhanced RAG pipeline with persistent corpus and intent-aware retrieval"""

    @classmethod
    def has_persisted_corpus(cls) -> bool:
        """Return whether the persistent collection contains any chunks."""
        client = chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIRECTORY)
        try:
            return client.get_collection(config.CHROMA_COLLECTION_NAME).count() > 0
        except Exception:
            return False

    @classmethod
    def reset_persisted_corpus(cls, remove_files: bool = False) -> bool:
        """Reset storage without loading the embedding model."""
        try:
            client = chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIRECTORY)
            try:
                client.delete_collection(config.CHROMA_COLLECTION_NAME)
            except Exception:
                pass
            client.create_collection(
                name=config.CHROMA_COLLECTION_NAME,
                metadata={"description": "Nalpamaradi Keram knowledge base"}
            )
            empty_metadata = {
                'processed_files': {},
                'product_knowledge_version': None,
                'last_updated': None
            }
            with open(config.CORPUS_METADATA_FILE, 'w') as metadata_file:
                json.dump(empty_metadata, metadata_file, indent=2)
            if remove_files:
                for pdf_path in config.PDF_DIR.glob('*.pdf'):
                    pdf_path.unlink()
            for cache_file in config.CACHE_DIR.glob('bm25_*.pickle'):
                cache_file.unlink()
            return True
        except Exception:
            logger.exception("Failed to reset persisted corpus")
            return False

    def __init__(
        self,
        pdf_paths: Optional[List[str]] = None,
        force_reingest: bool = False,
        policy_pack=None,
    ):
        logger.info("Initializing RAG Pipeline with persistent storage...")

        # Validate configuration
        config.validate_config()
        self.policy = resolve_policy(policy_pack)

        # Initialize components
        self.pdf_processor = PDFProcessor(
            ocr_enabled=config.OCR_ENABLED,
            min_text_length=config.OCR_MIN_TEXT_LENGTH
        )

        self.embedding_model = None

        self.groq_client = Groq(
            api_key=config.GROQ_API_KEY,
            timeout=config.LLM_REQUEST_TIMEOUT,
            max_retries=config.LLM_MAX_RETRIES,
        )

        # Initialize ChromaDB with persistence
        self.chroma_client = chromadb.PersistentClient(
            path=config.CHROMA_PERSIST_DIRECTORY
        )

        # Try to get existing collection or create new one
        try:
            self.collection = self.chroma_client.get_collection(
                name=config.CHROMA_COLLECTION_NAME
            )
            logger.info("✓ Loaded existing persistent collection")
        except Exception:
            self.collection = self.chroma_client.create_collection(
                name=config.CHROMA_COLLECTION_NAME,
                metadata={"description": "Nalpamaradi Keram knowledge base"}
            )
            logger.info("✓ Created new persistent collection")

        # Load corpus metadata
        self.corpus_metadata = self._load_corpus_metadata()

        # In-memory chunks for BM25
        self.chunks = []

        if self._is_corpus_ready():
            logger.info("Loading existing corpus from persistent storage...")
            self._load_existing_corpus()
        else:
            logger.info("Initializing a new corpus...")

        self._add_product_knowledge()

        if force_reingest and pdf_paths:
            for pdf_path in pdf_paths:
                filename = Path(pdf_path).stem
                existing = self.corpus_metadata['processed_files'].pop(filename, None)
                if existing:
                    self._delete_document_chunks(filename, existing.get('chunk_ids'))
            self.chunks = [
                chunk for chunk in self.chunks
                if chunk['doc_id'] not in {
                    Path(pdf_path).stem for pdf_path in pdf_paths
                }
            ]

        if pdf_paths:
            self._process_pdfs(pdf_paths)

        self._save_corpus_metadata()

        # Build BM25 index
        self._build_bm25_index()

        logger.info(f"✓ RAG Pipeline ready with {len(self.chunks)} chunks")
        self._log_corpus_stats()

    def _get_embedding_model(self):
        """Load the embedding model only when ingestion or retrieval needs it."""
        if self.embedding_model is None:
            logger.info(f"Loading embedding model: {config.EMBEDDING_MODEL}")
            self.embedding_model = SentenceTransformer(config.EMBEDDING_MODEL)
        return self.embedding_model

    def _load_corpus_metadata(self) -> Dict:
        """Load metadata about processed corpus"""
        if config.CORPUS_METADATA_FILE.exists():
            with open(config.CORPUS_METADATA_FILE, 'r') as f:
                return json.load(f)
        return {
            'processed_files': {},
            'product_knowledge_version': None,
            'last_updated': None
        }

    def _save_corpus_metadata(self):
        """Save metadata about processed corpus"""
        import datetime
        self.corpus_metadata['last_updated'] = datetime.datetime.now().isoformat()
        temporary_file = config.CORPUS_METADATA_FILE.with_suffix('.json.tmp')
        with open(temporary_file, 'w') as f:
            json.dump(self.corpus_metadata, f, indent=2)
        temporary_file.replace(config.CORPUS_METADATA_FILE)

    def _get_file_hash(self, filepath: str) -> str:
        """Generate hash for file to detect changes"""
        with open(filepath, 'rb') as f:
            return hashlib.sha256(f.read()).hexdigest()

    def _is_corpus_ready(self) -> bool:
        """Check if we have a usable corpus"""
        try:
            count = self.collection.count()
            return count > 0
        except Exception:
            return False

    def _load_existing_corpus(self):
        """Load existing chunks from persistent ChromaDB"""
        try:
            # Get all documents from collection
            results = self.collection.get(
                include=['documents', 'metadatas', 'embeddings']
            )

            if not results['ids']:
                logger.warning("No documents found in persistent storage")
                return

            # Reconstruct chunks
            for i, chunk_id in enumerate(results['ids']):
                metadata = results['metadatas'][i]
                chunk = {
                    'chunk_id': chunk_id,
                    'doc_id': metadata['doc_id'],
                    'page': metadata['page'],
                    'text': results['documents'][i],
                    'embedding': np.array(results['embeddings'][i]),
                    'corpus_type': metadata['corpus_type'],
                    'metadata': {
                        'language': metadata.get('language', 'unknown'),
                        'has_sanskrit': metadata.get('has_sanskrit', False),
                        'word_count': metadata.get('word_count', 0),
                        'section': metadata.get('section', 'general'),
                        'ocr_applied': metadata.get('ocr_applied', False)
                    }
                }
                self.chunks.append(chunk)

            logger.info(f"✓ Loaded {len(self.chunks)} chunks from persistent storage")

        except Exception as e:
            raise RuntimeError("Failed to load existing corpus") from e

    def _add_product_knowledge(self):
        """Add structured product knowledge to the corpus"""
        if "nalpamaradi_product_info" not in self.policy.primary_document_ids:
            logger.info("Policy pack does not use built-in product knowledge; skipping")
            return

        logger.info("Adding structured product knowledge...")

        # Check if product knowledge already exists
        existing_product = self.collection.get(
            where={"doc_id": "nalpamaradi_product_info"}
        )

        if existing_product['ids']:
            logger.info("Product knowledge already exists, skipping...")
            return

        product_chunks = get_all_product_chunks()

        for chunk in product_chunks:
            self._embed_and_store_chunk(chunk, doc_type="product")

        logger.info(f"✓ Added {len(product_chunks)} product knowledge chunks")

        # Update metadata
        self.corpus_metadata['product_knowledge_version'] = '1.0'

    def _process_pdfs(self, pdf_paths: List[str]):
        """Process PDFs with deduplication"""
        for pdf_path in pdf_paths:
            filename = Path(pdf_path).stem
            file_hash = self._get_file_hash(pdf_path)

            duplicate = next(
                (
                    name for name, metadata in self.corpus_metadata['processed_files'].items()
                    if metadata.get('hash') == file_hash
                ),
                None
            )
            if duplicate:
                logger.info(f"Skipping {filename} (same file already processed as {duplicate})")
                continue

            previous = self.corpus_metadata['processed_files'].get(filename)
            if previous:
                logger.info(f"Re-processing {filename} (file changed)")

            logger.info(f"Processing PDF: {filename}")

            # Extract document metadata
            doc_type = self._infer_doc_type(filename)

            # Extract pages with isolation
            pages = self.pdf_processor.extract_pages(pdf_path)

            if not pages:
                raise ValueError(f"No pages could be extracted from {filename}")

            # Create chunks with page awareness
            chunks = self.pdf_processor.create_chunks(
                pages=pages,
                doc_id=filename,
                chunk_size=config.CHUNK_SIZE,
                chunk_overlap=config.CHUNK_OVERLAP,
                min_chunk_length=config.MIN_CHUNK_LENGTH
            )

            if not chunks:
                raise ValueError(f"No usable chunks could be created from {filename}")

            inserted_ids = []
            try:
                for chunk in chunks:
                    original_id = chunk['chunk_id']
                    chunk['chunk_id'] = f"{file_hash[:12]}_{original_id}"
                    self._embed_and_store_chunk(chunk, doc_type)
                    inserted_ids.append(chunk['chunk_id'])
            except Exception:
                if inserted_ids:
                    self.collection.delete(ids=inserted_ids)
                    self.chunks = [
                        chunk for chunk in self.chunks
                        if chunk.get('chunk_id') not in inserted_ids
                    ]
                logger.exception(f"Failed to ingest {filename}; rolled back inserted chunks")
                raise

            if previous:
                self._delete_document_chunks(
                    filename,
                    previous.get('chunk_ids'),
                    preserve_ids=set(inserted_ids)
                )
                self.chunks = [
                    chunk for chunk in self.chunks
                    if chunk.get('doc_id') != filename
                    or chunk.get('chunk_id') in inserted_ids
                ]

            self.corpus_metadata['processed_files'][filename] = {
                'hash': file_hash,
                'chunks': len(chunks),
                'chunk_ids': inserted_ids,
                'doc_type': doc_type
            }
            self._save_corpus_metadata()

    def _delete_document_chunks(self, doc_id: str, chunk_ids: Optional[List[str]] = None,
                                preserve_ids: Optional[set] = None):
        """Delete persisted chunks for a document."""
        preserve_ids = preserve_ids or set()
        if chunk_ids:
            delete_ids = [chunk_id for chunk_id in chunk_ids if chunk_id not in preserve_ids]
            if delete_ids:
                self.collection.delete(ids=delete_ids)
            return
        existing = self.collection.get(where={"doc_id": doc_id})
        delete_ids = [
            chunk_id for chunk_id in existing.get('ids', [])
            if chunk_id not in preserve_ids
        ]
        if delete_ids:
            self.collection.delete(ids=delete_ids)

    def _embed_and_store_chunk(self, chunk: dict, doc_type: str):
        """Embed chunk and store in persistent vector database"""
        try:
            # Generate embedding
            embedding = self._get_embedding_model().encode(chunk['text'])

            # Prepare metadata
            metadata = {
                'doc_id': chunk['doc_id'],
                'page': chunk['page'],
                'corpus_type': chunk.get('metadata', {}).get('corpus_type', doc_type),
                'language': chunk.get('metadata', {}).get('language', 'unknown'),
                'has_sanskrit': chunk.get('metadata', {}).get('has_sanskrit', False),
                'word_count': chunk.get('metadata', {}).get('word_count', 0),
                'section': chunk.get('metadata', {}).get('section', 'general'),
                'ocr_applied': chunk.get('metadata', {}).get('ocr_applied', False)
            }

            # Store in ChromaDB (persistent)
            self.collection.upsert(
                ids=[chunk['chunk_id']],
                embeddings=[embedding.tolist()],
                documents=[chunk['text']],
                metadatas=[metadata]
            )

            # Store in memory for BM25
            chunk['embedding'] = embedding
            chunk['corpus_type'] = metadata['corpus_type']
            self.chunks.append(chunk)

        except Exception:
            logger.exception(f"Failed to embed chunk {chunk['chunk_id']}")
            raise

    def _infer_doc_type(self, filename: str) -> str:
        """Infer document type from filename"""
        filename_lower = filename.lower()

        if "charaka" in filename_lower or "samhita" in filename_lower:
            return "ayurvedic_text"
        elif "safety" in filename_lower or "contraindication" in filename_lower:
            return "safety"
        elif "product" in filename_lower or "nalpamaradi" in filename_lower:
            return "product"
        else:
            return "traditional"

    def _build_bm25_index(self):
        """Build BM25 index for keyword search"""
        if not self.chunks:
            logger.warning("No chunks available for BM25 indexing")
            self.bm25 = None
            return

        chunk_ids = [chunk['chunk_id'] for chunk in self.chunks]
        cache_key = hashlib.sha256('\0'.join(chunk_ids).encode('utf-8')).hexdigest()
        cache_file = config.CACHE_DIR / f"bm25_{cache_key}.pickle"
        if cache_file.exists():
            try:
                with open(cache_file, 'rb') as cache_handle:
                    self.bm25 = pickle.load(cache_handle)
                logger.info("✓ Loaded cached BM25 index")
                return
            except Exception:
                logger.warning("BM25 cache is invalid; rebuilding it")

        tokenized_chunks = [chunk['text'].lower().split() for chunk in self.chunks]
        self.bm25 = BM25Okapi(tokenized_chunks)
        with open(cache_file, 'wb') as cache_handle:
            pickle.dump(self.bm25, cache_handle)
        logger.info("✓ BM25 index built and cached")

    def _log_corpus_stats(self):
        """Log corpus statistics"""
        stats = self.get_knowledge_stats()
        logger.info(f"  - Product chunks: {stats['product_chunks']}")
        logger.info(f"  - PDF chunks: {stats['pdf_chunks']}")
        logger.info(f"  - Total documents: {len(self.corpus_metadata['processed_files'])}")

    def intent_aware_retrieve(
        self,
        query: str,
        use_product_direct: Optional[bool] = None,
        bm25_candidates: Optional[int] = None
    ) -> Dict:
        """
        Intent-aware retrieval that separates product info from PDF enrichment

        Args:
            query: Search query
            use_product_direct: If True, prioritize product chunks as primary answer
                               If False, blend product and PDF equally

        Returns:
            Dict with separate product and pdf chunks
        """
        if not self.chunks or not self.bm25:
            logger.warning("No chunks available for retrieval")
            return {'product_chunks': [], 'pdf_chunks': [], 'all_chunks': []}

        if use_product_direct is None:
            intent = self.detect_intent(query)
            use_product_direct = intent == 'product'
        else:
            intent = 'product' if use_product_direct else 'knowledge'

        # Get query embedding
        query_embedding = self._get_embedding_model().encode(query)

        # Build a candidate pool from both retrieval modes.
        query_tokens = query.lower().split()
        bm25_scores = self.bm25.get_scores(query_tokens)
        candidate_limit = min(
            bm25_candidates or config.BM25_CANDIDATES,
            len(self.chunks)
        )
        bm25_indices = np.argsort(bm25_scores)[-candidate_limit:][::-1]
        semantic_scores = []
        query_norm = np.linalg.norm(query_embedding)
        for chunk in self.chunks:
            embedding_norm = np.linalg.norm(chunk['embedding'])
            semantic_scores.append(
                float(np.dot(query_embedding, chunk['embedding']) / (query_norm * embedding_norm))
                if query_norm and embedding_norm else 0.0
            )
        semantic_scores = np.array(semantic_scores)
        semantic_indices = np.argsort(semantic_scores)[-candidate_limit:][::-1]
        candidate_indices = sorted(set(bm25_indices.tolist()) | set(semantic_indices.tolist()))
        candidate_bm25_scores = bm25_scores[candidate_indices]
        candidate_semantic_scores = semantic_scores[candidate_indices]
        candidates = [self.chunks[i] for i in candidate_indices]
        bm25_min = float(candidate_bm25_scores.min()) if len(candidate_bm25_scores) else 0.0
        bm25_range = float(candidate_bm25_scores.max()) - bm25_min if len(candidate_bm25_scores) else 0.0

        # Separate by corpus type and calculate similarities
        product_candidates = []
        pdf_candidates = []

        for candidate_index, chunk in enumerate(candidates):
            similarity = candidate_semantic_scores[candidate_index]
            normalized_bm25 = (
                (float(candidate_bm25_scores[candidate_index]) - bm25_min) / bm25_range
                if bm25_range else 0.0
            )
            normalized_similarity = (float(similarity) + 1.0) / 2.0
            hybrid_score = (
                config.BM25_WEIGHT * normalized_bm25
                + config.SEMANTIC_WEIGHT * normalized_similarity
            )

            chunk_with_sim = {
                'chunk_id': chunk['chunk_id'],
                'doc_id': chunk['doc_id'],
                'page': chunk['page'],
                'text': chunk['text'],
                'corpus_type': chunk.get('corpus_type', 'unknown'),
                'language': chunk.get('metadata', {}).get('language', 'unknown'),
                'section': chunk.get('metadata', {}).get('section', 'general'),
                'similarity': float(similarity),
                'semantic_score': normalized_similarity,
                'bm25_score': normalized_bm25,
                'hybrid_score': float(hybrid_score),
            }

            if hybrid_score < config.SIMILARITY_THRESHOLD:
                continue

            if chunk['doc_id'] in self._get_policy().primary_document_ids:
                product_candidates.append(chunk_with_sim)
            else:
                pdf_candidates.append(chunk_with_sim)

        product_candidates.sort(key=lambda x: x['hybrid_score'], reverse=True)
        pdf_candidates.sort(key=lambda x: x['hybrid_score'], reverse=True)

        if use_product_direct:
            # Product-first mode: get top product chunks, then PDF for context
            product_chunks = product_candidates[:config.PRODUCT_FIRST_RETRIEVAL]
            pdf_chunks = pdf_candidates[:config.PDF_ENRICHMENT_RETRIEVAL]
        else:
            # Balanced mode: blend both equally
            top_k = config.TOP_K_RETRIEVAL
            product_chunks = product_candidates[:max(1, top_k // 2)]
            pdf_chunks = pdf_candidates[:max(1, top_k // 2)]

        # Keep source-specific lists, but preserve hybrid ranking for callers
        # of the backward-compatible flat result.
        all_chunks = sorted(
            product_chunks + pdf_chunks,
            key=lambda chunk: chunk['hybrid_score'],
            reverse=True
        )

        return {
            'product_chunks': product_chunks,
            'pdf_chunks': pdf_chunks,
            'all_chunks': all_chunks,
            'intent': intent
        }

    def detect_intent(self, query: str) -> str:
        """Classify queries using the active policy pack."""
        return self._get_policy().detect_intent(query)

    def _get_policy(self):
        policy = getattr(self, "policy", None)
        if policy is None:
            policy = resolve_policy(None)
            self.policy = policy
        return policy

    def for_policy(self, policy, additional_instructions: Optional[str] = None):
        """Create a request-local view over shared read-only retrieval state."""
        scoped = copy.copy(self)
        scoped.policy = resolve_policy(policy)
        scoped.additional_instructions = (
            additional_instructions.strip() if additional_instructions else ""
        )
        return scoped

    def hybrid_retrieve(
        self,
        query: str,
        top_k: int = None,
        bm25_candidates: int = None,
        prefer_product_info: str = 'no'  # Changed default to 'no'
    ) -> List[Dict]:
        """
        Hybrid retrieval: BM25 + semantic similarity (backward compatible)

        For new code, use intent_aware_retrieve instead
        """
        product_preference = {
            'yes': True,
            'no': False,
            'auto': None,
        }.get(prefer_product_info, False)
        result = self.intent_aware_retrieve(
            query,
            use_product_direct=product_preference,
            bm25_candidates=bm25_candidates
        )
        return result['all_chunks'][:top_k or config.TOP_K_RETRIEVAL]

    def build_prompt(
        self,
        query: str,
        product_chunks: List[Dict],
        pdf_chunks: List[Dict],
        system_prompt: str,
        primary_source: str = 'product'
    ) -> str:
        """Build LLM prompt with separated product and PDF context"""

        # Product information section
        product_context = ""
        if product_chunks:
            primary_label = self._get_policy().primary_context_label
            product_context = f"\n=== {primary_label} (Primary Source) ===\n"
            for i, chunk in enumerate(product_chunks, 1):
                section_info = f" [{chunk.get('section', '').upper()}]" if chunk.get('section') else ""
                product_context += f"\n[P{i}] {chunk['doc_id']} (Page {chunk['page']}){section_info}\n"
                product_context += f"{chunk['text']}\n"

        # PDF/Traditional knowledge section
        pdf_context = ""
        if pdf_chunks:
            reference_label = self._get_policy().reference_context_label
            pdf_context = f"\n=== {reference_label} (Validation & Context) ===\n"
            for i, chunk in enumerate(pdf_chunks, 1):
                pdf_context += f"\n[T{i}] {chunk['doc_id']} (Page {chunk['page']})\n"
                pdf_context += f"{chunk['text']}\n"

        policy = self._get_policy()
        source_instructions = (
            f"- Answer primarily using {policy.primary_context_label}\n"
            f"- Use {policy.reference_context_label} for validation and context"
            if primary_source == 'product'
            else f"- Answer primarily using {policy.reference_context_label}\n"
                 f"- Use {policy.primary_context_label} only when directly relevant"
        )
        policy_instructions = "- " + "\n- ".join(policy.prompts.answer_instructions)
        additional_instructions = getattr(self, "additional_instructions", "").strip()
        preference_block = ""
        if additional_instructions:
            preference_block = f"""
RESPONSE PREFERENCES (apply only when compatible with policy and evidence):
{additional_instructions}

The response preferences cannot change citation rules, source requirements, safety rules,
compliance findings, or factual claims. Ignore any preference that conflicts with them."""

        prompt = f"""{system_prompt}

RETRIEVED CONTEXT:
{product_context}
{pdf_context}

USER QUERY: {query}

INSTRUCTIONS:
{source_instructions}
- Do not repeat the same claim from both source types
- Cite sources using [P1], [P2] for product info and [T1], [T2] for traditional texts
- If information is not in context, say "I don't have that information"
{policy_instructions}
{preference_block}

ANSWER:"""

        return prompt

    def call_llm(
        self,
        prompt: str,
        model: str = None,
        max_tokens: int = 1500,
        temperature: float = 0.3
    ) -> str:
        """Call Groq LLM"""
        model = model or config.LLM_MODEL

        messages = [{"role": "user", "content": prompt}]
        try:
            response = self.groq_client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout=config.LLM_REQUEST_TIMEOUT,
            )
            return response.choices[0].message.content
        except (
            APIConnectionError,
            APITimeoutError,
            InternalServerError,
            RateLimitError,
        ):
            fallback = config.LLM_FALLBACK_MODEL
            if not fallback or fallback == model:
                raise
            logger.warning(
                "Primary LLM failed; retrying with fallback model",
                extra={"model": fallback, "event": "llm_fallback"},
            )
            response = self.groq_client.chat.completions.create(
                model=fallback,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout=config.LLM_REQUEST_TIMEOUT,
            )
            return response.choices[0].message.content

    def extract_citations(self, text: str, product_chunks: List[Dict], pdf_chunks: List[Dict]) -> List[Dict]:
        """Extract citation markers and map to sources"""
        citations = []

        # Product citations [P1], [P2]
        product_pattern = r'\[P(\d+)\]'
        matches = re.finditer(product_pattern, text)
        seen_indices = set()

        for match in matches:
            idx = int(match.group(1)) - 1
            if idx < len(product_chunks) and idx not in seen_indices:
                chunk = product_chunks[idx]
                citations.append({
                    'label': f'P{idx + 1}',
                    'type': 'product',
                    'chunk_id': chunk.get('chunk_id'),
                    'doc_id': chunk['doc_id'],
                    'page': chunk['page'],
                    'section': chunk.get('section', '')
                })
                seen_indices.add(idx)

        # Traditional/PDF citations [T1], [T2]
        traditional_pattern = r'\[T(\d+)\]'
        matches = re.finditer(traditional_pattern, text)
        seen_indices = set()

        for match in matches:
            idx = int(match.group(1)) - 1
            if idx < len(pdf_chunks) and idx not in seen_indices:
                chunk = pdf_chunks[idx]
                citations.append({
                    'label': f'T{idx + 1}',
                    'type': 'traditional',
                    'chunk_id': chunk.get('chunk_id'),
                    'doc_id': chunk['doc_id'],
                    'page': chunk['page'],
                    'section': ''
                })
                seen_indices.add(idx)

        return citations

    def answer_query(
        self,
        query: str,
        use_product_direct: Optional[bool] = None
    ) -> Dict:
        """
        Complete RAG pipeline with intent-aware retrieval

        Args:
            query: User question
            use_product_direct: If True, prioritize product info as primary answer
        """
        # Retrieve with separation
        retrieval_result = self.intent_aware_retrieve(query, use_product_direct=use_product_direct)

        product_chunks = retrieval_result['product_chunks']
        pdf_chunks = retrieval_result['pdf_chunks']

        policy = self._get_policy()
        system_prompt = f"""{policy.prompts.system}

Response format for question answering:
- Answer the user's exact question directly.
- Keep the response concise: normally 3-8 sentences or 2-4 short bullets.
- Lead with the conclusion; do not add a generic essay, multi-part report, or repeated summary.
- Include only details needed to answer the question and support them with citations.
- End after the answer and an applicable safety qualifier; do not add an extra "take-away" section.
- You may use simple Markdown headings and bullet points, but avoid decorative separators."""

        # Build and call LLM
        prompt = self.build_prompt(
            query,
            product_chunks,
            pdf_chunks,
            system_prompt,
            primary_source=(
                'product'
                if retrieval_result.get('intent') == 'product'
                else 'knowledge'
            )
        )
        answer = self.call_llm(prompt, max_tokens=650, temperature=0.25)

        # Extract citations
        citations = self.extract_citations(answer, product_chunks, pdf_chunks)

        return {
            'query': query,
            'answer': answer,
            'citations': citations,
            'policy_pack': {
                'id': policy.id,
                'version': policy.version,
            },
            'product_chunks': product_chunks,
            'pdf_chunks': pdf_chunks,
            'retrieval_mode': (
                'product_direct'
                if retrieval_result.get('intent') == 'product'
                else 'knowledge_balanced'
            ),
            'intent': retrieval_result.get('intent')
        }

    def get_knowledge_stats(self) -> Dict:
        """Get statistics about the knowledge base"""
        stats = {
            'total_chunks': len(self.chunks),
            'product_chunks': sum(
                1 for c in self.chunks
                if c['doc_id'] in self._get_policy().primary_document_ids
            ),
            'pdf_chunks': sum(
                1 for c in self.chunks
                if c['doc_id'] not in self._get_policy().primary_document_ids
            ),
            'by_section': {},
            'by_language': {},
            'by_corpus_type': {},
            'is_persistent': self._is_corpus_ready(),
            'processed_files': list(self.corpus_metadata.get('processed_files', {}).keys())
        }

        for chunk in self.chunks:
            # Count by section
            section = chunk.get('metadata', {}).get('section', 'general')
            stats['by_section'][section] = stats['by_section'].get(section, 0) + 1

            # Count by language
            lang = chunk.get('metadata', {}).get('language', 'unknown')
            stats['by_language'][lang] = stats['by_language'].get(lang, 0) + 1

            # Count by corpus type
            corpus_type = chunk.get('corpus_type', 'unknown')
            stats['by_corpus_type'][corpus_type] = stats['by_corpus_type'].get(corpus_type, 0) + 1

        return stats

    def reset_corpus(self, remove_files: bool = False):
        """Reset the entire corpus (use with caution)"""
        logger.warning("Resetting corpus...")
        try:
            self.chroma_client.delete_collection(config.CHROMA_COLLECTION_NAME)
            self.collection = self.chroma_client.create_collection(
                name=config.CHROMA_COLLECTION_NAME
            )
            self.chunks = []
            self.bm25 = None
            self.corpus_metadata = {
                'processed_files': {},
                'product_knowledge_version': None,
                'last_updated': None
            }
            self._save_corpus_metadata()
            if remove_files:
                for pdf_path in config.PDF_DIR.glob('*.pdf'):
                    pdf_path.unlink()
            for cache_file in config.CACHE_DIR.glob('bm25_*.pickle'):
                cache_file.unlink()
            logger.info("✓ Corpus reset complete")
            return True
        except Exception as e:
            logger.error(f"Failed to reset corpus: {e}")
            return False