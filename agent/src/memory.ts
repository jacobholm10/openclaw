/**
 * Memory — context manager with SQLite index, markdown-aware chunking,
 * OpenAI embeddings, and hybrid (vector + BM25) search.
 *
 * Ported from the OpenClaw memory subsystem:
 *   - src/memory/internal.ts          (chunkMarkdown, hashText, cosineSimilarity, listMemoryFiles)
 *   - src/memory/hybrid.ts            (buildFtsQuery, bm25RankToScore, mergeHybridResults)
 *   - src/memory/memory-schema.ts     (SQLite table definitions)
 *   - src/memory/manager-search.ts    (vector + keyword search)
 *   - src/memory/sync-memory-files.ts (hash-based dirty detection)
 */

import crypto from "node:crypto";
import fs from "node:fs/promises";
import fsSync from "node:fs";
import path from "node:path";
import Database from "better-sqlite3";
import type BetterSqlite3 from "better-sqlite3";

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

export interface MemoryConfig {
  /** Root workspace directory containing MEMORY.md and memory/ folder. */
  workspaceDir: string;
  /** SQLite database path. Defaults to <workspaceDir>/.memory/index.sqlite */
  dbPath?: string;
  /** OpenAI API key for embeddings. If absent, falls back to keyword-only. */
  openaiApiKey?: string;
  /** Embedding model. Defaults to text-embedding-3-small. */
  embeddingModel?: string;
  /** Embedding dimensions. Defaults to 1536 (text-embedding-3-small). */
  embeddingDims?: number;
  /** Chunking: max tokens per chunk. Defaults to 400. */
  chunkTokens?: number;
  /** Chunking: overlap tokens. Defaults to 80. */
  chunkOverlap?: number;
  /** Search: max results. Defaults to 6. */
  searchMaxResults?: number;
  /** Search: min score threshold. Defaults to 0.35. */
  searchMinScore?: number;
  /** Search: snippet max chars. Defaults to 700. */
  snippetMaxChars?: number;
  /** Hybrid search weights. Defaults to 0.6 vector, 0.4 keyword. */
  vectorWeight?: number;
  textWeight?: number;
}

export const DEFAULT_MEMORY_CONFIG: Required<
  Pick<
    MemoryConfig,
    | "embeddingModel"
    | "embeddingDims"
    | "chunkTokens"
    | "chunkOverlap"
    | "searchMaxResults"
    | "searchMinScore"
    | "snippetMaxChars"
    | "vectorWeight"
    | "textWeight"
  >
> = {
  embeddingModel: "text-embedding-3-small",
  embeddingDims: 1536,
  chunkTokens: 400,
  chunkOverlap: 80,
  searchMaxResults: 6,
  searchMinScore: 0.35,
  snippetMaxChars: 700,
  vectorWeight: 0.6,
  textWeight: 0.4,
};

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface MemorySearchResult {
  path: string;
  startLine: number;
  endLine: number;
  score: number;
  snippet: string;
}

interface MemoryFileEntry {
  relPath: string;
  absPath: string;
  mtimeMs: number;
  size: number;
  hash: string;
}

interface MemoryChunk {
  startLine: number;
  endLine: number;
  text: string;
  hash: string;
}

// ---------------------------------------------------------------------------
// Memory class
// ---------------------------------------------------------------------------

export class Memory {
  private config: MemoryConfig & typeof DEFAULT_MEMORY_CONFIG;
  private db: BetterSqlite3.Database;
  private ftsAvailable = false;
  private embeddingsEnabled: boolean;
  private workingMemory = new Map<string, string>();
  private providerModel: string;

  constructor(config: MemoryConfig) {
    this.config = { ...DEFAULT_MEMORY_CONFIG, ...config };
    this.embeddingsEnabled = !!this.config.openaiApiKey;
    this.providerModel = this.embeddingsEnabled
      ? `openai/${this.config.embeddingModel}`
      : "keyword-only";

    const dbPath =
      this.config.dbPath ??
      path.join(this.config.workspaceDir, ".memory", "index.sqlite");
    ensureDir(path.dirname(dbPath));
    this.db = new Database(dbPath);
    this.db.pragma("journal_mode = WAL");
    this.initSchema();
  }

  // -- Schema ---------------------------------------------------------------

  private initSchema(): void {
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS meta (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
      );
    `);
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS files (
        path TEXT PRIMARY KEY,
        hash TEXT NOT NULL,
        mtime INTEGER NOT NULL,
        size INTEGER NOT NULL
      );
    `);
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS chunks (
        id TEXT PRIMARY KEY,
        path TEXT NOT NULL,
        start_line INTEGER NOT NULL,
        end_line INTEGER NOT NULL,
        hash TEXT NOT NULL,
        model TEXT NOT NULL,
        text TEXT NOT NULL,
        embedding TEXT NOT NULL,
        updated_at INTEGER NOT NULL
      );
    `);
    this.db.exec(
      `CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(path);`,
    );

    // FTS5 table
    try {
      this.db.exec(`
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
          text,
          id UNINDEXED,
          path UNINDEXED,
          model UNINDEXED,
          start_line UNINDEXED,
          end_line UNINDEXED
        );
      `);
      this.ftsAvailable = true;
    } catch (err) {
      console.warn(
        `[memory] FTS5 not available: ${err instanceof Error ? err.message : String(err)}`,
      );
      this.ftsAvailable = false;
    }

    // Check if provider/model changed since last index
    const stored = this.db
      .prepare(`SELECT value FROM meta WHERE key = ?`)
      .get("provider_model") as { value: string } | undefined;
    if (stored && stored.value !== this.providerModel) {
      console.log(
        `[memory] Embedding model changed (${stored.value} -> ${this.providerModel}), full reindex needed.`,
      );
      this.db.exec(`DELETE FROM chunks`);
      this.db.exec(`DELETE FROM files`);
      if (this.ftsAvailable) {
        try {
          this.db.exec(`DELETE FROM chunks_fts`);
        } catch {}
      }
    }
    this.db
      .prepare(`INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)`)
      .run("provider_model", this.providerModel);
  }

  // -- Public API -----------------------------------------------------------

  /**
   * Sync the index from markdown files on disk.
   * Hash-based dirty detection: only re-chunks and re-embeds changed files.
   */
  async syncIndex(): Promise<{ indexed: number; skipped: number; removed: number }> {
    const files = await listMemoryFiles(this.config.workspaceDir);
    const entries = await Promise.all(
      files.map((absPath) => buildFileEntry(absPath, this.config.workspaceDir)),
    );

    let indexed = 0;
    let skipped = 0;

    const activePaths = new Set(entries.map((e) => e.relPath));

    for (const entry of entries) {
      const record = this.db
        .prepare(`SELECT hash FROM files WHERE path = ?`)
        .get(entry.relPath) as { hash: string } | undefined;
      if (record?.hash === entry.hash) {
        skipped += 1;
        continue;
      }
      await this.indexFile(entry);
      indexed += 1;
    }

    // Remove stale files
    let removed = 0;
    const staleRows = this.db
      .prepare(`SELECT path FROM files`)
      .all() as Array<{ path: string }>;
    for (const stale of staleRows) {
      if (activePaths.has(stale.path)) continue;
      this.db.prepare(`DELETE FROM files WHERE path = ?`).run(stale.path);
      this.db.prepare(`DELETE FROM chunks WHERE path = ?`).run(stale.path);
      if (this.ftsAvailable) {
        try {
          this.db
            .prepare(`DELETE FROM chunks_fts WHERE path = ?`)
            .run(stale.path);
        } catch {}
      }
      removed += 1;
    }

    console.log(
      `[memory] Sync complete: ${indexed} indexed, ${skipped} unchanged, ${removed} removed.`,
    );
    return { indexed, skipped, removed };
  }

  /**
   * Hybrid search across indexed memory. Returns scored results.
   */
  async search(
    query: string,
    maxResults?: number,
    minScore?: number,
  ): Promise<MemorySearchResult[]> {
    const limit = maxResults ?? this.config.searchMaxResults;
    const threshold = minScore ?? this.config.searchMinScore;
    const candidateMultiplier = 3;

    // Vector search (if embeddings available)
    let vectorResults: Array<{
      id: string;
      path: string;
      startLine: number;
      endLine: number;
      score: number;
      snippet: string;
    }> = [];

    if (this.embeddingsEnabled) {
      const queryVec = await this.embed([query]);
      if (queryVec.length > 0 && queryVec[0]!.length > 0) {
        vectorResults = this.vectorSearch(
          queryVec[0]!,
          candidateMultiplier * limit,
        );
      }
    }

    // Keyword search (if FTS available)
    let keywordResults: Array<{
      id: string;
      path: string;
      startLine: number;
      endLine: number;
      score: number;
      snippet: string;
    }> = [];

    if (this.ftsAvailable) {
      keywordResults = this.keywordSearch(query, candidateMultiplier * limit);
    }

    // Merge results
    let merged: MemorySearchResult[];
    if (vectorResults.length > 0 && keywordResults.length > 0) {
      merged = mergeHybridResults({
        vector: vectorResults.map((r) => ({ ...r, vectorScore: r.score })),
        keyword: keywordResults.map((r) => ({ ...r, textScore: r.score })),
        vectorWeight: this.config.vectorWeight,
        textWeight: this.config.textWeight,
      });
    } else if (vectorResults.length > 0) {
      merged = vectorResults;
    } else {
      merged = keywordResults;
    }

    return merged
      .filter((r) => r.score >= threshold)
      .slice(0, limit);
  }

  /**
   * Save content to a memory file. Appends if file exists.
   */
  async save(content: string, filename?: string): Promise<string> {
    const memoryDir = path.join(this.config.workspaceDir, "memory");
    ensureDir(memoryDir);

    const fname =
      filename ?? `${new Date().toISOString().slice(0, 10)}.md`;
    const filePath = path.join(memoryDir, fname);

    try {
      const existing = await fs.readFile(filePath, "utf-8");
      await fs.writeFile(filePath, `${existing.trimEnd()}\n\n${content}\n`);
    } catch {
      await fs.writeFile(filePath, `${content}\n`);
    }

    console.log(`[memory] Saved to ${fname}`);
    return filePath;
  }

  /**
   * Build the context string to pipe into the CLI engine.
   * This is the critical output method that bridges memory → engine.
   */
  async formatContextForCli(query?: string): Promise<string> {
    const sections: string[] = [];

    // Section 1: MEMORY.md (long-term curated memory)
    const memoryMdPath = path.join(this.config.workspaceDir, "MEMORY.md");
    try {
      const content = await fs.readFile(memoryMdPath, "utf-8");
      if (content.trim()) {
        sections.push(`== LONG-TERM MEMORY (MEMORY.md) ==\n${content.trim()}`);
      }
    } catch {}

    // Section 2: Relevant memories from search
    if (query) {
      const results = await this.search(query);
      if (results.length > 0) {
        const formatted = results
          .map(
            (r, i) =>
              `[${i + 1}] ${r.path}:${r.startLine}-${r.endLine} (score: ${r.score.toFixed(2)})\n${r.snippet}`,
          )
          .join("\n\n");
        sections.push(`== RELEVANT MEMORIES ==\n${formatted}`);
      }
    }

    // Section 3: Working memory (short-term session facts)
    if (this.workingMemory.size > 0) {
      const entries = Array.from(this.workingMemory.entries())
        .map(([key, value]) => `- ${key}: ${value}`)
        .join("\n");
      sections.push(`== WORKING MEMORY ==\n${entries}`);
    }

    return sections.join("\n\n");
  }

  /**
   * Add a fact to working memory (in-process, not persisted to disk).
   */
  addWorkingMemory(key: string, value: string): void {
    this.workingMemory.set(key, value);
  }

  /**
   * Get all working memory entries.
   */
  getWorkingMemory(): Map<string, string> {
    return new Map(this.workingMemory);
  }

  /**
   * Clear all working memory entries.
   */
  clearWorkingMemory(): void {
    this.workingMemory.clear();
  }

  /**
   * Close the database connection.
   */
  close(): void {
    this.db.close();
  }

  // -- Indexing (private) ---------------------------------------------------

  private async indexFile(entry: MemoryFileEntry): Promise<void> {
    const content = await fs.readFile(entry.absPath, "utf-8");
    const chunks = chunkMarkdown(content, {
      tokens: this.config.chunkTokens,
      overlap: this.config.chunkOverlap,
    });

    if (chunks.length === 0) {
      // Still record the file so we don't re-process it
      this.db
        .prepare(
          `INSERT OR REPLACE INTO files (path, hash, mtime, size) VALUES (?, ?, ?, ?)`,
        )
        .run(entry.relPath, entry.hash, entry.mtimeMs, entry.size);
      return;
    }

    // Embed all chunks (or use empty arrays if no embeddings)
    let embeddings: number[][];
    if (this.embeddingsEnabled) {
      const texts = chunks.map((c) => c.text);
      embeddings = await this.embed(texts);
    } else {
      embeddings = chunks.map(() => []);
    }

    // Delete old chunks for this file
    this.db.prepare(`DELETE FROM chunks WHERE path = ?`).run(entry.relPath);
    if (this.ftsAvailable) {
      try {
        this.db
          .prepare(`DELETE FROM chunks_fts WHERE path = ?`)
          .run(entry.relPath);
      } catch {}
    }

    // Insert new chunks
    const insertChunk = this.db.prepare(
      `INSERT OR REPLACE INTO chunks (id, path, start_line, end_line, hash, model, text, embedding, updated_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    );
    const insertFts = this.ftsAvailable
      ? this.db.prepare(
          `INSERT INTO chunks_fts (text, id, path, model, start_line, end_line)
           VALUES (?, ?, ?, ?, ?, ?)`,
        )
      : null;

    const now = Date.now();
    const insertAll = this.db.transaction(() => {
      for (let i = 0; i < chunks.length; i++) {
        const chunk = chunks[i]!;
        const embedding = embeddings[i] ?? [];
        const id = `${entry.relPath}:${chunk.startLine}-${chunk.endLine}:${chunk.hash.slice(0, 8)}`;

        insertChunk.run(
          id,
          entry.relPath,
          chunk.startLine,
          chunk.endLine,
          chunk.hash,
          this.providerModel,
          chunk.text,
          JSON.stringify(embedding),
          now,
        );

        if (insertFts) {
          insertFts.run(
            chunk.text,
            id,
            entry.relPath,
            this.providerModel,
            chunk.startLine,
            chunk.endLine,
          );
        }
      }

      // Update files table
      this.db
        .prepare(
          `INSERT OR REPLACE INTO files (path, hash, mtime, size) VALUES (?, ?, ?, ?)`,
        )
        .run(entry.relPath, entry.hash, entry.mtimeMs, entry.size);
    });
    insertAll();

    console.log(
      `[memory] Indexed ${entry.relPath}: ${chunks.length} chunks`,
    );
  }

  // -- Search (private) -----------------------------------------------------

  private vectorSearch(
    queryVec: number[],
    limit: number,
  ): Array<{
    id: string;
    path: string;
    startLine: number;
    endLine: number;
    score: number;
    snippet: string;
  }> {
    // In-process cosine similarity over all chunks (no sqlite-vec extension)
    const rows = this.db
      .prepare(
        `SELECT id, path, start_line, end_line, text, embedding
         FROM chunks WHERE model = ?`,
      )
      .all(this.providerModel) as Array<{
      id: string;
      path: string;
      start_line: number;
      end_line: number;
      text: string;
      embedding: string;
    }>;

    const scored = rows
      .map((row) => {
        const embedding = parseEmbedding(row.embedding);
        const score = cosineSimilarity(queryVec, embedding);
        return {
          id: row.id,
          path: row.path,
          startLine: row.start_line,
          endLine: row.end_line,
          score,
          snippet: row.text.slice(0, this.config.snippetMaxChars),
        };
      })
      .filter((r) => Number.isFinite(r.score));

    return scored.sort((a, b) => b.score - a.score).slice(0, limit);
  }

  private keywordSearch(
    query: string,
    limit: number,
  ): Array<{
    id: string;
    path: string;
    startLine: number;
    endLine: number;
    score: number;
    snippet: string;
  }> {
    if (!this.ftsAvailable) return [];

    const ftsQuery = buildFtsQuery(query);
    if (!ftsQuery) return [];

    try {
      const rows = this.db
        .prepare(
          `SELECT id, path, start_line, end_line, text,
                  bm25(chunks_fts) AS rank
             FROM chunks_fts
            WHERE chunks_fts MATCH ? AND model = ?
            ORDER BY rank ASC
            LIMIT ?`,
        )
        .all(ftsQuery, this.providerModel, limit) as Array<{
        id: string;
        path: string;
        start_line: number;
        end_line: number;
        text: string;
        rank: number;
      }>;

      return rows.map((row) => ({
        id: row.id,
        path: row.path,
        startLine: row.start_line,
        endLine: row.end_line,
        score: bm25RankToScore(row.rank),
        snippet: row.text.slice(0, this.config.snippetMaxChars),
      }));
    } catch {
      return [];
    }
  }

  // -- Embeddings (private) -------------------------------------------------

  private async embed(texts: string[]): Promise<number[][]> {
    if (!this.config.openaiApiKey || texts.length === 0) {
      return texts.map(() => []);
    }

    try {
      const response = await fetch(
        "https://api.openai.com/v1/embeddings",
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: `Bearer ${this.config.openaiApiKey}`,
          },
          body: JSON.stringify({
            model: this.config.embeddingModel,
            input: texts,
          }),
        },
      );

      if (!response.ok) {
        const body = await response.text();
        console.error(`[memory] OpenAI embeddings error ${response.status}: ${body.slice(0, 300)}`);
        return texts.map(() => []);
      }

      const json = (await response.json()) as {
        data: Array<{ embedding: number[]; index: number }>;
      };

      // Sort by index to match input order
      const sorted = json.data.sort((a, b) => a.index - b.index);
      return sorted.map((d) => d.embedding);
    } catch (err) {
      console.error(
        `[memory] Embedding request failed: ${err instanceof Error ? err.message : String(err)}`,
      );
      return texts.map(() => []);
    }
  }
}

// ---------------------------------------------------------------------------
// Exported helpers — ported faithfully from OpenClaw
// ---------------------------------------------------------------------------

/**
 * Markdown-aware chunking. Splits content into ~`tokens` token chunks with
 * `overlap` token overlap. Uses the 4 chars ≈ 1 token heuristic.
 *
 * Ported from src/memory/internal.ts:166-247
 */
export function chunkMarkdown(
  content: string,
  chunking: { tokens: number; overlap: number },
): MemoryChunk[] {
  const lines = content.split("\n");
  if (lines.length === 0) return [];

  const maxChars = Math.max(32, chunking.tokens * 4);
  const overlapChars = Math.max(0, chunking.overlap * 4);
  const chunks: MemoryChunk[] = [];

  let current: Array<{ line: string; lineNo: number }> = [];
  let currentChars = 0;

  const flush = () => {
    if (current.length === 0) return;
    const firstEntry = current[0];
    const lastEntry = current[current.length - 1];
    if (!firstEntry || !lastEntry) return;
    const text = current.map((e) => e.line).join("\n");
    chunks.push({
      startLine: firstEntry.lineNo,
      endLine: lastEntry.lineNo,
      text,
      hash: hashText(text),
    });
  };

  const carryOverlap = () => {
    if (overlapChars <= 0 || current.length === 0) {
      current = [];
      currentChars = 0;
      return;
    }
    let acc = 0;
    const kept: Array<{ line: string; lineNo: number }> = [];
    for (let i = current.length - 1; i >= 0; i--) {
      const entry = current[i];
      if (!entry) continue;
      acc += entry.line.length + 1;
      kept.unshift(entry);
      if (acc >= overlapChars) break;
    }
    current = kept;
    currentChars = kept.reduce((sum, e) => sum + e.line.length + 1, 0);
  };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i] ?? "";
    const lineNo = i + 1;
    const segments: string[] = [];
    if (line.length === 0) {
      segments.push("");
    } else {
      for (let start = 0; start < line.length; start += maxChars) {
        segments.push(line.slice(start, start + maxChars));
      }
    }
    for (const segment of segments) {
      const lineSize = segment.length + 1;
      if (currentChars + lineSize > maxChars && current.length > 0) {
        flush();
        carryOverlap();
      }
      current.push({ line: segment, lineNo });
      currentChars += lineSize;
    }
  }
  flush();
  return chunks;
}

/** SHA-256 hex hash. Ported from src/memory/internal.ts:146-148 */
export function hashText(value: string): string {
  return crypto.createHash("sha256").update(value).digest("hex");
}

/**
 * Cosine similarity between two vectors.
 * Ported from src/memory/internal.ts:279-298
 */
export function cosineSimilarity(a: number[], b: number[]): number {
  if (a.length === 0 || b.length === 0) return 0;
  const len = Math.min(a.length, b.length);
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < len; i++) {
    const av = a[i] ?? 0;
    const bv = b[i] ?? 0;
    dot += av * bv;
    normA += av * av;
    normB += bv * bv;
  }
  if (normA === 0 || normB === 0) return 0;
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

/**
 * Build an FTS5 MATCH query from raw text.
 * Extracts alphanumeric tokens and joins with AND.
 * Ported from src/memory/hybrid.ts:23-34
 */
export function buildFtsQuery(raw: string): string | null {
  const tokens =
    raw
      .match(/[A-Za-z0-9_]+/g)
      ?.map((t) => t.trim())
      .filter(Boolean) ?? [];
  if (tokens.length === 0) return null;
  const quoted = tokens.map((t) => `"${t.replaceAll('"', "")}"`);
  return quoted.join(" AND ");
}

/**
 * Convert BM25 rank (lower = better) to a 0–1 score.
 * Ported from src/memory/hybrid.ts:36-39
 */
export function bm25RankToScore(rank: number): number {
  const normalized = Number.isFinite(rank) ? Math.max(0, rank) : 999;
  return 1 / (1 + normalized);
}

/**
 * Merge vector and keyword search results with weighted scoring.
 * Ported from src/memory/hybrid.ts:41-115
 */
export function mergeHybridResults(params: {
  vector: Array<{
    id: string;
    path: string;
    startLine: number;
    endLine: number;
    snippet: string;
    vectorScore: number;
  }>;
  keyword: Array<{
    id: string;
    path: string;
    startLine: number;
    endLine: number;
    snippet: string;
    textScore: number;
  }>;
  vectorWeight: number;
  textWeight: number;
}): MemorySearchResult[] {
  const byId = new Map<
    string,
    {
      id: string;
      path: string;
      startLine: number;
      endLine: number;
      snippet: string;
      vectorScore: number;
      textScore: number;
    }
  >();

  for (const r of params.vector) {
    byId.set(r.id, {
      ...r,
      vectorScore: r.vectorScore,
      textScore: 0,
    });
  }

  for (const r of params.keyword) {
    const existing = byId.get(r.id);
    if (existing) {
      existing.textScore = r.textScore;
      if (r.snippet.length > 0) existing.snippet = r.snippet;
    } else {
      byId.set(r.id, {
        id: r.id,
        path: r.path,
        startLine: r.startLine,
        endLine: r.endLine,
        snippet: r.snippet,
        vectorScore: 0,
        textScore: r.textScore,
      });
    }
  }

  return Array.from(byId.values())
    .map((entry) => ({
      path: entry.path,
      startLine: entry.startLine,
      endLine: entry.endLine,
      score:
        params.vectorWeight * entry.vectorScore +
        params.textWeight * entry.textScore,
      snippet: entry.snippet,
    }))
    .sort((a, b) => b.score - a.score);
}

// ---------------------------------------------------------------------------
// File discovery — ported from src/memory/internal.ts:78-144
// ---------------------------------------------------------------------------

/**
 * Discover all markdown memory files in the workspace.
 * Looks for MEMORY.md, memory.md, and memory/**\/*.md.
 */
export async function listMemoryFiles(
  workspaceDir: string,
): Promise<string[]> {
  const result: string[] = [];
  const memoryFile = path.join(workspaceDir, "MEMORY.md");
  const altMemoryFile = path.join(workspaceDir, "memory.md");
  const memoryDir = path.join(workspaceDir, "memory");

  const addMarkdownFile = async (absPath: string) => {
    try {
      const stat = await fs.lstat(absPath);
      if (stat.isSymbolicLink() || !stat.isFile()) return;
      if (!absPath.endsWith(".md")) return;
      result.push(absPath);
    } catch {}
  };

  await addMarkdownFile(memoryFile);
  await addMarkdownFile(altMemoryFile);

  try {
    const dirStat = await fs.lstat(memoryDir);
    if (!dirStat.isSymbolicLink() && dirStat.isDirectory()) {
      await walkDir(memoryDir, result);
    }
  } catch {}

  // Deduplicate
  if (result.length <= 1) return result;
  const seen = new Set<string>();
  const deduped: string[] = [];
  for (const entry of result) {
    let key = entry;
    try {
      key = await fs.realpath(entry);
    } catch {}
    if (seen.has(key)) continue;
    seen.add(key);
    deduped.push(entry);
  }
  return deduped;
}

async function walkDir(dir: string, files: string[]): Promise<void> {
  const entries = await fs.readdir(dir, { withFileTypes: true });
  for (const entry of entries) {
    const full = path.join(dir, entry.name);
    if (entry.isSymbolicLink()) continue;
    if (entry.isDirectory()) {
      await walkDir(full, files);
      continue;
    }
    if (!entry.isFile()) continue;
    if (!entry.name.endsWith(".md")) continue;
    files.push(full);
  }
}

async function buildFileEntry(
  absPath: string,
  workspaceDir: string,
): Promise<MemoryFileEntry> {
  const stat = await fs.stat(absPath);
  const content = await fs.readFile(absPath, "utf-8");
  const hash = hashText(content);
  return {
    relPath: path.relative(workspaceDir, absPath).replace(/\\/g, "/"),
    absPath,
    mtimeMs: stat.mtimeMs,
    size: stat.size,
    hash,
  };
}

function ensureDir(dir: string): void {
  try {
    fsSync.mkdirSync(dir, { recursive: true });
  } catch {}
}

function parseEmbedding(raw: string): number[] {
  try {
    const parsed = JSON.parse(raw) as number[];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}
