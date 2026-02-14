/**
 * Claude CLI Engine — wraps the `claude` CLI (Claude Code) as a subprocess.
 *
 * Process model: each invocation is one-shot (`claude -p`).  Sessions persist
 * to disk automatically by the CLI.  Multi-turn continuity is achieved via
 * `--resume <session_id>`.
 *
 * Permission modes:
 *   - "skip":         Pass --dangerously-skip-permissions (all tools auto-approved)
 *   - "auto-approve": Use --allowedTools with a default list; auto-send y to any
 *                     remaining permission prompts detected in stdout
 *   - "interactive":  Forward permission prompts to a callback so the user decides
 *
 * Ported from the TypeScript reference implementation:
 *   - src/agents/cli-backends.ts      (DEFAULT_CLAUDE_BACKEND flag config)
 *   - src/agents/cli-runner.ts        (runCliAgent subprocess orchestration)
 *   - src/agents/cli-runner/helpers.ts (arg building, output parsing, session resolution)
 */

import { execFile, spawn, type ChildProcess } from "node:child_process";
import crypto from "node:crypto";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface TokenUsage {
  inputTokens: number;
  outputTokens: number;
  cacheReadTokens: number;
  cacheWriteTokens: number;
  totalTokens: number;
}

export interface EngineResponse {
  text: string;
  sessionId?: string;
  usage?: TokenUsage;
  durationMs: number;
  rawJson?: Record<string, unknown>;
  isError: boolean;
  errorMessage?: string;
}

export type PermissionMode = "skip" | "auto-approve" | "interactive";

export interface EngineConfig {
  cliCommand: string;
  model: string;
  systemPrompt?: string;
  appendSystemPrompt?: string;
  allowedTools?: string[];
  maxTurns?: number;
  maxBudgetUsd?: number;
  timeoutMs: number;
  workingDirectory?: string;
  permissionMode: PermissionMode;
  verbose: boolean;
  maxPromptArgChars: number;
  clearEnv: string[];
}

export interface SendMessageOptions {
  model?: string;
  systemPrompt?: string;
  timeoutMs?: number;
  /** Called when the CLI prompts for tool permission (interactive mode). */
  onPermissionRequest?: (prompt: string) => Promise<boolean>;
  /** Called with text chunks as they stream from the CLI (non-skip modes). */
  onStreamText?: (text: string) => void;
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

export class EngineError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "EngineError";
  }
}

export class CliNotFoundError extends EngineError {
  constructor(message: string) {
    super(message);
    this.name = "CliNotFoundError";
  }
}

export class AuthenticationError extends EngineError {
  constructor(message: string) {
    super(message);
    this.name = "AuthenticationError";
  }
}

export class SessionCorruptedError extends EngineError {
  constructor(message: string) {
    super(message);
    this.name = "SessionCorruptedError";
  }
}

export class EngineTimeoutError extends EngineError {
  constructor(message: string) {
    super(message);
    this.name = "EngineTimeoutError";
  }
}

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/** Default tools to auto-approve when permissionMode is "auto-approve". */
const DEFAULT_AUTO_APPROVE_TOOLS = [
  "Bash",
  "Read",
  "Write",
  "Edit",
  "Glob",
  "Grep",
  "WebFetch",
  "WebSearch",
  "TodoWrite",
];

/** Patterns that indicate a CLI permission prompt in stdout text. */
const PERMISSION_PATTERNS: RegExp[] = [
  /allow.*tool/i,
  /wants? to (?:use|run|execute|call)/i,
  /permission requested/i,
  /\[y\/n\]/i,
  /\(y\/n\)/i,
  /approve\s*\?/i,
  /do you want to allow/i,
];

// ---------------------------------------------------------------------------
// Defaults
// ---------------------------------------------------------------------------

export const DEFAULT_ENGINE_CONFIG: EngineConfig = {
  cliCommand: "claude",
  model: "sonnet",
  timeoutMs: 300_000,
  permissionMode: "skip",
  verbose: false,
  maxPromptArgChars: 100_000,
  clearEnv: ["ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY_OLD"],
};

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

export class Engine {
  private config: EngineConfig;
  private _sessionId: string | undefined;
  private _turnCount = 0;
  private _cumulativeUsage: TokenUsage = {
    inputTokens: 0,
    outputTokens: 0,
    cacheReadTokens: 0,
    cacheWriteTokens: 0,
    totalTokens: 0,
  };
  private _isStarted = false;

  constructor(config?: Partial<EngineConfig>) {
    this.config = { ...DEFAULT_ENGINE_CONFIG, ...config };
  }

  // -- Properties -----------------------------------------------------------

  get sessionId(): string | undefined {
    return this._sessionId;
  }

  get turnCount(): number {
    return this._turnCount;
  }

  get cumulativeUsage(): TokenUsage {
    return { ...this._cumulativeUsage };
  }

  get isStarted(): boolean {
    return this._isStarted;
  }

  // -- Core public methods --------------------------------------------------

  async startSession(sessionId?: string): Promise<string> {
    try {
      await execFileAsync(this.config.cliCommand, ["--version"], {
        timeout: 10_000,
      });
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      if (msg.includes("ENOENT") || msg.includes("not found")) {
        throw new CliNotFoundError(
          `CLI binary not found: '${this.config.cliCommand}'. Ensure Claude Code is installed and on PATH.`,
        );
      }
      throw new CliNotFoundError(`CLI version check failed: ${msg}`);
    }

    this._sessionId = sessionId ?? crypto.randomUUID();
    this._turnCount = 0;
    this._cumulativeUsage = {
      inputTokens: 0,
      outputTokens: 0,
      cacheReadTokens: 0,
      cacheWriteTokens: 0,
      totalTokens: 0,
    };
    this._isStarted = true;
    return this._sessionId;
  }

  async sendMessage(
    instruction: string,
    context?: string,
    opts?: SendMessageOptions,
  ): Promise<EngineResponse> {
    if (!this._isStarted) {
      throw new EngineError("Call startSession() before sendMessage().");
    }

    const prompt = buildPrompt(instruction, context);
    const useStdin = prompt.length > this.config.maxPromptArgChars;
    const isResume = this._turnCount > 0 && this._sessionId !== undefined;
    const useStreaming = this.config.permissionMode !== "skip";

    const args = this.buildArgs({
      prompt: useStdin ? undefined : prompt,
      isResume,
      modelOverride: opts?.model,
      systemPromptOverride: opts?.systemPrompt,
      useStreamJson: useStreaming,
    });

    const started = Date.now();
    const timeout = opts?.timeoutMs ?? this.config.timeoutMs;

    let rawOutput: string;
    if (useStreaming) {
      rawOutput = await this.runCliStreaming(
        args,
        useStdin ? prompt : undefined,
        timeout,
        opts?.onPermissionRequest,
        opts?.onStreamText,
      );
    } else {
      rawOutput = await this.runCli(
        args,
        useStdin ? prompt : undefined,
        timeout,
      );
    }

    const durationMs = Date.now() - started;
    const response = useStreaming
      ? parseStreamJsonResponse(rawOutput, durationMs)
      : parseResponse(rawOutput, durationMs);

    if (response.sessionId) {
      this._sessionId = response.sessionId;
    }
    this._turnCount += 1;
    if (response.usage) {
      this._cumulativeUsage = addUsage(this._cumulativeUsage, response.usage);
    }

    return response;
  }

  resetSession(): string {
    const oldId = this._sessionId;
    this._sessionId = crypto.randomUUID();
    this._turnCount = 0;
    this._cumulativeUsage = {
      inputTokens: 0,
      outputTokens: 0,
      cacheReadTokens: 0,
      cacheWriteTokens: 0,
      totalTokens: 0,
    };
    console.log(`[engine] Session reset: ${oldId} -> ${this._sessionId}`);
    return this._sessionId;
  }

  // -- Private methods ------------------------------------------------------

  private buildArgs(params: {
    prompt?: string;
    isResume: boolean;
    modelOverride?: string;
    systemPromptOverride?: string;
    useStreamJson?: boolean;
  }): string[] {
    const cfg = this.config;
    const outputFormat = params.useStreamJson ? "stream-json" : "json";
    const args: string[] = ["-p", "--output-format", outputFormat];

    // Permission handling
    if (cfg.permissionMode === "skip") {
      args.push("--dangerously-skip-permissions");
    }
    // For auto-approve: add default tools to --allowedTools (merged with user-specified)
    if (cfg.permissionMode === "auto-approve") {
      const userTools = cfg.allowedTools ?? [];
      const merged = [...new Set([...DEFAULT_AUTO_APPROVE_TOOLS, ...userTools])];
      args.push("--allowedTools", merged.join(","));
    }
    // For interactive: only add user-specified --allowedTools if any
    if (cfg.permissionMode === "interactive" && cfg.allowedTools && cfg.allowedTools.length > 0) {
      args.push("--allowedTools", cfg.allowedTools.join(","));
    }

    // Session: --resume on subsequent turns, --session-id on first
    if (params.isResume && this._sessionId) {
      args.push("--resume", this._sessionId);
    } else if (this._sessionId) {
      args.push("--session-id", this._sessionId);
    }

    // Model: only on first turn (mirrors helpers.ts:509)
    if (!params.isResume) {
      const model = params.modelOverride ?? cfg.model;
      if (model) {
        args.push("--model", model);
      }
    }

    // System prompt: only on first turn (mirrors systemPromptWhen: "first")
    if (!params.isResume) {
      const sp = params.systemPromptOverride ?? cfg.appendSystemPrompt;
      if (sp) {
        args.push("--append-system-prompt", sp);
      } else if (cfg.systemPrompt) {
        args.push("--system-prompt", cfg.systemPrompt);
      }
    }

    if (cfg.maxTurns !== undefined) {
      args.push("--max-turns", String(cfg.maxTurns));
    }
    if (cfg.maxBudgetUsd !== undefined) {
      args.push("--max-budget-usd", String(cfg.maxBudgetUsd));
    }
    // In skip mode, still add user-specified allowed tools
    if (cfg.permissionMode === "skip" && cfg.allowedTools && cfg.allowedTools.length > 0) {
      args.push("--allowedTools", cfg.allowedTools.join(","));
    }
    if (cfg.verbose) {
      args.push("--verbose");
    }

    // Prompt as final positional arg (if not piped via stdin)
    if (params.prompt !== undefined) {
      args.push(params.prompt);
    }

    return args;
  }

  private resolveEnv(): NodeJS.ProcessEnv {
    const env = { ...process.env };
    for (const key of this.config.clearEnv) {
      delete env[key];
    }
    return env;
  }

  /**
   * One-shot execution via execFile (skip mode).
   * Captures all stdout/stderr, returns when process exits.
   */
  private async runCli(
    args: string[],
    stdinData?: string,
    timeoutMs = 300_000,
  ): Promise<string> {
    const cmd = this.config.cliCommand;
    const env = this.resolveEnv();
    const cwd = this.config.workingDirectory;

    // If we need to pipe stdin, use spawn instead of execFile
    if (stdinData !== undefined) {
      return this.runCliWithStdin(args, stdinData, timeoutMs);
    }

    try {
      const { stdout, stderr } = await execFileAsync(cmd, args, {
        timeout: timeoutMs,
        cwd,
        env,
        maxBuffer: 50 * 1024 * 1024, // 50 MB
      });

      if (stderr && stderr.trim()) {
        console.error(`[engine] CLI stderr: ${stderr.trim().slice(0, 500)}`);
      }

      return stdout.trim();
    } catch (err: unknown) {
      this.handleExecError(err);
      throw err; // unreachable, handleExecError always throws
    }
  }

  /**
   * Stdin-piped execution via spawn (for large prompts in skip mode).
   */
  private runCliWithStdin(
    args: string[],
    stdinData: string,
    timeoutMs: number,
  ): Promise<string> {
    return new Promise((resolve, reject) => {
      const child = spawn(this.config.cliCommand, args, {
        cwd: this.config.workingDirectory,
        env: this.resolveEnv(),
        stdio: ["pipe", "pipe", "pipe"],
      });

      let stdout = "";
      let stderr = "";
      let killed = false;

      const timer = setTimeout(() => {
        killed = true;
        child.kill("SIGKILL");
        reject(
          new EngineTimeoutError(
            `CLI timed out after ${timeoutMs}ms. Partial: ${stdout.slice(0, 500)}`,
          ),
        );
      }, timeoutMs);

      child.stdout!.on("data", (chunk: Buffer) => {
        stdout += chunk.toString();
      });
      child.stderr!.on("data", (chunk: Buffer) => {
        stderr += chunk.toString();
      });

      child.on("error", (err) => {
        clearTimeout(timer);
        if (!killed) {
          if (err.message.includes("ENOENT")) {
            reject(
              new CliNotFoundError(
                `CLI binary not found: '${this.config.cliCommand}'.`,
              ),
            );
          } else {
            reject(new EngineError(`CLI spawn error: ${err.message}`));
          }
        }
      });

      child.on("close", (code) => {
        clearTimeout(timer);
        if (killed) return;
        if (code !== 0) {
          const errorText = (stderr || stdout || "").trim();
          try {
            classifyAndThrow(errorText || "CLI failed.", code ?? 1);
          } catch (e) {
            reject(e);
          }
          return;
        }
        resolve(stdout.trim());
      });

      // Write stdin and close
      child.stdin!.write(stdinData);
      child.stdin!.end();
    });
  }

  /**
   * Streaming execution via spawn (auto-approve / interactive modes).
   * Reads stdout line-by-line, detects permission prompts, and optionally
   * streams text to a callback.
   */
  private runCliStreaming(
    args: string[],
    stdinData: string | undefined,
    timeoutMs: number,
    onPermissionRequest?: (prompt: string) => Promise<boolean>,
    onStreamText?: (text: string) => void,
  ): Promise<string> {
    return new Promise((resolve, reject) => {
      const child = spawn(this.config.cliCommand, args, {
        cwd: this.config.workingDirectory,
        env: this.resolveEnv(),
        stdio: ["pipe", "pipe", "pipe"],
      });

      const collectedLines: string[] = [];
      let stderr = "";
      let killed = false;
      let lineBuffer = "";

      const timer = setTimeout(() => {
        killed = true;
        child.kill("SIGKILL");
        reject(
          new EngineTimeoutError(
            `CLI timed out after ${timeoutMs}ms.`,
          ),
        );
      }, timeoutMs);

      child.stderr!.on("data", (chunk: Buffer) => {
        stderr += chunk.toString();
      });

      child.stdout!.on("data", (chunk: Buffer) => {
        lineBuffer += chunk.toString();
        const lines = lineBuffer.split("\n");
        // Keep the last (possibly incomplete) line in the buffer
        lineBuffer = lines.pop() ?? "";

        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed) continue;
          collectedLines.push(trimmed);
          this.handleStreamLine(
            trimmed,
            child,
            onPermissionRequest,
            onStreamText,
          );
        }
      });

      child.on("error", (err) => {
        clearTimeout(timer);
        if (!killed) {
          if (err.message.includes("ENOENT")) {
            reject(
              new CliNotFoundError(
                `CLI binary not found: '${this.config.cliCommand}'.`,
              ),
            );
          } else {
            reject(new EngineError(`CLI spawn error: ${err.message}`));
          }
        }
      });

      child.on("close", (code) => {
        clearTimeout(timer);
        if (killed) return;

        // Flush any remaining buffer
        if (lineBuffer.trim()) {
          collectedLines.push(lineBuffer.trim());
        }

        if (code !== 0) {
          const errorText = (stderr || collectedLines.join("\n") || "").trim();
          try {
            classifyAndThrow(errorText || "CLI failed.", code ?? 1);
          } catch (e) {
            reject(e);
          }
          return;
        }

        resolve(collectedLines.join("\n"));
      });

      // Write stdin if needed, then close
      if (stdinData !== undefined) {
        child.stdin!.write(stdinData);
      }
      child.stdin!.end();
    });
  }

  /**
   * Process a single NDJSON line from stream-json output.
   * Detects permission prompts and streams text deltas.
   */
  private handleStreamLine(
    line: string,
    child: ChildProcess,
    onPermissionRequest?: (prompt: string) => Promise<boolean>,
    onStreamText?: (text: string) => void,
  ): void {
    // Try to parse as JSON
    let parsed: Record<string, unknown>;
    try {
      parsed = JSON.parse(line) as Record<string, unknown>;
    } catch {
      // Not JSON — check for text-based permission prompts
      if (isPermissionPrompt(line)) {
        this.handlePermission(line, child, onPermissionRequest);
      }
      return;
    }

    // Extract text from stream-json events and forward to callback
    const text = extractStreamText(parsed);
    if (text && onStreamText) {
      onStreamText(text);
    }

    // Check for permission-like content in structured events
    const rawText = JSON.stringify(parsed);
    if (isPermissionPrompt(rawText)) {
      this.handlePermission(rawText, child, onPermissionRequest);
    }
  }

  /**
   * Handle a detected permission prompt based on the configured mode.
   */
  private handlePermission(
    promptText: string,
    child: ChildProcess,
    onPermissionRequest?: (prompt: string) => Promise<boolean>,
  ): void {
    const mode = this.config.permissionMode;

    if (mode === "auto-approve") {
      child.stdin?.write("y\n");
      return;
    }

    if (mode === "interactive" && onPermissionRequest) {
      onPermissionRequest(promptText)
        .then((approved) => {
          child.stdin?.write(approved ? "y\n" : "n\n");
        })
        .catch(() => {
          child.stdin?.write("n\n");
        });
      return;
    }

    // Fallback: deny
    child.stdin?.write("n\n");
  }

  private handleExecError(err: unknown): never {
    if (err && typeof err === "object") {
      const e = err as {
        code?: string | number;
        killed?: boolean;
        stderr?: string;
        stdout?: string;
        message?: string;
      };

      if (e.killed || e.code === "ERR_CHILD_PROCESS_STDIO_MAXBUFFER") {
        throw new EngineTimeoutError(
          `CLI timed out or exceeded buffer. stderr: ${(e.stderr ?? "").slice(0, 500)}`,
        );
      }

      if (e.message?.includes("ENOENT")) {
        throw new CliNotFoundError(
          `CLI binary not found: '${this.config.cliCommand}'.`,
        );
      }

      const errorText = (e.stderr ?? e.stdout ?? e.message ?? "").trim();
      classifyAndThrow(errorText || "CLI failed.", typeof e.code === "number" ? e.code : 1);
    }

    throw new EngineError(`CLI failed: ${String(err)}`);
  }
}

// ---------------------------------------------------------------------------
// Helpers (module-level, exported for testing)
// ---------------------------------------------------------------------------

export function buildPrompt(
  instruction: string,
  context?: string,
): string {
  if (context) {
    return `<context>\n${context}\n</context>\n\n${instruction}`;
  }
  return instruction;
}

/**
 * Parse a single JSON response (--output-format json, skip mode).
 */
export function parseResponse(
  rawOutput: string,
  durationMs: number,
): EngineResponse {
  if (!rawOutput.trim()) {
    return {
      text: "",
      durationMs,
      isError: true,
      errorMessage: "Empty CLI output",
    };
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(rawOutput);
  } catch {
    return { text: rawOutput, durationMs, isError: false };
  }

  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    return { text: rawOutput, durationMs, isError: false };
  }

  const obj = parsed as Record<string, unknown>;

  const sessionId = pickSessionId(obj);
  const usage = parseUsage(obj.usage);
  const text =
    collectText(obj.message) ||
    collectText(obj.content) ||
    collectText(obj.result) ||
    collectText(obj);

  return {
    text: text.trim(),
    sessionId,
    usage,
    durationMs,
    rawJson: obj,
    isError: false,
  };
}

/**
 * Parse NDJSON output from --output-format stream-json.
 * Aggregates multiple JSON lines into a single EngineResponse.
 */
export function parseStreamJsonResponse(
  rawOutput: string,
  durationMs: number,
): EngineResponse {
  if (!rawOutput.trim()) {
    return {
      text: "",
      durationMs,
      isError: true,
      errorMessage: "Empty CLI output",
    };
  }

  const lines = rawOutput.split("\n").filter((l) => l.trim());
  const textParts: string[] = [];
  let sessionId: string | undefined;
  let usage: TokenUsage | undefined;
  let lastParsed: Record<string, unknown> | undefined;

  for (const line of lines) {
    let parsed: Record<string, unknown>;
    try {
      parsed = JSON.parse(line) as Record<string, unknown>;
    } catch {
      continue;
    }
    lastParsed = parsed;

    // Pick session_id from any line
    if (!sessionId) {
      sessionId = pickSessionId(parsed);
    }

    // Extract usage from result or message_stop events
    if (parsed.usage && !usage) {
      usage = parseUsage(parsed.usage);
    }

    const type = parsed.type as string | undefined;

    // Final result message
    if (type === "result") {
      const resultText =
        collectText(parsed.result) || collectText(parsed);
      if (resultText) textParts.push(resultText);
      if (!sessionId) {
        sessionId = parsed.session_id as string | undefined;
      }
      if (parsed.usage) {
        usage = parseUsage(parsed.usage) ?? usage;
      }
    }

    // Assistant message
    if (type === "assistant") {
      const msgText =
        collectText(parsed.message) || collectText(parsed.content);
      if (msgText) textParts.push(msgText);
    }
  }

  // Fallback: try the last JSON line as a complete response
  if (textParts.length === 0 && lastParsed) {
    const fallbackText =
      collectText(lastParsed.message) ||
      collectText(lastParsed.content) ||
      collectText(lastParsed.result) ||
      collectText(lastParsed);
    if (fallbackText) textParts.push(fallbackText);
    if (!sessionId) sessionId = pickSessionId(lastParsed);
    if (!usage && lastParsed.usage) usage = parseUsage(lastParsed.usage);
  }

  return {
    text: textParts.join("").trim(),
    sessionId,
    usage,
    durationMs,
    rawJson: lastParsed,
    isError: false,
  };
}

/** Check if a text line looks like a CLI permission prompt. */
function isPermissionPrompt(text: string): boolean {
  return PERMISSION_PATTERNS.some((re) => re.test(text));
}

/** Extract streamed text from a stream-json event object. */
function extractStreamText(parsed: Record<string, unknown>): string | null {
  // Direct content_block_delta
  if (parsed.type === "content_block_delta") {
    const delta = parsed.delta as Record<string, unknown> | undefined;
    if (delta?.type === "text_delta" && typeof delta.text === "string") {
      return delta.text;
    }
  }

  // Nested under event
  const event = parsed.event as Record<string, unknown> | undefined;
  if (event?.type === "content_block_delta") {
    const delta = event.delta as Record<string, unknown> | undefined;
    if (delta?.type === "text_delta" && typeof delta.text === "string") {
      return delta.text;
    }
  }

  return null;
}

/** Mirrors pickSessionId from helpers.ts:311-328 */
function pickSessionId(obj: Record<string, unknown>): string | undefined {
  for (const field of [
    "session_id",
    "sessionId",
    "conversation_id",
    "conversationId",
  ]) {
    const val = obj[field];
    if (typeof val === "string" && val.trim()) {
      return val.trim();
    }
  }
  return undefined;
}

/** Mirrors toUsage from helpers.ts:268-281 */
function parseUsage(raw: unknown): TokenUsage | undefined {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return undefined;
  const r = raw as Record<string, unknown>;

  const pick = (...keys: string[]): number => {
    for (const k of keys) {
      const v = r[k];
      if (typeof v === "number" && v > 0) return v;
    }
    return 0;
  };

  const input = pick("input_tokens", "inputTokens");
  const output = pick("output_tokens", "outputTokens");
  const cacheRead = pick(
    "cache_read_input_tokens",
    "cached_input_tokens",
    "cacheRead",
  );
  const cacheWrite = pick("cache_write_input_tokens", "cacheWrite");

  if (!input && !output && !cacheRead && !cacheWrite) return undefined;

  return {
    inputTokens: input,
    outputTokens: output,
    cacheReadTokens: cacheRead,
    cacheWriteTokens: cacheWrite,
    totalTokens: input + output,
  };
}

/** Mirrors collectText from helpers.ts:283-309 */
function collectText(value: unknown): string {
  if (!value) return "";
  if (typeof value === "string") return value;
  if (Array.isArray(value)) {
    return value.map((v) => collectText(v)).join("");
  }
  if (typeof value === "object" && value !== null) {
    const obj = value as Record<string, unknown>;
    if (typeof obj.text === "string") return obj.text;
    if (typeof obj.content === "string") return obj.content;
    if (Array.isArray(obj.content)) {
      return obj.content.map((v) => collectText(v)).join("");
    }
    if (obj.message && typeof obj.message === "object") {
      return collectText(obj.message);
    }
  }
  return "";
}

function addUsage(a: TokenUsage, b: TokenUsage): TokenUsage {
  return {
    inputTokens: a.inputTokens + b.inputTokens,
    outputTokens: a.outputTokens + b.outputTokens,
    cacheReadTokens: a.cacheReadTokens + b.cacheReadTokens,
    cacheWriteTokens: a.cacheWriteTokens + b.cacheWriteTokens,
    totalTokens: a.totalTokens + b.totalTokens,
  };
}

/** Mirrors classifyFailoverReason from pi-embedded-helpers.ts */
function classifyAndThrow(errorText: string, exitCode: number): never {
  const lower = errorText.toLowerCase();

  if (
    ["auth", "unauthorized", "forbidden", "api key", "token expired", "login"]
      .some((kw) => lower.includes(kw))
  ) {
    throw new AuthenticationError(
      `Authentication failed (exit ${exitCode}): ${errorText}`,
    );
  }

  if (
    ["session", "corrupt", "invalid session", "failed to load"]
      .some((kw) => lower.includes(kw))
  ) {
    throw new SessionCorruptedError(
      `Session corrupted (exit ${exitCode}): ${errorText}`,
    );
  }

  throw new EngineError(`CLI failed (exit ${exitCode}): ${errorText}`);
}
