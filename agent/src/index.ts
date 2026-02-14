/**
 * Interactive REPL — the main entry point for the OpenClaw agent.
 *
 * Architecture: readline-driven Observe → Think → Act loop.
 *   OBSERVE: User types a message
 *   THINK:   Retrieve memory context, send to engine via Claude CLI
 *   ACT:     Display response, update state
 *
 * Replaces the original heartbeat timer loop with a conversational interface.
 */

import "dotenv/config";
import path from "node:path";
import readline from "node:readline";
import {
  Engine,
  type EngineConfig,
  type PermissionMode,
  type SendMessageOptions,
  EngineError,
  SessionCorruptedError,
  EngineTimeoutError,
} from "./engine.js";
import { Memory, type MemoryConfig } from "./memory.js";
import { SkillLoader, type SkillEntry } from "./skills/loader.js";

// ---------------------------------------------------------------------------
// Configuration (from .env)
// ---------------------------------------------------------------------------

interface ReplConfig {
  showUsage: boolean;
  showTiming: boolean;
  promptPrefix: string;
}

function loadConfig(): {
  engine: Partial<EngineConfig>;
  memory: MemoryConfig;
  repl: ReplConfig;
} {
  const workspaceDir = process.env.WORKSPACE_DIR ?? process.cwd();

  return {
    engine: {
      model: process.env.ENGINE_MODEL ?? "sonnet",
      appendSystemPrompt: process.env.ENGINE_SYSTEM_PROMPT,
      workingDirectory: workspaceDir,
      allowedTools: process.env.ENGINE_ALLOWED_TOOLS
        ?.split(",")
        .map((t) => t.trim())
        .filter(Boolean),
      maxTurns: process.env.ENGINE_MAX_TURNS
        ? parseInt(process.env.ENGINE_MAX_TURNS, 10)
        : undefined,
      timeoutMs: process.env.ENGINE_TIMEOUT_MS
        ? parseInt(process.env.ENGINE_TIMEOUT_MS, 10)
        : 300_000,
      permissionMode:
        (process.env.ENGINE_PERMISSION_MODE as PermissionMode | undefined) ??
        "skip",
    },
    memory: {
      workspaceDir,
      openaiApiKey: process.env.OPENAI_API_KEY,
      embeddingModel: process.env.EMBEDDING_MODEL,
    },
    repl: {
      showUsage: process.env.REPL_SHOW_USAGE !== "false",
      showTiming: process.env.REPL_SHOW_TIMING !== "false",
      promptPrefix: process.env.REPL_PROMPT ?? "> ",
    },
  };
}

// ---------------------------------------------------------------------------
// Slash commands
// ---------------------------------------------------------------------------

interface CommandResult {
  handled: boolean;
  quit?: boolean;
}

async function handleCommand(
  input: string,
  engine: Engine,
  memory: Memory,
  loadedSkills: readonly SkillEntry[],
): Promise<CommandResult> {
  const trimmed = input.trim();
  if (!trimmed.startsWith("/")) {
    return { handled: false };
  }

  const parts = trimmed.split(/\s+/);
  const cmd = parts[0]!.toLowerCase();
  const rest = trimmed.slice(cmd.length).trim();

  switch (cmd) {
    case "/quit":
    case "/exit":
    case "/q":
      return { handled: true, quit: true };

    case "/memory": {
      if (!rest) {
        console.log("Usage: /memory <query> -- search memory for relevant content");
        return { handled: true };
      }
      console.log(`Searching memory for: "${rest}"`);
      const results = await memory.search(rest);
      if (results.length === 0) {
        console.log("No results found.");
      } else {
        for (const r of results) {
          console.log(
            `\n  [${r.score.toFixed(2)}] ${r.path}:${r.startLine}-${r.endLine}`,
          );
          const snippetLines = r.snippet.split("\n").slice(0, 5);
          for (const line of snippetLines) {
            console.log(`    ${line}`);
          }
        }
        console.log();
      }
      return { handled: true };
    }

    case "/save": {
      if (!rest) {
        console.log("Usage: /save <text> -- save text to memory file");
        return { handled: true };
      }
      const filePath = await memory.save(rest);
      console.log(`Saved to: ${filePath}`);
      await memory.syncIndex();
      return { handled: true };
    }

    case "/reset": {
      const newId = engine.resetSession();
      memory.clearWorkingMemory();
      console.log(`Session reset. New session: ${newId}`);
      return { handled: true };
    }

    case "/remember": {
      const eqIndex = rest.indexOf("=");
      if (eqIndex === -1) {
        console.log("Usage: /remember key=value");
        return { handled: true };
      }
      const key = rest.slice(0, eqIndex).trim();
      const value = rest.slice(eqIndex + 1).trim();
      memory.addWorkingMemory(key, value);
      console.log(`Remembered: ${key} = ${value}`);
      return { handled: true };
    }

    case "/forget": {
      memory.clearWorkingMemory();
      console.log("Working memory cleared.");
      return { handled: true };
    }

    case "/status": {
      console.log(`Session: ${engine.sessionId}`);
      console.log(`Turns: ${engine.turnCount}`);
      const usage = engine.cumulativeUsage;
      console.log(
        `Tokens: in=${usage.inputTokens}, out=${usage.outputTokens}, total=${usage.totalTokens}`,
      );
      const wm = memory.getWorkingMemory();
      console.log(`Working memory: ${wm.size} entries`);
      return { handled: true };
    }

    case "/sync": {
      console.log("Syncing memory index...");
      const stats = await memory.syncIndex();
      console.log(
        `Indexed: ${stats.indexed}, unchanged: ${stats.skipped}, removed: ${stats.removed}`,
      );
      return { handled: true };
    }

    case "/skills": {
      if (loadedSkills.length === 0) {
        console.log("No skills loaded.");
      } else {
        console.log(`Skills (${loadedSkills.length}):`);
        for (const s of loadedSkills) {
          console.log(`  - ${s.name} (${s.content.length} chars)`);
        }
      }
      return { handled: true };
    }

    case "/help": {
      console.log("Commands:");
      console.log("  /quit, /exit, /q   -- Exit the REPL");
      console.log("  /memory <query>    -- Search memory");
      console.log("  /save <text>       -- Save text to memory");
      console.log("  /reset             -- Reset engine session");
      console.log("  /remember key=val  -- Add to working memory");
      console.log("  /forget            -- Clear working memory");
      console.log("  /status            -- Show session status");
      console.log("  /sync              -- Re-sync memory index");
      console.log("  /skills            -- Show loaded skills");
      console.log("  /help              -- Show this help");
      return { handled: true };
    }

    default:
      console.log(
        `Unknown command: ${cmd}. Type /help for available commands.`,
      );
      return { handled: true };
  }
}

// ---------------------------------------------------------------------------
// Permission handler (bridges engine callback to readline)
// ---------------------------------------------------------------------------

function createPermissionHandler(
  rl: readline.Interface,
): (prompt: string) => Promise<boolean> {
  return (prompt: string): Promise<boolean> => {
    return new Promise((resolve) => {
      console.log(`\n[Permission] ${prompt}`);
      rl.question("Allow? (y/n): ", (answer) => {
        resolve(answer.trim().toLowerCase() === "y");
      });
    });
  };
}

// ---------------------------------------------------------------------------
// Core REPL loop
// ---------------------------------------------------------------------------

async function runRepl(
  engine: Engine,
  memory: Memory,
  replConfig: ReplConfig,
  engineConfig: Partial<EngineConfig>,
  loadedSkills: readonly SkillEntry[],
): Promise<void> {
  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
    terminal: true,
  });

  const permissionMode = engineConfig.permissionMode ?? "skip";
  const permissionHandler =
    permissionMode === "interactive"
      ? createPermissionHandler(rl)
      : undefined;

  const askQuestion = (): Promise<string | null> => {
    return new Promise((resolve) => {
      rl.question(replConfig.promptPrefix, (answer) => {
        resolve(answer);
      });
      rl.once("close", () => resolve(null));
    });
  };

  console.log(
    'Type /help for commands, or just type a message. Ctrl+C to quit.\n',
  );

  while (true) {
    let input: string | null;
    try {
      input = await askQuestion();
    } catch {
      break;
    }

    // EOF (Ctrl+D)
    if (input === null) {
      console.log("\nGoodbye!");
      break;
    }

    const trimmed = input.trim();
    if (!trimmed) continue;

    // --- Slash commands ---
    const cmdResult = await handleCommand(trimmed, engine, memory, loadedSkills);
    if (cmdResult.handled) {
      if (cmdResult.quit) {
        console.log("Goodbye!");
        break;
      }
      continue;
    }

    // --- OBSERVE: User typed a message ---

    // --- THINK: Build memory context ---
    let context: string | undefined;
    try {
      const rawContext = await memory.formatContextForCli(trimmed);
      context = rawContext || undefined;
    } catch (err) {
      console.error(
        `[memory] Context error: ${err instanceof Error ? err.message : String(err)}`,
      );
    }

    // --- THINK: Send to engine ---
    try {
      const sendOpts: SendMessageOptions = {};
      if (permissionHandler) {
        sendOpts.onPermissionRequest = permissionHandler;
      }
      // Stream text as it arrives in non-skip modes
      if (permissionMode !== "skip") {
        sendOpts.onStreamText = (text: string) => {
          process.stdout.write(text);
        };
      }

      const response = await engine.sendMessage(trimmed, context, sendOpts);

      // --- ACT: Display response ---
      if (response.isError) {
        console.error(
          `\n[error] ${response.errorMessage ?? "Unknown error"}`,
        );
      } else if (permissionMode === "skip") {
        // Full text (wasn't streamed)
        console.log(`\n${response.text}\n`);
      } else {
        // Text was already streamed; just add trailing newline
        console.log("\n");
      }

      // Show metadata
      if (replConfig.showTiming) {
        console.log(
          `  [${response.durationMs}ms, turn ${engine.turnCount}]`,
        );
      }
      if (replConfig.showUsage && response.usage) {
        const u = response.usage;
        console.log(
          `  [tokens: in=${u.inputTokens}, out=${u.outputTokens}, cache_read=${u.cacheReadTokens}]`,
        );
      }
    } catch (err) {
      if (err instanceof SessionCorruptedError) {
        console.error("[engine] Session corrupted, resetting.");
        engine.resetSession();
      } else if (err instanceof EngineTimeoutError) {
        console.error(
          `[engine] Timeout: ${err.message}`,
        );
      } else if (err instanceof EngineError) {
        console.error(
          `[engine] Error: ${err.message}`,
        );
      } else {
        console.error(
          `[engine] Unexpected error: ${err instanceof Error ? err.message : String(err)}`,
        );
      }
    }
  }

  rl.close();
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

async function main(): Promise<void> {
  const config = loadConfig();

  console.log("[agent] OpenClaw Agent REPL");
  console.log(`[agent] Workspace: ${config.memory.workspaceDir}`);
  console.log(`[agent] Model: ${config.engine.model ?? "sonnet"}`);
  console.log(
    `[agent] Permission mode: ${config.engine.permissionMode ?? "skip"}`,
  );
  console.log(
    `[agent] Embeddings: ${config.memory.openaiApiKey ? "OpenAI" : "keyword-only"}`,
  );

  // Load skills
  const skillsDir =
    process.env.SKILLS_DIR ??
    path.join(config.memory.workspaceDir, "skills");
  const skillLoader = new SkillLoader({ skillsDir });
  const skills = await skillLoader.loadSkills();
  if (skills.length > 0) {
    console.log(`[agent] Skills: ${skills.map((s) => s.name).join(", ")}`);
    const skillPrompt = skillLoader.getSystemPrompt();
    const existing = config.engine.appendSystemPrompt ?? "";
    config.engine.appendSystemPrompt = existing
      ? `${existing}\n\n${skillPrompt}`
      : skillPrompt;
  } else {
    console.log("[agent] Skills: none");
  }

  // Initialize engine
  const engine = new Engine(config.engine);
  await engine.startSession();
  console.log(`[agent] Session: ${engine.sessionId}`);

  // Initialize memory
  const memory = new Memory(config.memory);
  await memory.syncIndex();

  // Graceful shutdown
  const shutdown = () => {
    console.log("\n[agent] Shutting down...");
    memory.close();
    process.exit(0);
  };
  process.on("SIGINT", shutdown);
  process.on("SIGTERM", shutdown);

  // Run the REPL
  await runRepl(engine, memory, config.repl, config.engine, skillLoader.loadedSkills);

  // Clean exit
  memory.close();
}

main().catch((err) => {
  console.error(
    `[agent] Fatal: ${err instanceof Error ? err.message : String(err)}`,
  );
  process.exit(1);
});
