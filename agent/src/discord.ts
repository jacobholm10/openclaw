/**
 * Discord adapter — alternative entry point that connects the agent to Discord.
 *
 * Architecture:
 *   - Each Discord channel gets its own Engine session (independent conversation)
 *   - Responds to @mentions in guild channels, all messages in DMs
 *   - Shared Memory instance across all channels
 *   - Skills injected via appendSystemPrompt (same as REPL)
 *   - Permission mode forced to "skip" (no interactive prompts over Discord)
 */

import "dotenv/config";
import path from "node:path";
import {
  Client,
  Events,
  GatewayIntentBits,
  Partials,
  ChannelType,
  type Message,
} from "discord.js";
import {
  Engine,
  type EngineConfig,
  EngineError,
  SessionCorruptedError,
  EngineTimeoutError,
} from "./engine.js";
import { Memory, type MemoryConfig } from "./memory.js";
import { SkillLoader } from "./skills/loader.js";

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

interface DiscordConfig {
  engine: Partial<EngineConfig>;
  memory: MemoryConfig;
  token: string;
}

function loadConfig(): DiscordConfig {
  const token = process.env.DISCORD_TOKEN;
  if (!token) {
    console.error("[discord] DISCORD_TOKEN is required in .env");
    process.exit(1);
  }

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
      // Always skip permissions for Discord (no interactive terminal)
      permissionMode: "skip" as const,
    },
    memory: {
      workspaceDir,
      openaiApiKey: process.env.OPENAI_API_KEY,
      embeddingModel: process.env.EMBEDDING_MODEL,
    },
    token,
  };
}

// ---------------------------------------------------------------------------
// Session Manager — one Engine per channel
// ---------------------------------------------------------------------------

class SessionManager {
  private sessions = new Map<string, Engine>();
  private readonly engineConfig: Partial<EngineConfig>;

  constructor(engineConfig: Partial<EngineConfig>) {
    this.engineConfig = engineConfig;
  }

  async getOrCreate(channelId: string): Promise<Engine> {
    const existing = this.sessions.get(channelId);
    if (existing) return existing;

    const engine = new Engine(this.engineConfig);
    await engine.startSession();
    this.sessions.set(channelId, engine);
    return engine;
  }

  async reset(channelId: string): Promise<string> {
    const existing = this.sessions.get(channelId);
    if (existing) {
      return existing.resetSession();
    }
    const engine = new Engine(this.engineConfig);
    const sessionId = await engine.startSession();
    this.sessions.set(channelId, engine);
    return sessionId;
  }
}

// ---------------------------------------------------------------------------
// Message chunking (Discord 2000-char limit)
// ---------------------------------------------------------------------------

const DISCORD_MAX_LENGTH = 2000;

function chunkText(text: string, maxLength: number = DISCORD_MAX_LENGTH): string[] {
  if (text.length <= maxLength) return [text];

  const chunks: string[] = [];
  const lines = text.split("\n");
  let current = "";

  for (const line of lines) {
    // If a single line exceeds maxLength, hard-split it
    if (line.length > maxLength) {
      if (current) {
        chunks.push(current);
        current = "";
      }
      for (let i = 0; i < line.length; i += maxLength) {
        chunks.push(line.slice(i, i + maxLength));
      }
      continue;
    }

    // Check if adding this line would exceed the limit
    const separator = current ? "\n" : "";
    if (current.length + separator.length + line.length > maxLength) {
      if (current) chunks.push(current);
      current = line;
    } else {
      current += separator + line;
    }
  }

  if (current) chunks.push(current);
  return chunks;
}

// ---------------------------------------------------------------------------
// Message handler
// ---------------------------------------------------------------------------

async function handleMessage(
  message: Message,
  sessions: SessionManager,
  memory: Memory,
  client: Client,
): Promise<void> {
  // Ignore bot messages
  if (message.author.bot) return;

  const isDM =
    message.channel.type === ChannelType.DM ||
    message.channel.type === ChannelType.GroupDM;

  // In guilds: only respond when @mentioned
  if (!isDM) {
    if (!client.user || !message.mentions.has(client.user)) return;
  }

  // Strip the bot's mention from the message content
  const mentionPattern = client.user
    ? new RegExp(`<@!?${client.user.id}>`, "g")
    : null;
  const text = mentionPattern
    ? message.content.replace(mentionPattern, "").trim()
    : message.content.trim();

  // Skip empty messages (just a mention with no text)
  if (!text) return;

  // Show typing indicator
  const channel = message.channel;
  if (!channel.isTextBased() || channel.isVoiceBased()) return;
  try {
    if ("sendTyping" in channel) await channel.sendTyping();
  } catch {
    // Typing indicator is non-critical
  }

  const channelId = message.channel.id;

  try {
    // Get or create Engine session for this channel
    const engine = await sessions.getOrCreate(channelId);

    // Retrieve memory context
    let context: string | undefined;
    try {
      const rawContext = await memory.formatContextForCli(text);
      context = rawContext || undefined;
    } catch (err) {
      console.error(
        `[discord] Memory error: ${err instanceof Error ? err.message : String(err)}`,
      );
    }

    // Send to engine
    const response = await engine.sendMessage(text, context);

    if (response.isError) {
      await message.reply(
        `Something went wrong: ${response.errorMessage ?? "Unknown error"}`,
      );
      return;
    }

    // Chunk and send response
    const responseText = response.text || "(No response)";
    const chunks = chunkText(responseText);

    for (let i = 0; i < chunks.length; i++) {
      if (i === 0) {
        await message.reply(chunks[i]!);
      } else if ("send" in channel) {
        await channel.send(chunks[i]!);
      }
    }

    console.log(
      `[discord] #${channelId} ${message.author.tag}: ${text.slice(0, 80)}... → ${responseText.length} chars (${response.durationMs}ms)`,
    );
  } catch (err) {
    if (err instanceof SessionCorruptedError) {
      console.error(`[discord] Session corrupted for #${channelId}, resetting.`);
      await sessions.reset(channelId);
      await message.reply("Session was corrupted and has been reset. Please try again.");
    } else if (err instanceof EngineTimeoutError) {
      await message.reply("Request timed out. Please try again.");
    } else if (err instanceof EngineError) {
      console.error(`[discord] Engine error: ${err.message}`);
      await message.reply(`Engine error: ${err.message}`);
    } else {
      console.error(
        `[discord] Unexpected error: ${err instanceof Error ? err.message : String(err)}`,
      );
      await message.reply("An unexpected error occurred. Please try again.");
    }
  }
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

async function main(): Promise<void> {
  const config = loadConfig();
  const workspaceDir = config.memory.workspaceDir;

  console.log("[discord] OpenClaw Discord Adapter");
  console.log(`[discord] Workspace: ${workspaceDir}`);
  console.log(`[discord] Model: ${config.engine.model ?? "sonnet"}`);
  console.log(
    `[discord] Embeddings: ${config.memory.openaiApiKey ? "OpenAI" : "keyword-only"}`,
  );

  // Load skills
  const skillsDir =
    process.env.SKILLS_DIR ?? path.join(workspaceDir, "skills");
  const skillLoader = new SkillLoader({ skillsDir });
  const skills = await skillLoader.loadSkills();
  if (skills.length > 0) {
    console.log(`[discord] Skills: ${skills.map((s) => s.name).join(", ")}`);
    const skillPrompt = skillLoader.getSystemPrompt();
    const existing = config.engine.appendSystemPrompt ?? "";
    config.engine.appendSystemPrompt = existing
      ? `${existing}\n\n${skillPrompt}`
      : skillPrompt;
  } else {
    console.log("[discord] Skills: none");
  }

  // Initialize memory (shared across all channels)
  const memory = new Memory(config.memory);
  await memory.syncIndex();

  // Create session manager
  const sessions = new SessionManager(config.engine);

  // Create Discord client
  const client = new Client({
    intents: [
      GatewayIntentBits.Guilds,
      GatewayIntentBits.GuildMessages,
      GatewayIntentBits.DirectMessages,
      GatewayIntentBits.MessageContent,
    ],
    partials: [Partials.Channel], // Required for DM support
  });

  // Ready handler
  client.once(Events.ClientReady, (readyClient) => {
    console.log(`[discord] Logged in as ${readyClient.user.tag}`);
    console.log(`[discord] Guilds: ${readyClient.guilds.cache.size}`);
    console.log("[discord] Listening for mentions and DMs...");
  });

  // Message handler
  client.on(Events.MessageCreate, (message) => {
    handleMessage(message, sessions, memory, client).catch((err) => {
      console.error(
        `[discord] Unhandled error in message handler: ${err instanceof Error ? err.message : String(err)}`,
      );
    });
  });

  // Graceful shutdown
  const shutdown = () => {
    console.log("\n[discord] Shutting down...");
    client.destroy();
    memory.close();
    process.exit(0);
  };
  process.on("SIGINT", shutdown);
  process.on("SIGTERM", shutdown);

  // Login
  await client.login(config.token);
}

main().catch((err) => {
  console.error(
    `[discord] Fatal: ${err instanceof Error ? err.message : String(err)}`,
  );
  process.exit(1);
});
