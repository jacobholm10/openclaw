/**
 * SkillLoader — scans a directory for Markdown skill files and builds
 * a system prompt string to inject into the Claude CLI session.
 *
 * Each `.md` file in the skills directory becomes a `<skill>` XML block.
 * Files are sorted alphabetically for deterministic ordering.
 *
 * Simplified port of the OpenClaw skills system (src/agents/skills/).
 */

import fs from "node:fs";
import fsp from "node:fs/promises";
import path from "node:path";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface SkillEntry {
  /** Filename without extension (e.g. "python_expert") */
  name: string;
  /** Original filename (e.g. "python_expert.md") */
  filename: string;
  /** Raw markdown content */
  content: string;
}

export interface SkillLoaderConfig {
  /** Absolute path to the skills directory */
  skillsDir: string;
}

// ---------------------------------------------------------------------------
// SkillLoader
// ---------------------------------------------------------------------------

export class SkillLoader {
  private readonly skillsDir: string;
  private skills: SkillEntry[] = [];

  constructor(config: SkillLoaderConfig) {
    this.skillsDir = config.skillsDir;
  }

  /**
   * Scan the skills directory for `.md` files and load their contents.
   * Returns the loaded skill entries. Safe to call if the directory
   * does not exist (returns []).
   */
  async loadSkills(): Promise<SkillEntry[]> {
    if (!fs.existsSync(this.skillsDir)) {
      this.skills = [];
      return [];
    }

    const entries = await fsp.readdir(this.skillsDir, { withFileTypes: true });

    const mdFiles = entries
      .filter((e) => e.isFile() && e.name.endsWith(".md"))
      .map((e) => e.name)
      .sort();

    const loaded: SkillEntry[] = [];

    for (const filename of mdFiles) {
      const filePath = path.join(this.skillsDir, filename);
      const content = await fsp.readFile(filePath, "utf-8");
      const trimmed = content.trim();

      if (!trimmed) continue;

      loaded.push({
        name: path.basename(filename, ".md"),
        filename,
        content: trimmed,
      });
    }

    this.skills = loaded;
    return loaded;
  }

  /**
   * Build a system prompt string from loaded skills.
   * Each skill is wrapped in `<skill name="...">` XML tags.
   * Returns empty string if no skills are loaded.
   */
  getSystemPrompt(): string {
    if (this.skills.length === 0) return "";

    const sections = this.skills.map(
      (s) => `<skill name="${s.name}">\n${s.content}\n</skill>`,
    );

    return `<skills>\n${sections.join("\n\n")}\n</skills>`;
  }

  /** Read-only view of loaded skills. */
  get loadedSkills(): readonly SkillEntry[] {
    return this.skills;
  }
}
