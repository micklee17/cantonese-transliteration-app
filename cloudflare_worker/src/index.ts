export interface Env {
  DB: D1Database;
  EXPORT_TOKEN: string;
  ALLOWED_ORIGINS?: string;
}

interface CollectPayload {
  input_text?: unknown;
  model_output?: unknown;
  stage?: unknown;
  model_version?: unknown;
  session_hash?: unknown;
}

const DEFAULT_ORIGINS = new Set<string>([
  "https://micklee17.github.io",
  "http://localhost:5173",
  "http://127.0.0.1:5173",
  "http://localhost:4173",
  "http://127.0.0.1:4173",
]);

const MAX_INPUT_LEN = 200;
const MAX_OUTPUT_LEN = 300;
const RATE_WINDOW_MS = 60_000;
const RATE_LIMIT_PER_WINDOW = 60;

function getAllowedOrigins(env: Env): Set<string> {
  if (!env.ALLOWED_ORIGINS) return DEFAULT_ORIGINS;
  const set = new Set<string>(DEFAULT_ORIGINS);
  for (const item of env.ALLOWED_ORIGINS.split(",")) {
    const trimmed = item.trim();
    if (trimmed) set.add(trimmed);
  }
  return set;
}

function corsHeaders(origin: string | null, env: Env): HeadersInit {
  const allowed = getAllowedOrigins(env);
  const headers: Record<string, string> = {
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, Authorization",
    "Access-Control-Max-Age": "86400",
    Vary: "Origin",
  };
  if (origin && allowed.has(origin)) {
    headers["Access-Control-Allow-Origin"] = origin;
  }
  return headers;
}

function scrubPii(text: string): string {
  return text
    .replace(/[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g, "<EMAIL>")
    .replace(/\b\d{8,}\b/g, "<NUM>")
    .replace(/(?:\+?\d[\d\s\-()]{6,}\d)/g, (m) => {
      const digits = m.replace(/\D/g, "").length;
      return digits >= 8 ? "<NUM>" : m;
    })
    .trim();
}

async function sha256Hex(value: string): Promise<string> {
  const buf = new TextEncoder().encode(value);
  const digest = await crypto.subtle.digest("SHA-256", buf);
  return Array.from(new Uint8Array(digest))
    .slice(0, 8)
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

function timingSafeEqual(a: string, b: string): boolean {
  const enc = new TextEncoder();
  const bufA = enc.encode(a);
  const bufB = enc.encode(b);
  if (bufA.length !== bufB.length) return false;
  let diff = 0;
  for (let i = 0; i < bufA.length; i++) {
    diff |= bufA[i] ^ bufB[i];
  }
  return diff === 0;
}

function jsonResponse(
  body: unknown,
  status: number,
  origin: string | null,
  env: Env
): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      ...corsHeaders(origin, env),
    },
  });
}

async function checkRateLimit(env: Env, ipHash: string): Promise<boolean> {
  const now = Date.now();
  const bucket = await env.DB.prepare(
    "SELECT window_start, count FROM rate_limits WHERE bucket_key = ?"
  )
    .bind(ipHash)
    .first<{ window_start: number; count: number }>();

  if (!bucket || now - bucket.window_start >= RATE_WINDOW_MS) {
    await env.DB.prepare(
      "INSERT OR REPLACE INTO rate_limits (bucket_key, window_start, count) VALUES (?, ?, 1)"
    )
      .bind(ipHash, now)
      .run();
    return true;
  }

  if (bucket.count >= RATE_LIMIT_PER_WINDOW) {
    return false;
  }

  await env.DB.prepare(
    "UPDATE rate_limits SET count = count + 1 WHERE bucket_key = ?"
  )
    .bind(ipHash)
    .run();
  return true;
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    const origin = request.headers.get("Origin");

    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: corsHeaders(origin, env) });
    }

    if (request.method === "GET" && url.pathname === "/health") {
      return jsonResponse({ ok: true }, 200, origin, env);
    }

    if (request.method === "POST" && url.pathname === "/api/collect") {
      const allowed = getAllowedOrigins(env);
      if (origin && !allowed.has(origin)) {
        return jsonResponse({ error: "forbidden_origin" }, 403, origin, env);
      }

      let payload: CollectPayload;
      try {
        payload = (await request.json()) as CollectPayload;
      } catch {
        return jsonResponse({ error: "invalid_json" }, 400, origin, env);
      }

      const rawInput =
        typeof payload.input_text === "string" ? payload.input_text.trim() : "";
      const rawOutput =
        typeof payload.model_output === "string"
          ? payload.model_output.trim()
          : "";
      const stage =
        typeof payload.stage === "string"
          ? payload.stage.slice(0, 32).replace(/[^a-zA-Z0-9_-]/g, "")
          : "unknown";
      const modelVersion =
        typeof payload.model_version === "string"
          ? payload.model_version.slice(0, 48).replace(/[^a-zA-Z0-9._-]/g, "")
          : "v2.2.0";
      const sessionHash =
        typeof payload.session_hash === "string"
          ? payload.session_hash.slice(0, 32).replace(/[^a-zA-Z0-9_-]/g, "")
          : "";

      if (
        !rawInput ||
        Array.from(rawInput).length > MAX_INPUT_LEN ||
        Array.from(rawOutput).length > MAX_OUTPUT_LEN
      ) {
        return jsonResponse({ error: "invalid_length" }, 400, origin, env);
      }

      const ip = request.headers.get("CF-Connecting-IP") || "anon";
      const ipHash = await sha256Hex(ip);
      const allowedRate = await checkRateLimit(env, ipHash);
      if (!allowedRate) {
        return jsonResponse({ error: "rate_limited" }, 429, origin, env);
      }

      const cleanInput = scrubPii(rawInput);
      const cleanOutput = scrubPii(rawOutput);
      if (!cleanInput) {
        return jsonResponse({ error: "empty_after_scrub" }, 400, origin, env);
      }

      await env.DB.prepare(
        "INSERT INTO telemetry_events (input_text, model_output, stage, model_version, session_hash) VALUES (?, ?, ?, ?, ?)"
      )
        .bind(cleanInput, cleanOutput, stage || "unknown", modelVersion || "v2.2.0", sessionHash)
        .run();

      return jsonResponse({ ok: true }, 202, origin, env);
    }

    if (request.method === "GET" && url.pathname === "/api/export") {
      const expected = env.EXPORT_TOKEN || "";
      const auth = request.headers.get("Authorization") || "";
      const prefix = "Bearer ";
      if (
        !expected ||
        !auth.startsWith(prefix) ||
        !timingSafeEqual(auth.slice(prefix.length), expected)
      ) {
        return jsonResponse({ error: "unauthorized" }, 401, origin, env);
      }

      const sinceId = Math.max(
        0,
        Number.parseInt(url.searchParams.get("since_id") || "0", 10) || 0
      );
      const limit = Math.min(
        5000,
        Math.max(1, Number.parseInt(url.searchParams.get("limit") || "1000", 10) || 1000)
      );

      const { results } = await env.DB.prepare(
        "SELECT id, input_text, model_output, stage, model_version, session_hash, created_at FROM telemetry_events WHERE id > ? ORDER BY id ASC LIMIT ?"
      )
        .bind(sinceId, limit)
        .all();

      const lines = (results || []).map((row) => JSON.stringify(row)).join("\n");
      return new Response(lines ? lines + "\n" : "", {
        status: 200,
        headers: {
          "Content-Type": "application/x-ndjson; charset=utf-8",
          "Cache-Control": "no-store",
        },
      });
    }

    return jsonResponse({ error: "not_found" }, 404, origin, env);
  },
};
