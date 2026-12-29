"""Web UI server for utterance generation (stdlib only, no extra deps).

Serves a single-page HTML interface on localhost. The user selects a
speech frame and optional slot fillers; the model generates the rest.

Usage:
    uv run python -m m1_japanese_lm.chat --ckpt <ckpt> --serve --port 8000
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .core import (
    Frame,
    build_prefix,
    generate_utterance,
    lexicon_options,
    load_model,
)

_HTML = """<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>1M Japanese LM</title>
<style>
  :root { --bg: #1a1a2e; --fg: #eaeaea; --accent: #e94560; --card: #16213e; --border: #0f3460; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: -apple-system, 'Hiragino Sans', 'Noto Sans JP', sans-serif;
         background: var(--bg); color: var(--fg); line-height: 1.7; padding: 2rem; }
  .container { max-width: 720px; margin: 0 auto; }
  h1 { font-size: 1.4rem; margin-bottom: 0.2rem; }
  .subtitle { color: #888; font-size: 0.85rem; margin-bottom: 2rem; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px;
          padding: 1.5rem; margin-bottom: 1.5rem; }
  .card h2 { font-size: 0.95rem; color: var(--accent); margin-bottom: 1rem; }
  .row { display: flex; gap: 1rem; flex-wrap: wrap; margin-bottom: 0.8rem; }
  .field { flex: 1; min-width: 140px; }
  label { display: block; font-size: 0.8rem; color: #aaa; margin-bottom: 0.3rem; }
  select, input { width: 100%; padding: 0.5rem; border-radius: 6px;
                  border: 1px solid var(--border); background: var(--bg);
                  color: var(--fg); font-size: 0.9rem; }
  button { background: var(--accent); color: white; border: none; border-radius: 8px;
           padding: 0.7rem 2rem; font-size: 1rem; cursor: pointer; width: 100%; }
  button:hover { opacity: 0.9; }
  button:disabled { opacity: 0.5; cursor: wait; }
  #output { margin-top: 1.5rem; }
  .sentence { font-size: 1.3rem; padding: 1rem; background: var(--bg);
              border-radius: 8px; border-left: 3px solid var(--accent); margin-bottom: 0.8rem; }
  .tokens { font-family: monospace; font-size: 0.8rem; color: #888;
            word-break: break-all; line-height: 1.6; }
  .history-item { border-bottom: 1px solid var(--border); padding: 0.8rem 0; }
  .history-item:last-child { border-bottom: none; }
  .history-sentence { font-size: 1.05rem; }
  .history-tokens { font-family: monospace; font-size: 0.75rem; color: #666; margin-top: 0.3rem; }
  .slider-row { display: flex; align-items: center; gap: 1rem; }
  .slider-row input[type=range] { flex: 1; }
  .slider-val { min-width: 2.5rem; text-align: right; font-family: monospace; }
</style>
</head>
<body>
<div class="container">
  <h1>1M Japanese LM</h1>
  <div class="subtitle">100万パラメータの日本語言語モデル — 発話生成デモ</div>

  <div class="card">
    <h2>話枠（モデルへの与え）</h2>
    <div class="row">
      <div class="field">
        <label>文種</label>
        <select id="mood">
          <option value="declarative">平叙文</option>
          <option value="interrogative">疑問文</option>
        </select>
      </div>
      <div class="field">
        <label>敬体</label>
        <select id="politeness">
          <option value="plain">常体</option>
          <option value="polite">敬体</option>
        </select>
      </div>
      <div class="field">
        <label>時制</label>
        <select id="tense">
          <option value="nonpast">非過去</option>
          <option value="past">過去</option>
        </select>
      </div>
      <div class="field">
        <label>極性</label>
        <select id="polarity">
          <option value="affirmative">肯定</option>
          <option value="negative">否定</option>
        </select>
      </div>
    </div>
  </div>

  <div class="card">
    <h2>スロット指定（空欄＝モデルに任せる）</h2>
    <div class="row">
      <div class="field">
        <label>時間</label>
        <select id="time"><option value="">（モデルに任せる）</option></select>
      </div>
      <div class="field">
        <label>場所</label>
        <select id="location"><option value="">（モデルに任せる）</option></select>
      </div>
      <div class="field">
        <label>動詞</label>
        <select id="verb"><option value="">（モデルに任せる）</option></select>
      </div>
    </div>
    <div class="slider-row" style="margin-top: 0.8rem;">
      <label style="margin:0;">温度</label>
      <input type="range" id="temperature" min="0.1" max="1.5" step="0.1" value="1.0">
      <span class="slider-val" id="temp-val">1.0</span>
    </div>
    <div style="margin-top: 1rem;">
      <button id="generate" onclick="generate()">生成</button>
    </div>
  </div>

  <div id="output"></div>

  <div class="card" id="history-card" style="display:none;">
    <h2>履歴</h2>
    <div id="history"></div>
  </div>
</div>

<script>
let options = null;

async function loadOptions() {
  const res = await fetch('/api/options');
  options = await res.json();
  fillSelect('time', options.time_words);
  fillSelect('location', options.nouns.filter(n => n.category === 'place'));
  fillSelect('verb', options.verbs);
}

function fillSelect(id, items) {
  const sel = document.getElementById(id);
  for (const item of items) {
    const opt = document.createElement('option');
    opt.value = item.key;
    opt.textContent = item.japanese + ' (' + item.key + ')';
    sel.appendChild(opt);
  }
}

document.getElementById('temperature').addEventListener('input', e => {
  document.getElementById('temp-val').textContent = e.target.value;
});

async function generate() {
  const btn = document.getElementById('generate');
  btn.disabled = true;
  btn.textContent = '生成中...';
  const body = {
    mood: document.getElementById('mood').value,
    politeness: document.getElementById('politeness').value,
    tense: document.getElementById('tense').value,
    polarity: document.getElementById('polarity').value,
    time: document.getElementById('time').value || null,
    location: document.getElementById('location').value || null,
    verb: document.getElementById('verb').value || null,
    temperature: parseFloat(document.getElementById('temperature').value),
  };
  try {
    const res = await fetch('/api/generate', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (data.error) {
      showError(data.error);
    } else {
      showResult(data);
      addToHistory(data);
    }
  } catch (e) {
    showError(String(e));
  }
  btn.disabled = false;
  btn.textContent = '生成';
}

function showResult(data) {
  const sentence = data.japanese || '(invalid sequence — try again)';
  document.getElementById('output').innerHTML =
    '<div class="card"><h2>生成結果</h2>' +
    '<div class="sentence">' + escapeHtml(sentence) + '</div>' +
    '<div class="tokens">' + escapeHtml(data.full_tokens.join(' ')) + '</div></div>';
}

function showError(msg) {
  document.getElementById('output').innerHTML =
    '<div class="card"><h2>エラー</h2><div class="sentence" style="border-color:#e94560;">' +
    escapeHtml(msg) + '</div></div>';
}

function addToHistory(data) {
  const card = document.getElementById('history-card');
  card.style.display = 'block';
  const hist = document.getElementById('history');
  const item = document.createElement('div');
  item.className = 'history-item';
  const sentence = data.japanese || '(invalid)';
  item.innerHTML =
    '<div class="history-sentence">' + escapeHtml(sentence) + '</div>' +
    '<div class="history-tokens">' + escapeHtml(data.full_tokens.join(' ')) + '</div>';
  hist.prepend(item);
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

loadOptions();
</script>
</body>
</html>
"""


def make_handler(model, device):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass  # suppress request logging

        def _send_json(self, obj: dict, status: int = 200):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                body = _HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/options":
                self._send_json(lexicon_options())
            else:
                self._send_json({"error": "not found"}, 404)

        def do_POST(self):
            path = urlparse(self.path).path
            if path != "/api/generate":
                self._send_json({"error": "not found"}, 404)
                return
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length))
            try:
                frame = Frame(
                    mood=body.get("mood", "declarative"),
                    politeness=body.get("politeness", "plain"),
                    tense=body.get("tense", "nonpast"),
                    polarity=body.get("polarity", "affirmative"),
                )
                prefix, corrections = build_prefix(
                    frame,
                    time=body.get("time") or None,
                    location=body.get("location") or None,
                    verb=body.get("verb") or None,
                )
                result = generate_utterance(
                    model,
                    prefix,
                    temperature=float(body.get("temperature", 1.0)),
                    device=device,
                )
                self._send_json({
                    "japanese": result.japanese,
                    "full_tokens": result.full_tokens,
                    "prefix_tokens": result.prefix_tokens,
                    "continuation_tokens": result.continuation_tokens,
                    "corrections": [
                        {
                            "field": c.field,
                            "before": c.before,
                            "after": c.after,
                            "reason": c.reason,
                        }
                        for c in corrections
                    ],
                })
            except Exception as e:
                self._send_json({"error": str(e)}, 400)

    return Handler


def run_server(checkpoint: Path, host: str = "127.0.0.1", port: int = 8000, device: str = "auto"):
    print("Loading model...")
    model, dev = load_model(checkpoint, device)
    print(f"Loaded on {dev}.")
    server = HTTPServer((host, port), make_handler(model, dev))
    url = f"http://{host}:{port}"
    print(f"\n  Web UI: {url}\n  (Ctrl+C to stop)\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
