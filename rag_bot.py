import os
import re
import chromadb
import requests
from flask import Flask, request, jsonify, render_template_string

# ==================== КОНФИГ ====================
CHUNK_SIZE = 400        # символов в чанке
CHUNK_OVERLAP = 80      # перекрытие между чанками
TOP_K = 4               # сколько чанков достаём из базы


# ==================== ЧАНКИНГ ====================
def split_into_chunks(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """
    Режет текст на перекрывающиеся чанки по chunk_size символов.
    Старается резать по границам предложений/абзацев, а не посреди слова.
    """
    text = re.sub(r'\r\n', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text).strip()

    if not text:
        return []

    # Разбиваем на абзацы, затем собираем чанки
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]

    chunks = []
    current = ""

    for para in paragraphs:
        # Если абзац сам длиннее chunk_size — режем его по предложениям
        if len(para) > chunk_size:
            sentences = re.split(r'(?<=[.!?])\s+', para)
            for sent in sentences:
                if len(current) + len(sent) + 1 <= chunk_size:
                    current = (current + " " + sent).strip()
                else:
                    if current:
                        chunks.append(current)
                    # Если предложение само длиннее chunk_size — режем жёстко
                    while len(sent) > chunk_size:
                        chunks.append(sent[:chunk_size])
                        sent = sent[chunk_size - overlap:]
                    current = sent
        else:
            if len(current) + len(para) + 2 <= chunk_size:
                current = (current + "\n\n" + para).strip()
            else:
                if current:
                    chunks.append(current)
                current = para

    if current:
        chunks.append(current)

    # Добавляем перекрытие: каждый чанк начинается с хвоста предыдущего
    if overlap > 0 and len(chunks) > 1:
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            tail = chunks[i - 1][-overlap:]
            overlapped.append((tail + " " + chunks[i]).strip())
        chunks = overlapped

    return chunks


# ==================== RAG: ЗАГРУЗКА ====================
def load_knowledge_base():
    """
    Читает все .txt из knowledge_base/, режет на чанки,
    кладёт чанки в ChromaDB. Один раз.
    """
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection("demexam_knowledge")

    if collection.count() > 0:
        print(f"✅ База уже загружена: {collection.count()} чанков")
        return collection

    documents = []   # тексты чанков
    ids = []         # уникальные id
    metadatas = []   # откуда чанк

    for filename in sorted(os.listdir("knowledge_base")):
        if not filename.endswith(".txt"):
            continue

        filepath = os.path.join("knowledge_base", filename)
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()

        chunks = split_into_chunks(text)

        for i, chunk in enumerate(chunks):
            documents.append(chunk)
            ids.append(f"{filename}#chunk_{i}")
            metadatas.append({
                "source": filename,
                "chunk_index": i,
                "chunk_total": len(chunks)
            })

        print(f"  📄 {filename}: {len(chunks)} чанков")

    if not documents:
        print("⚠️  Папка knowledge_base/ пуста — нечего индексировать!")
        return collection

    collection.add(documents=documents, ids=ids, metadatas=metadatas)
    print(f"✅ Всего загружено чанков: {len(documents)}")
    return collection


# ==================== RAG: ПОИСК ====================
def retrieve_chunks(collection, question, top_k=TOP_K):
    """
    Ищет top_k наиболее релевантных чанков по эмбеддингу вопроса.
    Возвращает список (текст, источник, расстояние).
    """
    results = collection.query(
        query_texts=[question],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    chunks = []
    if results and results["documents"] and results["documents"][0]:
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        dists = results["distances"][0]
        for doc, meta, dist in zip(docs, metas, dists):
            chunks.append({
                "text": doc,
                "source": meta.get("source", "?"),
                "chunk_index": meta.get("chunk_index", 0),
                "distance": dist
            })
    return chunks


# ==================== LLM ====================
def ask_ollama(question, context_chunks):
    """
    Отправляет в LLM ТОЛЬКО найденные чанки (а не файлы целиком).
    """
    context = "\n\n---\n\n".join(
        f"[Источник: {c['source']}, чанк {c['chunk_index']}]\n{c['text']}"
        for c in context_chunks
    )

    prompt = f"""Ты — помощник студента на демэкзамене по специальности 09.02.13.
Отвечай на русском языке, опираясь ТОЛЬКО на приведённые ниже фрагменты из билетов.
Форматируй ответ в Markdown: списки, **жирный**, `код`, блоки ``` для кода.
Если во фрагментах нет ответа — честно скажи "В базе знаний нет ответа на этот вопрос".

ФРАГМЕНТЫ ИЗ БАЗЫ ЗНАНИЙ:
{context}

ВОПРОС СТУДЕНТА: {question}

ОТВЕТ:"""

    resp = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": "qwen2.5:1.5b", "prompt": prompt, "stream": False},
        timeout=180
    )
    return resp.json().get("response", "")


# ==================== FLASK ====================
app = Flask(__name__)
collection = load_knowledge_base()

HTML = r"""
<!DOCTYPE html>
<html lang="ru" data-theme="dark">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ИИ-помощник демэкзамена</title>
<style>
:root {
  --bg: #0f1117; --bg-sidebar: #171923; --bg-chat: #0f1117;
  --bg-msg-user: #1e40af; --bg-msg-bot: #1f2937; --bg-input: #1f2937;
  --border: #2d3748; --text: #e5e7eb; --text-muted: #9ca3af;
  --accent: #3b82f6; --accent-hover: #2563eb;
  --success: #10b981; --danger: #ef4444; --code-bg: #111827;
}
[data-theme="light"] {
  --bg: #ffffff; --bg-sidebar: #f7f7f8; --bg-chat: #ffffff;
  --bg-msg-user: #2563eb; --bg-msg-bot: #f3f4f6; --bg-input: #f3f4f6;
  --border: #e5e7eb; --text: #111827; --text-muted: #6b7280;
  --accent: #2563eb; --accent-hover: #1d4ed8;
  --success: #059669; --danger: #dc2626; --code-bg: #1f2937;
}
* { margin: 0; padding: 0; box-sizing: border-box; }
html, body { height: 100%; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  background: var(--bg); color: var(--text);
  display: flex; height: 100vh; overflow: hidden;
}
.sidebar {
  width: 280px; background: var(--bg-sidebar);
  border-right: 1px solid var(--border);
  display: flex; flex-direction: column; transition: transform 0.25s;
}
.sidebar.hidden { transform: translateX(-100%); margin-left: -280px; }
.sidebar-header { padding: 16px; border-bottom: 1px solid var(--border); }
.logo { font-size: 1.1em; font-weight: 700; margin-bottom: 12px; display: flex; align-items: center; gap: 8px; }
.new-chat-btn {
  width: 100%; padding: 11px; background: var(--accent); color: white;
  border: none; border-radius: 8px; font-size: 0.95em; font-weight: 600;
  cursor: pointer; display: flex; align-items: center; justify-content: center; gap: 8px;
  transition: background 0.15s;
}
.new-chat-btn:hover { background: var(--accent-hover); }
.chat-list { flex: 1; overflow-y: auto; padding: 8px; }
.chat-item {
  padding: 10px 12px; border-radius: 8px; cursor: pointer;
  display: flex; align-items: center; gap: 8px; margin-bottom: 4px;
  font-size: 0.9em; color: var(--text); transition: background 0.15s; position: relative;
}
.chat-item:hover { background: rgba(255,255,255,0.06); }
.chat-item.active { background: rgba(59,130,246,0.15); color: var(--accent); }
.chat-item .title { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.chat-item .actions { display: none; gap: 2px; }
.chat-item:hover .actions { display: flex; }
.chat-item .icon-btn {
  background: transparent; border: none; color: var(--text-muted);
  cursor: pointer; padding: 3px; border-radius: 4px; font-size: 0.85em;
}
.chat-item .icon-btn:hover { background: rgba(255,255,255,0.1); color: var(--text); }
.sidebar-footer {
  padding: 12px 16px; border-top: 1px solid var(--border);
  display: flex; justify-content: space-between; align-items: center;
  font-size: 0.8em; color: var(--text-muted);
}
.theme-toggle {
  background: transparent; border: 1px solid var(--border); color: var(--text);
  padding: 6px 10px; border-radius: 6px; cursor: pointer; font-size: 0.85em;
}
.theme-toggle:hover { background: rgba(255,255,255,0.05); }
.main { flex: 1; display: flex; flex-direction: column; background: var(--bg-chat); min-width: 0; }
.topbar {
  padding: 12px 20px; border-bottom: 1px solid var(--border);
  display: flex; align-items: center; gap: 12px; background: var(--bg-sidebar);
}
.menu-btn {
  background: transparent; border: none; color: var(--text);
  font-size: 1.3em; cursor: pointer; padding: 4px 8px; border-radius: 6px;
}
.menu-btn:hover { background: rgba(255,255,255,0.06); }
.topbar .chat-title {
  font-weight: 600; font-size: 0.95em; color: var(--text-muted);
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.status-dot {
  width: 8px; height: 8px; border-radius: 50%; background: var(--success);
  display: inline-block; margin-right: 6px; animation: pulse 2s infinite;
}
@keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.4; } }
.chat-container { flex: 1; overflow-y: auto; padding: 20px; }
.messages { max-width: 820px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; }
.msg { display: flex; gap: 12px; animation: fadeIn 0.2s ease; }
@keyframes fadeIn { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: translateY(0); } }
.avatar {
  width: 32px; height: 32px; border-radius: 6px; flex-shrink: 0;
  display: flex; align-items: center; justify-content: center;
  font-size: 1em; font-weight: 700; color: white;
}
.msg.user .avatar { background: #6366f1; }
.msg.bot .avatar { background: var(--success); }
.msg .body { flex: 1; min-width: 0; padding-top: 4px; }
.msg .author { font-size: 0.82em; font-weight: 600; color: var(--text-muted); margin-bottom: 4px; }
.msg .content { line-height: 1.65; font-size: 0.95em; word-wrap: break-word; }
.msg .content p { margin: 0 0 10px; }
.msg .content p:last-child { margin-bottom: 0; }
.msg .content ul, .msg .content ol { margin: 8px 0 8px 22px; }
.msg .content li { margin: 4px 0; }
.msg .content strong { color: var(--text); }
.msg .content code {
  background: var(--code-bg); padding: 2px 6px; border-radius: 4px;
  font-family: "Courier New", monospace; font-size: 0.88em; color: #fbbf24;
}
.msg .content pre {
  background: var(--code-bg); padding: 14px; border-radius: 8px;
  overflow-x: auto; margin: 10px 0; border: 1px solid var(--border);
}
.msg .content pre code { background: transparent; padding: 0; color: #e5e7eb; font-size: 0.85em; }
.sources {
  margin-top: 12px; padding: 10px 12px; background: rgba(59,130,246,0.08);
  border-left: 3px solid var(--accent); border-radius: 6px;
  font-size: 0.82em; color: var(--text-muted);
}
.sources b { color: var(--accent); }
.sources ul { margin: 6px 0 0 18px; }
.typing { display: inline-flex; gap: 4px; padding: 8px 0; }
.typing span {
  width: 6px; height: 6px; background: var(--text-muted);
  border-radius: 50%; animation: typing 1.2s infinite;
}
.typing span:nth-child(2) { animation-delay: 0.2s; }
.typing span:nth-child(3) { animation-delay: 0.4s; }
@keyframes typing {
  0%,60%,100% { transform: translateY(0); opacity: 0.4; }
  30% { transform: translateY(-6px); opacity: 1; }
}
.welcome { max-width: 820px; margin: 0 auto; text-align: center; padding: 60px 20px 20px; }
.welcome .big-logo { font-size: 3.5em; margin-bottom: 16px; }
.welcome h1 {
  font-size: 1.8em; margin-bottom: 10px;
  background: linear-gradient(135deg, #3b82f6, #10b981);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
}
.welcome p { color: var(--text-muted); margin-bottom: 30px; }
.suggestions {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
  gap: 10px; margin-top: 20px;
}
.suggestion {
  background: var(--bg-msg-bot); border: 1px solid var(--border);
  padding: 14px; border-radius: 10px; cursor: pointer; text-align: left;
  font-size: 0.88em; color: var(--text); transition: all 0.15s;
}
.suggestion:hover { border-color: var(--accent); transform: translateY(-2px); }
.input-area { padding: 16px 20px 20px; background: var(--bg-chat); }
.input-wrap {
  max-width: 820px; margin: 0 auto; display: flex; gap: 8px;
  background: var(--bg-input); border: 1px solid var(--border);
  border-radius: 12px; padding: 8px; transition: border-color 0.15s;
}
.input-wrap:focus-within { border-color: var(--accent); }
#msg {
  flex: 1; background: transparent; border: none; outline: none;
  color: var(--text); font-size: 0.95em; padding: 8px 10px;
  resize: none; max-height: 200px; font-family: inherit; line-height: 1.5;
}
#send {
  background: var(--accent); color: white; border: none;
  padding: 0 18px; border-radius: 8px; cursor: pointer;
  font-size: 0.95em; font-weight: 600; transition: background 0.15s;
}
#send:hover { background: var(--accent-hover); }
#send:disabled { background: var(--border); cursor: not-allowed; }
.hint { max-width: 820px; margin: 8px auto 0; font-size: 0.75em; color: var(--text-muted); text-align: center; }
@media (max-width: 768px) {
  .sidebar { position: fixed; left: 0; top: 0; bottom: 0; z-index: 100; }
  .sidebar.hidden { margin-left: 0; }
}
</style>
</head>
<body>

<aside class="sidebar" id="sidebar">
  <div class="sidebar-header">
    <div class="logo">🤖 ИИ-помощник</div>
    <button class="new-chat-btn" onclick="newChat()">＋ Новый чат</button>
  </div>
  <div class="chat-list" id="chatList"></div>
  <div class="sidebar-footer">
    <span>Qwen2.5 · RAG</span>
    <button class="theme-toggle" onclick="toggleTheme()" id="themeBtn">🌙</button>
  </div>
</aside>

<main class="main">
  <div class="topbar">
    <button class="menu-btn" onclick="toggleSidebar()">☰</button>
    <span class="status-dot"></span>
    <span class="chat-title" id="topbarTitle">Новый чат</span>
  </div>
  <div class="chat-container" id="chatContainer">
    <div class="messages" id="messages"></div>
  </div>
  <div class="input-area">
    <div class="input-wrap">
      <textarea id="msg" rows="1" placeholder="Задай вопрос по билетам…"></textarea>
      <button id="send" onclick="send()">Отправить</button>
    </div>
    <div class="hint">Enter — отправить · Shift+Enter — новая строка</div>
  </div>
</main>

<script>
const STORAGE_KEY = "demexam_chats_v1";
let chats = [];
let activeChatId = null;
let isSending = false;

function loadChats() {
  try { chats = JSON.parse(localStorage.getItem(STORAGE_KEY)) || []; }
  catch { chats = []; }
  if (chats.length === 0) newChat();
  else { activeChatId = chats[0].id; renderChatList(); renderMessages(); }
}
function saveChats() { localStorage.setItem(STORAGE_KEY, JSON.stringify(chats)); }

function newChat() {
  const chat = {
    id: "chat_" + Date.now() + "_" + Math.random().toString(36).slice(2, 7),
    title: "Новый чат", messages: [], createdAt: Date.now()
  };
  chats.unshift(chat);
  activeChatId = chat.id;
  saveChats(); renderChatList(); renderMessages();
  document.getElementById("msg").focus();
}
function selectChat(id) { activeChatId = id; renderChatList(); renderMessages(); }
function deleteChat(id, e) {
  e.stopPropagation();
  if (!confirm("Удалить этот чат?")) return;
  chats = chats.filter(c => c.id !== id);
  if (activeChatId === id) {
    if (chats.length === 0) newChat();
    else { activeChatId = chats[0].id; }
  }
  saveChats(); renderChatList(); renderMessages();
}
function renameChat(id, e) {
  e.stopPropagation();
  const chat = chats.find(c => c.id === id);
  if (!chat) return;
  const name = prompt("Новое название чата:", chat.title);
  if (name && name.trim()) { chat.title = name.trim(); saveChats(); renderChatList(); updateTopbar(); }
}
function getActiveChat() { return chats.find(c => c.id === activeChatId); }

function renderChatList() {
  const list = document.getElementById("chatList");
  list.innerHTML = chats.map(chat => `
    <div class="chat-item ${chat.id === activeChatId ? 'active' : ''}" onclick="selectChat('${chat.id}')">
      <span class="title">💬 ${escapeHtml(chat.title)}</span>
      <div class="actions">
        <button class="icon-btn" onclick="renameChat('${chat.id}', event)" title="Переименовать">✏️</button>
        <button class="icon-btn" onclick="deleteChat('${chat.id}', event)" title="Удалить">🗑️</button>
      </div>
    </div>
  `).join("");
  updateTopbar();
}
function updateTopbar() {
  const chat = getActiveChat();
  document.getElementById("topbarTitle").textContent = chat ? chat.title : "Новый чат";
}
function renderMessages() {
  const chat = getActiveChat();
  const container = document.getElementById("messages");
  if (!chat || chat.messages.length === 0) {
    container.innerHTML = `
      <div class="welcome">
        <div class="big-logo">🤖</div>
        <h1>Чем помочь на демэкзамене?</h1>
        <p>Задай вопрос по билетам — отвечу со ссылками на источники</p>
        <div class="suggestions">
          <button class="suggestion" onclick="quickAsk('Что такое RAG?')">📚 Что такое RAG?</button>
          <button class="suggestion" onclick="quickAsk('Чем отличается fine-tuning от RAG?')">🔄 Fine-tuning vs RAG</button>
          <button class="suggestion" onclick="quickAsk('Что нужно сдать на оценку 3?')">🎯 Что нужно на «3»?</button>
          <button class="suggestion" onclick="quickAsk('Какие команды Git нужно знать?')">🌿 Команды Git</button>
          <button class="suggestion" onclick="quickAsk('Как сохранить модель через joblib?')">💾 Сохранить модель</button>
          <button class="suggestion" onclick="quickAsk('Что такое матрица ошибок?')">📊 Матрица ошибок</button>
        </div>
      </div>`;
    return;
  }
  container.innerHTML = chat.messages.map(m => {
    const isUser = m.role === "user";
    let sourcesHtml = "";
    if (m.sources && m.sources.length) {
      sourcesHtml = `<div class="sources"><b>📚 Найденные чанки:</b><ul>` +
        m.sources.map(s => `<li><code>${escapeHtml(s)}</code></li>`).join("") +
        `</ul></div>`;
    }
    return `
      <div class="msg ${isUser ? 'user' : 'bot'}">
        <div class="avatar">${isUser ? '👨‍🎓' : '🤖'}</div>
        <div class="body">
          <div class="author">${isUser ? 'Студент' : 'ИИ-помощник'}</div>
          <div class="content">${isUser ? escapeHtml(m.text) : renderMarkdown(m.text)}</div>
          ${sourcesHtml}
        </div>
      </div>`;
  }).join("");
  scrollToBottom();
}
function scrollToBottom() {
  const c = document.getElementById("chatContainer");
  c.scrollTop = c.scrollHeight;
}

async function send() {
  if (isSending) return;
  const input = document.getElementById("msg");
  const text = input.value.trim();
  if (!text) return;
  const chat = getActiveChat();
  if (!chat) return;

  chat.messages.push({ role: "user", text });
  if (chat.messages.length === 1) {
    chat.title = text.length > 30 ? text.slice(0, 30) + "…" : text;
  }
  saveChats(); renderChatList(); renderMessages();
  input.value = ""; input.style.height = "auto";
  isSending = true;
  document.getElementById("send").disabled = true;

  const container = document.getElementById("messages");
  const typingEl = document.createElement("div");
  typingEl.className = "msg bot";
  typingEl.id = "typing";
  typingEl.innerHTML = `
    <div class="avatar">🤖</div>
    <div class="body">
      <div class="author">ИИ-помощник</div>
      <div class="typing"><span></span><span></span><span></span></div>
    </div>`;
  container.appendChild(typingEl);
  scrollToBottom();

  try {
    const resp = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: text })
    });
    const data = await resp.json();
    chat.messages.push({
      role: "bot",
      text: data.answer || "Не удалось получить ответ.",
      sources: data.sources || []
    });
    saveChats(); renderChatList(); renderMessages();
  } catch (err) {
    chat.messages.push({
      role: "bot",
      text: "⚠️ Ошибка соединения с Ollama. Проверь, что запущен `ollama serve`.",
      sources: []
    });
    saveChats(); renderMessages();
  } finally {
    isSending = false;
    document.getElementById("send").disabled = false;
    const t = document.getElementById("typing");
    if (t) t.remove();
    input.focus();
  }
}
function quickAsk(text) { document.getElementById("msg").value = text; send(); }

function renderMarkdown(text) {
  let html = escapeHtml(text);
  html = html.replace(/```(\w*)\n([\s\S]*?)```/g, (_, lang, code) => `<pre><code>${code.trim()}</code></pre>`);
  html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/\*([^*]+)\*/g, "<em>$1</em>");
  html = html.replace(/^### (.+)$/gm, "<h3>$1</h3>");
  html = html.replace(/^## (.+)$/gm, "<h2>$1</h2>");
  html = html.replace(/^# (.+)$/gm, "<h1>$1</h1>");
  html = html.replace(/^\s*[-*] (.+)$/gm, "<li>$1</li>");
  html = html.replace(/(<li>.*<\/li>\n?)+/g, m => `<ul>${m}</ul>`);
  html = html.split(/\n{2,}/).map(p => {
    if (/^<(h[1-6]|ul|ol|pre|li)/.test(p.trim())) return p;
    return `<p>${p.replace(/\n/g, "<br>")}</p>`;
  }).join("");
  return html;
}
function escapeHtml(s) {
  if (!s) return "";
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#039;");
}
function toggleSidebar() { document.getElementById("sidebar").classList.toggle("hidden"); }
function toggleTheme() {
  const html = document.documentElement;
  const next = html.getAttribute("data-theme") === "dark" ? "light" : "dark";
  html.setAttribute("data-theme", next);
  localStorage.setItem("theme", next);
  document.getElementById("themeBtn").textContent = next === "dark" ? "🌙" : "☀️";
}
document.getElementById("msg").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
});
document.getElementById("msg").addEventListener("input", function() {
  this.style.height = "auto";
  this.style.height = Math.min(this.scrollHeight, 200) + "px";
});
const savedTheme = localStorage.getItem("theme") || "dark";
document.documentElement.setAttribute("data-theme", savedTheme);
document.getElementById("themeBtn").textContent = savedTheme === "dark" ? "🌙" : "☀️";
loadChats();
</script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML)

@app.route('/ask', methods=['POST'])
def ask():
    question = request.json['question']

    # 1. Retrieval — достаём top-K чанков (а не файлы целиком)
    chunks = retrieve_chunks(collection, question, top_k=TOP_K)

    if not chunks:
        return jsonify({
            'answer': 'В базе знаний нет подходящих фрагментов. Попробуй переформулировать вопрос.',
            'sources': []
        })

    # 2. Generation — отдаём в LLM только найденные чанки
    answer = ask_ollama(question, chunks)

    # 3. Возвращаем источники в виде "файл#chunk_N"
    sources = [f"{c['source']}#chunk_{c['chunk_index']}" for c in chunks]

    return jsonify({'answer': answer, 'sources': sources})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080, debug=False)
