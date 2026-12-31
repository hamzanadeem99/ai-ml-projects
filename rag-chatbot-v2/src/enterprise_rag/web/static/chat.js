(() => {
  'use strict';

  const MAX_HISTORY = 6;
  const KEY_NAME = 'rag_access_key';
  const MARKER = /(\[\s*S\d+(?:\s*[,;]\s*S\d+)*\s*\])/gi;

  const $ = (id) => document.getElementById(id);
  const logEl = $('log');
  const composer = $('composer');
  const input = $('question');
  const sendBtn = $('send');
  const resetBtn = $('reset');
  const keyForm = $('keygate');
  const keyInput = $('key-input');
  const keyNote = $('key-note');

  const state = {
    config: { app_name: 'Knowledge Assistant', welcome_message: '', requires_key: false, max_question_chars: 2000 },
    key: readKey(),
    history: [],
    busy: false,
    turns: 0,
  };

  function readKey() {
    try { return sessionStorage.getItem(KEY_NAME) || ''; } catch (e) { return ''; }
  }

  function storeKey(value) {
    try {
      if (value) sessionStorage.setItem(KEY_NAME, value);
      else sessionStorage.removeItem(KEY_NAME);
    } catch (e) { /* storage unavailable: the key lives only in memory */ }
  }

  // Text from the server is always set with textContent, so it can never be parsed as markup.
  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function headers() {
    const h = { 'Content-Type': 'application/json' };
    if (state.key) h['X-API-Key'] = state.key;
    return h;
  }

  const scrollToEnd = () => { logEl.scrollTop = logEl.scrollHeight; };

  function fitInput() {
    input.style.height = 'auto';
    input.style.height = Math.min(input.scrollHeight, 160) + 'px';
  }

  function setBusy(busy) {
    state.busy = busy;
    sendBtn.disabled = busy;
    input.disabled = busy;
    if (!busy) input.focus();
  }

  function applyGate() {
    const locked = state.config.requires_key && !state.key;
    keyForm.hidden = !locked;
    composer.hidden = locked;
    if (locked) keyInput.focus();
  }

  function resetChat() {
    state.history = [];
    logEl.textContent = '';
    if (state.config.welcome_message) logEl.append(el('p', 'welcome', state.config.welcome_message));
  }

  function renderWithCitations(text, numberById, turnId) {
    const frag = document.createDocumentFragment();
    text.split(MARKER).forEach((part) => {
      if (!part) return;
      if (!/^\[\s*S\d+/i.test(part)) {
        frag.append(document.createTextNode(part));
        return;
      }
      const ids = (part.match(/S\d+/gi) || []).map((s) => s.toUpperCase());
      const group = el('sup', 'cites');
      ids.forEach((id) => {
        const n = numberById[id];
        if (!n) return;
        if (group.childNodes.length) group.append(document.createTextNode(','));
        const button = el('button', 'cite', String(n));
        button.type = 'button';
        button.setAttribute('aria-label', 'Source ' + n);
        button.addEventListener('click', () => openSource(turnId, n));
        group.append(button);
      });
      if (group.childNodes.length) frag.append(group);
    });
    return frag;
  }

  function openSource(turnId, n) {
    const item = document.getElementById('src-' + turnId + '-' + n);
    if (!item) return;
    const details = item.closest('details');
    if (details) details.open = true;
    item.focus();
  }

  function renderSources(citations, turnId) {
    const details = el('details', 'sources');
    details.append(el('summary', '', 'Sources (' + citations.length + ')'));
    const list = el('ol');
    citations.forEach((c, i) => {
      const item = el('li');
      item.id = 'src-' + turnId + '-' + (i + 1);
      item.tabIndex = -1;
      item.append(el('span', 'src-title', [c.title, c.section].filter(Boolean).join(' \u203A ')));
      const where = c.page ? c.doc_id + ', page ' + c.page : c.doc_id;
      item.append(document.createTextNode(' '), el('span', 'src-file', '(' + where + ')'));
      item.append(el('p', 'snippet', c.snippet));
      list.append(item);
    });
    details.append(list);
    return details;
  }

  function renderFeedback(requestId, question, answer) {
    const box = el('div', 'feedback');
    box.append(el('span', '', 'Was this helpful?'));
    const send = async (rating) => {
      box.textContent = '';
      const note = el('span', '', 'Sending\u2026');
      note.setAttribute('role', 'status');
      box.append(note);
      try {
        const res = await fetch('/v1/feedback', {
          method: 'POST',
          headers: headers(),
          body: JSON.stringify({ request_id: requestId, rating, question, answer }),
        });
        note.textContent = res.ok ? 'Thanks for the feedback.' : 'Feedback could not be sent.';
      } catch (e) {
        note.textContent = 'Feedback could not be sent.';
      }
    };
    [['up', 'Yes'], ['down', 'No']].forEach(([rating, label]) => {
      const button = el('button', 'quiet', label);
      button.type = 'button';
      button.setAttribute('aria-label', rating === 'up' ? 'This answer was helpful' : 'This answer was not helpful');
      button.addEventListener('click', () => send(rating));
      box.append(button);
    });
    return box;
  }

  function renderAnswer(turn, turnId, question, data) {
    const wrap = el('div', 'answer');
    if (data.answered) {
      const numberById = {};
      data.citations.forEach((c, i) => { numberById[c.id] = i + 1; });
      const text = el('p', 'a');
      text.append(renderWithCitations(data.answer, numberById, turnId));
      wrap.append(text);
      if (data.citations.length) wrap.append(renderSources(data.citations, turnId));
    } else {
      const notice = el('div', 'notice');
      notice.append(el('p', 'notice-title', 'Not found in the documents'), el('p', 'notice-body', data.answer));
      wrap.append(notice);
    }
    wrap.append(renderFeedback(data.request_id, question, data.answer));
    turn.append(wrap);
  }

  function showError(turn, message) {
    const p = el('p', 'error', message);
    p.setAttribute('role', 'alert');
    turn.append(p);
  }

  async function ask(question) {
    const turnId = ++state.turns;
    const turn = el('section', 'turn');
    turn.append(el('p', 'q', question));
    const status = el('p', 'status', 'Searching the documents\u2026');
    status.setAttribute('role', 'status');
    turn.append(status);
    logEl.append(turn);
    scrollToEnd();
    setBusy(true);
    try {
      const res = await fetch('/v1/chat', {
        method: 'POST',
        headers: headers(),
        body: JSON.stringify({ question, history: state.history.slice(-MAX_HISTORY) }),
      });
      status.remove();
      if (res.status === 401) {
        storeKey('');
        state.key = '';
        keyNote.textContent = 'That access key was not accepted.';
        applyGate();
        showError(turn, 'Your access key was not accepted. Enter it again to continue.');
      } else if (res.status === 429) {
        showError(turn, 'Too many questions. Try again in ' + (res.headers.get('Retry-After') || '60') + ' seconds.');
      } else if (res.status === 503) {
        showError(turn, 'The assistant is temporarily unavailable. Try again in a minute.');
      } else if (!res.ok) {
        showError(turn, 'Something went wrong on our side. Try again.');
      } else {
        const data = await res.json();
        renderAnswer(turn, turnId, question, data);
        state.history.push({ role: 'user', content: question }, { role: 'assistant', content: data.answer });
      }
    } catch (e) {
      status.remove();
      showError(turn, 'The connection failed. Check your network and try again.');
    } finally {
      setBusy(false);
      scrollToEnd();
    }
  }

  composer.addEventListener('submit', (event) => {
    event.preventDefault();
    const question = input.value.trim();
    if (!question || state.busy) return;
    input.value = '';
    fitInput();
    ask(question);
  });

  input.addEventListener('input', fitInput);
  input.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      if (typeof composer.requestSubmit === 'function') composer.requestSubmit();
      else composer.dispatchEvent(new Event('submit', { cancelable: true }));
    }
  });

  keyForm.addEventListener('submit', (event) => {
    event.preventDefault();
    const value = keyInput.value.trim();
    if (!value) return;
    state.key = value;
    storeKey(value);
    keyInput.value = '';
    keyNote.textContent = '';
    applyGate();
  });

  resetBtn.addEventListener('click', () => { resetChat(); input.focus(); });

  async function init() {
    try {
      const res = await fetch('/ui/config');
      if (res.ok) Object.assign(state.config, await res.json());
    } catch (e) { /* keep the defaults */ }
    $('app-name').textContent = state.config.app_name;
    document.title = state.config.app_name;
    input.maxLength = state.config.max_question_chars;
    resetChat();
    applyGate();
  }

  init();
})();
