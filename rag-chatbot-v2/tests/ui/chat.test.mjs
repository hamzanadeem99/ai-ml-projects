// Behaviour tests for the chat page, run in a simulated browser DOM (jsdom) with a scripted server.
// Run:  cd tests/ui && npm install && npm test
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { JSDOM } from 'jsdom';

const WEB = new URL('../../src/enterprise_rag/web/', import.meta.url);
const html = readFileSync(new URL('index.html', WEB), 'utf8');
const script = readFileSync(new URL('static/chat.js', WEB), 'utf8');

const reply = (body, status = 200, headers = {}) => ({
  ok: status >= 200 && status < 300,
  status,
  headers: { get: (name) => headers[name] ?? null },
  json: async () => body,
});

const ANSWER = {
  answer: 'Full-time employees receive 24 days [S1], or 27 after five years [S2].',
  answered: true,
  abstain_reason: null,
  citations: [
    { id: 'S1', doc_id: 'hr_leave_policy.md', title: 'Leave and Time-Off Policy', section: 'Annual leave', page: null, snippet: 'Full-time employees receive 24 days of paid annual leave.', score: 0.97 },
    { id: 'S2', doc_id: 'hr_leave_policy.md', title: 'Leave and Time-Off Policy', section: 'Annual leave', page: 3, snippet: 'Employees with 5 or more years of service receive 27 days.', score: 0.9 },
  ],
  request_id: 'req-1',
  latency_ms: 900,
};
const REFUSAL = {
  answer: "I couldn't find a reliable answer to that in the knowledge base, so I'd rather not guess.",
  answered: false, abstain_reason: 'low_confidence', citations: [], request_id: 'req-2', latency_ms: 40,
};

const settle = async () => { for (let i = 0; i < 8; i += 1) await new Promise((resolve) => setTimeout(resolve, 0)); };

async function boot({ config = {}, responses = [] } = {}) {
  const dom = new JSDOM(html, { url: 'http://127.0.0.1:8000/', runScripts: 'outside-only', pretendToBeVisual: true });
  const { window } = dom;
  const { document } = window;
  const calls = [];
  const queue = [...responses];
  window.fetch = async (url, options = {}) => {
    calls.push({ url, options, body: options.body ? JSON.parse(options.body) : null });
    if (url === '/ui/config') {
      return reply({ app_name: 'Acme Assistant', welcome_message: 'Ask about Acme.', requires_key: false, max_question_chars: 2000, ...config });
    }
    const next = queue.shift();
    if (next instanceof Error) throw next;
    return next ?? reply({ status: 'recorded' }, 202);
  };
  window.eval(script);
  await settle();
  const ask = async (text) => {
    document.getElementById('question').value = text;
    document.getElementById('composer').dispatchEvent(new window.Event('submit', { cancelable: true, bubbles: true }));
    await settle();
  };
  return { window, document, calls, ask, log: document.getElementById('log') };
}

test('shows the configured name and welcome message', async () => {
  const { document, log } = await boot();
  assert.equal(document.getElementById('app-name').textContent, 'Acme Assistant');
  assert.equal(document.title, 'Acme Assistant');
  assert.equal(log.querySelector('.welcome').textContent, 'Ask about Acme.');
  assert.equal(document.getElementById('keygate').hidden, true);
  assert.equal(document.getElementById('composer').hidden, false);
});

test('renders the answer with numbered footnotes and a sources list', async () => {
  const { ask, log, calls } = await boot({ responses: [reply(ANSWER)] });
  await ask('How many days of annual leave?');
  assert.equal(log.querySelector('.q').textContent, 'How many days of annual leave?');
  const answer = log.querySelector('.a');
  assert.equal(answer.textContent, 'Full-time employees receive 24 days 1, or 27 after five years 2.');
  assert.deepEqual([...answer.querySelectorAll('button.cite')].map((b) => b.textContent), ['1', '2']);
  assert.equal(log.querySelector('.sources summary').textContent, 'Sources (2)');
  const items = [...log.querySelectorAll('.sources li')];
  assert.match(items[0].textContent, /Leave and Time-Off Policy \u203A Annual leave \(hr_leave_policy\.md\)/);
  assert.match(items[1].textContent, /hr_leave_policy\.md, page 3/);
  assert.equal(calls.at(-1).url, '/v1/chat');
  assert.deepEqual(calls.at(-1).body, { question: 'How many days of annual leave?', history: [] });
});

test('clicking a footnote opens the sources and focuses that entry', async () => {
  const { ask, log, document } = await boot({ responses: [reply(ANSWER)] });
  await ask('leave?');
  const details = log.querySelector('details.sources');
  assert.equal(details.open, false);
  log.querySelectorAll('button.cite')[1].click();
  assert.equal(details.open, true);
  assert.equal(document.activeElement.id, 'src-1-2');
});

test('sends recent history with follow-ups, capped at six messages', async () => {
  const { ask, calls } = await boot({ responses: Array.from({ length: 5 }, () => reply(ANSWER)) });
  for (let i = 1; i <= 5; i += 1) await ask(`question ${i}`);
  const bodies = calls.filter((c) => c.url === '/v1/chat').map((c) => c.body);
  assert.equal(bodies[0].history.length, 0);
  assert.equal(bodies[1].history.length, 2);
  assert.deepEqual(bodies[1].history[0], { role: 'user', content: 'question 1' });
  assert.equal(bodies[4].history.length, 6);
  assert.equal(bodies[4].history.at(-2).content, 'question 4');
});

test('shows a calm notice when the documents do not contain the answer', async () => {
  const { ask, log } = await boot({ responses: [reply(REFUSAL)] });
  await ask('stock options?');
  assert.equal(log.querySelector('.notice-title').textContent, 'Not found in the documents');
  assert.match(log.querySelector('.notice-body').textContent, /rather not guess/);
  assert.equal(log.querySelector('.sources'), null);
});

test('never turns server text into markup', async () => {
  const hostile = { ...ANSWER, answer: '<img src=x onerror="window.pwned=1"> and <b>bold</b> [S1]',
    citations: [{ ...ANSWER.citations[0], title: '<script>window.pwned=1</script>', snippet: '<iframe src=x></iframe>' }] };
  const { ask, log, window } = await boot({ responses: [reply(hostile)] });
  await ask('<script>alert(1)</script>');
  assert.equal(log.querySelector('img, b, script, iframe'), null);
  assert.match(log.querySelector('.a').textContent, /<img src=x onerror=/);
  assert.equal(window.pwned, undefined);
});

test('maps failures to plain, actionable messages', async () => {
  const { ask, log } = await boot({
    responses: [reply({}, 429, { 'Retry-After': '12' }), reply({}, 503), reply({}, 500), new Error('network down')],
  });
  await ask('one');
  await ask('two');
  await ask('three');
  await ask('four');
  const errors = [...log.querySelectorAll('.error')].map((e) => e.textContent);
  assert.match(errors[0], /Try again in 12 seconds/);
  assert.match(errors[1], /temporarily unavailable/);
  assert.match(errors[2], /Something went wrong on our side/);
  assert.match(errors[3], /connection failed/);
});

test('asks for an access key when the server requires one, then sends it', async () => {
  const { ask, document, calls, window } = await boot({ config: { requires_key: true }, responses: [reply(ANSWER)] });
  assert.equal(document.getElementById('keygate').hidden, false);
  assert.equal(document.getElementById('composer').hidden, true);
  document.getElementById('key-input').value = 'secret-key';
  document.getElementById('keygate').dispatchEvent(new window.Event('submit', { cancelable: true, bubbles: true }));
  assert.equal(document.getElementById('keygate').hidden, true);
  assert.equal(document.getElementById('composer').hidden, false);
  await ask('leave?');
  assert.equal(calls.at(-1).options.headers['X-API-Key'], 'secret-key');
});

test('forgets a rejected access key and asks again', async () => {
  const { ask, document, log } = await boot({ config: { requires_key: true }, responses: [reply({}, 401)] });
  document.getElementById('key-input').value = 'wrong';
  document.getElementById('keygate').dispatchEvent(new document.defaultView.Event('submit', { cancelable: true }));
  await ask('leave?');
  assert.equal(document.getElementById('keygate').hidden, false);
  assert.match(document.getElementById('key-note').textContent, /not accepted/);
  assert.match(log.querySelector('.error').textContent, /access key was not accepted/);
});

test('sends feedback with the request id and thanks the user', async () => {
  const { ask, log, calls } = await boot({ responses: [reply(ANSWER)] });
  await ask('leave?');
  const buttons = log.querySelectorAll('.feedback button');
  assert.deepEqual([...buttons].map((b) => b.textContent), ['Yes', 'No']);
  buttons[1].click();
  await settle();
  const sent = calls.at(-1);
  assert.equal(sent.url, '/v1/feedback');
  assert.deepEqual(sent.body, { request_id: 'req-1', rating: 'down', question: 'leave?', answer: ANSWER.answer });
  assert.equal(log.querySelector('.feedback').textContent, 'Thanks for the feedback.');
});

test('New chat clears the conversation and the history', async () => {
  const { ask, document, log, calls } = await boot({ responses: [reply(ANSWER), reply(ANSWER)] });
  await ask('first');
  document.getElementById('reset').click();
  assert.equal(log.querySelector('.turn'), null);
  assert.equal(log.querySelector('.welcome').textContent, 'Ask about Acme.');
  await ask('second');
  assert.deepEqual(calls.filter((c) => c.url === '/v1/chat').at(-1).body.history, []);
});

test('Enter submits, Shift+Enter does not, and the button is disabled while waiting', async () => {
  let release;
  const slow = new Promise((resolve) => { release = resolve; });
  const { document, window, calls } = await boot();
  window.fetch = async (url, options = {}) => {
    calls.push({ url, body: options.body ? JSON.parse(options.body) : null });
    await slow;
    return reply(ANSWER);
  };
  const input = document.getElementById('question');
  input.value = 'wait for it';
  input.dispatchEvent(new window.KeyboardEvent('keydown', { key: 'Enter', shiftKey: true, bubbles: true, cancelable: true }));
  await settle();
  assert.equal(calls.filter((c) => c.url === '/v1/chat').length, 0);
  input.dispatchEvent(new window.KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
  await settle();
  assert.equal(calls.filter((c) => c.url === '/v1/chat').length, 1);
  assert.equal(document.getElementById('send').disabled, true);
  assert.match(document.querySelector('.status').textContent, /Searching the documents/);
  release();
  await settle();
  assert.equal(document.getElementById('send').disabled, false);
  assert.equal(document.querySelector('.status'), null);
});
