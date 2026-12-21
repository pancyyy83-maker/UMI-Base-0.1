'use strict';
const el = id => document.getElementById(id);
const draft = el('draft');
const send = el('send');
const settings = el('settings');
const dialogue = [];
let active = null;
let ready = false;

function drawWeave() {
  const canvas = el('weave');
  const ctx = canvas.getContext('2d');
  for (let row = 0; row < 17; row++) {
    const shift = row / 16;
    for (let col = 0; col <= 94; col++) {
      const x = col / 94;
      const envelope = Math.pow(Math.sin(x * Math.PI), .68);
      const phase = x * Math.PI * 3.1 - shift * 1.9;
      const y = 112 + envelope * (Math.sin(phase) * 67 + 67 * (shift - .5));
      ctx.globalAlpha = (.18 + .77 * envelope) * (.93 - .28 * shift);
      ctx.fillStyle = row < 10 ? '#2557d4' : '#078d8c';
      ctx.beginPath();
      ctx.arc(26 + x * 608, y, 1.5 + envelope * .94, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
}
drawWeave();

function resizeComposer() {
  draft.style.height = 'auto';
  draft.style.height = Math.min(150, Math.max(52, draft.scrollHeight)) + 'px';
  send.disabled = !active && (!ready || !draft.value.trim());
}
function setBusy(busy) {
  send.firstChild.textContent = busy ? '■' : '↑';
  send.setAttribute('aria-label', busy ? '停止生成' : '发送消息');
  send.classList.toggle('busy', busy);
  el('new').disabled = busy;
  resizeComposer();
}
function panel(open) {
  settings.hidden = !open;
  el('tune').setAttribute('aria-expanded', String(open));
}
function problem(message) {
  el('problems').textContent = message;
  el('problems').hidden = !message;
}
function bottom() {
  const pane = el('scroll');
  pane.scrollTop = pane.scrollHeight;
}
function bubble(who, text) {
  const block = document.createElement('article');
  block.className = 'msg ' + who;
  if (who === 'assistant') {
    const label = document.createElement('div');
    label.className = 'label';
    label.append(document.querySelector('.brand .mark').cloneNode(true), 'UMI');
    block.append(label);
  }
  const content = document.createElement('div');
  content.textContent = text;
  block.append(content);
  el('messages').append(block);
  bottom();
  return content;
}

async function receive(response, reply) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffered = '';
  for (;;) {
    const {value, done} = await reader.read();
    if (done) throw new Error('连接已中断，请重试。');
    buffered += value;
    const lines = buffered.split('\n');
    buffered = lines.pop();
    for (const line of lines) {
      if (!line) continue;
      const chunk = JSON.parse(line);
      if (chunk.event === 'error') throw new Error(chunk.error);
      reply.textContent = chunk.text;
      bottom();
      if (chunk.event === 'done') return chunk;
    }
  }
}

el('composer').addEventListener('submit', async event => {
  event.preventDefault();
  if (active) {
    active.abort();
    return;
  }
  const question = draft.value.trim();
  if (!question || !ready) return;
  active = new AbortController();
  panel(false);
  problem('');
  el('workspace').classList.remove('empty');
  const user = bubble('user', question);
  const reply = bubble('assistant', '');
  draft.value = '';
  el('feedback').textContent = '正在生成…';
  setBusy(true);
  try {
    const response = await fetch('/api/chat', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      signal:active.signal,
      body:JSON.stringify({question, history:dialogue.slice(-12), limit:Number(el('limit').value),
                           temperature:Number(el('temp').value)})
    });
    if (!response.ok) throw new Error((await response.json()).error);
    const result = await receive(response, reply);
    if (result.text) dialogue.push([question,result.text]);
    else reply.textContent = '（本次直接生成了结束标记）';
    const suffix = result.stopped_on_end ? '' : ' · 已达上限';
    el('feedback').textContent = '参考 ' + result.previous_turns + ' 轮 · ' + result.ids.length + ' token' + suffix;
  } catch (error) {
    const cancelled = error.name === 'AbortError';
    if (cancelled) {
      if (reply.textContent) dialogue.push([question,reply.textContent]);
      else reply.textContent = '（已停止）';
    } else {
      problem(error.message === 'Failed to fetch' ? '无法连接本机模型，请重新打开 Chat.cmd。' : error.message);
      user.parentElement.remove();
      reply.parentElement.remove();
      if (!draft.value) draft.value = question;
      if (!el('messages').childElementCount) el('workspace').classList.add('empty');
    }
    el('feedback').textContent = cancelled ? '已停止' : 'Enter 发送';
  } finally {
    active = null;
    setBusy(false);
    draft.focus();
    bottom();
  }
});

el('new').addEventListener('click', () => {
  if (active) return;
  dialogue.length = 0;
  el('messages').replaceChildren();
  el('workspace').classList.add('empty');
  problem('');
  el('feedback').textContent = 'Enter 发送';
  draft.value = '';
  resizeComposer();
  draft.focus();
});
draft.addEventListener('keydown', event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    if (!active) el('composer').requestSubmit();
  }
});
draft.addEventListener('input',resizeComposer);
el('tune').addEventListener('click', () => panel(settings.hidden));
el('shutdown').addEventListener('click', async () => {
  panel(false);
  try {
    const response = await fetch('/api/shutdown', {
      method:'POST', headers:{'Content-Type':'application/json'}, body:'{}'
    });
    if (!response.ok) return problem((await response.json()).error);
    ready = false;
    draft.disabled = true;
    send.disabled = true;
    el('status').classList.remove('ready');
    el('status').textContent = '服务已关闭';
    problem('模型已退出。重新打开 Chat.cmd 可以继续使用。');
  } catch {
    problem('无法连接本机模型，请检查服务是否已经退出。');
  }
});
document.addEventListener('click',e => {
  if (!settings.contains(e.target) && !el('tune').contains(e.target)) panel(false);
});
document.addEventListener('keydown',e => {if (e.key === 'Escape') panel(false);});
el('temp').addEventListener('input', e => {el('tempValue').value = Number(e.target.value).toFixed(2);});
el('limit').addEventListener('input', e => {el('limitValue').value = e.target.value + ' token';});
for (const example of el('suggestions').children) {
  example.addEventListener('click', () => {
    draft.value = example.textContent;
    resizeComposer();
    draft.focus();
  });
}

fetch('/api/info').then(response => {
  if (!response.ok) throw new Error('无法连接模型');
  return response.json();
}).then(info => {
  ready = true;
  el('status').textContent = '本机离线';
  el('status').classList.add('ready');
  el('identity').textContent = 'UMI 双语 02 · ' + (info.parameters / 1e6).toFixed(1) + 'M';
  el('device').textContent = info.device + ' · ' + info.stage + ' / ' + info.step;
  draft.disabled = false;
  resizeComposer();
  draft.focus();
}).catch(() => {
  el('status').textContent = '未连接';
  problem('请先在本机打开 Chat.cmd，然后刷新页面。');
});
