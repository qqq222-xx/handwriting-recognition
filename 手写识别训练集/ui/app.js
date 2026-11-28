// ============================================================
// app.js —— 手写识别界面的前端逻辑
// 负责：画板书写、调用 Python 端识别、渲染结果、逐字改正、自动学习状态
// ============================================================

// 画板逻辑尺寸。CSS 里按比例缩放显示，这里始终按这个坐标系算
const BOARD_W = 1000;
const BOARD_H = 300;

const canvas = document.getElementById('board');
const ctx = canvas.getContext('2d');

// 笔画数据：[[{x,y}, ...], ...]，一笔一个数组
let strokes = [];
let drawing = false;
let currentStroke = null;

// 上一次识别的结果和原始图片，字间距/语言变化时可以不用重画直接重认
let lastResult = null;
let lastDataUrl = null;

// 当前选中的是第几个字（改正面板用）
let selectedIndex = -1;

// 已经被用户改正过的字下标集合（只用于显示绿色）
const correctedSet = new Set();

// 撤销/重做：history[historyIndex] 是某一时刻的笔画快照
// 每写完一笔就存一份，笔画数据很小，几十份也不占内存
const MAX_HISTORY = 60;
let history = [[]];
let historyIndex = 0;

// 常用 DOM
const tip = document.getElementById('canvasTip');
const btnRecognize = document.getElementById('btnRecognize');
const btnClear = document.getElementById('btnClear');
const btnOpen = document.getElementById('btnOpen');
const btnCopy = document.getElementById('btnCopy');
const statusPill = document.getElementById('modelStatus');
const footerTip = document.getElementById('footerTip');
const elapsedEl = document.getElementById('elapsed');
const sentenceEl = document.getElementById('sentence');
const sentenceActions = document.getElementById('sentenceActions');
const charCountEl = document.getElementById('charCount');
const detailEl = document.getElementById('detail');
const langSelect = document.getElementById('langSelect');
const gapRange = document.getElementById('gapRange');
const gapValue = document.getElementById('gapValue');
const learnBadge = document.getElementById('learnBadge');
const learnText = document.getElementById('learnText');
const btnSelfopt = document.getElementById('btnSelfopt');
const versionInfo = document.getElementById('versionInfo');
const btnUndo = document.getElementById('btnUndo');
const btnRedo = document.getElementById('btnRedo');
// 训练模块
const trainPanel = document.getElementById('trainPanel');
const trainTask = document.getElementById('trainTask');
const trainLabel = document.getElementById('trainLabel');
const trainCands = document.getElementById('trainCands');
const trainStat = document.getElementById('trainStat');
const trainStatus = document.getElementById('trainStatus');
const btnSaveSample = document.getElementById('btnSaveSample');
const btnTrainStart = document.getElementById('btnTrainStart');
const btnTrainGuess = document.getElementById('btnTrainGuess');

// ------------------------------------------------------------
// 画板初始化：白底、圆头粗线
// ------------------------------------------------------------
function setupCanvas() {
  canvas.width = BOARD_W;
  canvas.height = BOARD_H;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.strokeStyle = '#111';
  ctx.lineWidth = 10;
  clearBoard(false);
  resetHistory();
}

// ------------------------------------------------------------
// 清空画板
// 参数 push: 是否把“清空”本身记进撤销历史（初始化时不记）
// ------------------------------------------------------------
function clearBoard(push = true) {
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, BOARD_W, BOARD_H);
  strokes = [];
  drawing = false;
  currentStroke = null;
  lastResult = null;
  lastDataUrl = null;
  selectedIndex = -1;
  correctedSet.clear();

  tip.classList.remove('hide');
  tip.textContent = '在这里写 ✍️';
  sentenceEl.innerHTML = '<span class="empty">写完点“识别”，认错的字点一下就能改</span>';
  sentenceActions.hidden = true;
  detailEl.hidden = true;
  elapsedEl.textContent = '';
  footerTip.textContent = '写一个字或一整行，点“识别”或按 Enter';

  if (push) pushHistory();
}

// ------------------------------------------------------------
// 撤销 / 重做
// ------------------------------------------------------------
function cloneStrokes(list) {
  return list.map((s) => s.map((p) => ({ x: p.x, y: p.y })));
}

function resetHistory() {
  history = [[]];
  historyIndex = 0;
  updateHistoryButtons();
}

// 每写完一笔存一份快照；如果之前撤销过，新的这一笔会丢掉“重做”分支
function pushHistory() {
  history = history.slice(0, historyIndex + 1);
  history.push(cloneStrokes(strokes));
  if (history.length > MAX_HISTORY) history.shift();
  historyIndex = history.length - 1;
  updateHistoryButtons();
}

function restoreHistory(index) {
  historyIndex = index;
  strokes = cloneStrokes(history[index]);
  drawing = false;
  currentStroke = null;
  redraw();

  // 画板变了，上一次的识别结果就过期了，别让它看起来还“有效”
  lastResult = null;
  lastDataUrl = null;
  selectedIndex = -1;
  correctedSet.clear();
  detailEl.hidden = true;
  sentenceEl.innerHTML = '<span class="empty">画板改过了，点“识别”重新识别</span>';
  sentenceActions.hidden = true;
  elapsedEl.textContent = '';
  tip.classList.toggle('hide', strokes.length > 0);
  footerTip.textContent = index === 0 ? '已回到空白画板' : '已撤销一步（Ctrl+Y 重做）';
  updateHistoryButtons();
}

function undo() {
  if (historyIndex > 0) restoreHistory(historyIndex - 1);
}

function redo() {
  if (historyIndex < history.length - 1) restoreHistory(historyIndex + 1);
}

function updateHistoryButtons() {
  btnUndo.disabled = historyIndex <= 0;
  btnRedo.disabled = historyIndex >= history.length - 1;
}

// ------------------------------------------------------------
// 坐标换算：鼠标坐标 -> 画板内部坐标
// ------------------------------------------------------------
function getPos(evt) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: (evt.clientX - rect.left) * (BOARD_W / rect.width),
    y: (evt.clientY - rect.top) * (BOARD_H / rect.height),
  };
}

// ------------------------------------------------------------
// 按当前字高决定笔宽
// 训练用的 EMNIST 笔画很粗，画板上的线太细时数字容易被认成字母
// （实测：线宽 10 时 0→O、2→Z、4→A、6→G、7→T、9→g）。
// 让笔宽随字高缩放，写大字更粗、写小字更细，送到 48×48 后笔画宽度才接近训练集。
// ------------------------------------------------------------
function strokeWidthForStrokes() {
  let minY = Infinity;
  let maxY = -Infinity;
  for (const stroke of strokes) {
    for (const p of stroke) {
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
  }
  const h = maxY - minY;
  if (!Number.isFinite(h) || h <= 0) return 12;
  return Math.max(8, Math.min(22, Math.round(h * 0.08)));
}

// ------------------------------------------------------------
// 重绘所有笔画（简单直接，笔画量不大）
// ------------------------------------------------------------
function redraw() {
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, BOARD_W, BOARD_H);
  ctx.lineWidth = strokeWidthForStrokes();
  ctx.beginPath();
  for (const stroke of strokes) {
    if (stroke.length === 1) {
      // 单点：画一个圆，保证“点”也能看见
      const p = stroke[0];
      ctx.moveTo(p.x + 4, p.y);
      ctx.arc(p.x, p.y, 5, 0, Math.PI * 2);
    } else {
      for (let i = 0; i < stroke.length; i++) {
        const p = stroke[i];
        if (i === 0) ctx.moveTo(p.x, p.y);
        else ctx.lineTo(p.x, p.y);
      }
    }
  }
  ctx.stroke();
}

// ------------------------------------------------------------
// 指针事件：按下开始一笔，移动加点，抬起结束
// ------------------------------------------------------------
canvas.addEventListener('pointerdown', (evt) => {
  canvas.setPointerCapture(evt.pointerId);
  drawing = true;
  currentStroke = [getPos(evt)];
  strokes.push(currentStroke);
  tip.classList.add('hide');
  redraw();
});

canvas.addEventListener('pointermove', (evt) => {
  if (!drawing) return;
  const p = getPos(evt);
  const last = currentStroke[currentStroke.length - 1];
  // 距离太近的点丢掉，减少数据量
  if (Math.hypot(p.x - last.x, p.y - last.y) >= 2) {
    currentStroke.push(p);
    redraw();
  }
});

// 一笔结束：抬起或指针被系统取消时才收笔。
// 不再监听 pointerleave：已经 setPointerCapture，鼠标划出画板再回来应该还是同一笔，
// 之前这里会半路收笔，写字贴边时笔画会被截断。
function endStroke() {
  if (drawing) {
    drawing = false;
    currentStroke = null;
    pushHistory();
  }
}

canvas.addEventListener('pointerup', endStroke);
canvas.addEventListener('pointercancel', endStroke);
canvas.addEventListener('lostpointercapture', endStroke);

// ------------------------------------------------------------
// 识别：整张画板交给 Python，由它切字、逐字识别
// ------------------------------------------------------------
async function recognize() {
  if (strokes.length === 0) {
    footerTip.textContent = '画板是空的，先写点什么吧。';
    return;
  }
  if (!window.pywebview || !window.pywebview.api) {
    footerTip.textContent = '当前是浏览器预览模式，识别功能需要在桌面程序里使用。';
    return;
  }

  const t0 = performance.now();
  btnRecognize.disabled = true;
  footerTip.textContent = '识别中…';

  try {
    const dataUrl = canvas.toDataURL('image/png');
    lastDataUrl = dataUrl;
    const result = await window.pywebview.api.predict_line(
      dataUrl, langSelect.value, Number(gapRange.value) / 100,
    );
    if (result.error) {
      footerTip.textContent = result.error;
      return;
    }
    renderResult(result);
    footerTip.textContent = `完成，用时 ${(performance.now() - t0).toFixed(0)} ms`;
  } catch (err) {
    console.error(err);
    footerTip.textContent = '识别失败：' + err;
  } finally {
    btnRecognize.disabled = false;
  }
}

// ------------------------------------------------------------
// 渲染识别结果：一串可点击的字
// ------------------------------------------------------------
function renderResult(result) {
  lastResult = result;
  selectedIndex = -1;
  detailEl.hidden = true;

  sentenceEl.innerHTML = '';
  if (!result.chars || result.chars.length === 0) {
    sentenceEl.innerHTML = '<span class="empty">没找到笔画，再写清楚一点？</span>';
    sentenceActions.hidden = true;
    return;
  }

  result.chars.forEach((ch, idx) => {
    const el = document.createElement('button');
    el.className = 'ch';
    el.textContent = ch.best;
    el.title = `置信度 ${(ch.conf * 100).toFixed(0)}%，点我改正`;
    // 置信度低的字标成橙色，提醒用户重点检查
    if (ch.conf < 0.55) el.classList.add('low');
    if (correctedSet.has(idx)) el.classList.add('corrected');
    el.addEventListener('click', () => selectChar(idx));
    sentenceEl.appendChild(el);
  });

  sentenceActions.hidden = false;
  charCountEl.textContent = `共 ${result.count} 个字 · 推理 ${result.elapsed} ms`;
  elapsedEl.textContent = result.count > 1 ? '整句' : '单字';
}

// ------------------------------------------------------------
// 选中某个字：打开改正面板
// ------------------------------------------------------------
function selectChar(idx) {
  const ch = lastResult.chars[idx];
  selectedIndex = idx;

  // 高亮当前选中的字
  [...sentenceEl.children].forEach((el, i) => el.classList.toggle('selected', i === idx));

  detailEl.hidden = false;
  document.getElementById('detailCrop').src = ch.crop;
  document.getElementById('detailTitle').textContent = `第 ${idx + 1} 个字：${ch.best}`;
  document.getElementById('detailSub').textContent =
    `模型：${ch.model === 'latin' ? '字母数字' : '汉字'} · 置信度 ${(ch.conf * 100).toFixed(1)}%`;

  // 候选按钮：点哪个就把这个字改成哪个
  const box = document.getElementById('candidates');
  box.innerHTML = '';
  (ch.top || []).forEach(([label, prob]) => {
    const b = document.createElement('button');
    b.className = 'cand';
    // --p 交给 CSS 画底部概率条：直观看出模型有多犹豫
    b.style.setProperty('--p', prob);
    b.title = `置信度 ${(prob * 100).toFixed(1)}%，点击改成这个字`;
    b.innerHTML = `${escapeHtml(label)}<small>${(prob * 100).toFixed(0)}%</small>`;
    b.addEventListener('click', () => applyCorrection(idx, label));
    box.appendChild(b);
  });

  // 另一个模型的猜测也放进来（中英文混写时很有用）
  if (ch.alt && ch.alt.best) {
    const b = document.createElement('button');
    b.className = 'cand alt';
    b.style.setProperty('--p', ch.alt.conf);
    b.title = `另一个模型（${ch.model === 'latin' ? '汉字' : '字母数字'}）的猜测`;
    b.innerHTML = `${escapeHtml(ch.alt.best)}<small>另模型 ${(ch.alt.conf * 100).toFixed(0)}%</small>`;
    b.addEventListener('click', () => applyCorrection(idx, ch.alt.best));
    box.appendChild(b);
  }

  const input = document.getElementById('manualLabel');
  input.value = '';
  input.placeholder = '或者输入正确的字';
}

// ------------------------------------------------------------
// 改正一个字：告诉 Python 存下来，并触发自动学习
// ------------------------------------------------------------
async function applyCorrection(idx, label) {
  const ch = lastResult.chars[idx];
  if (!label || label === ch.best) return;
  // “打开图片”模式没有画板裁剪图，存不了训练样本，只能改界面上的显示
  if (!ch.crop) {
    ch.best = label;
    ch.corrected = true;
    correctedSet.add(idx);
    renderCharsOnly();
    footerTip.textContent = '图片模式只能改显示，不能拿来学习（学习需要画板上的字）';
    return;
  }

  try {
    const res = await window.pywebview.api.correct(ch.crop, ch.model, label);
    if (!res.ok) {
      footerTip.textContent = res.message || '没能记下来';
      return;
    }
    // 界面上先改掉，用户马上能看到
    ch.best = label;
    ch.conf = 1.0;
    ch.corrected = true;
    correctedSet.add(idx);
    renderCharsOnly();

    footerTip.textContent = `已记住「${label}」，累计改正 ${res.count} 个`;
    // 只有真的开始学习了才轮询，否则会白白每 1.5 秒问一次
    if (res.learn_started) {
      showLearnBadge('正在后台学习…', true);
      pollLearning();
    }
  } catch (err) {
    console.error(err);
    footerTip.textContent = '保存失败：' + err;
  }
}

// 只重画字符，不动其它状态（改字后用，避免重排把选中状态弄丢）
function renderCharsOnly() {
  const chars = lastResult.chars;
  sentenceEl.innerHTML = '';
  chars.forEach((ch, idx) => {
    const el = document.createElement('button');
    el.className = 'ch';
    el.textContent = ch.best;
    el.title = ch.corrected ? '已改正' : `置信度 ${(ch.conf * 100).toFixed(0)}%`;
    if (!ch.corrected && ch.conf < 0.55) el.classList.add('low');
    if (ch.corrected) el.classList.add('corrected');
    if (idx === selectedIndex) el.classList.add('selected');
    el.addEventListener('click', () => selectChar(idx));
    sentenceEl.appendChild(el);
  });
}

// ------------------------------------------------------------
// 删除一个字（误切出来的笔画碎片）
// ------------------------------------------------------------
function deleteChar() {
  if (selectedIndex < 0) return;
  lastResult.chars.splice(selectedIndex, 1);
  lastResult.count = lastResult.chars.length;
  correctedSet.clear();              // 下标变了，绿色标记全部重来
  selectedIndex = -1;
  detailEl.hidden = true;
  renderCharsOnly();
  charCountEl.textContent = `共 ${lastResult.count} 个字`;
}

// ------------------------------------------------------------
// 自动学习：轮询后台学习状态
// ------------------------------------------------------------
let pollTimer = null;

function pollLearning() {
  if (pollTimer) return;
  pollTimer = setInterval(async () => {
    try {
      const st = await window.pywebview.api.learn_status();
      if (st.running) {
        showLearnBadge('正在后台学习…', true);
        learnText.textContent = '正在用你改过的字重新训练…';
        return;
      }
      if (st.done) {
        clearInterval(pollTimer);
        pollTimer = null;
        showLearnBadge(st.message, !st.ok);
        learnText.textContent = st.message;
        if (st.ok) {
          // 学完用新模型把这句话重认一遍，用户能直接看到变准了
          footerTip.textContent = '学习完成，正在用新模型重新识别…';
          await recognize();
        }
      } else if (!st.running) {
        // 后台既没在学也没有结果（比如锁被别的任务占着），别再空转轮询
        clearInterval(pollTimer);
        pollTimer = null;
      }
    } catch (e) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }, 1500);
}

function showLearnBadge(text, busy) {
  if (!text) {
    learnBadge.hidden = true;
    return;
  }
  learnBadge.hidden = false;
  learnBadge.textContent = text;
  learnBadge.classList.toggle('busy', !!busy);
}

// ------------------------------------------------------------
// 自优化：软件用验证集自动比较模型组合，也可以手动点按钮重跑
// ------------------------------------------------------------
let selfoptTimer = null;

async function startSelfopt() {
  if (!window.pywebview || !window.pywebview.api) return;
  btnSelfopt.disabled = true;
  try {
    const res = await window.pywebview.api.selfopt();
    if (res && res.started) {
      showLearnBadge('正在自优化…', true);
      learnText.textContent = res.message || '正在用验证集比较模型组合…';
      footerTip.textContent = '正在后台用验证集挑选最优模型组合，识别可以照常使用';
      pollSelfopt();
    } else {
      btnSelfopt.disabled = false;
      showLearnBadge(res ? res.message : '无需自优化', false);
      if (res && res.message) learnText.textContent = res.message;
    }
  } catch (err) {
    btnSelfopt.disabled = false;
    footerTip.textContent = '自优化失败：' + err;
  }
}

function pollSelfopt() {
  if (selfoptTimer) return;
  selfoptTimer = setInterval(async () => {
    try {
      const st = await window.pywebview.api.selfopt_status();
      if (st.running) {
        showLearnBadge('正在自优化…', true);
        return;
      }
      clearInterval(selfoptTimer);
      selfoptTimer = null;
      btnSelfopt.disabled = false;
      if (st.done) {
        showLearnBadge(st.message, !st.ok);
        learnText.textContent = st.message;
        if (st.ok) footerTip.textContent = '自优化完成，后面的识别会使用新的模型组合';
      }
    } catch (e) {
      clearInterval(selfoptTimer);
      selfoptTimer = null;
      btnSelfopt.disabled = false;
    }
  }, 1200);
}

// ------------------------------------------------------------
// 打开图片：交给 Python 弹出文件对话框并识别（按单字处理）
// ------------------------------------------------------------
async function openImage() {
  if (!window.pywebview || !window.pywebview.api) return;
  const res = await window.pywebview.api.open_image(langSelect.value);
  if (res && res.ok) {
    footerTip.textContent = `已识别：${res.filename}（图片模式不支持改字）`;
    renderResult({ chars: pickBest(res), count: 1, elapsed: 0 });
  } else if (res && res.error) {
    footerTip.textContent = res.error;
  }
}

// 把 open_image 返回的两个模型结果，挑一个最靠谱的做成“一个字”的结果
function pickBest(res) {
  const cn = res.chinese && res.chinese[0];
  const en = res.latin && res.latin[0];
  let chosen = cn;
  let model = 'chinese';
  const mode = langSelect.value;
  // 和 app.py 的 _choose 保持同一条规则：谁置信度高用谁
  if (mode === 'latin' || (mode === 'auto' && en && cn && en[1] > cn[1])) {
    chosen = en;
    model = 'latin';
  }
  if (!chosen) return [];
  return [{
    crop: '', top: model === 'chinese' ? res.chinese : res.latin,
    best: chosen[0], conf: chosen[1], model,
    alt: model === 'chinese'
      ? { best: en && en[0], conf: en ? en[1] : 0 }
      : { best: cn && cn[0], conf: cn ? cn[1] : 0 },
  }];
}

// 防止类别里有奇怪字符破坏 HTML
function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  }[c]));
}

// ------------------------------------------------------------
// 复制识别出来的文字
// ------------------------------------------------------------
async function copyText() {
  const text = (lastResult && lastResult.chars) ? lastResult.chars.map((c) => c.best).join('') : '';
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    footerTip.textContent = '已复制：' + text;
  } catch (e) {
    footerTip.textContent = '复制失败，可以手动选中文字';
  }
}

// ------------------------------------------------------------
// 初始化：等 pywebview 注入 API 后查询模型信息
// ------------------------------------------------------------
async function initModelInfo() {
  if (!window.pywebview || !window.pywebview.api) {
    statusPill.textContent = '浏览器预览模式';
    return;
  }
  try {
    const info = await window.pywebview.api.info();
    const cn = info.chinese, en = info.latin;
    if (cn || en) {
      statusPill.textContent =
        `汉字 ${info.chinese_classes} 类 / ${(info.chinese_acc * 100).toFixed(1)}% · ` +
        `字母数字 ${info.latin_classes} 类 / ${(info.latin_acc * 100).toFixed(1)}%`;
      learnText.textContent = `已收集改正样本：汉字 ${info.chinese_corrections} 个、字母数字 ${info.latin_corrections} 个`;
      footerTip.textContent = '写一个字或一整行，点“识别”';
      refreshTrainStats();

      // 启动时的自优化可能还在跑：轮询到出结果为止；已经完成就直接显示结论
      if (info.selfopt && info.selfopt.running) {
        btnSelfopt.disabled = true;
        showLearnBadge('正在自优化…', true);
        pollSelfopt();
      } else if (info.selfopt && info.selfopt.done && info.selfopt.message) {
        learnText.textContent = info.selfopt.message;
      }
    } else {
      statusPill.textContent = '模型未训练';
      footerTip.textContent = '请先运行 prepare_data.py 和 train.py';
    }
  } catch (e) {
    statusPill.textContent = '模型状态未知';
  }
}

// ------------------------------------------------------------
// 关闭改正面板（Esc 或点别的字时）
// ------------------------------------------------------------
function closeDetail() {
  detailEl.hidden = true;
  selectedIndex = -1;
  [...sentenceEl.children].forEach((el) => el.classList.remove('selected'));
}

// ------------------------------------------------------------
// 训练模块：写一个字 -> 模型初判 -> 人工核对标签 -> 保存 -> 显式训练
// 和识别页“点错字改正”的区别：这里的每个样本都必须由用户确认标签，
// 而且不会攒够 5 个就自动开训，训练由用户点“开始训练”触发。
// ------------------------------------------------------------
let trainBusy = false;

function trainApi() {
  return window.pywebview && window.pywebview.api;
}

function hasInk() {
  return strokes.length > 0;
}

// 刷新右侧的样本统计（按类别显示前 8 个，太多就省略）
async function refreshTrainStats() {
  const api = trainApi();
  if (!api) return;
  const res = await api.train_stats(trainTask.value);
  if (!res || !res.ok) return;
  const detail = res.labels.slice(0, 8)
    .map((item) => `${item.label}×${item.count}`)
    .join(' · ');
  trainStat.textContent = `已收集 ${res.count} 张`
    + (detail ? `（${detail}${res.labels.length > 8 ? ' …' : ''}）` : '');
  btnTrainStart.disabled = res.count === 0 || trainBusy;
}

// 让模型猜一下，结果只是候选；填哪一项必须由用户点选/输入
async function trainGuess() {
  const api = trainApi();
  if (!api) return;
  if (!hasInk()) {
    trainStatus.textContent = '画板是空的，先写一个字';
    return;
  }
  trainStatus.textContent = '模型正在猜…';
  trainCands.innerHTML = '';
  const res = await api.train_guess(canvas.toDataURL('image/png'), trainTask.value);
  if (!res.ok) {
    trainStatus.textContent = res.message || '识别失败';
    return;
  }
  res.tops.forEach(([label, prob]) => {
    const b = document.createElement('button');
    b.className = 'cand';
    b.style.setProperty('--p', prob.toFixed(3));
    b.innerHTML = `${escapeHtml(label)}<small>${(prob * 100).toFixed(0)}%</small>`;
    b.title = '点一下把这个候选填进输入框';
    b.addEventListener('click', () => {
      trainLabel.value = label;
      [...trainCands.children].forEach((el) => el.classList.remove('selected'));
      b.classList.add('selected');
      trainLabel.focus();
    });
    trainCands.appendChild(b);
  });
  trainStatus.textContent = '核对模型给的候选：点正确的那一项填进输入框，或自己输入，确认后再保存。';
}

// 保存人工核对过的样本
async function saveSample() {
  const api = trainApi();
  if (!api) return;
  if (!hasInk()) {
    trainStatus.textContent = '画板是空的，先写一个字';
    return;
  }
  const label = trainLabel.value.trim();
  if (!label) {
    trainStatus.textContent = '请先填写或点选正确的字，再保存';
    trainLabel.focus();
    return;
  }
  btnSaveSample.disabled = true;
  try {
    const res = await api.train_save(
      canvas.toDataURL('image/png'), trainTask.value, label,
    );
    if (!res.ok) {
      trainStatus.textContent = res.message || '保存失败';
      return;
    }
    trainStatus.textContent = res.message + '。接着写下一个字。';
    clearBoard(true);
    trainCands.innerHTML = '';
    trainLabel.value = '';
    await refreshTrainStats();
  } finally {
    btnSaveSample.disabled = false;
  }
}

// 开始训练 + 轮询进度（3 轮微调 + 原测试集验收）
async function startTraining() {
  const api = trainApi();
  if (!api || trainBusy) return;
  trainBusy = true;
  btnTrainStart.disabled = true;
  btnSaveSample.disabled = true;
  const startedAt = performance.now();
  const res = await api.train_start(trainTask.value, 3);
  trainStatus.textContent = res.message || (res.started ? '训练已开始…' : '没能开始训练');
  if (!res.started) {
    trainBusy = false;
    btnSaveSample.disabled = false;
    await refreshTrainStats();
    return;
  }
  for (;;) {
    await new Promise((resolve) => setTimeout(resolve, 1500));
    const st = await api.learn_status();
    const sec = Math.round((performance.now() - startedAt) / 1000);
    if (st && st.running) {
      trainStatus.textContent = `训练中…已用 ${sec} 秒（3 轮微调 + 原测试集验收，别关软件）`;
      continue;
    }
    trainStatus.textContent = (st && st.message) || '训练结束';
    break;
  }
  trainBusy = false;
  btnSaveSample.disabled = false;
  await refreshTrainStats();
  initModelInfo();
}

// ------------------------------------------------------------
// 事件绑定
// ------------------------------------------------------------
btnRecognize.addEventListener('click', recognize);
btnClear.addEventListener('click', () => clearBoard(true));
btnUndo.addEventListener('click', undo);
btnRedo.addEventListener('click', redo);
btnOpen.addEventListener('click', openImage);
btnCopy.addEventListener('click', copyText);
btnSelfopt.addEventListener('click', startSelfopt);
// 训练模块
btnTrainGuess.addEventListener('click', trainGuess);
btnSaveSample.addEventListener('click', saveSample);
btnTrainStart.addEventListener('click', startTraining);
trainTask.addEventListener('change', () => {
  trainCands.innerHTML = '';
  trainLabel.value = '';
  trainStatus.textContent = '已切换任务；写一个字后重新校验样本。';
  refreshTrainStats();
});
trainPanel.addEventListener('toggle', () => {
  if (trainPanel.open) refreshTrainStats();
});
// 在标签输入框里按回车 = 保存样本，别触发全局的“回车识别”
trainLabel.addEventListener('keydown', (e) => {
  if (e.key !== 'Enter') return;
  e.preventDefault();
  saveSample();
});
document.getElementById('btnDeleteChar').addEventListener('click', deleteChar);
document.getElementById('btnApplyManual').addEventListener('click', () => {
  const label = document.getElementById('manualLabel').value.trim();
  if (label && selectedIndex >= 0) applyCorrection(selectedIndex, label.slice(0, 2));
});

// 输入框里按回车 = 点“确定”（避免被下面的全局回车识别抢走）
document.getElementById('manualLabel').addEventListener('keydown', (e) => {
  if (e.key !== 'Enter') return;
  e.preventDefault();
  const label = e.target.value.trim();
  if (label && selectedIndex >= 0) {
    applyCorrection(selectedIndex, label.slice(0, 2));
    e.target.value = '';
  }
});

// 全局快捷键
window.addEventListener('keydown', (e) => {
  const mod = e.ctrlKey || e.metaKey;
  const key = e.key.toLowerCase();

  // 撤销 / 重做
  if (mod && key === 'z') {
    e.preventDefault();
    if (e.shiftKey) redo(); else undo();
    return;
  }
  if (mod && key === 'y') {
    e.preventDefault();
    redo();
    return;
  }
  // Esc：收起改正面板
  if (e.key === 'Escape') {
    closeDetail();
    return;
  }
  // 回车识别；在输入框里回车由上面那个处理器负责
  if (e.key !== 'Enter') return;
  if (document.activeElement
      && ['manualLabel', 'trainLabel'].includes(document.activeElement.id)) return;
  recognize();
});

// 字间距滑块：实时显示百分比，拖完自动重认
gapRange.addEventListener('input', () => {
  gapValue.textContent = gapRange.value + '%';
});
gapRange.addEventListener('change', () => {
  if (lastDataUrl) reRecognize();
});

// 语言切换后重认
langSelect.addEventListener('change', () => {
  if (lastDataUrl) reRecognize();
});

// 用同一张图重新识别（不重画）
async function reRecognize() {
  if (!lastDataUrl || !window.pywebview || !window.pywebview.api) return;
  const result = await window.pywebview.api.predict_line(
    lastDataUrl, langSelect.value, Number(gapRange.value) / 100,
  );
  if (!result.error) renderResult(result);
}

window.addEventListener('pywebviewready', initModelInfo);

setupCanvas();
setTimeout(initModelInfo, 300);   // 兼容 pywebviewready 已经触发过的情况
