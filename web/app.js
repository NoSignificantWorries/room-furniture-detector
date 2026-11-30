(() => {
  const state = {
    config: { batch_size: 4, poll_interval_ms: 1500, use_mock: true },
    files: [],
    batches: new Map(),
    sending: false,
    showLabels: true,
  };

  let galleryResizeObserver;

  let fileInput,
    confirmBtn,
    clearBtn,
    healthEl,
    configInfo,
    galleryEl,
    batchesEl,
    overallEl,
    overallBar,
    logEl,
    showLabelsCheckbox;

  document.addEventListener('DOMContentLoaded', init);

  async function init() {
    fileInput = document.getElementById('fileInput');
    confirmBtn = document.getElementById('confirmBtn');
    clearBtn = document.getElementById('clearBtn');
    healthEl = document.getElementById('health');
    configInfo = document.getElementById('configInfo');
    galleryEl = document.getElementById('gallery');
    batchesEl = document.getElementById('batches');
    overallEl = document.getElementById('overall');
    overallBar = document.getElementById('overallBar');
    logEl = document.getElementById('log');
    showLabelsCheckbox = document.getElementById('showLabels');

    await loadConfig();
    await checkHealth();
    setInterval(checkHealth, 10000);

    fileInput.addEventListener('change', onFilesSelected);
    confirmBtn.addEventListener('click', confirmAndSend);
    clearBtn.addEventListener('click', clearAll);
    showLabelsCheckbox.addEventListener('change', (e) => {
      state.showLabels = e.target.checked;
      redrawAll();
    });

    // Следим за реальным размером области изображения, а не окна/карточки.
    galleryResizeObserver = new ResizeObserver((entries) => {
      entries.forEach((entry) => {
        const card = entry.target.closest('.card');
        if (!card) return;
        const index = Number(card.dataset.index);
        const item = state.files.find((it) => it.index === index);
        if (item) drawBoxesForFile(item);
      });
    });

    updateControls();
  }

  async function loadConfig() {
    try {
      const r = await fetch('/config', { cache: 'no-store' });
      if (r.ok) state.config = { ...state.config, ...(await r.json()) };
    } catch (e) {
      log(`Не удалось получить /config: ${e.message}`, true);
    }
    configInfo.textContent =
      `Размер батча: ${state.config.batch_size} | ` +
      `Интервал опроса: ${state.config.poll_interval_ms} мс | ` +
      `Mock: ${state.config.use_mock ? 'Да' : 'Нет'}`;
  }

  async function checkHealth() {
    if (!healthEl) return;
    try {
      const r = await fetch('/health', { cache: 'no-store' });
      const d = await r.json().catch(() => ({}));
      if (d.status === 'ok') {
        healthEl.textContent = 'Сервис: онлайн';
        healthEl.className = 'health ok';
      } else if (d.status === 'disabled') {
        healthEl.textContent = 'Mock-режим (без сервиса)';
        healthEl.className = 'health mock';
      } else {
        healthEl.textContent = 'Сервис: ошибка соединения';
        healthEl.className = 'health error';
      }
    } catch {
      healthEl.textContent = 'Веб-сервер недоступен';
      healthEl.className = 'health error';
    }
  }

  function onFilesSelected(event) {
    if (state.sending) return;
    const allowed = ['image/jpeg', 'image/png', 'image/webp'];
    const picked = [...event.target.files].filter((f) => allowed.includes(f.type));

    state.files.forEach((it) => URL.revokeObjectURL(it.url));
    state.files = picked.map((file, index) => ({
      index,
      file,
      url: URL.createObjectURL(file),
      imageId: null,
      batchId: null,
      boxes: [],
      status: 'queued',
    }));

    state.batches.clear();
    batchesEl.innerHTML = '';
    overallEl.textContent = state.files.length ? `Выбрано изображений: ${state.files.length}` : '';
    overallBar.style.width = '0%';

    renderGallery();
    updateControls();
    log(`Выбрано изображений: ${state.files.length}`);
  }

  async function confirmAndSend() {
    if (state.sending || state.files.length === 0) return;
    state.sending = true;
    updateControls();
    log('Пользователь подтвердил отправку. Начинаю отправку батчей.');

    state.batches.clear();
    state.files.forEach((it) => {
      it.imageId = null;
      it.batchId = null;
      it.boxes = [];
      it.status = 'queued';
    });

    updateGallery();
    renderBatches();
    overallBar.style.width = '0%';
    overallEl.textContent = 'Отправка батчей...';

    const batchSize = Math.max(1, Number(state.config.batch_size) || 4);
    const chunks = [];
    for (let i = 0; i < state.files.length; i += batchSize) {
      chunks.push(state.files.slice(i, i + batchSize));
    }

    for (let bi = 0; bi < chunks.length; bi++) {
      const items = chunks[bi];
      const form = new FormData();
      items.forEach((it) => form.append('files', it.file, it.file.name));

      try {
        const r = await fetch('/batches', { method: 'POST', body: form });
        const d = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(d.detail || d.error || `HTTP ${r.status}`);

        const batchId = d.batch_id;
        const imageIds = Array.isArray(d.image_ids) ? d.image_ids : [];

        items.forEach((it, idx) => {
          it.batchId = batchId;
          it.imageId = imageIds[idx] || null;
          it.status = 'processing';
        });

        state.batches.set(batchId, {
          id: batchId,
          items,
          status: d.status || 'processing',
          ready: false,
          results: [],
          error: null,
        });
        log(`Батч ${bi + 1}/${chunks.length} принят: ${batchId}`);
      } catch (e) {
        const lid = `local-${bi + 1}-${Date.now()}`;
        items.forEach((it) => (it.status = 'failed'));
        state.batches.set(lid, {
          id: lid,
          items,
          status: 'failed',
          ready: false,
          results: [],
          error: e.message,
        });
        log(`Батч ${bi + 1}/${chunks.length} не отправлен: ${e.message}`, true);
      }
      renderBatches();
      updateGallery();
      updateOverall();
    }

    await pollBatches();
    state.sending = false;
    updateControls();
    updateOverall();
    log('Опрос батчей завершён.');
  }

  async function pollBatches() {
    const interval = Math.max(250, Number(state.config.poll_interval_ms) || 1500);
    while (true) {
      const pending = [...state.batches.values()].filter(
        (b) => b.status !== 'done' && b.status !== 'failed'
      );
      if (pending.length === 0) break;

      await Promise.all(
        pending.map(async (b) => {
          try {
            const r = await fetch(`/batches/${encodeURIComponent(b.id)}`, { cache: 'no-store' });
            const d = await r.json().catch(() => ({}));
            if (!r.ok) throw new Error(d.detail || d.error || `HTTP ${r.status}`);

            b.status = d.status || b.status;
            b.ready = Boolean(d.ready);
            b.error = d.error || null;

            if (d.ready && Array.isArray(d.results)) {
              b.results = d.results;
              applyBatchResults(b);
            }
            if (b.status === 'failed') b.items.forEach((it) => (it.status = 'failed'));
          } catch (e) {
            b.status = 'failed';
            b.error = e.message;
            b.items.forEach((it) => (it.status = 'failed'));
            log(`Ошибка опроса батча ${b.id}: ${e.message}`, true);
          }
        })
      );

      renderBatches();
      updateGallery();
      updateOverall();
      await sleep(interval);
    }
  }

  function applyBatchResults(batch) {
    const byId = new Map();
    batch.items.forEach((it) => {
      if (it.imageId) byId.set(it.imageId, it);
    });
    batch.results.forEach((r, idx) => {
      const it = byId.get(r.image_id) || batch.items[idx];
      if (!it) return;
      it.boxes = Array.isArray(r.boxes) ? r.boxes : [];
      it.width = r.width;
      it.height = r.height;
      it.status = 'done';
    });
    batch.items.forEach((it) => {
      if (it.status !== 'failed' && it.status !== 'done') it.status = 'done';
    });
  }

  function renderGallery() {
    galleryEl.innerHTML = '';

    state.files.forEach((it) => {
      const card = document.createElement('div');
      card.className = 'card';
      card.dataset.index = String(it.index);

      // Изображение и canvas живут в одном контейнере и имеют одну геометрию.
      const imageContainer = document.createElement('div');
      imageContainer.className = 'image-container';

      const img = document.createElement('img');
      img.src = it.url;
      img.alt = it.file.name;
      img.draggable = false;

      const canvas = document.createElement('canvas');
      canvas.className = 'bbox-canvas';
      canvas.setAttribute('aria-hidden', 'true');

      imageContainer.append(img, canvas);

      const caption = document.createElement('div');
      caption.className = 'caption';
      const fname = document.createElement('span');
      fname.className = 'fname';
      fname.textContent = it.file.name;
      const istatus = document.createElement('span');
      istatus.className = 'istatus';
      istatus.textContent = statusLabel(it.status);
      caption.append(fname, istatus);

      card.append(imageContainer, caption);
      galleryEl.appendChild(card);

      if (galleryResizeObserver) galleryResizeObserver.observe(imageContainer);
      img.addEventListener('load', () => drawBoxesForFile(it));
      if (img.complete && img.naturalWidth) drawBoxesForFile(it);
    });

    requestAnimationFrame(() => state.files.forEach(drawBoxesForFile));
  }

  function updateGallery() {
    state.files.forEach((it) => {
      const card = galleryEl.querySelector(`.card[data-index="${it.index}"]`);
      if (!card) return;
      const s = card.querySelector('.istatus');
      if (s) s.textContent = statusLabel(it.status);
      drawBoxesForFile(it);
    });
  }

  // Рисуем bbox в координатах области изображения (CSS pixels).
  // Размер backing store canvas отдельно учитывает DPR для чёткости.
  function drawBoxesForFile(item) {
    const card = galleryEl.querySelector(`.card[data-index="${item.index}"]`);
    if (!card) return;

    const img = card.querySelector('img');
    const canvas = card.querySelector('.bbox-canvas');
    const imageContainer = card.querySelector('.image-container');
    if (!img || !canvas || !imageContainer || !img.complete || !img.naturalWidth) return;

    const rect = imageContainer.getBoundingClientRect();
    const cssW = rect.width;
    const cssH = rect.height;
    if (!cssW || !cssH) return;

    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const pixelW = Math.round(cssW * dpr);
    const pixelH = Math.round(cssH * dpr);

    // CSS-геометрия canvas всегда равна контейнеру; внутренний размер — для DPR.
    if (canvas.width !== pixelW) canvas.width = pixelW;
    if (canvas.height !== pixelH) canvas.height = pixelH;
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    (item.boxes || []).forEach((box) => {
      const xy = box.xyxy_norm;
      if (!Array.isArray(xy) || xy.length !== 4) return;
      const values = xy.map(Number);
      if (!values.every(Number.isFinite)) return;

      const [a, b, c, d] = values.map((v) => Math.max(0, Math.min(1, v)));
      const x1 = Math.min(a, c);
      const y1 = Math.min(b, d);
      const x2 = Math.max(a, c);
      const y2 = Math.max(b, d);

      const px = x1 * cssW;
      const py = y1 * cssH;
      const pw = (x2 - x1) * cssW;
      const ph = (y2 - y1) * cssH;
      if (pw <= 0 || ph <= 0) return;

      ctx.strokeStyle = '#ef4444';
      ctx.lineWidth = Math.max(2, Math.min(cssW, cssH) / 200);
      ctx.strokeRect(px, py, pw, ph);

      if (!state.showLabels) return;

      const className = String(box.class_name || 'object');
      const confValue = Number(box.conf);
      const conf = Number.isFinite(confValue) ? Math.max(0, Math.min(1, confValue)) : 0;
      const label = `${className} ${conf.toFixed(2)}`;
      const fontSize = Math.max(12, Math.min(22, cssW / 28));
      ctx.font = `600 ${fontSize}px -apple-system, system-ui, sans-serif`;
      ctx.textBaseline = 'top';

      const padX = 6;
      const padY = 3;
      const labelW = ctx.measureText(label).width + padX * 2;
      const labelH = fontSize + padY * 2;
      const labelX = Math.max(0, Math.min(px, cssW - labelW));
      const labelY = py - labelH >= 0 ? py - labelH : Math.min(py, cssH - labelH);

      ctx.fillStyle = '#ef4444';
      ctx.fillRect(labelX, labelY, labelW, labelH);
      ctx.fillStyle = '#ffffff';
      ctx.fillText(label, labelX + padX, labelY + padY);
    });
  }

  function renderBatches() {
    batchesEl.innerHTML = '';
    [...state.batches.values()].forEach((b, idx) => {
      const row = document.createElement('div');
      row.className = 'batch-row';

      const head = document.createElement('div');
      head.className = 'batch-head';
      const title = document.createElement('span');
      title.textContent = `Батч ${idx + 1}`;
      const status = document.createElement('span');
      status.className = `batch-status ${b.status}`;
      status.textContent = batchStatusLabel(b);
      head.append(title, status);

      const done = b.items.filter((it) => it.status === 'done').length;
      const total = b.items.length;

      const prog = document.createElement('div');
      prog.className = 'progress';
      const fill = document.createElement('div');
      fill.style.width = `${total ? Math.round((done / total) * 100) : 0}%`;
      prog.appendChild(fill);

      const meta = document.createElement('div');
      meta.className = 'batch-meta';
      meta.textContent =
        `${done}/${total} изображений обработано` + (b.error ? ` · ${b.error}` : '');

      row.append(head, prog, meta);
      batchesEl.appendChild(row);
    });
  }

  function updateOverall() {
    const total = state.files.length;
    if (!total) {
      overallEl.textContent = '';
      overallBar.style.width = '0%';
      return;
    }

    const items = [...state.batches.values()].flatMap((b) => b.items);
    const done = items.filter((it) => it.status === 'done').length;
    const failed = items.filter((it) => it.status === 'failed').length;

    overallEl.textContent = `Готово ${done} из ${total}` + (failed ? `, ошибок: ${failed}` : '');
    overallBar.style.width = `${Math.round((done / total) * 100)}%`;
  }

  function clearAll() {
    if (state.sending) return;
    state.files.forEach((it) => URL.revokeObjectURL(it.url));
    state.files = [];
    state.batches.clear();
    fileInput.value = '';
    galleryEl.innerHTML = '';
    batchesEl.innerHTML = '';
    overallEl.textContent = '';
    overallBar.style.width = '0%';
    updateControls();
    log('Альбом очищен.');
  }

  function updateControls() {
    if (!confirmBtn) return;
    confirmBtn.disabled = state.sending || state.files.length === 0;
    clearBtn.disabled = state.sending || state.files.length === 0;
    fileInput.disabled = state.sending;
  }

  function statusLabel(s) {
    return (
      { queued: 'в очереди', processing: 'обработка', done: 'готово', failed: 'ошибка' }[s] ||
      s ||
      ''
    );
  }

  function batchStatusLabel(b) {
    if (b.status === 'done') return 'готово';
    if (b.status === 'failed') return 'ошибка';
    if (b.status === 'accepted') return 'принят';
    return 'обработка';
  }

  function redrawAll() {
    state.files.forEach(drawBoxesForFile);
  }

  function sleep(ms) {
    return new Promise((r) => setTimeout(r, ms));
  }

  function log(msg, isError = false) {
    if (!logEl) return;
    const line = document.createElement('div');
    line.textContent = `[${new Date().toLocaleTimeString()}] ${msg}`;
    if (isError) line.style.color = '#fca5a5';
    logEl.appendChild(line);
    logEl.scrollTop = logEl.scrollHeight;
  }
})();
