// Outline editor: correct the garment's segmentation by hand (paint garment in, erase a hanger or
// background out), or turn a sideways photo. The mask is edited at the photo's own resolution and
// sent back as a PNG (white = garment); the server rebuilds the cut and textures from it.

const MAX_UNDO = 20;

export class OutlineEditor {
  /**
   * @param {HTMLDialogElement} dialog  the editor's <dialog> (see index.html)
   * @param {{ apply: (png: Blob) => Promise<object|null>, rotate: () => Promise<object|null> }} actions
   *   each resolves to the garment's new /api/garment info (or null on failure)
   */
  constructor(dialog, actions) {
    this.dialog = dialog;
    this.actions = actions;
    this.view = dialog.querySelector('canvas');
    this.ctx = this.view.getContext('2d');
    this.photo = document.createElement('canvas');      // the upright photo, full size
    this.mask = document.createElement('canvas');       // white = garment, black = background
    this.mode = 'erase';
    this.size = 24;                                      // brush radius, photo pixels
    this.undo = [];
    this.drawing = false;
    this.last = null;
    this.hover = null;
    this.busy = false;

    const $ = (sel) => dialog.querySelector(sel);
    this.status = $('[data-status]');
    for (const input of dialog.querySelectorAll('input[name="outline-mode"]')) {
      input.addEventListener('change', () => { this.mode = input.value; });
    }
    const size = $('[data-size]');
    size.addEventListener('input', () => {
      this.size = Number(size.value);
      size.nextElementSibling.textContent = `${size.value} px`;
      this.draw();
    });
    $('[data-undo]').addEventListener('click', () => this.popUndo());
    $('[data-reset]').addEventListener('click', () => this.loadMask(this.info.files['mask.png']).then(() => this.draw()));
    $('[data-rotate]').addEventListener('click', () => this.run('Turning the photo and segmenting it again…', this.actions.rotate));
    $('[data-cancel]').addEventListener('click', () => this.dialog.close());
    $('[data-apply]').addEventListener('click', async () => {
      const png = await this.maskPng();
      await this.run('Re-cutting the garment from your outline…', () => this.actions.apply(png), true);
    });

    this.view.addEventListener('pointerdown', (e) => this.down(e));
    this.view.addEventListener('pointermove', (e) => this.move(e));
    for (const type of ['pointerup', 'pointercancel']) this.view.addEventListener(type, () => { this.drawing = false; });
    this.view.addEventListener('pointerleave', () => { this.hover = null; this.drawing = false; this.draw(); });
    dialog.addEventListener('keydown', (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'z') { e.preventDefault(); this.popUndo(); }
    });
  }

  /** Open the editor for a garment (an /api/garment response). */
  async open(info) {
    this.info = info;
    this.undo = [];
    this.setStatus('Loading the photo…');
    this.dialog.showModal();
    await this.load(info);
    this.setStatus('Paint with Add to include fabric, Erase to remove a hanger, stand or background. Ctrl+Z undoes.');
  }

  async load(info) {
    const [img, mask] = await Promise.all([loadImage(info.files['source.jpg']), loadImage(info.files['mask.png'])]);
    for (const c of [this.photo, this.mask]) { c.width = img.naturalWidth; c.height = img.naturalHeight; }
    this.photo.getContext('2d').drawImage(img, 0, 0);
    this.drawMask(mask);
    this.fit();
    this.draw();
  }

  async loadMask(url) {
    this.pushUndo();
    this.drawMask(await loadImage(url));
  }

  drawMask(img) {
    const m = this.mask.getContext('2d');
    m.fillStyle = '#000';
    m.fillRect(0, 0, this.mask.width, this.mask.height);
    m.drawImage(img, 0, 0, this.mask.width, this.mask.height);
  }

  // Scale the view canvas to fit the dialog, keeping the photo's aspect.
  fit() {
    const maxW = Math.min(window.innerWidth * 0.9, 900) - 32;
    const maxH = window.innerHeight * 0.68;
    const s = Math.min(maxW / this.photo.width, maxH / this.photo.height, 1.5);
    this.scale = s;
    this.view.width = Math.round(this.photo.width * s);
    this.view.height = Math.round(this.photo.height * s);
  }

  // Photo, background shaded, garment tinted, the outline traced, and the brush.
  draw() {
    const { ctx, view } = this;
    if (!this.photo.width) return;
    ctx.save();
    ctx.clearRect(0, 0, view.width, view.height);
    ctx.drawImage(this.photo, 0, 0, view.width, view.height);
    const shade = document.createElement('canvas');
    shade.width = view.width;
    shade.height = view.height;
    const s = shade.getContext('2d');
    s.fillStyle = 'rgba(10, 12, 20, 0.62)';
    s.fillRect(0, 0, view.width, view.height);
    s.globalCompositeOperation = 'destination-out';      // cut the garment out of the shade
    s.drawImage(this.maskAlpha(), 0, 0, view.width, view.height);
    ctx.drawImage(shade, 0, 0);
    if (this.hover) {
      ctx.beginPath();
      ctx.arc(this.hover.x * this.scale, this.hover.y * this.scale, this.size * this.scale, 0, Math.PI * 2);
      ctx.lineWidth = 2;
      ctx.strokeStyle = this.mode === 'add' ? '#40c057' : '#fa5252';
      ctx.stroke();
    }
    ctx.restore();
  }

  // The mask as an alpha channel (white -> opaque), for compositing.
  maskAlpha() {
    const out = document.createElement('canvas');
    out.width = this.mask.width;
    out.height = this.mask.height;
    const src = this.mask.getContext('2d').getImageData(0, 0, out.width, out.height);
    const d = src.data;
    for (let i = 0; i < d.length; i += 4) { d[i + 3] = d[i]; d[i] = d[i + 1] = d[i + 2] = 255; }
    out.getContext('2d').putImageData(src, 0, 0);
    return out;
  }

  toPhoto(e) {
    const r = this.view.getBoundingClientRect();
    return { x: (e.clientX - r.left) / r.width * this.photo.width, y: (e.clientY - r.top) / r.height * this.photo.height };
  }

  down(e) {
    if (this.busy) return;
    try { this.view.setPointerCapture(e.pointerId); } catch { /* synthetic events have no capturable pointer */ }
    this.pushUndo();
    this.drawing = true;
    this.last = this.toPhoto(e);
    this.paint(this.last, this.last);
  }

  move(e) {
    this.hover = this.toPhoto(e);
    if (this.drawing) {
      this.paint(this.last, this.hover);
      this.last = this.hover;
    }
    this.draw();
  }

  paint(a, b) {
    const m = this.mask.getContext('2d');
    m.strokeStyle = m.fillStyle = this.mode === 'add' ? '#fff' : '#000';
    m.lineWidth = this.size * 2;
    m.lineCap = 'round';
    m.beginPath();
    m.moveTo(a.x, a.y);
    m.lineTo(b.x, b.y);
    m.stroke();
  }

  pushUndo() {
    if (!this.mask.width) return;
    this.undo.push(this.mask.getContext('2d').getImageData(0, 0, this.mask.width, this.mask.height));
    if (this.undo.length > MAX_UNDO) this.undo.shift();
  }

  popUndo() {
    const last = this.undo.pop();
    if (!last) return;
    this.mask.getContext('2d').putImageData(last, 0, 0);
    this.draw();
  }

  maskPng() {
    return new Promise((resolve) => this.mask.toBlob(resolve, 'image/png'));
  }

  async run(message, action, close = false) {
    if (this.busy) return;
    this.busy = true;
    this.dialog.classList.add('busy');
    this.setStatus(message);
    try {
      const info = await action();
      if (!info) { this.setStatus('That did not work (see the garment panel for details).', true); return; }
      if (close) { this.dialog.close(); return; }
      this.info = info;
      this.undo = [];
      await this.load(info);
      this.setStatus('Turned. Check the outline, then Apply (or Cancel to keep it as it is now).');
    } finally {
      this.busy = false;
      this.dialog.classList.remove('busy');
    }
  }

  setStatus(text, isError = false) {
    this.status.textContent = text;
    this.status.classList.toggle('error', isError);
  }
}

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`could not load ${url}`));
    img.src = url;
  });
}
