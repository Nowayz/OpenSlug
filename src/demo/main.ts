/**
 * OpenSlug Interactive WebGPU Demo Application.
 *
 * Drives smooth 2D pan/infinite-zoom + 3D perspective orbit camera,
 * lazy asset loading for all 28 original `.slug` files, runtime `.ttf`/`.slug` upload,
 * shader specialization toggles (Weight, Supersampling, Wireframe), and live GPU telemetry.
 */

import {
  compileFontToSlug,
  compileSvgToSlug,
  mat4Identity,
  mat4LookAt,
  mat4Multiply,
  mat4Ortho,
  mat4Perspective,
  mat4RotationX,
  mat4RotationY,
  mat4Translation,
  OpenSlugRenderer,
  parseSlugOrOsf,
  ShaderFlags,
  type SlugAlbumData,
  type SlugFontData,
  type StrokeCap,
} from '../index';
import {
  ALL_ALBUM_FILES,
  createAssetLoader,
  DEMO_PAGES,
  type BuiltPage,
} from './pages';

interface CameraState {
  panX: number;
  panY: number;
  zoom: number;
  pitch: number; // 3D tilt X radians
  yaw: number;   // 3D tilt Y radians
  is3D: boolean;
}

async function main(): Promise<void> {
  const canvas = document.getElementById('openslug-canvas') as HTMLCanvasElement;
  const pageSelect = document.getElementById('page-select') as HTMLSelectElement;
  const btnPrev = document.getElementById('btn-prev') as HTMLButtonElement;
  const btnNext = document.getElementById('btn-next') as HTMLButtonElement;
  const btnWeight = document.getElementById('btn-weight') as HTMLButtonElement;
  const btnSuper = document.getElementById('btn-super') as HTMLButtonElement;
  const btnWire = document.getElementById('btn-wire') as HTMLButtonElement;
  const btn3D = document.getElementById('btn-3d') as HTMLButtonElement;
  const btnTheme = document.getElementById('btn-theme') as HTMLButtonElement;
  const btnReset = document.getElementById('btn-reset') as HTMLButtonElement;
  const statsBar = document.getElementById('stats-bar') as HTMLElement;
  const albumBar = document.getElementById('album-bar') as HTMLElement;
  const albumButtons = document.getElementById('album-buttons') as HTMLElement;
  const sandboxPanel = document.getElementById('sandbox-panel') as HTMLElement;
  const sandboxText = document.getElementById('sandbox-text') as HTMLTextAreaElement;
  const sandboxSvg = document.getElementById('sandbox-svg') as HTMLInputElement;
  const sandboxCap = document.getElementById('sandbox-cap') as HTMLSelectElement;
  const fileUpload = document.getElementById('file-upload') as HTMLInputElement;
  const loadErrorBanner = document.getElementById('load-error-banner') as HTMLElement;
  const loadErrorText = document.getElementById('load-error-text') as HTMLElement;
  const btnRetryLoad = document.getElementById('btn-retry-load') as HTMLButtonElement;
  const errorOverlay = document.getElementById('error-overlay') as HTMLElement;
  const errorMessage = document.getElementById('error-message') as HTMLElement;

  let renderer: OpenSlugRenderer;
  let context: GPUCanvasContext;
  let format: GPUTextureFormat;

  const showLoadError = (msg: string) => {
    loadErrorText.textContent = msg;
    loadErrorBanner.classList.remove('hidden');
  };
  const hideLoadError = () => {
    loadErrorBanner.classList.add('hidden');
  };

  try {
    const init = await OpenSlugRenderer.createWithCanvas(canvas, {
      preferSRGB: true,
      weightMode: 'backdrop',
    });
    renderer = init.renderer;
    context = init.context;
    format = init.format;
    init.device.addEventListener('uncapturederror', (ev) => {
      const msg = (ev as GPUUncapturedErrorEvent).error?.message ?? 'Unknown WebGPU validation error';
      console.error('[OpenSlug WebGPU Error]', msg);
      showLoadError(`WebGPU error: ${msg}`);
    });
  } catch (err) {
    errorOverlay.classList.remove('hidden');
    errorMessage.textContent = err instanceof Error ? err.message : String(err);
    return;
  }

  const assets = createAssetLoader();

  // Populate page dropdown
  DEMO_PAGES.forEach((p, idx) => {
    const opt = document.createElement('option');
    opt.value = String(idx);
    opt.textContent = p.title;
    pageSelect.appendChild(opt);
  });

  // Populate album switcher chips
  let activeAlbumName: string = 'slug.slug';
  const albumChipMap = new Map<string, HTMLButtonElement>();
  for (const name of ALL_ALBUM_FILES) {
    const chip = document.createElement('button');
    chip.className = 'chip-btn' + (name === activeAlbumName ? ' active' : '');
    chip.textContent = name.replace('.slug', '');
    chip.addEventListener('click', () => {
      activeAlbumName = name;
      for (const [k, btn] of albumChipMap) btn.classList.toggle('active', k === name);
      void loadPage(pageIndex, true);
    });
    albumButtons.appendChild(chip);
    albumChipMap.set(name, chip);
  }

  let pageIndex = 0;
  let currentPage: BuiltPage | null = null;
  let customUploadedFont: SlugFontData | null = null;
  let customUploadedAlbum: SlugAlbumData | null = null;
  let loadingToken = 0;

  // Match SlugVulkan.exe (0x14010AC84 = 2): SLUG_WEIGHT is ON by default for crisp text, toggled by 'W'
  let enableWeight = true;
  let enableSuper = false;
  let enableWireframe = false;
  let darkTheme = false;

  const cam: CameraState = {
    panX: 0,
    panY: 0,
    zoom: 1,
    pitch: 0,
    yaw: 0,
    is3D: false,
  };

  function resetCamera(): void {
    cam.panX = 0;
    cam.panY = 0;
    cam.zoom = 1;
    cam.pitch = cam.is3D ? -0.45 : 0;
    cam.yaw = cam.is3D ? 0.25 : 0;
  }

  function syncToggleButtons(): void {
    btnWeight.classList.toggle('active', enableWeight);
    btnSuper.classList.toggle('active', enableSuper);
    btnWire.classList.toggle('active', enableWireframe);
    btn3D.classList.toggle('active', cam.is3D);
    btnTheme.classList.toggle('active', darkTheme);
    btnTheme.textContent = darkTheme ? 'Dark' : 'Light';
  }
  syncToggleButtons();

  function resizeCanvas(): { w: number; h: number; dpr: number } {
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.floor(window.innerWidth * dpr));
    const h = Math.max(1, Math.floor(window.innerHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    return { w, h, dpr };
  }

  async function loadPage(idx: number, preserveCamera = false): Promise<void> {
    pageIndex = ((idx % DEMO_PAGES.length) + DEMO_PAGES.length) % DEMO_PAGES.length;
    pageSelect.value = String(pageIndex);

    const desc = DEMO_PAGES[pageIndex];
    albumBar.classList.toggle('hidden', desc.id !== 'albums');
    sandboxPanel.classList.toggle('hidden', desc.id !== 'sandbox');

    const token = ++loadingToken;
    statsBar.textContent = `Loading ${desc.title}...`;

    const { w, h, dpr } = resizeCanvas();
    try {
      const built = await desc.build(renderer, assets, darkTheme, {
        albumName: activeAlbumName,
        sandboxText: sandboxText.value,
        sandboxSvg: sandboxSvg.value,
        sandboxCap: sandboxCap.value as StrokeCap,
        customFont: customUploadedFont,
        customAlbum: customUploadedAlbum,
        viewportW: w,
        viewportH: h,
        dpiScale: dpr,
      });

      if (token !== loadingToken) {
        built.destroy();
        return;
      }
      currentPage?.destroy();
      currentPage = built;
      hideLoadError();
      if (!preserveCamera) resetCamera();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      console.error('[OpenSlug Page Load Error]', err);
      statsBar.textContent = `Error: ${msg}`;
      showLoadError(
        `Could not load "${desc.title}": ${msg}. Check your network connection or click Retry.`
      );
    }
  }

  // UI Events
  btnRetryLoad.addEventListener('click', () => void loadPage(pageIndex, true));
  btnPrev.addEventListener('click', () => void loadPage(pageIndex - 1));
  btnNext.addEventListener('click', () => void loadPage(pageIndex + 1));
  pageSelect.addEventListener('change', () => void loadPage(parseInt(pageSelect.value, 10)));
  btnWeight.addEventListener('click', () => { enableWeight = !enableWeight; syncToggleButtons(); });
  btnSuper.addEventListener('click', () => { enableSuper = !enableSuper; syncToggleButtons(); });
  btnWire.addEventListener('click', () => { enableWireframe = !enableWireframe; syncToggleButtons(); });
  btn3D.addEventListener('click', () => {
    cam.is3D = !cam.is3D;
    cam.pitch = cam.is3D ? -0.45 : 0;
    cam.yaw = cam.is3D ? 0.25 : 0;
    syncToggleButtons();
  });
  btnTheme.addEventListener('click', () => {
    darkTheme = !darkTheme;
    syncToggleButtons();
    void loadPage(pageIndex, true);
  });
  btnReset.addEventListener('click', () => resetCamera());

  // Live Sandbox handlers
  let sandboxTimer = 0;
  const triggerSandboxRebuild = () => {
    window.clearTimeout(sandboxTimer);
    sandboxTimer = window.setTimeout(() => {
      if (DEMO_PAGES[pageIndex].id === 'sandbox') void loadPage(pageIndex, true);
    }, 80);
  };
  sandboxText.addEventListener('input', triggerSandboxRebuild);
  sandboxSvg.addEventListener('input', triggerSandboxRebuild);
  sandboxCap.addEventListener('change', triggerSandboxRebuild);

  fileUpload.addEventListener('change', async () => {
    const file = fileUpload.files?.[0];
    if (!file) return;
    const lower = file.name.toLowerCase();
    try {
      const t0 = performance.now();
      if (lower.endsWith('.slug') || lower.endsWith('.osf')) {
        const parsed = await parseSlugOrOsf(await file.arrayBuffer());
        const dt = (performance.now() - t0).toFixed(1);
        const extLabel = lower.endsWith('.osf') ? '.osf' : '.slug';
        if (parsed.kind === 'font') {
          customUploadedFont = parsed;
          statsBar.textContent = `Loaded ${extLabel} font: ${parsed.metrics.familyName} (${parsed.glyphs.length} glyphs, ${dt} ms)`;
        } else {
          customUploadedAlbum = parsed;
          const modeLabel = parsed.pictures.length > 0 ? `${parsed.pictures.length} pic(s)` : `${parsed.shapes.length} icon shape(s)`;
          statsBar.textContent = `Loaded ${extLabel} album: ${file.name} (${modeLabel}, ${dt} ms)`;
        }
      } else if (lower.endsWith('.svg')) {
        const svgText = await file.text();
        const compiled = compileSvgToSlug(svgText, { pictureMode: true });
        const dt = (performance.now() - t0).toFixed(1);
        customUploadedAlbum = compiled.album;
        statsBar.textContent = `Compiled SVG "${file.name}" -> .slug (${compiled.stats.outputBytes} B in ${dt} ms)`;
      } else {
        const compiled = compileFontToSlug(new Uint8Array(await file.arrayBuffer()));
        const dt = (performance.now() - t0).toFixed(1);
        customUploadedFont = compiled.font;
        statsBar.textContent = `Compiled ${compiled.stats.outlineFormat} "${compiled.stats.familyName}" (${compiled.stats.glyphCount} glyphs, ${dt} ms)`;
      }
      if (DEMO_PAGES[pageIndex].id !== 'sandbox') {
        const sbIdx = DEMO_PAGES.findIndex((p) => p.id === 'sandbox');
        await loadPage(sbIdx >= 0 ? sbIdx : DEMO_PAGES.length - 1);
      } else {
        await loadPage(pageIndex, true);
      }
    } catch (err) {
      statsBar.textContent = `Load error: ${err instanceof Error ? err.message : String(err)}`;
    }
  });

  // Pointer & Wheel Camera Interaction
  let dragging = false;
  let dragMode: 'pan' | 'orbit' = 'pan';
  let dragMoved = false;
  let downX = 0;
  let downY = 0;
  let lastX = 0;
  let lastY = 0;

  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('pointerdown', (e) => {
    if (e.button !== 0 && e.button !== 2) return;
    dragging = true;
    dragMoved = false;
    dragMode = e.button === 2 || e.shiftKey ? 'orbit' : 'pan';
    downX = lastX = e.clientX;
    downY = lastY = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  });

  canvas.addEventListener('pointermove', (e) => {
    if (!dragging || !currentPage) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    if (dx === 0 && dy === 0) return;
    lastX = e.clientX;
    lastY = e.clientY;

    if (dragMode === 'orbit') {
      if (currentPage.isPixelAligned) return;
      if (!dragMoved) {
        const totalDx = e.clientX - downX;
        const totalDy = e.clientY - downY;
        if (totalDx * totalDx + totalDy * totalDy < 4) return;
        dragMoved = true;
      }
      cam.is3D = true;
      cam.yaw += dx * 0.005;
      cam.pitch = Math.max(-1.38, Math.min(1.38, cam.pitch + dy * 0.005));
      syncToggleButtons();
    } else if (!currentPage.isPixelAligned) {
      dragMoved = true;
      const worldPerPx = getBaseWorldPerCssPixel(currentPage) / cam.zoom;
      cam.panX += dx * worldPerPx;
      cam.panY -= dy * worldPerPx;
    }
  });

  const endDrag = (e: PointerEvent) => {
    dragging = false;
    dragMoved = false;
    if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
  };
  canvas.addEventListener('pointerup', endDrag);
  canvas.addEventListener('pointercancel', endDrag);

  canvas.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault();
      if (!currentPage || currentPage.isPixelAligned) return;
      const factor = Math.exp(-e.deltaY * 0.0014);
      const nextZoom = Math.max(0.08, Math.min(500, cam.zoom * factor));

      // Zoom toward cursor position in 2D mode
      if (!cam.is3D) {
        const rect = canvas.getBoundingClientRect();
        const cx = e.clientX - rect.left - rect.width * 0.5;
        const cy = -(e.clientY - rect.top - rect.height * 0.5);
        const wpp = getBaseWorldPerCssPixel(currentPage);
        const wx = cx * (wpp / cam.zoom) - cam.panX;
        const wy = cy * (wpp / cam.zoom) - cam.panY;
        cam.zoom = nextZoom;
        cam.panX = cx * (wpp / cam.zoom) - wx;
        cam.panY = cy * (wpp / cam.zoom) - wy;
      } else {
        cam.zoom = nextZoom;
      }
    },
    { passive: false }
  );

  // Keyboard shortcuts (exact SlugDemo bindings!)
  window.addEventListener('keydown', (e) => {
    const tag = (e.target as HTMLElement)?.tagName;
    if (tag === 'TEXTAREA' || tag === 'INPUT' || tag === 'SELECT') return;
    if (e.code === 'Space' || e.code === 'ArrowRight') {
      e.preventDefault();
      void loadPage(pageIndex + 1);
    } else if (e.code === 'ArrowLeft' || e.code === 'Backspace') {
      e.preventDefault();
      void loadPage(pageIndex - 1);
    } else if (e.key === 'w' || e.key === 'W') {
      enableWeight = !enableWeight;
      syncToggleButtons();
    } else if (e.key === 's' || e.key === 'S') {
      enableSuper = !enableSuper;
      syncToggleButtons();
    } else if (e.key === 'f' || e.key === 'F') {
      enableWireframe = !enableWireframe;
      syncToggleButtons();
    } else if (e.key === '3') {
      cam.is3D = !cam.is3D;
      cam.pitch = cam.is3D ? -0.45 : 0;
      cam.yaw = cam.is3D ? 0.25 : 0;
      syncToggleButtons();
    } else if (e.key === 't' || e.key === 'T') {
      darkTheme = !darkTheme;
      syncToggleButtons();
      void loadPage(pageIndex, true);
    } else if (e.key === 'r' || e.key === 'R') {
      resetCamera();
    }
  });

  function getBaseWorldPerCssPixel(page: BuiltPage): number {
    const cssW = Math.max(1, window.innerWidth);
    const cssH = Math.max(1, window.innerHeight - 110);
    return Math.max(page.sceneWidth / cssW, page.sceneHeight / cssH);
  }

  function computeMVP(page: BuiltPage, physW: number, physH: number, dpr: number): Float32Array {
    const cssW = physW / dpr;
    const cssH = physH / dpr;

    if (page.isPixelAligned) {
      // Exact 1:1 CSS-pixel orthographic projection so capHeight lands on exact physical pixels!
      return mat4Ortho(-cssW * 0.5, cssW * 0.5, -cssH * 0.5, cssH * 0.5, -100, 100);
    }

    const wpp = getBaseWorldPerCssPixel(page);
    const halfW = (cssW * 0.5 * wpp) / cam.zoom;
    const halfH = (cssH * 0.5 * wpp) / cam.zoom;
    if (!cam.is3D) {
      const proj = mat4Ortho(-halfW, halfW, -halfH, halfH, -1000, 1000);
      const view = mat4Translation(cam.panX, cam.panY, 0);
      return mat4Multiply(proj, view);
    }

    // 3D perspective camera orbiting the vector canvas so SlugDilate works across oblique grazing angles.
    // Match exact z=0 vertical/horizontal half-extents (`halfH`, `halfW`) to 2D ortho so entering 3D never jumps zoom!
    const aspect = physW / Math.max(1, physH);
    const fov = (45 * Math.PI) / 180;
    const dist = halfH / Math.tan(fov * 0.5);

    const near = Math.max(1e-3, dist * 0.01);
    const far = Math.max(dist * 20, Math.max(page.sceneWidth, page.sceneHeight) * 4 + dist * 2);
    const proj = mat4Perspective(fov, aspect, near, far);
    const view = mat4LookAt(0, 0, dist, 0, 0, 0, 0, 1, 0);
    const rot = mat4Multiply(mat4RotationX(cam.pitch), mat4RotationY(cam.yaw));
    const pan = mat4Translation(cam.panX, cam.panY, 0);
    const model = mat4Multiply(rot, pan);
    return mat4Multiply(proj, mat4Multiply(view, model));
  }

  // Expose debug helper on window for automated verification & inspection
  (window as any).__openslug = {
    goToPage: (idx: number) => loadPage(idx),
    setAlbum: (name: string) => {
      activeAlbumName = name;
      for (const [k, btn] of albumChipMap) btn.classList.toggle('active', k === name);
      return loadPage(9, false);
    },
    setFlags: (opts: { weight?: boolean; super?: boolean; wire?: boolean; is3D?: boolean; dark?: boolean; zoom?: number }) => {
      if (opts.weight !== undefined) enableWeight = opts.weight;
      if (opts.super !== undefined) enableSuper = opts.super;
      if (opts.wire !== undefined) enableWireframe = opts.wire;
      if (opts.is3D !== undefined) {
        cam.is3D = opts.is3D;
        cam.pitch = cam.is3D ? -0.45 : 0;
        cam.yaw = cam.is3D ? 0.25 : 0;
      }
      if (opts.zoom !== undefined) cam.zoom = opts.zoom;
      if (opts.dark !== undefined && opts.dark !== darkTheme) {
        darkTheme = opts.dark;
        void loadPage(pageIndex, true);
      }
      syncToggleButtons();
    },
    getStats: () => renderer.getStats(),
    getPageCount: () => DEMO_PAGES.length,
  };

  // Load initial page
  await loadPage(0);

  // Render loop
  let fpsFrames = 0;
  let fpsLast = performance.now();
  let smoothedFps = 60;

  function frame(now: number): void {
    const { w, h, dpr } = resizeCanvas();
    fpsFrames++;
    if (now - fpsLast >= 400) {
      smoothedFps = (fpsFrames * 1000) / (now - fpsLast);
      fpsFrames = 0;
      fpsLast = now;
    }

    renderer.beginFrame();
    if (currentPage) {
      const mvp = computeMVP(currentPage, w, h, dpr);

      for (const item of currentPage.items) {
        let itemMvp = mvp;
        if (item.x || item.y) {
          itemMvp = mat4Multiply(mvp, mat4Translation(item.x ?? 0, item.y ?? 0, 0));
        }
        // Match SlugVulkan.exe: clear SLUG_WEIGHT on vector albums, shadows/outlines, and multicolor emoji
        const applyWeight = enableWeight && item.kind === 'text' && !item.disableWeight;
        const itemFlags =
          (applyWeight ? ShaderFlags.Weight : 0) |
          (enableSuper ? ShaderFlags.Super : 0) |
          (item.extraShaderFlags ?? 0);

        const callOpts = {
          mvp: itemMvp ?? mat4Identity(),
          viewportWidth: w,
          viewportHeight: h,
          shaderFlags: itemFlags,
          wireframe: enableWireframe,
        };
        if (item.kind === 'text' && item.text) {
          renderer.drawText(item.text, callOpts);
        } else if (item.kind === 'album' && item.album) {
          renderer.drawMesh(item.album.gpu.gpu, item.album.mesh, callOpts);
        }
      }
    }

    // Clear color in linear space when using *-srgb swapchain
    const clear = darkTheme
      ? { r: 0.015, g: 0.02, b: 0.032, a: 1 }
      : { r: 0.94, g: 0.95, b: 0.965, a: 1 };

    const stats = renderer.renderToCanvas(context, clear);

    if (currentPage) {
      statsBar.textContent =
        `${smoothedFps.toFixed(0)} FPS | ${stats.drawCalls} draws | ${stats.triangles.toLocaleString()} tris | ` +
        `${stats.vertices.toLocaleString()} verts | ${stats.pipelinesCached} WGSL pipes | ` +
        `Zoom ${cam.zoom.toFixed(2)}× | ${format} | CPU ${stats.cpuSubmitMs.toFixed(2)} ms`;
    }

    requestAnimationFrame(frame);
  }

  requestAnimationFrame(frame);
}

void main();
