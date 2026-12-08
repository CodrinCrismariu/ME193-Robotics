import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { SparkRenderer, SplatMesh, SplatFileType } from '@sparkjsdev/spark';

const byId = id => document.getElementById(id);
const state = byId('status');

async function start() {
    const config = JSON.parse(byId('cameras').textContent);
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x20292b);
    const host = byId('scene');
    const camera = new THREE.PerspectiveCamera(config.fov, 1, 0.02, 2000);
    camera.up.fromArray(config.up);
    const renderer = new THREE.WebGLRenderer({ antialias: false, alpha: false });
    const gl = renderer.getContext();
    const deviceInfo = gl.getExtension('WEBGL_debug_renderer_info');
    const gpu = deviceInfo ? String(gl.getParameter(deviceInfo.UNMASKED_RENDERER_WEBGL)) : '';
    const software = /swiftshader|llvmpipe|software|basic render/i.test(gpu);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    host.prepend(renderer.domElement);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.fromArray(config.target);
    const radius = new THREE.Vector3().fromArray(config.positions.front).distanceTo(controls.target);
    controls.minDistance = radius * 0.18;
    controls.maxDistance = radius * 3;
    controls.enableDamping = true;
    controls.enablePan = false;
    controls.autoRotateSpeed = 1.4;
    let ready = false;
    let scheduled = false;
    let previousTime = performance.now();
    function requestRender() {
        if (!ready || scheduled) return;
        scheduled = true;
        requestAnimationFrame(now => {
            scheduled = false;
            controls.update(Math.min((now - previousTime) / 1000, 0.1));
            previousTime = now;
            renderer.render(scene, camera);
            if (controls.autoRotate) requestRender();
        });
    }
    controls.addEventListener('change', requestRender);

    function choose(view) {
        controls.reset();
        camera.up.fromArray(config.up);
        controls.target.fromArray(config.target);
        camera.position.fromArray(config.positions[view]);
        camera.lookAt(controls.target);
        controls.update();
        document.querySelectorAll('[data-view]').forEach(button => {
            button.setAttribute('aria-pressed', String(button.dataset.view === view));
        });
    }
    function spin(enabled) {
        controls.autoRotate = enabled;
        byId('spin').setAttribute('aria-pressed', String(enabled));
        byId('spin').textContent = enabled ? 'Pause rotation' : 'Rotate';
        requestRender();
    }
    document.querySelectorAll('[data-view]').forEach(button => {
        button.onclick = () => { spin(false); choose(button.dataset.view); };
    });
    controls.addEventListener('start', () => {
        spin(false);
        document.querySelectorAll('[data-view]').forEach(button => button.setAttribute('aria-pressed', 'false'));
    });
    byId('spin').onclick = () => spin(!controls.autoRotate);
    function resize() {
        const box = host.getBoundingClientRect();
        renderer.setSize(box.width, box.height, false);
        camera.aspect = box.width / box.height;
        camera.updateProjectionMatrix();
        requestRender();
    }
    new ResizeObserver(resize).observe(host);
    resize();
    choose('front');
    controls.saveState();

    const spark = new SparkRenderer({ renderer, onDirty: requestRender, sortRadial: false,
        enableLod: software, lodSplatCount: software ? 170000 : undefined });
    scene.add(spark);
    const source = byId('payload');
    const encoded = source.textContent.trim();
    let bytes;
    if (Uint8Array.fromBase64) {
        bytes = Uint8Array.fromBase64(encoded);
    } else {
        const binary = atob(encoded);
        bytes = new Uint8Array(binary.length);
        for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    }
    source.remove();
    const head = new SplatMesh({ fileBytes: bytes, fileType: SplatFileType.SPZ, lod: software });
    // Spark 2.4 decodes SPZ in the same right/up/back axes as the Atlas cameras.
    scene.add(head);
    await head.initialized;
    ready = true;
    requestRender();
    state.hidden = true;
    document.documentElement.dataset.loaded = 'splat';
    host.setAttribute('aria-busy', 'false');
}
start().catch(error => {
    console.error(error);
    state.textContent = 'The splat could not be displayed. Open the accompanying orbit video or use a browser with WebGL 2.';
});
