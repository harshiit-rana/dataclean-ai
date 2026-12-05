import { useEffect, useRef, useState, type ReactNode } from "react";
import * as THREE from "three";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";

/** The landing page's 3D scene (#152): a field of cells that starts scattered, with the "messy" ones in amber, and
 * settles into an ordered grid where they turn teal -- what the tool does to a file. Then it idles: a slow wave and
 * a highlight sweeping across like a scan.
 *
 * Loaded only by the landing page (React.lazy), so no page of the tool downloads three.js. Decorative, so the canvas
 * is aria-hidden. Under prefers-reduced-motion it draws the settled grid once and stops. It pauses when scrolled out
 * of view or when the tab is hidden, follows the light/dark theme, and releases every GPU resource on unmount (React
 * StrictMode mounts twice in development). Without WebGL it shows `fallback` instead. */

const SIDE = 8;
const COUNT = SIDE * SIDE;
const GAP = 1.18;
const SETTLE_SECONDS = 2.6;

type Palette = { base: THREE.Color; messy: THREE.Color; accent: THREE.Color };

function palette(): Palette {
  const dark = document.documentElement.classList.contains("dark");
  return {
    base: new THREE.Color(dark ? "#2a2a30" : "#e7e7ea"),
    messy: new THREE.Color("#f59e0b"),
    accent: new THREE.Color(dark ? "#2dd4bf" : "#0f766e"),
  };
}

function easeInOutCubic(t: number) {
  return t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2;
}

function webglAvailable(): boolean {
  try {
    const canvas = document.createElement("canvas");
    return Boolean(canvas.getContext("webgl2") ?? canvas.getContext("webgl"));
  } catch {
    return false;
  }
}

export default function HeroScene({ fallback }: { fallback?: ReactNode }) {
  const container = useRef<HTMLDivElement | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    const host = container.current;
    if (!host) return;
    if (!webglAvailable()) {
      setFailed(true);
      return;
    }

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "low-power" });
    } catch {
      setFailed(true);
      return;
    }
    const reduceMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;

    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.domElement.setAttribute("aria-hidden", "true");
    renderer.domElement.style.display = "block";
    host.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 100);
    camera.position.set(14.5, 15.5, 17);
    camera.lookAt(0, -0.6, 0);

    scene.add(new THREE.HemisphereLight(0xffffff, 0x444455, 1.6));
    const sun = new THREE.DirectionalLight(0xffffff, 1.4);
    sun.position.set(6, 12, 4);
    scene.add(sun);

    const geometry = new RoundedBoxGeometry(0.92, 0.32, 0.92, 3, 0.12);
    const material = new THREE.MeshStandardMaterial({ roughness: 0.45, metalness: 0.05 });
    const cells = new THREE.InstancedMesh(geometry, material, COUNT);
    const group = new THREE.Group();
    group.add(cells);
    scene.add(group);

    // Fixed seed, so the scene is the same on every visit.
    let seed = 7;
    const random = () => {
      seed = (seed * 16807) % 2147483647;
      return (seed - 1) / 2147483646;
    };

    const offset = ((SIDE - 1) * GAP) / 2;
    const items = Array.from({ length: COUNT }, (_, index) => {
      const x = (index % SIDE) * GAP - offset;
      const z = Math.floor(index / SIDE) * GAP - offset;
      return {
        target: new THREE.Vector3(x, 0, z),
        start: new THREE.Vector3(x + (random() - 0.5) * 1.6, 0.6 + random() * 3.2, z + (random() - 0.5) * 1.6),
        spin: new THREE.Euler((random() - 0.5) * 2.4, (random() - 0.5) * 2.4, (random() - 0.5) * 2.4),
        messy: random() < 0.18,
        highlight: random() < 0.12,
        // Settle from one corner to the other, so the order spreads across the grid.
        delay: ((index % SIDE) + Math.floor(index / SIDE)) / (2 * SIDE),
      };
    });

    let colors = palette();
    const dummy = new THREE.Object3D();
    const color = new THREE.Color();

    const draw = (elapsed: number) => {
      const settle = reduceMotion ? 1 : Math.min(1, elapsed / SETTLE_SECONDS);
      const sweep = ((elapsed * 0.35) % 1.6) * SIDE - SIDE * 0.3;
      items.forEach((item, index) => {
        const local = easeInOutCubic(Math.min(1, Math.max(0, (settle - item.delay * 0.55) / 0.45)));
        dummy.position.lerpVectors(item.start, item.target, local);
        const column = index % SIDE;
        const row = Math.floor(index / SIDE);
        if (!reduceMotion && local >= 1) {
          dummy.position.y += Math.sin(elapsed * 1.2 + (column + row) * 0.5) * 0.06;
        }
        dummy.rotation.set(
          item.spin.x * (1 - local),
          item.spin.y * (1 - local),
          item.spin.z * (1 - local)
        );
        dummy.updateMatrix();
        cells.setMatrixAt(index, dummy.matrix);

        const scan = !reduceMotion && local >= 1 ? Math.max(0, 1 - Math.abs(column + row * 0.35 - sweep) / 1.4) : 0;
        if (item.messy) color.copy(colors.messy).lerp(colors.accent, local);
        else if (item.highlight) color.copy(colors.base).lerp(colors.accent, 0.55 * local);
        else color.copy(colors.base);
        if (scan > 0) color.lerp(colors.accent, scan * 0.6);
        cells.setColorAt(index, color);
      });
      cells.instanceMatrix.needsUpdate = true;
      if (cells.instanceColor) cells.instanceColor.needsUpdate = true;
    };

    // Follow the pointer a little, eased.
    const pointer = { x: 0, y: 0 };
    const onPointer = (event: PointerEvent) => {
      pointer.x = event.clientX / window.innerWidth - 0.5;
      pointer.y = event.clientY / window.innerHeight - 0.5;
    };

    const resize = () => {
      const { width, height } = host.getBoundingClientRect();
      if (width === 0 || height === 0) return;
      renderer.setSize(width, height, false);
      renderer.domElement.style.width = `${width}px`;
      renderer.domElement.style.height = `${height}px`;
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
    };

    let frame = 0;
    let running = false;
    let visible = true;
    let elapsed = 0;
    let last = 0;

    const render = () => {
      group.rotation.y += (pointer.x * 0.35 - group.rotation.y) * 0.05;
      group.rotation.x += (pointer.y * 0.12 - group.rotation.x) * 0.05;
      renderer.render(scene, camera);
    };

    const tick = (now: number) => {
      if (!running) return;
      elapsed += last ? Math.min(0.05, (now - last) / 1000) : 0;
      last = now;
      draw(elapsed);
      render();
      frame = requestAnimationFrame(tick);
    };

    const start = () => {
      if (running || reduceMotion || !visible || document.hidden) return;
      running = true;
      last = 0;
      frame = requestAnimationFrame(tick);
    };
    const stop = () => {
      running = false;
      cancelAnimationFrame(frame);
    };

    resize();
    draw(reduceMotion ? SETTLE_SECONDS : 0);
    render();

    const resizeObserver = new ResizeObserver(() => {
      resize();
      if (!running) render();
    });
    resizeObserver.observe(host);

    const visibility = new IntersectionObserver((entries) => {
      visible = entries.some((entry) => entry.isIntersecting);
      if (visible) start();
      else stop();
    });
    visibility.observe(host);

    const onVisibility = () => (document.hidden ? stop() : start());
    document.addEventListener("visibilitychange", onVisibility);
    window.addEventListener("pointermove", onPointer, { passive: true });

    // The theme toggle flips a class on <html>; recolour without a reload.
    const themeObserver = new MutationObserver(() => {
      colors = palette();
      draw(reduceMotion ? SETTLE_SECONDS : elapsed);
      render();
    });
    themeObserver.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });

    start();

    return () => {
      stop();
      resizeObserver.disconnect();
      visibility.disconnect();
      themeObserver.disconnect();
      document.removeEventListener("visibilitychange", onVisibility);
      window.removeEventListener("pointermove", onPointer);
      cells.dispose();
      geometry.dispose();
      material.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
      renderer.domElement.remove();
    };
  }, []);

  if (failed) return <>{fallback ?? null}</>;
  return <div ref={container} className="absolute inset-0 animate-fade-in" aria-hidden />;
}
