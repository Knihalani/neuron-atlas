import { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { useAtlasStore } from '../store';
import type { AnalysisResult } from '../types';

const VERTEX_SHADER = `
attribute vec3 semanticPosition;
attribute vec3 architecturePosition;
attribute float pointSize;
attribute float pointAlpha;
attribute vec3 pointColor;
uniform float layoutBlend;
uniform float scaleFactor;
uniform float pixelRatio;
varying vec3 vColor;
varying float vAlpha;
void main() {
  vec3 worldPosition = mix(semanticPosition, architecturePosition, layoutBlend);
  vec4 mvPosition = modelViewMatrix * vec4(worldPosition, 1.0);
  gl_Position = projectionMatrix * mvPosition;
  float depthScale = clamp(240.0 / max(20.0, -mvPosition.z), 0.7, 3.4);
  gl_PointSize = pointSize * scaleFactor * pixelRatio * depthScale;
  vColor = pointColor;
  vAlpha = pointAlpha;
}
`;

const FRAGMENT_SHADER = `
precision highp float;
varying vec3 vColor;
varying float vAlpha;
void main() {
  vec2 uv = gl_PointCoord.xy - vec2(0.5);
  float radius = length(uv) * 2.0;
  float core = smoothstep(0.82, 0.34, radius);
  float rim = smoothstep(1.0, 0.76, radius) * 0.55;
  float alpha = (core + rim) * vAlpha;
  if (alpha < 0.012) discard;
  gl_FragColor = vec4(vColor * (0.65 + 0.8 * core), alpha);
}
`;

function formatClusterName(name: string): string {
  return name.length > 28 ? `${name.slice(0, 28)}…` : name;
}

export function NeuronScene({ result }: { result: AnalysisResult }) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const layoutMode = useAtlasStore((s) => s.layoutMode);
  const selectedNeuron = useAtlasStore((s) => s.selectedNeuron);
  const hoveredNeuron = useAtlasStore((s) => s.hoveredNeuron);
  const featureFilter = useAtlasStore((s) => s.featureFilter);
  const clusterFilter = useAtlasStore((s) => s.clusterFilter);
  const minImportance = useAtlasStore((s) => s.minImportance);
  const pointScale = useAtlasStore((s) => s.pointScale);
  const selectNeuron = useAtlasStore((s) => s.selectNeuron);
  const hoverNeuron = useAtlasStore((s) => s.hoverNeuron);
  const sceneState = useRef<{
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    points: THREE.Points;
    material: THREE.ShaderMaterial;
    geometry: THREE.BufferGeometry;
    raycaster: THREE.Raycaster;
    pointer: THREE.Vector2;
    blend: number;
    labels: HTMLDivElement[];
    frame: number;
  } | null>(null);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
    renderer.setClearColor(0x000000, 0);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    host.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x07090f, 0.012);
    const camera = new THREE.PerspectiveCamera(48, 1, 0.1, 500);
    camera.position.set(34, 23, 42);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.rotateSpeed = 0.55;
    controls.zoomSpeed = 0.8;
    controls.panSpeed = 0.55;
    controls.target.set(0, 0, 0);

    const grid = new THREE.GridHelper(72, 24, 0x173341, 0x0c1a23);
    grid.position.y = -24;
    (grid.material as THREE.Material).transparent = true;
    (grid.material as THREE.Material).opacity = 0.42;
    scene.add(grid);

    const axes = new THREE.Group();
    const axisMaterialX = new THREE.LineBasicMaterial({ color: 0x1a5364, transparent: true, opacity: 0.45 });
    const axisMaterialY = new THREE.LineBasicMaterial({ color: 0x315b39, transparent: true, opacity: 0.36 });
    const axisMaterialZ = new THREE.LineBasicMaterial({ color: 0x5b3e28, transparent: true, opacity: 0.36 });
    const makeAxis = (points: THREE.Vector3[], material: THREE.LineBasicMaterial) => {
      const geometry = new THREE.BufferGeometry().setFromPoints(points);
      axes.add(new THREE.Line(geometry, material));
    };
    makeAxis([new THREE.Vector3(-30, -23.9, 0), new THREE.Vector3(30, -23.9, 0)], axisMaterialX);
    makeAxis([new THREE.Vector3(0, -23.9, -30), new THREE.Vector3(0, -23.9, 30)], axisMaterialY);
    makeAxis([new THREE.Vector3(-30, -23.9, 0), new THREE.Vector3(30, 23.9, 0)], axisMaterialZ);
    scene.add(axes);

    const geometry = new THREE.BufferGeometry();
    const material = new THREE.ShaderMaterial({
      vertexShader: VERTEX_SHADER,
      fragmentShader: FRAGMENT_SHADER,
      transparent: true,
      depthWrite: false,
      depthTest: true,
      blending: THREE.AdditiveBlending,
      uniforms: {
        layoutBlend: { value: 0 },
        scaleFactor: { value: 1 },
        pixelRatio: { value: Math.min(2, window.devicePixelRatio || 1) },
      },
    });
    const points = new THREE.Points(geometry, material);
    points.frustumCulled = false;
    scene.add(points);

    const raycaster = new THREE.Raycaster();
    raycaster.params.Points = { threshold: 0.72 };
    const pointer = new THREE.Vector2(10, 10);
    const labels: HTMLDivElement[] = [];

    const state = { renderer, scene, camera, controls, points, material, geometry, raycaster, pointer, blend: 0, labels, frame: 0 };
    sceneState.current = state;

    const resize = () => {
      const rect = host.getBoundingClientRect();
      renderer.setSize(Math.max(1, rect.width), Math.max(1, rect.height), false);
      renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
      camera.aspect = Math.max(1, rect.width) / Math.max(1, rect.height);
      camera.updateProjectionMatrix();
    };
    resize();
    const resizeObserver = new ResizeObserver(resize);
    resizeObserver.observe(host);

    const updatePointer = (event: PointerEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
    };
    const onMove = (event: PointerEvent) => {
      updatePointer(event);
      raycaster.setFromCamera(pointer, camera);
      const hit = raycaster.intersectObject(points, false)[0];
      useAtlasStore.getState().hoverNeuron(typeof hit?.index === 'number' ? hit.index : null);
      renderer.domElement.style.cursor = hit ? 'crosshair' : 'grab';
    };
    const onClick = (event: PointerEvent) => {
      updatePointer(event);
      raycaster.setFromCamera(pointer, camera);
      const hit = raycaster.intersectObject(points, false)[0];
      useAtlasStore.getState().selectNeuron(typeof hit?.index === 'number' ? hit.index : null);
    };
    renderer.domElement.addEventListener('pointermove', onMove);
    renderer.domElement.addEventListener('pointerdown', onClick);

    const clusterLabelLayer = document.createElement('div');
    clusterLabelLayer.className = 'cluster-label-layer';
    host.appendChild(clusterLabelLayer);

    const animate = () => {
      state.frame = requestAnimationFrame(animate);
      const targetBlend = useAtlasStore.getState().layoutMode === 'architecture' ? 1 : 0;
      state.blend += (targetBlend - state.blend) * 0.085;
      material.uniforms.layoutBlend.value = state.blend;
      material.uniforms.scaleFactor.value = useAtlasStore.getState().pointScale;
      const positionAttribute = state.geometry.getAttribute('position') as THREE.BufferAttribute | undefined;
      const semanticAttribute = state.geometry.getAttribute('semanticPosition') as THREE.BufferAttribute | undefined;
      const architectureAttribute = state.geometry.getAttribute('architecturePosition') as THREE.BufferAttribute | undefined;
      if (positionAttribute && semanticAttribute && architectureAttribute) {
        const positions = positionAttribute.array as Float32Array;
        const semantic = semanticAttribute.array as Float32Array;
        const architectural = architectureAttribute.array as Float32Array;
        for (let i = 0; i < positions.length; i++) {
          positions[i] = semantic[i] + (architectural[i] - semantic[i]) * state.blend;
        }
        positionAttribute.needsUpdate = true;
      }
      controls.update();
      renderer.render(scene, camera);

      const width = renderer.domElement.clientWidth;
      const height = renderer.domElement.clientHeight;
      clusterLabelLayer.innerHTML = '';
      const projected = new THREE.Vector3();
      const visibleClusters = result.clusters.slice().sort((a, b) => b.size - a.size).slice(0, 8);
      for (const cluster of visibleClusters) {
        projected.set(cluster.center[0], cluster.center[1], cluster.center[2]).project(camera);
        if (projected.z < -1 || projected.z > 1) continue;
        const label = document.createElement('div');
        label.className = 'cluster-label';
        label.style.transform = `translate(${((projected.x + 1) / 2) * width}px, ${((-projected.y + 1) / 2) * height}px)`;
        label.style.borderColor = `hsl(${cluster.hue} 78% 48% / .42)`;
        label.style.color = `hsl(${cluster.hue} 86% 74%)`;
        label.textContent = `${formatClusterName(cluster.label)} · ${cluster.size}`;
        label.addEventListener('pointerdown', (event) => {
          event.stopPropagation();
          useAtlasStore.getState().setClusterFilter(cluster.id);
        });
        clusterLabelLayer.appendChild(label);
      }
    };
    animate();

    return () => {
      cancelAnimationFrame(state.frame);
      resizeObserver.disconnect();
      renderer.domElement.removeEventListener('pointermove', onMove);
      renderer.domElement.removeEventListener('pointerdown', onClick);
      controls.dispose();
      geometry.dispose();
      material.dispose();
      renderer.dispose();
      host.innerHTML = '';
      sceneState.current = null;
    };
  }, [result]);

  useEffect(() => {
    const state = sceneState.current;
    if (!state) return;
    const count = result.neurons.length;
    const semantic = new Float32Array(count * 3);
    const architecture = new Float32Array(count * 3);
    const colors = new Float32Array(count * 3);
    const sizes = new Float32Array(count);
    const alphas = new Float32Array(count);
    const featureIndex = featureFilter ? result.features.findIndex((feature) => feature.id === featureFilter) : -1;
    const color = new THREE.Color();

    for (const neuron of result.neurons) {
      const i = neuron.index;
      semantic[i * 3] = neuron.position[0];
      semantic[i * 3 + 1] = neuron.position[1];
      semantic[i * 3 + 2] = neuron.position[2];
      architecture[i * 3] = neuron.architecturePosition[0];
      architecture[i * 3 + 1] = neuron.architecturePosition[1];
      architecture[i * 3 + 2] = neuron.architecturePosition[2];

      const cluster = result.clusters.find((item) => item.id === neuron.cluster);
      let hue = cluster?.hue ?? 190;
      let saturation = 0.78;
      let lightness = 0.42 + neuron.importance * 0.3;
      let alpha = 0.2 + neuron.importance * 0.68;

      if (featureIndex >= 0) {
        const score = neuron.profile[featureIndex] ?? 0;
        const magnitude = Math.min(1, Math.abs(score) / 2.2);
        hue = score >= 0 ? 149 : 8;
        saturation = 0.86;
        lightness = 0.28 + magnitude * 0.42;
        alpha = 0.055 + magnitude * 0.92;
      }
      if (clusterFilter !== null) {
        const active = neuron.cluster === clusterFilter;
        alpha = active ? Math.max(alpha, 0.82) : 0.035;
        lightness = active ? Math.max(lightness, 0.58) : 0.22;
        saturation = active ? saturation : 0.25;
      }
      if (neuron.importance < minImportance) alpha *= 0.08;
      if (i === hoveredNeuron) {
        lightness = 0.78;
        alpha = 1;
      }
      if (i === selectedNeuron) {
        hue = 48;
        saturation = 1;
        lightness = 0.72;
        alpha = 1;
      }

      color.setHSL(hue / 360, saturation, lightness);
      colors[i * 3] = color.r;
      colors[i * 3 + 1] = color.g;
      colors[i * 3 + 2] = color.b;
      sizes[i] = (i === selectedNeuron ? 5.8 : i === hoveredNeuron ? 4.8 : 2.2 + neuron.importance * 2.6 + neuron.causalScore * 1.2);
      alphas[i] = Math.min(1, alpha);
    }

    state.geometry.setAttribute('position', new THREE.BufferAttribute(semantic.slice(), 3));
    state.geometry.setAttribute('semanticPosition', new THREE.BufferAttribute(semantic, 3));
    state.geometry.setAttribute('architecturePosition', new THREE.BufferAttribute(architecture, 3));
    state.geometry.setAttribute('pointColor', new THREE.BufferAttribute(colors, 3));
    state.geometry.setAttribute('pointSize', new THREE.BufferAttribute(sizes, 1));
    state.geometry.setAttribute('pointAlpha', new THREE.BufferAttribute(alphas, 1));
    state.geometry.computeBoundingSphere();
  }, [result, selectedNeuron, hoveredNeuron, featureFilter, clusterFilter, minImportance, layoutMode]);

  useEffect(() => {
    void layoutMode;
  }, [layoutMode]);

  return (
    <div className="scene-wrap">
      <div ref={hostRef} className="scene-host" />
      <div className="scene-vignette" />
      <div className="scene-hud">
        <div>{result.neurons.length.toLocaleString()} MLP neurons</div>
        <div>{result.probeCount} contrast probes</div>
        <div>{result.backend === 'webgpu' ? 'WebGPU active' : 'CPU fallback'}</div>
      </div>
    </div>
  );
}
