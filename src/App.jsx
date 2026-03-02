import React, { useState, useEffect, useRef } from 'react';
import * as THREE from 'three';

// --- Physics & Simulation Constants ---
const COLUMN_RADIUS = 120;
const COLUMN_HEIGHT = 600; 
const FUNNEL_HEIGHT = 100;
const SPOUT_HEIGHT = 80;
const SPOUT_RADIUS = 15;
const BEAD_RADIUS = 16; 
const FLOW_RATE = 1.4; 
const BROWNIAN_MOTION = 0.4; 
const MAX_PARTICLES = 3000;
const MAX_ELUENT = 2500;
const NUM_BINS = 128; 

// --- Physical Coordinate System ---
const BOTTOM_OF_COLUMN = -COLUMN_HEIGHT / 2; 
const BOTTOM_OF_FUNNEL = BOTTOM_OF_COLUMN - FUNNEL_HEIGHT; 
const BOTTOM_OF_SPOUT = BOTTOM_OF_FUNNEL - SPOUT_HEIGHT; 
const TUBES_GROUP_Y = BOTTOM_OF_SPOUT - 50; 
const BENCH_Y = TUBES_GROUP_Y - 40; 
const BEAD_TOP = 0.0; 

const TYPE_COLORS = {
  Salt: 0xfde047,    
  Solvent: 0xf472b6, 
  Ligand: 0xc084fc   
};

const MODES = {
  SEC: 'SEC',
  IEC: 'IEC',
  AFF: 'AFF',
  RPC: 'RPC'
};

// --- Procedural Polypeptide Geometry Generators ---
const generateRandomWalk = (numNodes, stepSize) => {
    const pos = [new THREE.Vector3(0,0,0)];
    for(let i=1; i<numNodes; i++) {
        const prev = pos[i-1];
        let next;
        let attempts = 0;
        do {
            const dir = new THREE.Vector3((Math.random()-0.5)*2, (Math.random()-0.5)*2, (Math.random()-0.5)*2).normalize();
            next = prev.clone().add(dir.multiplyScalar(stepSize));
            attempts++;
        } while (attempts < 10 && pos.some(p => p.distanceTo(next) < stepSize * 0.5)); 
        pos.push(next);
    }
    const center = new THREE.Vector3();
    pos.forEach(p => center.add(p));
    center.divideScalar(numNodes);
    pos.forEach(p => p.sub(center));
    return pos;
};

const createBaseProteinGeometry = (positions, targetRadius) => {
    const baseGeo = new THREE.SphereGeometry(1, 8, 8); 
    const vCount = baseGeo.attributes.position.count;
    const iCount = baseGeo.index.count;
    
    const posArr = new Float32Array(vCount * positions.length * 3);
    const indArr = new Uint16Array(iCount * positions.length);
    const tempPos = new THREE.Vector3();
    
    for(let i=0; i<positions.length; i++) {
        const offset = positions[i];
        for(let v=0; v<vCount; v++) {
            tempPos.fromBufferAttribute(baseGeo.attributes.position, v);
            posArr[(i*vCount + v)*3] = tempPos.x + offset.x;
            posArr[(i*vCount + v)*3+1] = tempPos.y + offset.y;
            posArr[(i*vCount + v)*3+2] = tempPos.z + offset.z;
        }
        for(let j=0; j<iCount; j++) {
            indArr[i*iCount + j] = baseGeo.index.array[j] + i*vCount;
        }
    }
    
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
    geo.setIndex(new THREE.BufferAttribute(indArr, 1));
    geo.computeVertexNormals();
    geo.computeBoundingSphere();
    
    const scale = targetRadius / geo.boundingSphere.radius;
    geo.scale(scale, scale, scale);
    
    return geo;
};

// --- Custom GLSL Shaders ---

const macroVertexShader = `
  varying vec3 vWorldPosition;
  uniform float uTime;
  void main() {
    vec3 pos = position;
    float localTop = 240.0; 
    float waveDist = smoothstep(localTop - 10.0, localTop, pos.y);
    
    float bump = (sin(pos.x * 0.15) * cos(pos.z * 0.15) * 8.0) + (sin(pos.x * 0.4 + pos.z * 0.2) * 3.0);
    pos.y += bump * waveDist;
    
    vec4 worldPosition = modelMatrix * vec4(pos, 1.0);
    vWorldPosition = worldPosition.xyz;
    gl_Position = projectionMatrix * viewMatrix * worldPosition;
  }
`;

const macroFragmentShader = `
  uniform sampler2D uGradientTex;
  uniform float uBeadTop;
  uniform float uFunnelTop;
  uniform float uFunnelBottom;
  uniform float uSpoutBottom;
  uniform float uColRadius;
  uniform float uSpoutRadius;
  uniform float uOpacity;

  varying vec3 vWorldPosition;

  float getRadius(float y) {
      if (y > uFunnelTop) return uColRadius;
      if (y < uFunnelBottom) return uSpoutRadius;
      float progress = (uFunnelTop - y) / (uFunnelTop - uFunnelBottom);
      return mix(uColRadius, uSpoutRadius, progress);
  }

  void main() {
      float r = getRadius(vWorldPosition.y);
      float d = length(vWorldPosition.xz);
      
      if (d > r + 1.0) discard;

      float totalHeight = uBeadTop - uFunnelTop;
      float yRatio = 0.0;
      if (vWorldPosition.y > uFunnelTop) {
          yRatio = clamp((vWorldPosition.y - uFunnelTop) / totalHeight, 0.0, 1.0);
      }

      vec4 gradColor = texture2D(uGradientTex, vec2(0.5, yRatio));
      
      vec3 normal = normalize(vec3(vWorldPosition.x, 0.0, vWorldPosition.z));
      vec3 lightDir = normalize(vec3(1.0, 0.8, 0.5));
      float diff = max(dot(normal, lightDir), 0.0) * 0.5 + 0.5;
      
      vec3 finalColor = gradColor.rgb * diff;
      gl_FragColor = vec4(finalColor, gradColor.a * uOpacity);
  }
`;

const vialVertexShader = `
  varying vec3 vWorldPos;
  varying vec3 vLocalPos;
  void main() {
    vLocalPos = position;
    vec4 worldPosition = modelMatrix * vec4(position, 1.0);
    vWorldPos = worldPosition.xyz;
    gl_Position = projectionMatrix * viewMatrix * worldPosition;
  }
`;

const vialFragmentShader = `
  uniform vec3 uColor;
  uniform float uFill;
  uniform float uSlosh;
  uniform float uBaseY;
  uniform float uTime;
  uniform float uIsFilling;
  varying vec3 vWorldPos;
  varying vec3 vLocalPos;

  void main() {
    if (uFill < 0.01) discard; 
    
    float sloshOffset = uSlosh * vLocalPos.x * 0.4; 
    float ripplePhase = uTime * 12.0 - vLocalPos.x * 0.8 - vLocalPos.z * 0.5;
    float ripple = sin(ripplePhase) * 1.5 * uIsFilling;
    
    float fillWorldY = uBaseY - 38.0 + (uFill * 76.0) + sloshOffset + ripple; 
    
    if (vWorldPos.y > fillWorldY) discard; 

    float meniscus = smoothstep(fillWorldY - 2.0, fillWorldY, vWorldPos.y);
    vec3 finalColor = mix(uColor, uColor * 0.6, meniscus);

    gl_FragColor = vec4(finalColor, 0.92); 
  }
`;

const cloudVertexShader = `
  varying vec3 vWorldPosition;
  void main() {
    vec4 worldPosition = modelMatrix * vec4(position, 1.0);
    vWorldPosition = worldPosition.xyz;
    gl_Position = projectionMatrix * viewMatrix * worldPosition;
  }
`;

const cloudFragmentShader = `
  uniform float uTime;
  uniform vec3 uColor;
  uniform float uColRadius;
  uniform float uSpoutRadius;
  uniform float uColumnTop;
  uniform float uBeadTop;
  uniform float uFunnelTop;
  uniform float uFunnelBottom;
  uniform float uSpoutBottom;
  uniform float uDropBottom;
  uniform float uIsMacro;
  uniform sampler2D uGradientTex;
  
  varying vec3 vWorldPosition;

  vec4 permute(vec4 x){return mod(((x*34.0)+1.0)*x, 289.0);}
  vec4 taylorInvSqrt(vec4 r){return 1.79284291400159 - 0.85373472095314 * r;}
  float snoise(vec3 v){ 
    const vec2  C = vec2(1.0/6.0, 1.0/3.0) ;
    const vec4  D = vec4(0.0, 0.5, 1.0, 2.0);
    vec3 i  = floor(v + dot(v, C.yyy) );
    vec3 x0 = v - i + dot(i, C.xxx) ;
    vec3 g = step(x0.yzx, x0.xyz);
    vec3 l = 1.0 - g;
    vec3 i1 = min( g.xyz, l.zxy );
    vec3 i2 = max( g.xyz, l.zxy );
    vec3 x1 = x0 - i1 + 1.0 * C.xxx;
    vec3 x2 = x0 - i2 + 2.0 * C.xxx;
    vec3 x3 = x0 - 1.0 + 3.0 * C.xxx;
    i = mod(i, 289.0 ); 
    vec4 p = permute( permute( permute( i.z + vec4(0.0, i1.z, i2.z, 1.0 )) + i.y + vec4(0.0, i1.y, i2.y, 1.0 )) + i.x + vec4(0.0, i1.x, i2.x, 1.0 ));
    float n_ = 1.4142135623730950488016887242097;
    vec3  ns = n_ * D.wyz - D.xzx;
    vec4 j = p - 49.0 * floor(p * ns.z *ns.z);
    vec4 x_ = floor(j * ns.z);
    vec4 y_ = floor(j - 7.0 * x_ );
    vec4 x = x_ *ns.x + ns.yyyy;
    vec4 y = y_ *ns.x + ns.yyyy;
    vec4 h = 1.0 - abs(x) - abs(y);
    vec4 b0 = vec4( x.xy, y.xy );
    vec4 b1 = vec4( x.zw, y.zw );
    vec4 s0 = floor(b0)*2.0 + 1.0;
    vec4 s1 = floor(b1)*2.0 + 1.0;
    vec4 sh = -step(h, vec4(0.0));
    vec4 a0 = b0.xzyw + s0.xzyw*sh.xxyy ;
    vec4 a1 = b1.xzyw + s1.xzyw*sh.zzww ;
    vec3 p0 = vec3(a0.xy,h.x);
    vec3 p1 = vec3(a0.zw,h.y);
    vec3 p2 = vec3(a1.xy,h.z);
    vec3 p3 = vec3(a1.zw,h.w);
    vec4 norm = taylorInvSqrt(vec4(dot(p0,p0), dot(p1,p1), dot(p2, p2), dot(p3,p3)));
    p0 *= norm.x; p1 *= norm.y; p2 *= norm.z; p3 *= norm.w;
    vec4 m = max(0.5 - vec4(dot(x0,x0), dot(x1,x1), dot(x2,x2), dot(x3,x3)), 0.0);
    m = m * m;
    return 42.0 * dot( m*m, vec4( dot(p0,x0), dot(p1,x1), dot(p2,x2), dot(p3,x3) ) );
  }

  float getRadius(float y) {
      if (y > uFunnelTop) return uColRadius;
      if (y > uFunnelBottom) {
          float progress = (uFunnelTop - y) / (uFunnelTop - uFunnelBottom);
          return mix(uColRadius, uSpoutRadius, progress);
      }
      if (y > uSpoutBottom) return uSpoutRadius;
      return uSpoutRadius * 0.4; 
  }

  void main() {
    if (vWorldPosition.y > uBeadTop) discard;

    vec3 ro = cameraPosition;
    vec3 rd = normalize(vWorldPosition - cameraPosition);
    float density = 0.0;
    float stepSize = 5.0; 
    vec3 pos = vWorldPosition; 
    
    for(int i = 0; i < 40; i++) {
        pos += rd * stepSize;
        if (pos.y > uColumnTop || pos.y < uDropBottom) continue;
        float r = getRadius(pos.y);
        float d = length(pos.xz);
        if (d < r) {
            vec3 noisePos = pos * 0.02;
            noisePos.y += uTime * 0.6; 
            float n = snoise(noisePos) * 0.5 + 0.5;
            n += snoise(noisePos * 2.0) * 0.25;
            float edgeFade = smoothstep(r, r - 8.0, d);
            density += smoothstep(0.3, 0.7, n) * 0.03 * edgeFade; 
        }
        if (density > 0.95) break;
    }
    if (density <= 0.01) discard;

    float totalHeight = uBeadTop - uFunnelTop;
    float yRatio = 0.0;
    if (vWorldPosition.y > uFunnelTop) {
        yRatio = clamp((vWorldPosition.y - uFunnelTop) / totalHeight, 0.0, 1.0);
    }
    vec4 gradColor = texture2D(uGradientTex, vec2(0.5, yRatio));
    
    vec3 particleColor = gradColor.rgb;
    float isParticle = min(1.0, length(vec3(1.0) - particleColor) * 2.0); 
    vec3 finalBaseColor = mix(uColor, particleColor, isParticle);

    float topFade = mix(1.0, 0.15, smoothstep(uBeadTop - 150.0, uBeadTop, vWorldPosition.y));
    
    float macroAlpha = 1.0;
    if (vWorldPosition.y > uFunnelTop) {
        macroAlpha = mix(1.0, 0.0, uIsMacro);
    }

    gl_FragColor = vec4(finalBaseColor, min(density, 0.35) * macroAlpha * topFade); 
  }
`;

export default function App() {
  const mountRef = useRef(null);
  const guiRefs = useRef([]);
  
  const [isDarkMode, setIsDarkMode] = useState(false);
  const [mode, setMode] = useState(MODES.SEC);
  const [solventFlowing, setSolventFlowing] = useState(false);
  const [beadsTransparent, setBeadsTransparent] = useState(false);
  const [isMacroView, setIsMacroView] = useState(false);
  const [particleCount, setParticleCount] = useState(0);
  const [collectedFractions, setCollectedFractions] = useState(0);

  const [poreSize, setPoreSize] = useState(3.5);
  const [ionCharge, setIonCharge] = useState(0.0);
  const [epitopeShape, setEpitopeShape] = useState('A');
  const [mobilePolarity, setMobilePolarity] = useState(0.5);

  const sceneRef = useRef(null);
  const cameraRef = useRef(null);
  const rendererRef = useRef(null);
  const reqRef = useRef(null);
  
  const holdSampleInterval = useRef(null);
  const holdEluentInterval = useRef(null);
  
  const state = useRef({
    particles: [], beads: [], eluent: [], mouse: new THREE.Vector2(-1000, -1000), hoveredTube: -1,
    cameraTargetY: 0, solventFlowing: false, mode: MODES.SEC, isMacroView: false, beadsTransparent: false,
    meshes: {}, materials: {}, tubesGroup: null, liquidMeshes: [], tubeData: [],
    activeTube: 0, tubeFill: 0, solventCloud: null, shaderUniforms: null,
    macroTexture: null, macroTextureData: null, macroVolume: null,
    poreSize: 3.5, ionCharge: 0.0, epitopeShape: 'A', mobilePolarity: 0.5,
    viewBlend: 0.0, modeBlend: 1.0, transparencyBlend: 0.0, targetMode: MODES.SEC, isModeTransitioning: false
  });

  const camControls = useRef({
    theta: Math.PI / 4, phi: Math.PI / 2.2, 
    radius: 800, targetRadius: 800, 
    isDragging: false, lastMouseX: 0, lastMouseY: 0
  });

  useEffect(() => {
      const match = window.matchMedia('(prefers-color-scheme: dark)');
      setIsDarkMode(match.matches);
      const handler = (e) => setIsDarkMode(e.matches);
      match.addEventListener('change', handler);
      return () => match.removeEventListener('change', handler);
  }, []);

  useEffect(() => {
      if (sceneRef.current) {
          sceneRef.current.background = new THREE.Color(isDarkMode ? '#0f172a' : '#cbd5e1');
      }
  }, [isDarkMode]);

  useEffect(() => {
    return () => {
      if (holdSampleInterval.current) clearInterval(holdSampleInterval.current);
      if (holdEluentInterval.current) clearInterval(holdEluentInterval.current);
    };
  }, []);

  useEffect(() => { state.current.poreSize = poreSize; }, [poreSize]);
  useEffect(() => { state.current.mobilePolarity = mobilePolarity; }, [mobilePolarity]);
  useEffect(() => { state.current.beadsTransparent = beadsTransparent; }, [beadsTransparent]);
  
  useEffect(() => { 
      if (state.current.mode === MODES.AFF && state.current.meshes.dec2) {
          const oldGeo = state.current.meshes.dec2.geometry;
          let newGeo;
          if (epitopeShape === 'A') {
              newGeo = new THREE.SphereGeometry(2.0, 8, 8);
          } else {
              newGeo = new THREE.BoxGeometry(3.5, 3.5, 3.5);
          }
          newGeo.translate(0, 4, 0);
          newGeo.rotateX(Math.PI/2);
          state.current.meshes.dec2.geometry = newGeo;
          if(oldGeo) oldGeo.dispose();
      }
      state.current.epitopeShape = epitopeShape; 
  }, [epitopeShape]);

  useEffect(() => { 
      state.current.ionCharge = ionCharge; 
      if (state.current.mode === MODES.IEC) {
          if (state.current.materials.dec2 && state.current.materials.dec1) {
              const red = new THREE.Color(0xef4444);
              const blue = new THREE.Color(0x3b82f6);
              const neutral = new THREE.Color(0xffffff);
              const c = new THREE.Color();
              if (ionCharge > 0) c.lerpColors(neutral, blue, ionCharge / 2.0);
              else c.lerpColors(neutral, red, Math.abs(ionCharge) / 2.0);
              
              state.current.materials.dec1.color.copy(c);
              state.current.materials.dec2.color.copy(c);
          }
      }
  }, [ionCharge]);

  const handleModeChange = (newMode) => {
    if (state.current.mode === newMode || state.current.isModeTransitioning) return;
    state.current.targetMode = newMode;
    state.current.isModeTransitioning = true;
    setMode(newMode); 
  };

  const flushColumn = () => {
    clearScene();
    initSimulation(state.current.mode);
  };

  useEffect(() => {
    if (!mountRef.current) return;
    const width = mountRef.current.clientWidth;
    const height = mountRef.current.clientHeight;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(isDarkMode ? '#0f172a' : '#cbd5e1');
    sceneRef.current = scene;

    const camera = new THREE.PerspectiveCamera(45, width / height, 1, 4000);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    renderer.setSize(width, height);
    renderer.setPixelRatio(window.devicePixelRatio);
    
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    
    mountRef.current.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    scene.add(new THREE.AmbientLight(0xffffff, 0.5));
    
    const dirLight = new THREE.DirectionalLight(0xffffff, 0.9);
    dirLight.position.set(300, 600, 400);
    dirLight.castShadow = true;
    dirLight.shadow.mapSize.width = 2048;
    dirLight.shadow.mapSize.height = 2048;
    dirLight.shadow.camera.near = 10;
    dirLight.shadow.camera.far = 3000;
    dirLight.shadow.camera.left = -500;
    dirLight.shadow.camera.right = 500;
    dirLight.shadow.camera.top = 500;
    dirLight.shadow.camera.bottom = -500;
    dirLight.shadow.bias = -0.001;
    scene.add(dirLight);
    
    const fillLight = new THREE.DirectionalLight(0xffffff, 0.2);
    fillLight.position.set(-300, 400, -400);
    scene.add(fillLight);

    // --- Laboratory Environment Setup ---
    const benchGeo = new THREE.BoxGeometry(2000, 50, 1000);
    const benchMat = new THREE.MeshStandardMaterial({ color: 0x111827, roughness: 0.6, metalness: 0.2 });
    const bench = new THREE.Mesh(benchGeo, benchMat);
    bench.position.y = BENCH_Y - 25; 
    bench.receiveShadow = true;
    scene.add(bench);

    const standMat = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.7, metalness: 0.3 });
    const metallicMat = new THREE.MeshStandardMaterial({ color: 0x9ca3af, roughness: 0.4, metalness: 0.8 });

    const standZ = -200;
    const baseGeo = new THREE.BoxGeometry(150, 15, 200);
    const standBase = new THREE.Mesh(baseGeo, standMat);
    standBase.position.set(0, BENCH_Y + 7.5, standZ);
    standBase.castShadow = true; standBase.receiveShadow = true;
    scene.add(standBase);

    const rodHeight = COLUMN_HEIGHT + 400;
    const rodGeo = new THREE.CylinderGeometry(8, 8, rodHeight);
    const rod = new THREE.Mesh(rodGeo, metallicMat);
    rod.position.set(0, BENCH_Y + 15 + rodHeight / 2, standZ);
    rod.castShadow = true; rod.receiveShadow = true;
    scene.add(rod);

    const bossheadGeo = new THREE.BoxGeometry(25, 35, 25);
    const bosshead = new THREE.Mesh(bossheadGeo, standMat);
    bosshead.position.set(0, 0, standZ); 
    bosshead.castShadow = true;
    scene.add(bosshead);

    const armLength = Math.abs(standZ) - COLUMN_RADIUS - 10;
    const clampArmGeo = new THREE.CylinderGeometry(5, 5, armLength);
    const clampArm = new THREE.Mesh(clampArmGeo, metallicMat);
    clampArm.rotation.x = Math.PI / 2;
    clampArm.position.set(0, 0, standZ + armLength / 2);
    clampArm.castShadow = true;
    scene.add(clampArm);

    const jawGeo = new THREE.TorusGeometry(COLUMN_RADIUS + 4, 6, 16, 32, Math.PI * 1.3);
    const jaw = new THREE.Mesh(jawGeo, standMat);
    jaw.rotation.x = Math.PI / 2;
    jaw.rotation.z = -Math.PI / 2 - (0.65 * Math.PI); 
    jaw.position.set(0, 0, 0);
    jaw.castShadow = true;

    const capGeo = new THREE.SphereGeometry(6, 16, 16);
    const cap1 = new THREE.Mesh(capGeo, standMat);
    cap1.position.set(COLUMN_RADIUS + 4, 0, 0);
    const cap2 = new THREE.Mesh(capGeo, standMat);
    const angle = Math.PI * 1.3;
    cap2.position.set((COLUMN_RADIUS + 4) * Math.cos(angle), (COLUMN_RADIUS + 4) * Math.sin(angle), 0);
    jaw.add(cap1);
    jaw.add(cap2);
    scene.add(jaw);

    // --- Column & Simulation Setup ---
    const glassMat = new THREE.MeshPhongMaterial({ color: 0xeeeeee, transparent: true, opacity: 0.15, depthWrite: false, side: THREE.BackSide });
    
    const mainBody = new THREE.Mesh(new THREE.CylinderGeometry(COLUMN_RADIUS + 2, COLUMN_RADIUS + 2, COLUMN_HEIGHT, 32, 1, true), glassMat);
    mainBody.position.y = 0; mainBody.renderOrder = 6;
    scene.add(mainBody);

    const funnel = new THREE.Mesh(new THREE.CylinderGeometry(COLUMN_RADIUS + 2, SPOUT_RADIUS + 2, FUNNEL_HEIGHT, 32, 1, true), glassMat);
    funnel.position.y = BOTTOM_OF_COLUMN - FUNNEL_HEIGHT / 2; funnel.renderOrder = 6;
    scene.add(funnel);

    const spout = new THREE.Mesh(new THREE.CylinderGeometry(SPOUT_RADIUS + 2, SPOUT_RADIUS + 2, SPOUT_HEIGHT, 16, 1, true), glassMat);
    spout.position.y = BOTTOM_OF_FUNNEL - SPOUT_HEIGHT / 2; spout.renderOrder = 6;
    scene.add(spout);

    // --- Macro Volume Texture ---
    const macroTextureData = new Uint8Array(NUM_BINS * 4);
    for(let i=0; i<NUM_BINS*4; i+=4) { macroTextureData[i]=255; macroTextureData[i+1]=255; macroTextureData[i+2]=255; macroTextureData[i+3]=255; }
    const macroTexture = new THREE.DataTexture(macroTextureData, 1, NUM_BINS, THREE.RGBAFormat);
    macroTexture.wrapS = THREE.ClampToEdgeWrapping;
    macroTexture.wrapT = THREE.ClampToEdgeWrapping;
    macroTexture.minFilter = THREE.LinearFilter;
    macroTexture.magFilter = THREE.LinearFilter;
    macroTexture.generateMipmaps = false;
    macroTexture.needsUpdate = true;

    const uniforms = {
        uTime: { value: 0.0 }, uColor: { value: new THREE.Color(0x38bdf8) },
        uColRadius: { value: COLUMN_RADIUS }, uSpoutRadius: { value: SPOUT_RADIUS },
        uColumnTop: { value: COLUMN_HEIGHT / 2.0 }, uFunnelTop: { value: BOTTOM_OF_COLUMN },
        uFunnelBottom: { value: BOTTOM_OF_FUNNEL }, uSpoutBottom: { value: BOTTOM_OF_SPOUT },
        uDropBottom: { value: TUBES_GROUP_Y },
        uOpacity: { value: 1.0 }, uIsMacro: { value: 0.0 }, uBeadTop: { value: BEAD_TOP },
        uGradientTex: { value: macroTexture }
    };
    state.current.shaderUniforms = uniforms;

    const totalCloudHeight = COLUMN_HEIGHT + FUNNEL_HEIGHT + SPOUT_HEIGHT + 50; 
    const cloudGeo = new THREE.CylinderGeometry(COLUMN_RADIUS + 2, COLUMN_RADIUS + 2, totalCloudHeight + 10, 32);
    const cloudMat = new THREE.ShaderMaterial({
        vertexShader: cloudVertexShader, fragmentShader: cloudFragmentShader,
        uniforms, transparent: true, depthWrite: false, side: THREE.FrontSide, blending: THREE.NormalBlending
    });
    const solventCloud = new THREE.Mesh(cloudGeo, cloudMat);
    solventCloud.position.y = TUBES_GROUP_Y + totalCloudHeight / 2.0; 
    solventCloud.visible = true; solventCloud.renderOrder = 4; 
    scene.add(solventCloud);
    state.current.solventCloud = solventCloud;

    const macroTotalHeight = BEAD_TOP - BOTTOM_OF_SPOUT; 
    const macroGeo = new THREE.CylinderGeometry(COLUMN_RADIUS, COLUMN_RADIUS, macroTotalHeight, 32, 64, false); 
    const macroUniforms = {
        uTime: { value: 0.0 }, uGradientTex: { value: macroTexture },
        uBeadTop: { value: BEAD_TOP }, uFunnelTop: { value: BOTTOM_OF_COLUMN },
        uFunnelBottom: { value: BOTTOM_OF_FUNNEL }, uSpoutBottom: { value: BOTTOM_OF_SPOUT },
        uColRadius: { value: COLUMN_RADIUS }, uSpoutRadius: { value: SPOUT_RADIUS }, uOpacity: { value: 0.0 }
    };
    const macroMat = new THREE.ShaderMaterial({
        vertexShader: macroVertexShader, fragmentShader: macroFragmentShader,
        uniforms: macroUniforms, transparent: true, side: THREE.FrontSide, depthWrite: true
    });
    const macroVolume = new THREE.Mesh(macroGeo, macroMat);
    macroVolume.position.y = BOTTOM_OF_SPOUT + macroTotalHeight / 2.0; 
    macroVolume.renderOrder = 5;
    macroVolume.visible = false;
    scene.add(macroVolume);
    
    state.current.macroVolume = macroVolume;
    state.current.macroTexture = macroTexture;
    state.current.macroTextureData = macroTextureData;

    // --- Lathed Vials & Tubes Setup ---
    const tubesGroup = new THREE.Group();
    tubesGroup.position.y = TUBES_GROUP_Y; 
    scene.add(tubesGroup);
    state.current.tubesGroup = tubesGroup;

    const tubePoints = [];
    const r = 20, h = 80;
    for(let i=0; i<=12; i++){
        const t = (i/12) * (Math.PI/2);
        tubePoints.push(new THREE.Vector2(r * Math.sin(t), -h/2 + r - r*Math.cos(t)));
    }
    tubePoints.push(new THREE.Vector2(r, h/2));
    const tubeGeo = new THREE.LatheGeometry(tubePoints, 24);
    const tubeMat = new THREE.MeshPhysicalMaterial({ color: 0xe0e7ff, transmission: 0.9, opacity: 0.2, transparent: true, depthWrite: false });

    const liqPoints = [];
    const lr = 18, lh = 76;
    for(let i=0; i<=12; i++){
        const t = (i/12) * (Math.PI/2);
        liqPoints.push(new THREE.Vector2(lr * Math.sin(t), lr - lr*Math.cos(t)));
    }
    liqPoints.push(new THREE.Vector2(lr, lh));
    const liquidGeo = new THREE.LatheGeometry(liqPoints, 24);

    state.current.liquidMeshes = [];
    state.current.tubeData = [];
    for (let i = 0; i < 20; i++) {
        const tGroup = new THREE.Group();
        tGroup.position.x = i * 45; 
        
        const glassMatInst = tubeMat.clone();
        const glass = new THREE.Mesh(tubeGeo, glassMatInst);
        glass.renderOrder = 6;
        
        const lMat = new THREE.ShaderMaterial({
            vertexShader: vialVertexShader, fragmentShader: vialFragmentShader,
            uniforms: { 
                uColor: { value: new THREE.Color(0xa5b4fc) }, uFill: { value: 0.001 }, 
                uSlosh: { value: 0.0 }, uBaseY: { value: TUBES_GROUP_Y },
                uTime: { value: 0.0 }, uIsFilling: { value: 0.0 }
            },
            transparent: true, side: THREE.DoubleSide
        });
        const liquid = new THREE.Mesh(liquidGeo, lMat);
        liquid.position.y = -38; liquid.renderOrder = 5;
        
        tGroup.add(glass); tGroup.add(liquid); tubesGroup.add(tGroup);
        state.current.liquidMeshes.push(liquid);
        state.current.tubeData.push({ 
            count: 0, r: 0, g: 0, b: 0, 
            maxCapacity: 70 + Math.random() * 20,
            composition: {} 
        });
    }

    const handleMouseDown = (e) => { camControls.current.isDragging = true; camControls.current.lastMouseX = e.clientX; camControls.current.lastMouseY = e.clientY; };
    const handleMouseMove = (e) => {
      const rect = rendererRef.current.domElement.getBoundingClientRect();
      state.current.mouse.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      state.current.mouse.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

      if (!camControls.current.isDragging) return;
      camControls.current.theta -= (e.clientX - camControls.current.lastMouseX) * 0.01;
      camControls.current.phi -= (e.clientY - camControls.current.lastMouseY) * 0.01;
      camControls.current.phi = Math.max(0.1, Math.min(Math.PI - 0.1, camControls.current.phi));
      camControls.current.lastMouseX = e.clientX; camControls.current.lastMouseY = e.clientY;
    };
    const handleMouseUp = () => camControls.current.isDragging = false;
    const handleWheel = (e) => {
      e.preventDefault();
      camControls.current.targetRadius += e.deltaY * 0.5;
      camControls.current.targetRadius = Math.max(150, Math.min(1500, camControls.current.targetRadius));
    };

    const canvasDom = renderer.domElement;
    canvasDom.addEventListener('mousedown', handleMouseDown);
    window.addEventListener('mousemove', handleMouseMove);
    window.addEventListener('mouseup', handleMouseUp);
    canvasDom.addEventListener('wheel', handleWheel, { passive: false });
    
    const handleResize = () => {
      if (!mountRef.current || !rendererRef.current || !cameraRef.current) return;
      rendererRef.current.setSize(mountRef.current.clientWidth, mountRef.current.clientHeight);
      cameraRef.current.aspect = mountRef.current.clientWidth / mountRef.current.clientHeight;
      cameraRef.current.updateProjectionMatrix();
    };
    window.addEventListener('resize', handleResize);

    reqRef.current = requestAnimationFrame(animate);
    initSimulation(MODES.SEC);

    return () => {
      cancelAnimationFrame(reqRef.current);
      canvasDom.removeEventListener('mousedown', handleMouseDown);
      window.removeEventListener('mousemove', handleMouseMove);
      window.removeEventListener('mouseup', handleMouseUp);
      canvasDom.removeEventListener('wheel', handleWheel);
      window.removeEventListener('resize', handleResize);
      if (mountRef.current) mountRef.current.removeChild(renderer.domElement);
      renderer.dispose();
    };
  }, []);

  const clearScene = () => {
    const scene = sceneRef.current;
    if (!scene) return;
    Object.values(state.current.meshes).forEach(mesh => {
      if (mesh) { scene.remove(mesh); mesh.geometry.dispose(); if (Array.isArray(mesh.material)) mesh.material.forEach(m => m.dispose()); else mesh.material.dispose(); }
    });
    state.current.beads = []; state.current.particles = []; state.current.eluent = []; state.current.meshes = {};
    if (state.current.tubesGroup) {
        state.current.tubesGroup.position.x = 0; state.current.activeTube = 0; state.current.tubeFill = 0;
        state.current.liquidMeshes.forEach((l, i) => {
            if(l && l.material && l.material.uniforms) {
                l.material.uniforms.uFill.value = 0.001; l.material.uniforms.uColor.value.setHex(0xa5b4fc);
                l.material.uniforms.uSlosh.value = 0.0; l.material.uniforms.uIsFilling.value = 0.0;
            }
            state.current.tubeData[i] = { count: 0, r: 0, g: 0, b: 0, maxCapacity: 70 + Math.random() * 20, composition: {} };
        });
    }
    setParticleCount(0); setCollectedFractions(0); setSolventFlowing(false);
    if (state.current.macroTexture) {
        for(let i=0; i<NUM_BINS*4; i++) state.current.macroTextureData[i] = 255;
        state.current.macroTexture.needsUpdate = true;
    }
  };

  const createInstancedMesh = (geo, mat, count, scene) => {
    const mesh = new THREE.InstancedMesh(geo, mat, count);
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    if (mesh.instanceColor) mesh.instanceColor.setUsage(THREE.DynamicDrawUsage);
    mesh.frustumCulled = false; mesh.castShadow = true; mesh.receiveShadow = true;
    scene.add(mesh);
    return mesh;
  };

  const setupStationaryPhase = (currentMode, scene) => {
    const spacing = BEAD_RADIUS * 2.05; 
    const layerHeight = spacing * Math.sqrt(2/3); 
    const hexOffsetZ = spacing * Math.sqrt(3)/2; 
    
    const beadsData = []; let layer = 0;
    
    for (let y = BOTTOM_OF_COLUMN + BEAD_RADIUS; y < BEAD_TOP; y += layerHeight) {
      const isOddLayer = layer % 2 !== 0; let row = 0;
      for (let z = -COLUMN_RADIUS; z <= COLUMN_RADIUS; z += hexOffsetZ) {
        const isOddRow = row % 2 !== 0;
        const offsetX = (isOddLayer ? spacing * 0.5 : 0) + (isOddRow ? spacing * 0.5 : 0);
        const offsetZ = isOddLayer ? spacing * 0.288 : 0; 
        for (let x = -COLUMN_RADIUS - offsetX; x <= COLUMN_RADIUS; x += spacing) {
          const adjX = x + (Math.random()-0.5)*2; const adjY = y + (Math.random()-0.5)*2; const adjZ = z + offsetZ + (Math.random()-0.5)*2;
          if (adjX*adjX + adjZ*adjZ < Math.pow(COLUMN_RADIUS - BEAD_RADIUS, 2)) {
            beadsData.push({ x: adjX, y: adjY, z: adjZ, radius: BEAD_RADIUS, charge: currentMode === MODES.IEC ? -1 : 0, bindingSites: [] });
          }
        }
        row++;
      }
      layer++;
    }
    
    for (let y = BOTTOM_OF_COLUMN - BEAD_RADIUS; y > BOTTOM_OF_FUNNEL + BEAD_RADIUS * 2; y -= layerHeight) {
      const progress = (BOTTOM_OF_COLUMN - y) / FUNNEL_HEIGHT;
      const localRadius = COLUMN_RADIUS * (1 - progress) + SPOUT_RADIUS * progress;
      const isOddLayer = layer % 2 !== 0; let row = 0;
      for (let z = -localRadius; z <= localRadius; z += hexOffsetZ) {
        const isOddRow = row % 2 !== 0;
        const offsetX = (isOddLayer ? spacing * 0.5 : 0) + (isOddRow ? spacing * 0.5 : 0);
        const offsetZ = isOddLayer ? spacing * 0.288 : 0; 
        for (let x = -localRadius - offsetX; x <= localRadius; x += spacing) {
          if (x*x + (z+offsetZ)*(z+offsetZ) < Math.pow(localRadius - BEAD_RADIUS, 2)) {
             beadsData.push({ x: x, y: y, z: z+offsetZ, radius: BEAD_RADIUS, charge: currentMode === MODES.IEC ? -1 : 0, bindingSites: [] });
          }
        }
        row++;
      }
      layer++;
    }

    beadsData.sort((a, b) => a.z - b.z);
    state.current.beads = beadsData;

    let beadGeo, beadMat;
    let beadInstCount = beadsData.length;

    if (currentMode === MODES.SEC) {
      beadGeo = new THREE.SphereGeometry(BEAD_RADIUS, 24, 24);
      beadMat = new THREE.MeshPhongMaterial({ 
          color: 0x94a3b8, transparent: true, opacity: state.current.beadsTransparent ? 0.3 : 0.85, 
          depthWrite: true, side: THREE.DoubleSide 
      });
      beadMat.onBeforeCompile = (shader) => {
        shader.vertexShader = shader.vertexShader.replace(`#include <common>`, `#include <common>\n varying vec3 vLocalPos;`).replace(`#include <begin_vertex>`, `#include <begin_vertex>\n vLocalPos = position;`);
        shader.fragmentShader = shader.fragmentShader.replace(`#include <common>`, `#include <common>\n varying vec3 vLocalPos;\n vec3 hash3(vec3 p) { p = vec3(dot(p,vec3(127.1,311.7, 74.7)), dot(p,vec3(269.5,183.3,246.1)), dot(p,vec3(113.5,271.9,124.6))); return fract(sin(p)*43758.5453123); }\n float voronoi(vec3 x) { vec3 n = floor(x); vec3 f = fract(x); float res = 1.0; for(int k=-1; k<=1; k++) for(int j=-1; j<=1; j++) for(int i=-1; i<=1; i++) { vec3 b = vec3(float(i), float(j), float(k)); vec3 p = b + hash3(n + b) - f; float d = dot(p, p); if(d < res) res = d; } return sqrt(res); }`).replace(`vec4 diffuseColor = vec4( diffuse, opacity );`, `float v = voronoi(vLocalPos * 0.4);\n float mask = smoothstep(0.35, 0.65, v);\n if (mask < 0.1) discard;\n vec4 diffuseColor = vec4( diffuse, opacity * mask );`);
      };
      beadInstCount = beadsData.length * 3;
    } else {
      beadGeo = new THREE.SphereGeometry(BEAD_RADIUS, 12, 12);
      let color = 0xe2e8f0; 
      if (currentMode === MODES.RPC) color = 0xf8fafc;
      if (currentMode === MODES.AFF) color = 0xe5e7eb;
      beadMat = new THREE.MeshPhongMaterial({ color, transparent: true, opacity: state.current.beadsTransparent ? 0.3 : 1.0, depthWrite: true });
    }
    
    const beadMesh = createInstancedMesh(beadGeo, beadMat, beadInstCount, scene);
    beadMesh.renderOrder = 3; 
    
    const numDecs = 12; const totalDecs = beadsData.length * numDecs;
    const dummy = new THREE.Object3D();
    
    let decMesh1, decMesh2;
    const decMatParams = { transparent: true, depthWrite: true, opacity: state.current.beadsTransparent ? 0.4 : 1.0 };

    if (currentMode === MODES.IEC) {
      const stickGeo = new THREE.CylinderGeometry(0.8, 0.8, 4); stickGeo.translate(0, 2, 0); stickGeo.rotateX(Math.PI/2);
      const headGeo = new THREE.SphereGeometry(2.5, 8, 8); headGeo.translate(0, 4, 0); headGeo.rotateX(Math.PI/2);
      
      const c = new THREE.Color(0xffffff);
      if (state.current.ionCharge > 0) c.lerpColors(new THREE.Color(0xffffff), new THREE.Color(0x3b82f6), state.current.ionCharge / 2.0);
      else if (state.current.ionCharge < 0) c.lerpColors(new THREE.Color(0xffffff), new THREE.Color(0xef4444), Math.abs(state.current.ionCharge) / 2.0);
      
      decMesh1 = createInstancedMesh(stickGeo, new THREE.MeshPhongMaterial({ color: c, ...decMatParams }), totalDecs, scene);
      decMesh2 = createInstancedMesh(headGeo, new THREE.MeshPhongMaterial({ color: c, ...decMatParams }), totalDecs, scene);
    } else if (currentMode === MODES.AFF) {
      const stickGeo = new THREE.CylinderGeometry(0.8, 0.8, 4); stickGeo.translate(0, 2, 0); stickGeo.rotateX(Math.PI/2);
      const headGeo = state.current.epitopeShape === 'A' ? new THREE.SphereGeometry(2.0, 8, 8) : new THREE.BoxGeometry(3.5, 3.5, 3.5); 
      headGeo.translate(0, 4, 0); headGeo.rotateX(Math.PI/2);
      decMesh1 = createInstancedMesh(stickGeo, new THREE.MeshPhongMaterial({ color: 0x9ca3af, ...decMatParams }), totalDecs, scene);
      decMesh2 = createInstancedMesh(headGeo, new THREE.MeshPhongMaterial({ color: 0x10b981, ...decMatParams }), totalDecs, scene); 
    } else if (currentMode === MODES.RPC) {
      const chainGeo = new THREE.CylinderGeometry(1, 1, 8); chainGeo.translate(0, 4, 0); chainGeo.rotateX(Math.PI/2);
      decMesh1 = createInstancedMesh(chainGeo, new THREE.MeshPhongMaterial({ color: 0x475569, ...decMatParams }), totalDecs, scene);
    }

    if (decMesh1) decMesh1.renderOrder = 4;
    if (decMesh2) decMesh2.renderOrder = 4;

    let decIdx = 0;
    const goldenAngle = Math.PI * (3 - Math.sqrt(5));

    beadsData.forEach((b, i) => {
      dummy.position.set(b.x, b.y, b.z);
      if (currentMode === MODES.SEC) {
          dummy.rotation.set(Math.random() * Math.PI, Math.random() * Math.PI, 0);
          dummy.scale.set(0.3, 0.3, 0.3); dummy.updateMatrix(); beadMesh.setMatrixAt(i * 3, dummy.matrix);
          dummy.scale.set(0.65, 0.65, 0.65); dummy.updateMatrix(); beadMesh.setMatrixAt(i * 3 + 1, dummy.matrix);
          dummy.scale.set(1, 1, 1); dummy.updateMatrix(); beadMesh.setMatrixAt(i * 3 + 2, dummy.matrix);
      } else {
          dummy.rotation.set(0,0,0); dummy.updateMatrix(); beadMesh.setMatrixAt(i, dummy.matrix);
      }

      if (currentMode !== MODES.SEC) {
        for (let d = 0; d < numDecs; d++) {
          const cy = 1 - (d / (numDecs - 1)) * 2;
          const radius = Math.sqrt(1 - cy * cy);
          const theta = goldenAngle * d;
          
          const dx = Math.cos(theta) * radius * BEAD_RADIUS;
          const dy = cy * BEAD_RADIUS;
          const dz = Math.sin(theta) * radius * BEAD_RADIUS;
          
          dummy.position.set(b.x + dx*0.8, b.y + dy*0.8, b.z + dz*0.8);
          const normalVec = new THREE.Vector3(dx, dy, dz).normalize();
          dummy.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), normalVec);
          dummy.updateMatrix();

          if (decMesh1) decMesh1.setMatrixAt(decIdx, dummy.matrix);
          if (decMesh2) decMesh2.setMatrixAt(decIdx, dummy.matrix);
          
          b.bindingSites.push({
            lx: dx * 1.15, ly: dy * 1.15, lz: dz * 1.15,
            gx: b.x + dx * 1.15, gy: b.y + dy * 1.15, gz: b.z + dz * 1.15, boundParticle: null
          });
          decIdx++;
        }
      }
    });

    beadMesh.instanceMatrix.needsUpdate = true;
    if (decMesh1) decMesh1.instanceMatrix.needsUpdate = true;
    if (decMesh2) decMesh2.instanceMatrix.needsUpdate = true;
    
    state.current.meshes.beads = beadMesh;
    if (decMesh1) state.current.meshes.dec1 = decMesh1;
    if (decMesh2) state.current.meshes.dec2 = decMesh2;
    
    state.current.materials.beads = beadMat;
    if (decMesh1) state.current.materials.dec1 = decMesh1.material;
    if (decMesh2) state.current.materials.dec2 = decMesh2.material;
  };

  const setupMobilePhaseMeshes = (scene) => {
    const m = state.current.meshes;
    const baseProteinGeom = createBaseProteinGeometry(generateRandomWalk(15, 1.2), 1.0); 
    
    const proteinMaterial = new THREE.MeshPhongMaterial({ color: 0xffffff, transparent: true, depthWrite: true }); 
    const peptidesMesh = new THREE.InstancedMesh(baseProteinGeom, proteinMaterial, MAX_PARTICLES);
    peptidesMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    
    const colorArray = new Float32Array(MAX_PARTICLES * 3);
    for (let i = 0; i < MAX_PARTICLES; i++) { colorArray[i*3] = 1; colorArray[i*3+1] = 1; colorArray[i*3+2] = 1; }
    peptidesMesh.instanceColor = new THREE.InstancedBufferAttribute(colorArray, 3);
    peptidesMesh.instanceColor.setUsage(THREE.DynamicDrawUsage);
    
    peptidesMesh.frustumCulled = false; peptidesMesh.castShadow = true; peptidesMesh.receiveShadow = true;
    peptidesMesh.renderOrder = 1; 
    scene.add(peptidesMesh);
    m.peptides = peptidesMesh;
    state.current.materials.peptides = proteinMaterial;

    const eluentMaterial = new THREE.MeshPhongMaterial({ color: 0xffffff, transparent: true, depthWrite: true });
    const eluentMesh = new THREE.InstancedMesh(new THREE.SphereGeometry(2, 8, 8), eluentMaterial, MAX_ELUENT);
    eluentMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    
    const eluentColorArray = new Float32Array(MAX_ELUENT * 3);
    for (let i = 0; i < MAX_ELUENT; i++) { eluentColorArray[i*3] = 1; eluentColorArray[i*3+1] = 1; eluentColorArray[i*3+2] = 1; }
    eluentMesh.instanceColor = new THREE.InstancedBufferAttribute(eluentColorArray, 3);
    eluentMesh.instanceColor.setUsage(THREE.DynamicDrawUsage);
    
    eluentMesh.frustumCulled = false; eluentMesh.renderOrder = 1;
    scene.add(eluentMesh);
    m.eluent = eluentMesh;
    state.current.materials.eluent = eluentMaterial;
  };

  const initSimulation = (currentMode) => {
    clearScene();
    const scene = sceneRef.current;
    if (!scene) return;
    state.current.mode = currentMode;
    setupStationaryPhase(currentMode, scene);
    setupMobilePhaseMeshes(scene);
    if (state.current.shaderUniforms) {
        state.current.shaderUniforms.uColor.value.setHex(currentMode === MODES.RPC ? 0xec4899 : 0x38bdf8);
    }
  };

  const addSample = (count = 100) => {
    const currentMode = state.current.mode;
    if (state.current.particles.length + count > MAX_PARTICLES) return;

    for (let i = 0; i < count; i++) {
      const randSize = Math.random(); 
      const radius = 1.8 + randSize * 3.7; 
      const charge = (Math.random() - 0.5) * 4.0; 
      const affinity = Math.pow(Math.random(), 3); 
      const hydrophobicity = Math.random(); 

      const color = new THREE.Color();
      let typeStr = "Unknown";

      if (currentMode === MODES.SEC) {
          color.lerpColors(new THREE.Color(0xff3333), new THREE.Color(0x3333ff), randSize);
          typeStr = randSize < 0.5 ? 'Small Peptides' : 'Large Proteins';
      } else if (currentMode === MODES.IEC) {
          const roundedCharge = Math.round(charge);
          const chargeSign = roundedCharge > 0 ? '+' : '';
          typeStr = `Charge: ${chargeSign}${roundedCharge}`;
          
          if (charge < -0.5) { color.lerpColors(new THREE.Color(0xaaaaaa), new THREE.Color(0xff3333), Math.abs(charge)/2); }
          else if (charge > 0.5) { color.lerpColors(new THREE.Color(0xaaaaaa), new THREE.Color(0x3333ff), charge/2); }
          else { color.lerpColors(new THREE.Color(0xaaaaaa), new THREE.Color(0x4ade80), 0.5); }
      } else if (currentMode === MODES.AFF) {
          const shapeType = Math.random() > 0.5 ? 'A' : 'B';
          typeStr = 'Target ' + shapeType;
          color.setHex(shapeType === 'A' ? 0x22c55e : 0xa855f7); 
      } else if (currentMode === MODES.RPC) {
          color.lerpColors(new THREE.Color(0x0ea5e9), new THREE.Color(0xf97316), hydrophobicity);
          typeStr = hydrophobicity > 0.6 ? 'Hydrophobic' : (hydrophobicity < 0.4 ? 'Hydrophilic' : 'Amphiphilic');
      }

      const spawnTheta = Math.random() * 2 * Math.PI;
      const sprayForce = Math.random() * 1.5 + 0.5;
      const shape = typeStr.includes('A') ? 'A' : 'B';

      state.current.particles.push({
        x: (Math.random() - 0.5) * 5, y: BEAD_TOP + 15 + Math.random() * 15, z: (Math.random() - 0.5) * 5,
        vx: Math.cos(spawnTheta) * sprayForce, vy: -0.5 - Math.random() * 1.0, vz: Math.sin(spawnTheta) * sprayForce,
        rotX: Math.random() * Math.PI, rotY: Math.random() * Math.PI, rotZ: Math.random() * Math.PI,
        radius, charge, affinity, hydrophobicity, shape, typeStr,
        color, stuckTo: null, stuckX: 0, stuckY: 0, stuckZ: 0, 
        inPore: false, ligandBound: false, shielded: false, eluted: false, scale: 0.01 
      });
    }
    setParticleCount(prev => prev + count);
  };

  const addElutionBuffer = (count = 200) => {
    for (let i = 0; i < count; i++) {
      if (state.current.eluent.length >= MAX_ELUENT) break;
      const isSalt = state.current.mode === MODES.IEC;
      const isSolvent = state.current.mode === MODES.RPC;
      
      const typeStr = isSalt ? 'Salt' : (isSolvent ? 'Solvent' : 'Ligand');
      const color = new THREE.Color(TYPE_COLORS[typeStr]);
      
      const spawnTheta = Math.random() * 2 * Math.PI;
      const sprayForce = Math.random() * 1.5 + 0.5;

      state.current.eluent.push({
        x: (Math.random() - 0.5) * 5, y: BEAD_TOP + 15 + Math.random() * 15, z: (Math.random() - 0.5) * 5,
        vx: Math.cos(spawnTheta) * sprayForce, vy: -0.5 - Math.random() * 1.0, vz: Math.sin(spawnTheta) * sprayForce,
        radius: 2, isSalt, isSolvent, isLigand: !isSalt && !isSolvent, 
        color, eluted: false, scale: 0.01
      });
    }
  };

  const startLoadingSample = () => {
    addSample(20);
    if (holdSampleInterval.current) clearInterval(holdSampleInterval.current);
    holdSampleInterval.current = setInterval(() => addSample(10), 50);
  };

  const stopLoadingSample = () => {
    if (holdSampleInterval.current) { clearInterval(holdSampleInterval.current); holdSampleInterval.current = null; }
  };

  const startLoadingEluent = () => {
    if (!state.current.solventFlowing) return;
    addElutionBuffer(20);
    if (holdEluentInterval.current) clearInterval(holdEluentInterval.current);
    holdEluentInterval.current = setInterval(() => {
      if (!state.current.solventFlowing) { stopLoadingEluent(); return; }
      addElutionBuffer(10);
    }, 50);
  };

  const stopLoadingEluent = () => {
    if (holdEluentInterval.current) { clearInterval(holdEluentInterval.current); holdEluentInterval.current = null; }
  };

  const handleZoomToggle = () => {
    const isCurrentlyZoomed = camControls.current.targetRadius < 400;
    camControls.current.targetRadius = isCurrentlyZoomed ? 850 : 200;
  };

  const toggleTransparency = () => setBeadsTransparent(!beadsTransparent);

  useEffect(() => { state.current.solventFlowing = solventFlowing; }, [solventFlowing]);
  useEffect(() => { state.current.isMacroView = isMacroView; }, [isMacroView]);

  // --- Core Physics & Rendering Loop ---
  const animate = () => {
    const { particles, beads, eluent, mode, solventFlowing, meshes, tubesGroup, liquidMeshes, tubeData, shaderUniforms, isMacroView, beadsTransparent } = state.current;
    
    let activeParticles = 0;
    let sumY = 0;
    const dummy = new THREE.Object3D();

    let pCount = 0;
    let eCount = 0;

    if (state.current.isModeTransitioning) {
        state.current.modeBlend -= 0.08;
        if (state.current.modeBlend <= 0) {
            state.current.modeBlend = 0;
            initSimulation(state.current.targetMode);
            state.current.isModeTransitioning = false;
        }
    } else {
        if (state.current.modeBlend < 1.0) state.current.modeBlend = Math.min(1.0, state.current.modeBlend + 0.08);
    }

    const targetViewBlend = isMacroView ? 1.0 : 0.0;
    state.current.viewBlend += (targetViewBlend - state.current.viewBlend) * 0.1;
    
    const targetTransparencyBlend = beadsTransparent ? 1.0 : 0.0;
    state.current.transparencyBlend += (targetTransparencyBlend - state.current.transparencyBlend) * 0.1;

    const bOpacityBase = (state.current.mode === MODES.SEC ? 0.85 : 1.0);
    const bOpacityTransp = 0.25;
    const computedBeadOpacity = bOpacityBase * (1.0 - state.current.transparencyBlend) + bOpacityTransp * state.current.transparencyBlend;
    const computedDecOpacity = 1.0 * (1.0 - state.current.transparencyBlend) + 0.4 * state.current.transparencyBlend;

    const microMultiplier = state.current.modeBlend * (1.0 - state.current.viewBlend);
    const macroMultiplier = state.current.modeBlend * state.current.viewBlend;

    // Mobile phases seamlessly crossfade into macro view ONLY IF beads are physically transparent
    const mobileOpacity = state.current.modeBlend * ((1.0 - state.current.viewBlend) + (state.current.viewBlend * state.current.transparencyBlend));

    if (state.current.materials.beads) state.current.materials.beads.opacity = computedBeadOpacity * microMultiplier;
    if (state.current.materials.dec1) state.current.materials.dec1.opacity = computedDecOpacity * microMultiplier;
    if (state.current.materials.dec2) state.current.materials.dec2.opacity = computedDecOpacity * microMultiplier;
    if (state.current.materials.peptides) state.current.materials.peptides.opacity = 1.0 * microMultiplier;
    if (state.current.materials.eluent) state.current.materials.eluent.opacity = 1.0 * microMultiplier;
    
    if (shaderUniforms) shaderUniforms.uOpacity.value = microMultiplier;
    if (shaderUniforms) shaderUniforms.uIsMacro.value = state.current.viewBlend;
    if (state.current.macroVolume) state.current.macroVolume.material.uniforms.uOpacity.value = macroMultiplier * computedDecOpacity;

    const microVisible = microMultiplier > 0.01;
    const mobileVisible = mobileOpacity > 0.01;
    
    if (meshes.beads) meshes.beads.visible = microVisible;
    if (meshes.dec1) meshes.dec1.visible = microVisible;
    if (meshes.dec2) meshes.dec2.visible = microVisible;
    if (meshes.peptides) meshes.peptides.visible = mobileVisible;
    if (meshes.eluent) meshes.eluent.visible = mobileVisible;
    if (state.current.macroVolume) state.current.macroVolume.visible = macroMultiplier > 0.01;

    if (shaderUniforms && solventFlowing) {
        shaderUniforms.uTime.value += 0.015;
        if(state.current.macroVolume) state.current.macroVolume.material.uniforms.uTime.value += 0.015;
    }

    const segments = Array(NUM_BINS).fill(0).map(() => ({ r: 0, g: 0, b: 0, weight: 0 }));

    if (cameraRef.current && tubesGroup) {
        const raycaster = new THREE.Raycaster();
        raycaster.setFromCamera(state.current.mouse, cameraRef.current);
        const glassMeshes = tubesGroup.children.map(g => g.children[0]).filter(Boolean);
        const intersects = raycaster.intersectObjects(glassMeshes);
        state.current.hoveredTube = intersects.length > 0 ? glassMeshes.indexOf(intersects[0].object) : -1;
    }

    const processKinematics = (p, isEluentPhase) => {
      if (p.eluted) return;

      if (p.scale < 1.0) p.scale += (1.0 - p.scale) * 0.1; 

      if (p.y < BOTTOM_OF_SPOUT - 10) {
        p.eluted = true;
        if (state.current.activeTube < liquidMeshes.length) {
            const tubeInfo = tubeData[state.current.activeTube];
            tubeInfo.r += p.color.r; tubeInfo.g += p.color.g; tubeInfo.b += p.color.b;
            tubeInfo.count++;
            if (!isEluentPhase) {
                tubeInfo.composition[p.typeStr] = (tubeInfo.composition[p.typeStr] || 0) + 1;
                setCollectedFractions(prev => prev + 1);
            }
        }
        return;
      }

      if (!isEluentPhase) {
          let splatY = p.y;
          if (splatY > BEAD_TOP && splatY < COLUMN_HEIGHT/2.0) splatY = BEAD_TOP - 0.1; 
          
          if (splatY < BOTTOM_OF_COLUMN) splatY = BOTTOM_OF_COLUMN; 

          if (splatY >= BOTTOM_OF_COLUMN && splatY <= BEAD_TOP) {
              const ratio = (splatY - BOTTOM_OF_COLUMN) / (BEAD_TOP - BOTTOM_OF_COLUMN);
              const exactIdx = Math.max(0, Math.min(NUM_BINS - 1, ratio * (NUM_BINS - 1)));
              const rSplatter = 6;
              for(let offset = -rSplatter; offset <= rSplatter; offset++) {
                  const idx = Math.floor(exactIdx) + offset;
                  if (idx >= 0 && idx < NUM_BINS) {
                      const dist = Math.abs(exactIdx - idx);
                      const w = Math.exp(-(dist*dist)/(rSplatter*0.5));
                      segments[idx].r += p.color.r * w; segments[idx].g += p.color.g * w; segments[idx].b += p.color.b * w; segments[idx].weight += w;
                  }
              }
          }
      }

      if (!p.stuckTo) {
        p.x += p.vx; p.y += p.vy; p.z += p.vz;
        p.rotX += p.vx * 0.1; p.rotY += p.vz * 0.1;

        if (p.y <= BOTTOM_OF_FUNNEL) {
            p.vy -= 0.6; 
            p.vx *= 0.8; p.vz *= 0.8; 
        } else if (p.y <= BOTTOM_OF_COLUMN && p.y > BOTTOM_OF_FUNNEL) {
            p.vy -= FLOW_RATE * 0.15;
            p.vx *= 0.95; p.vz *= 0.95;
        } else if (p.y > BEAD_TOP) {
            p.vy -= 0.15; p.vy *= 0.98; p.vx *= 0.95; p.vz *= 0.95;
        } else {
            if (solventFlowing) {
                p.vy -= 0.02; 
                p.vy -= FLOW_RATE * 0.05; 
                p.vx += (Math.random() - 0.5) * BROWNIAN_MOTION * 1.5; 
                p.vz += (Math.random() - 0.5) * BROWNIAN_MOTION * 1.5;
                const dragFactor = Math.min(0.9, 0.1 + (p.radius * 0.02));
                p.vx *= (1.0 - dragFactor); p.vz *= (1.0 - dragFactor); p.vy *= (1.0 - dragFactor);
            } else {
                p.vy *= 0.1; p.vx *= 0.1; p.vz *= 0.1;
            }
        }
      } else {
        p.x = p.stuckX; p.y = p.stuckY; p.z = p.stuckZ;

        let k_off = 0.001;
        if (mode === MODES.AFF && solventFlowing && p.affinity > 0) {
            k_off = Math.pow(1.0 - p.affinity, 3) * 0.01;
            if (p.shape !== state.current.epitopeShape) k_off = 1.0; 
        } else if (mode === MODES.RPC && solventFlowing) {
            k_off = (1.0 - state.current.mobilePolarity) * 0.05; 
        }
        
        if (Math.random() < k_off) { 
            p.stuckTo = null; p.stuckSite.boundParticle = null; p.stuckSite = null;
        }
      }

      let currentMaxR = COLUMN_RADIUS - p.radius;
      if (p.y <= BOTTOM_OF_COLUMN && p.y > BOTTOM_OF_FUNNEL) {
        const progress = (BOTTOM_OF_COLUMN - p.y) / FUNNEL_HEIGHT;
        currentMaxR = (COLUMN_RADIUS * (1 - progress) + SPOUT_RADIUS * progress) - p.radius;
      } else if (p.y <= BOTTOM_OF_FUNNEL) {
        currentMaxR = SPOUT_RADIUS - p.radius;
      }

      const r2 = p.x*p.x + p.z*p.z;
      if (r2 > currentMaxR * currentMaxR) {
        const r = Math.sqrt(r2);
        if (r > 0) { p.x = (p.x / r) * currentMaxR; p.z = (p.z / r) * currentMaxR; }
        p.vx *= -0.8; p.vz *= -0.8;
      }

      p.inPore = false;

      if (p.y <= BEAD_TOP + BEAD_RADIUS && p.y >= BOTTOM_OF_COLUMN) {
          for (let i = 0; i < beads.length; i++) {
            const bead = beads[i];
            
            if (Math.abs(bead.y - p.y) > BEAD_RADIUS + 15.0) continue;
            if (Math.abs(bead.x - p.x) > BEAD_RADIUS + 15.0) continue;
            if (Math.abs(bead.z - p.z) > BEAD_RADIUS + 15.0) continue;

            const dx = p.x - bead.x; const dy = p.y - bead.y; const dz = p.z - bead.z;
            const distSq = dx*dx + dy*dy + dz*dz;
            if (distSq > (BEAD_RADIUS + 15.0) * (BEAD_RADIUS + 15.0)) continue;
            
            const dist = Math.sqrt(distSq);
            const nx = dx / dist; const ny = dy / dist; const nz = dz / dist;

            if (mode === MODES.SEC && !isEluentPhase) {
              if (p.radius < state.current.poreSize) { 
                if (dist < bead.radius) {
                  p.inPore = true;
                  if (solventFlowing) {
                      // K_d (partition coefficient) structural approximation 
                      const Kd = Math.max(0.05, (state.current.poreSize - p.radius) / state.current.poreSize);
                      p.vy *= (1.0 - Kd * 0.85);
                      p.vx *= 0.3; p.vz *= 0.3; 
                  } else { p.vx *= 0.0; p.vy *= 0.0; p.vz *= 0.0; }
                }
              } else { 
                const effectiveRadius = 1.5; 
                const overlap = (bead.radius + effectiveRadius) - dist;
                if (overlap > 0) {
                  p.x += nx * overlap; p.y += ny * overlap; p.z += nz * overlap;
                  const dot = p.vx * nx + p.vy * ny + p.vz * nz;
                  if (dot < 0) { p.vx -= nx * dot; p.vy -= ny * dot; p.vz -= nz * dot; }
                  if (ny > 0.7 && Math.abs(p.vx) < 0.2 && Math.abs(p.vz) < 0.2) { p.vx += (Math.random() - 0.5) * 1.5; p.vz += (Math.random() - 0.5) * 1.5; }
                }
              }
            } 
            else if (mode !== MODES.SEC) {
              if (isEluentPhase) {
                if (dist < bead.radius + p.radius + 15) {
                  for (let s of bead.bindingSites) {
                    if (s.boundParticle) {
                      const eDist = Math.sqrt((p.x - s.gx)**2 + (p.y - s.gy)**2 + (p.z - s.gz)**2);
                      if (eDist < p.radius + s.boundParticle.radius + 10) {
                        const boundP = s.boundParticle;
                        
                        if (mode === MODES.AFF && p.isLigand) {
                          boundP.stuckTo = null; boundP.ligandBound = true; boundP.stuckSite = null; s.boundParticle = null; p.eluted = true; break; 
                        } else if (mode === MODES.IEC && p.isSalt) {
                          const reqThreshold = Math.abs(boundP.charge / (state.current.ionCharge || 0.001)); 
                          if (Math.random() > reqThreshold * 0.8) {
                            boundP.stuckTo = null; boundP.shielded = true; boundP.stuckSite = null; s.boundParticle = null; p.eluted = true; break;
                          }
                        } else if (mode === MODES.RPC && p.isSolvent) {
                          const reqThreshold = boundP.hydrophobicity;
                          if (Math.random() > reqThreshold * 0.8) {
                            boundP.stuckTo = null; boundP.shielded = true; boundP.stuckSite = null; s.boundParticle = null; p.eluted = true; break;
                          }
                        }
                      }
                    }
                  }
                }
                const effectiveRadius = 1.0;
                const overlap = (bead.radius + effectiveRadius) - dist;
                if (overlap > 0) {
                  p.x += nx * overlap; p.y += ny * overlap; p.z += nz * overlap;
                  const dot = p.vx * nx + p.vy * ny + p.vz * nz;
                  if (dot < 0) { p.vx -= nx * dot; p.vy -= ny * dot; p.vz -= nz * dot; }
                  if (ny > 0.7 && Math.abs(p.vx) < 0.2 && Math.abs(p.vz) < 0.2) { p.vx += (Math.random() - 0.5) * 1.5; p.vz += (Math.random() - 0.5) * 1.5; }
                }
              } else {
                const effectiveRadius = 1.5;
                const overlap = (bead.radius + effectiveRadius) - dist;
                if (overlap > 0 && !p.stuckTo) {
                  let prob = 0.0;
                  if (mode === MODES.IEC && p.charge !== 0 && !p.shielded) prob = Math.max(0.0, (-p.charge * state.current.ionCharge) / 4.0);
                  if (mode === MODES.AFF && p.affinity > 0 && !p.ligandBound) prob = p.shape === state.current.epitopeShape ? p.affinity : 0;
                  if (mode === MODES.RPC && p.hydrophobicity > 0 && !p.shielded) prob = p.hydrophobicity * state.current.mobilePolarity;

                  if (Math.random() < prob) {
                    let closestSite = null; let minDist = Infinity;
                    for (let s of bead.bindingSites) {
                      if (!s.boundParticle) {
                        const sDist = Math.sqrt((p.x - s.gx)**2 + (p.y - s.gy)**2 + (p.z - s.gz)**2);
                        if (sDist < minDist) { minDist = sDist; closestSite = s; }
                      }
                    }
                    if (closestSite && minDist < bead.radius) {
                      p.stuckTo = bead; p.stuckSite = closestSite; closestSite.boundParticle = p;
                      p.stuckX = closestSite.gx; p.stuckY = closestSite.gy; p.stuckZ = closestSite.gz;
                      p.vx = 0; p.vy = 0; p.vz = 0;
                      p.rotX = Math.atan2(closestSite.ly, closestSite.lz); p.rotY = Math.atan2(closestSite.lx, closestSite.lz);
                    } else {
                      p.x += nx * overlap; p.y += ny * overlap; p.z += nz * overlap;
                      const dot = p.vx * nx + p.vy * ny + p.vz * nz;
                      if (dot < 0) { p.vx -= nx * dot; p.vy -= ny * dot; p.vz -= nz * dot; }
                      if (ny > 0.7 && Math.abs(p.vx) < 0.2 && Math.abs(p.vz) < 0.2) { p.vx += (Math.random() - 0.5) * 1.5; p.vz += (Math.random() - 0.5) * 1.5; }
                    }
                  } else {
                    p.x += nx * overlap; p.y += ny * overlap; p.z += nz * overlap;
                    const dot = p.vx * nx + p.vy * ny + p.vz * nz;
                    if (dot < 0) { p.vx -= nx * dot; p.vy -= ny * dot; p.vz -= nz * dot; }
                    if (ny > 0.7 && Math.abs(p.vx) < 0.2 && Math.abs(p.vz) < 0.2) { p.vx += (Math.random() - 0.5) * 1.5; p.vz += (Math.random() - 0.5) * 1.5; }
                  }
                }
              }
            }
          }
      }

      if (!isEluentPhase && p.y > BOTTOM_OF_SPOUT && p.y < COLUMN_HEIGHT/2) {
        sumY += p.y; activeParticles++;
      }

      dummy.position.set(p.x, p.y, p.z);
      if (p.rotX !== undefined) dummy.rotation.set(p.rotX, p.rotY, p.rotZ); else dummy.rotation.set(0,0,0);
      
      const finalScale = p.scale * (isEluentPhase ? 1.0 : (p.radius / 1.0)); 
      dummy.scale.set(finalScale, finalScale, finalScale); 
      dummy.updateMatrix();

      if (!isEluentPhase) {
          if (meshes.peptides) { meshes.peptides.setMatrixAt(pCount, dummy.matrix); if (meshes.peptides.instanceColor) meshes.peptides.setColorAt(pCount, p.color); }
          pCount++;
      } else {
          if (meshes.eluent) { meshes.eluent.setMatrixAt(eCount, dummy.matrix); if (meshes.eluent.instanceColor) meshes.eluent.setColorAt(eCount, p.color); }
          eCount++;
      }
    };

    particles.forEach(p => processKinematics(p, false));
    eluent.forEach(e => processKinematics(e, true));

    if (state.current.macroTexture) {
        const baseColor = new THREE.Color(0xffffff); 
        for(let i = 0; i < NUM_BINS; i++) {
            const seg = segments[i];
            let finalR = 1.0, finalG = 1.0, finalB = 1.0; 
            if (seg.weight > 0.01) {
                const factor = Math.min(1.0, seg.weight / 3.0); 
                const avgR = seg.r / seg.weight; const avgG = seg.g / seg.weight; const avgB = seg.b / seg.weight;
                finalR = 1.0 * (1 - factor) + avgR * factor; finalG = 1.0 * (1 - factor) + avgG * factor; finalB = 1.0 * (1 - factor) + avgB * factor;
            }
            state.current.macroTextureData[i*4] = Math.floor(finalR * 255); state.current.macroTextureData[i*4+1] = Math.floor(finalG * 255); state.current.macroTextureData[i*4+2] = Math.floor(finalB * 255); state.current.macroTextureData[i*4+3] = 255; 
        }
        state.current.macroTexture.needsUpdate = true;
    }

    if (solventFlowing) {
        state.current.tubeFill += FLOW_RATE * 0.05; 
    }
    
    let currentMaxCapacity = 100;
    if (state.current.activeTube < tubeData.length) {
        currentMaxCapacity = tubeData[state.current.activeTube].maxCapacity;
    }

    if (state.current.tubeFill >= currentMaxCapacity && state.current.activeTube < liquidMeshes.length - 1) {
        state.current.activeTube++;
        state.current.tubeFill = 0;
    }
    
    const targetX = -(state.current.activeTube * 45);
    const trayVelocity = (targetX - tubesGroup.position.x) * 0.08;
    tubesGroup.position.x += trayVelocity;

    for (let i = 0; i < 20; i++) {
        const isHovered = (i === state.current.hoveredTube);
        const glass = tubesGroup.children[i]?.children[0];
        
        if (glass && glass.material) {
            const targetEmissive = isHovered ? 0.25 : 0.0;
            glass.material.emissiveIntensity += (targetEmissive - glass.material.emissiveIntensity) * 0.15;
            glass.material.emissive.setHex(0x60a5fa); 
        }

        const liquid = liquidMeshes[i];
        if (liquid && liquid.material && liquid.material.uniforms) {
            liquid.material.uniforms.uSlosh.value = trayVelocity;
            liquid.material.uniforms.uTime.value += 0.015;
            
            const targetFilling = (solventFlowing && state.current.activeTube === i) ? 1.0 : 0.0;
            liquid.material.uniforms.uIsFilling.value += (targetFilling - liquid.material.uniforms.uIsFilling.value) * 0.1;

            if (i === state.current.activeTube) {
                 liquid.material.uniforms.uFill.value = Math.min(1.0, Math.max(0.001, state.current.tubeFill / 100.0));
                 const tubeInfo = tubeData[i];
                 if (tubeInfo.count > 0) {
                     const r = tubeInfo.r / tubeInfo.count; const g = tubeInfo.g / tubeInfo.count; const b = tubeInfo.b / tubeInfo.count;
                     const particleAvgColor = new THREE.Color(r, g, b);
                     const concentration = Math.min(1.0, tubeInfo.count / 20.0);
                     const baseColor = new THREE.Color(0xa5b4fc);
                     liquid.material.uniforms.uColor.value.lerpColors(baseColor, particleAvgColor, concentration);
                 }
            }
        }
    }

    state.current.particles = particles.filter(p => !p.eluted);
    state.current.eluent = eluent.filter(e => !e.eluted);

    if (meshes.peptides) { meshes.peptides.count = pCount; if(meshes.peptides.instanceMatrix) meshes.peptides.instanceMatrix.needsUpdate = true; if(meshes.peptides.instanceColor) meshes.peptides.instanceColor.needsUpdate = true; }
    if (meshes.eluent) { meshes.eluent.count = eCount; if(meshes.eluent.instanceMatrix) meshes.eluent.instanceMatrix.needsUpdate = true; if(meshes.eluent.instanceColor) meshes.eluent.instanceColor.needsUpdate = true; }

    if (activeParticles > 0 && camControls.current.targetRadius < 400) {
      const targetY = sumY / activeParticles;
      state.current.cameraTargetY += (targetY - state.current.cameraTargetY) * 0.03;
    } else {
      const defaultY = camControls.current.targetRadius < 400 ? BEAD_TOP : 0;
      state.current.cameraTargetY += (defaultY - state.current.cameraTargetY) * 0.03;
    }

    camControls.current.radius += (camControls.current.targetRadius - camControls.current.radius) * 0.05;
    const cx = camControls.current.radius * Math.sin(camControls.current.phi) * Math.cos(camControls.current.theta);
    const cz = camControls.current.radius * Math.sin(camControls.current.phi) * Math.sin(camControls.current.theta);
    const cy = camControls.current.radius * Math.cos(camControls.current.phi) + state.current.cameraTargetY;

    if (cameraRef.current) {
      cameraRef.current.position.set(cx, cy, cz);
      cameraRef.current.lookAt(0, state.current.cameraTargetY, 0);
    }
    
    if (rendererRef.current && sceneRef.current && cameraRef.current) {
      rendererRef.current.render(sceneRef.current, cameraRef.current);
      
      const halfW = rendererRef.current.domElement.clientWidth / 2;
      const halfH = rendererRef.current.domElement.clientHeight / 2;
      
      for (let i = 0; i < 20; i++) {
        const el = guiRefs.current[i];
        if (!el) continue;
        const tData = tubeData[i];
        
        if (tData.count > 0 && i === state.current.hoveredTube) {
            dummy.position.set(0, 50, 0); 
            if(tubesGroup.children[i]) {
                tubesGroup.children[i].localToWorld(dummy.position);
                dummy.position.project(cameraRef.current);
                
                if (dummy.position.z < 1 && dummy.position.z > -1 && dummy.position.x > -1 && dummy.position.x < 1 && dummy.position.y > -1 && dummy.position.y < 1) {
                    el.style.opacity = '1';
                    const x = (dummy.position.x * halfW) + halfW;
                    const y = -(dummy.position.y * halfH) + halfH;
                    el.style.transform = `translate(-50%, -100%) translate3d(${x}px, ${y - 10}px, 0)`;
                    
                    if (el.dataset.count !== String(tData.count)) {
                        el.dataset.count = tData.count;
                        let compHtml = Object.entries(tData.composition).map(([k,v]) => `<div class="flex justify-between"><span class="truncate">${k}</span><span class="font-bold">${v}</span></div>`).join('');
                        el.innerHTML = `<div class="font-bold border-b border-slate-300 dark:border-slate-600 mb-1 pb-1 text-center">Fraction ${i+1}</div>${compHtml}`;
                    }
                } else {
                    el.style.opacity = '0';
                }
            }
        } else {
            el.style.opacity = '0';
        }
      }
    }
    
    reqRef.current = requestAnimationFrame(animate);
  };

  return (
    <div className={`flex flex-col md:flex-row h-screen font-sans transition-colors duration-500 select-none ${isDarkMode ? 'dark bg-slate-900 text-slate-100' : 'bg-slate-100 text-slate-800'}`}>
      <div className="flex-1 relative cursor-grab active:cursor-grabbing overflow-hidden shadow-inner">
        <div className="absolute top-4 left-4 bg-black/50 text-white px-3 py-1 rounded-md text-sm font-medium z-10 pointer-events-none backdrop-blur-sm">
          Click & Drag to Rotate | Scroll to Zoom
        </div>
        <div className="absolute top-4 right-4 bg-black/50 text-white px-4 py-2 rounded-md text-sm font-medium z-10 backdrop-blur-sm flex flex-col items-end gap-1">
          <span>Particles Loaded: {particleCount}</span>
          <span className="text-emerald-400">Total Eluted: {collectedFractions}</span>
          <span className={solventFlowing ? "text-blue-400" : "text-amber-400"}>
            Mobile Phase: {solventFlowing ? "FLOWING" : "STATIC"}
          </span>
        </div>
        
        <div className="absolute top-0 left-0 w-full h-full pointer-events-none overflow-hidden z-20">
            {Array.from({length: 20}).map((_, i) => (
                <div 
                    key={i} 
                    ref={el => guiRefs.current[i] = el}
                    className="absolute top-0 left-0 bg-white/95 dark:bg-slate-800/95 backdrop-blur-sm text-slate-800 dark:text-slate-100 p-2 rounded-lg shadow-lg text-[10px] w-36 border border-slate-200 dark:border-slate-700 transition-opacity duration-300 pointer-events-none opacity-0"
                    style={{ willChange: 'transform' }}
                />
            ))}
        </div>

        <div className="absolute top-0 bottom-0 right-0 w-16 bg-gradient-to-r from-transparent to-white dark:to-slate-800 pointer-events-none z-20" />

        <div ref={mountRef} className="w-full h-full relative z-10" />
      </div>

      <div className="w-full md:w-80 bg-white dark:bg-slate-800 shadow-[rgba(0,0,0,0.1)_0px_0px_20px] p-6 flex flex-col gap-6 overflow-y-auto z-30 transition-colors duration-500">
        <div className="flex justify-between items-start">
          <div>
            <h1 className="text-2xl font-bold border-b border-slate-200 dark:border-slate-700 pb-2 mb-1 text-slate-900 dark:text-white">Protein Purification</h1>
            <p className="text-xs text-slate-500 dark:text-slate-400 mb-4 font-medium italic">by Maxim Savenkov</p>
          </div>
          <button onClick={() => setIsDarkMode(!isDarkMode)} className="p-2 rounded-full hover:bg-slate-100 dark:hover:bg-slate-700 transition-colors cursor-pointer mt-1">
             {isDarkMode ? <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><circle cx="12" cy="12" r="5"/><path d="M12 1v2M12 21v2M4.22 4.22l1.42 1.42M18.36 18.36l1.42 1.42M1 12h2M21 12h2M4.22 19.78l1.42-1.42M18.36 5.64l1.42-1.42"/></svg> : <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>}
          </button>
        </div>

        <div className="space-y-3">
          <h3 className="font-semibold text-slate-700 dark:text-slate-300 text-sm uppercase tracking-wider">Optics</h3>
          
          <button 
            onClick={() => setIsMacroView(!isMacroView)}
            className="relative w-full h-10 bg-slate-200 dark:bg-slate-700 rounded-lg cursor-pointer overflow-hidden shadow-inner border border-slate-300 dark:border-slate-600"
          >
            <div className={`absolute top-1 bottom-1 w-[calc(50%-4px)] bg-white dark:bg-slate-800 rounded shadow-sm transition-transform duration-300 ease-in-out ${isMacroView ? 'translate-x-[calc(100%+4px)]' : 'translate-x-1'}`} />
            <div className="absolute inset-0 flex items-center justify-between text-xs font-bold px-1 pointer-events-none">
               <span className={`transition-colors duration-300 flex-1 text-center ${!isMacroView ? 'text-blue-700 dark:text-blue-400' : 'text-slate-500 dark:text-slate-400'}`}>MICRO (PARTICLES)</span>
               <span className={`transition-colors duration-300 flex-1 text-center ${isMacroView ? 'text-emerald-700 dark:text-emerald-400' : 'text-slate-500 dark:text-slate-400'}`}>MACRO (VOLUME)</span>
            </div>
          </button>
          
          <button 
            onClick={handleZoomToggle}
            className={`w-full py-2 px-4 rounded-md font-medium transition-colors border bg-slate-50 dark:bg-slate-700 border-slate-200 dark:border-slate-600 text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-600 cursor-pointer`}
          >
            Toggle Macro / Micro Focus
          </button>
          
          <label className="flex items-center gap-2 cursor-pointer p-2 rounded hover:bg-slate-50 dark:hover:bg-slate-700/50 border border-transparent">
            <input 
              type="checkbox" 
              checked={beadsTransparent} 
              onChange={toggleTransparency}
              className="w-4 h-4 text-blue-600 cursor-pointer"
            />
            <span className="text-sm font-medium dark:text-slate-300 cursor-pointer">Transparent Beads</span>
          </label>
        </div>

        <div className="space-y-3">
          <h3 className="font-semibold text-slate-700 dark:text-slate-300 text-sm uppercase tracking-wider">Stationary Phase</h3>
          <div className="flex flex-col gap-2">
            {[
              { id: MODES.SEC, label: 'Size-Exclusion (Gel Filtration)' },
              { id: MODES.IEC, label: 'Ion-Exchange' },
              { id: MODES.AFF, label: 'Affinity' },
              { id: MODES.RPC, label: 'Reverse-Phase (Hydrophobic)' }
            ].map(m => (
              <label key={m.id} className="flex items-center gap-2 cursor-pointer p-2 rounded hover:bg-slate-50 dark:hover:bg-slate-700/50 border border-transparent hover:border-slate-200 dark:hover:border-slate-600">
                <input 
                  type="radio" 
                  name="mode" 
                  checked={mode === m.id} 
                  onChange={() => handleModeChange(m.id)}
                  className="w-4 h-4 text-blue-600 cursor-pointer"
                />
                <span className="text-sm font-medium dark:text-slate-200 cursor-pointer">{m.label}</span>
              </label>
            ))}
          </div>

          <div className="p-3 bg-slate-50 dark:bg-slate-700/50 rounded border border-slate-200 dark:border-slate-600 mt-2">
            {mode === MODES.SEC && (
               <div>
                 <label className="flex justify-between text-xs font-bold text-slate-700 dark:text-slate-300 mb-1">
                   <span>Resin Pore Size</span>
                   <span>{poreSize.toFixed(1)} kDa</span>
                 </label>
                 <input type="range" min="1" max="10" step="0.1" value={poreSize} onChange={e => setPoreSize(parseFloat(e.target.value))} className="w-full accent-blue-600 cursor-pointer" />
               </div>
            )}
            {mode === MODES.IEC && (
               <div>
                 <label className="flex justify-between text-xs font-bold text-slate-700 dark:text-slate-300 mb-1">
                   <span>Bead Charge Density</span>
                   <span>{ionCharge > 0 ? '+' : ''}{ionCharge.toFixed(1)}x</span>
                 </label>
                 <input 
                   type="range" min="-2" max="2" step="0.1" 
                   value={ionCharge} 
                   onChange={e => setIonCharge(parseFloat(e.target.value))} 
                   className="w-full appearance-none h-2 rounded-full outline-none [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:w-4 [&::-webkit-slider-thumb]:h-4 [&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:bg-[var(--thumb-color)] [&::-webkit-slider-thumb]:shadow-md [&::-webkit-slider-thumb]:border [&::-webkit-slider-thumb]:border-slate-200 [&::-webkit-slider-thumb]:transition-colors cursor-pointer" 
                   style={{
                       background: ionCharge > 0 
                         ? `linear-gradient(to right, #e2e8f0 50%, #3b82f6 50%, #3b82f6 ${50 + (ionCharge/2)*50}%, #e2e8f0 ${50 + (ionCharge/2)*50}%)`
                         : `linear-gradient(to right, #e2e8f0 ${50 - (Math.abs(ionCharge)/2)*50}%, #ef4444 ${50 - (Math.abs(ionCharge)/2)*50}%, #ef4444 50%, #e2e8f0 50%)`,
                       '--thumb-color': ionCharge > 0 ? '#3b82f6' : (ionCharge < 0 ? '#ef4444' : '#ffffff')
                   }}
                 />
                 <div className="flex justify-between text-[9px] text-slate-400 mt-1 font-medium">
                     <span>Anionic</span>
                     <span>Neutral</span>
                     <span>Cationic</span>
                 </div>
               </div>
            )}
            {mode === MODES.AFF && (
               <div className="flex flex-col gap-2">
                 <label className="text-xs font-bold text-slate-700 dark:text-slate-300">Immobilized Ligand Shape</label>
                 <div className="flex gap-2">
                    <button onClick={() => setEpitopeShape('A')} className={`cursor-pointer flex-1 py-1.5 flex items-center justify-center gap-2 text-xs rounded border ${epitopeShape === 'A' ? 'bg-emerald-100 dark:bg-emerald-900/50 border-emerald-500 text-emerald-800 dark:text-emerald-400 font-bold' : 'bg-white dark:bg-slate-700 border-slate-300 dark:border-slate-500 text-slate-500 dark:text-slate-300'}`}>
                       <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><circle cx="12" cy="12" r="10"/></svg>
                       Target A
                    </button>
                    <button onClick={() => setEpitopeShape('B')} className={`cursor-pointer flex-1 py-1.5 flex items-center justify-center gap-2 text-xs rounded border ${epitopeShape === 'B' ? 'bg-purple-100 dark:bg-purple-900/50 border-purple-500 text-purple-800 dark:text-purple-400 font-bold' : 'bg-white dark:bg-slate-700 border-slate-300 dark:border-slate-500 text-slate-500 dark:text-slate-300'}`}>
                       <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><path d="M2 22h20L12 2z"/></svg>
                       Target B
                    </button>
                 </div>
               </div>
            )}
            {mode === MODES.RPC && (
               <div>
                 <label className="flex justify-between text-xs font-bold text-slate-700 dark:text-slate-300 mb-1">
                   <span>Mobile Phase Polarity</span>
                   <span>{(mobilePolarity * 100).toFixed(0)}%</span>
                 </label>
                 <input type="range" min="0" max="1" step="0.05" value={mobilePolarity} onChange={e => setMobilePolarity(parseFloat(e.target.value))} className="w-full accent-pink-500 cursor-pointer" />
                 <p className="text-[10px] text-slate-500 dark:text-slate-400 mt-1">Lower polarity (organic solvent) elutes hydrophobic peptides faster.</p>
               </div>
            )}
          </div>
        </div>

        <div className="space-y-3 mt-auto">
          <h3 className="font-semibold text-slate-700 dark:text-slate-300 text-sm uppercase tracking-wider">Process Control</h3>
          <div className="grid grid-cols-2 gap-2">
            <button 
              onPointerDown={startLoadingSample}
              onPointerUp={stopLoadingSample}
              onPointerLeave={stopLoadingSample}
              disabled={particleCount > MAX_PARTICLES - 100}
              className="py-2 px-2 bg-emerald-100 dark:bg-emerald-900/60 text-emerald-800 dark:text-emerald-300 border border-emerald-300 dark:border-emerald-700 rounded-md text-sm font-bold hover:bg-emerald-200 dark:hover:bg-emerald-800 transition-colors shadow-sm disabled:opacity-50 select-none touch-none cursor-pointer"
            >
              Load Sample
            </button>
            <button 
              onClick={() => setSolventFlowing(!solventFlowing)}
              className={`py-2 px-2 border rounded-md text-sm font-bold transition-colors shadow-sm select-none cursor-pointer ${solventFlowing ? 'bg-blue-600 text-white border-blue-700 hover:bg-blue-700' : 'bg-blue-50 dark:bg-slate-700 text-blue-700 dark:text-blue-300 border-blue-200 dark:border-slate-600 hover:bg-blue-100 dark:hover:bg-slate-600'}`}
            >
              {solventFlowing ? 'Stop Flow' : 'Run Solvent'}
            </button>
          </div>

          {(mode === MODES.IEC || mode === MODES.AFF || mode === MODES.RPC) && (
            <button 
              onPointerDown={startLoadingEluent}
              onPointerUp={stopLoadingEluent}
              onPointerLeave={stopLoadingEluent}
              disabled={!solventFlowing}
              className={`w-full py-2 px-4 rounded-md text-sm font-bold transition-colors shadow-sm border select-none touch-none cursor-pointer ${solventFlowing ? 'bg-indigo-50 dark:bg-indigo-900/60 text-indigo-700 dark:text-indigo-300 border-indigo-200 dark:border-indigo-700 hover:bg-indigo-100 dark:hover:bg-indigo-800' : 'bg-slate-100 dark:bg-slate-800 text-slate-400 dark:text-slate-500 border-slate-200 dark:border-slate-700 cursor-not-allowed'}`}
            >
              Load Eluent
            </button>
          )}

          <button 
            onClick={flushColumn} 
            className="w-full py-2 px-4 bg-slate-800 dark:bg-slate-900 text-white rounded-md text-sm font-bold hover:bg-slate-700 dark:hover:bg-slate-950 border dark:border-slate-700 transition-colors shadow-sm mt-2 cursor-pointer"
          >
            Flush & Prepare Column
          </button>
        </div>

        <div className="bg-slate-50 dark:bg-slate-700/50 p-4 rounded-md border border-slate-200 dark:border-slate-600 text-xs text-slate-600 dark:text-slate-400">
          <h4 className="font-bold mb-3 text-slate-800 dark:text-slate-200 uppercase tracking-wider">Continuous Parameter Key</h4>
          
          {mode === MODES.SEC && (
            <div className="space-y-4">
              <div>
                <div className="flex justify-between text-[10px] font-bold mb-1">
                  <span>Small (Enters Pores)</span>
                  <span>Large (Excluded)</span>
                </div>
                <div className="h-3 w-full rounded-sm bg-gradient-to-r from-red-500 to-blue-500 shadow-inner"></div>
              </div>
              <ul className="space-y-2 mt-3 pt-3 border-t border-slate-200 dark:border-slate-600">
                <li className="flex items-center gap-2"><div className="w-3 h-3 border border-slate-400 bg-transparent shadow-sm"></div> Polymer Gel Matrix</li>
              </ul>
            </div>
          )}

          {mode === MODES.IEC && (
            <div className="space-y-4">
              <div>
                <div className="flex justify-between text-[10px] font-bold mb-1">
                  <span>Strong Anion (-2)</span>
                  <span>Neutral</span>
                  <span>Strong Cation (+2)</span>
                </div>
                <div className="h-3 w-full rounded-sm bg-gradient-to-r from-red-500 via-gray-400 to-blue-500 shadow-inner"></div>
              </div>
              <ul className="space-y-2 mt-3 pt-3 border-t border-slate-200 dark:border-slate-600">
                <li className="flex items-center gap-2"><div className="w-1.5 h-1.5 rounded-full bg-yellow-400 mx-0.5 shadow-sm"></div> Salt Ion (Eluent)</li>
                <li className="flex items-center gap-2"><div className="w-3 h-3 rounded-full bg-red-300 dark:bg-red-400 shadow-sm"></div> Anionic Bead (-)</li>
              </ul>
            </div>
          )}

          {mode === MODES.AFF && (
            <div className="space-y-4">
              <div>
                <div className="flex justify-between text-[10px] font-bold mb-1">
                  <span>No Affinity</span>
                  <span>High Affinity</span>
                </div>
                <div className="h-3 w-full rounded-sm bg-gradient-to-r from-gray-400 to-emerald-500 shadow-inner"></div>
              </div>
              <ul className="space-y-2 mt-3 pt-3 border-t border-slate-200 dark:border-slate-600">
                <li className="flex items-center gap-2"><div className="w-1.5 h-1.5 rounded-full bg-purple-400 mx-0.5 shadow-sm"></div> Free Ligand (Eluent)</li>
                <li className="flex items-center gap-2"><div className="w-3 h-3 rounded-full bg-slate-200 dark:bg-slate-600 border border-slate-400 flex items-center justify-center"><div className="w-1 h-1 rounded-full bg-emerald-500"></div></div> Bead w/ Epitope</li>
              </ul>
            </div>
          )}

          {mode === MODES.RPC && (
            <div className="space-y-4">
              <div>
                <div className="flex justify-between text-[10px] font-bold mb-1">
                  <span>Hydrophilic</span>
                  <span>Highly Hydrophobic</span>
                </div>
                <div className="h-3 w-full rounded-sm bg-gradient-to-r from-sky-400 to-orange-500 shadow-inner"></div>
              </div>
              <ul className="space-y-2 mt-3 pt-3 border-t border-slate-200 dark:border-slate-600">
                <li className="flex items-center gap-2"><div className="w-1.5 h-1.5 rounded-full bg-pink-400 mx-0.5 shadow-sm"></div> Organic Solvent (Eluent)</li>
                <li className="flex items-center gap-2"><div className="w-3 h-3 rounded-full bg-slate-200 dark:bg-slate-600 relative"><div className="absolute top-0 right-0 w-1.5 h-[2px] bg-slate-600 dark:bg-slate-400 rotate-45"></div></div> Alkyl Chain Bead</li>
              </ul>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}